"""Light *Located event table* path: events with a single resolved ``geo_unit_id``.

The cheap feed for ``core/aggregate``. A *Decoded event table* carries
``person_id`` / ``venue_id`` but no geo unit; the full *Enriched event table*
does, but only by joining the **entire** people lookup (plus every
``people_properties`` column) and the whole venues lookup. This module joins
**only** ``geo_unit_id`` from those lookups and coalesces it to one column per
event (venue-then-person priority), returning just ``time, geo_unit_id``.

The venue/person priority is an analysis choice (ADR-0005). No render deps are
imported here (ADR-0002).
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .june_events import (
    PEOPLE_DATASET,
    VENUES_DATASET,
    dataset_field_names,
    enrich_with_people,
    enrich_with_venues,
    load_decoded_events,
    load_people_lookup,
    load_venues_lookup,
)

# Geo-source name -> (event id column, its prefixed geo column after the join,
# lookup dataset path the geo unit is read from).
_GEO_SOURCES = {
    "venue": ("venue_id", "venue_geo_unit_id", VENUES_DATASET),
    "person": ("person_id", "person_geo_unit_id", PEOPLE_DATASET),
}

_LOOKUP_GEO_COLUMN = "geo_unit_id"

logger = logging.getLogger(__name__)


def load_geo_events(
    path: str,
    dataset_path: str,
    *,
    geo_priority=("venue", "person"),
    source_geo=(),
) -> pd.DataFrame | None:
    """Load one event type as ``time, geo_unit_id`` — the *Located event table*.

    Resolves each event's geo unit by joining **only** ``geo_unit_id`` from the
    venue/person lookups and coalescing per ``geo_priority``. A source that
    cannot supply a geo unit is skipped, not an error — whether **absent** (its
    id column isn't on this event type, or its lookup is missing) or
    **malformed** (the lookup exists but lacks ``geo_unit_id`` or its own id
    column; logged at DEBUG). Rows with no resolvable geo unit keep ``NaN`` —
    ``aggregate_events`` drops them. Returns ``None`` if the dataset is absent.

    Each source named in ``source_geo`` adds a ``<source>_geo_unit_id`` column
    (that source's own geo unit, before coalescing) from the same read; it does
    not affect ``geo_unit_id``. A source that cannot supply geo gives an
    all-``NaN`` column, so the columns depend only on the call.
    """
    for source in (*geo_priority, *source_geo):
        if source not in _GEO_SOURCES:
            raise ValueError(
                f"unknown geo source {source!r}; expected one of "
                f"{sorted(_GEO_SOURCES)}"
            )

    raw_fields = dataset_field_names(path, dataset_path)
    if raw_fields is None:
        return None

    # Every source to join, once each: the priority first, then source columns.
    sources = list(dict.fromkeys((*geo_priority, *source_geo)))
    # Only load the id columns this event type actually has, plus time.
    wanted_ids = [
        id_column
        for source in sources
        if (id_column := _GEO_SOURCES[source][0]) in raw_fields
    ]
    events = load_decoded_events(
        path, dataset_path, columns=["time", *wanted_ids]
    )
    if events is None:
        return None

    unresolved = pd.Series(np.nan, index=events.index, dtype="float64")
    geo_by_source = {
        source: _source_geo_unit(path, events, source) for source in sources
    }

    resolved = unresolved
    for source in geo_priority:
        if geo_by_source[source] is not None:
            resolved = resolved.fillna(geo_by_source[source])

    located = {"time": events["time"].to_numpy(), "geo_unit_id": resolved.to_numpy()}
    for source in source_geo:
        source_geo_unit = geo_by_source[source]
        if source_geo_unit is None:
            source_geo_unit = unresolved
        located[_GEO_SOURCES[source][1]] = source_geo_unit.to_numpy(dtype="float64")
    return pd.DataFrame(located)


def _source_geo_unit(path, events, source):
    """One **Geo source**'s geo unit per event row (``float64``, ``NaN`` where the
    id has no lookup row), or ``None`` if the source cannot supply geo."""
    id_column, geo_column, lookup_dataset = _GEO_SOURCES[source]
    if id_column not in events.columns:
        return None  # absent source: id column not on this event type
    # Peek then project: skip a source whose lookup can't supply geo, rather
    # than let the projected read raise. Two skip cases:
    #   absent   - lookup dataset missing: nothing to join from (silent).
    #   malformed - dataset exists but lacks a projected column (below).
    lookup_fields = dataset_field_names(path, lookup_dataset)
    if lookup_fields is None:
        return None  # absent source: lookup dataset missing
    missing = [
        column
        for column in (id_column, _LOOKUP_GEO_COLUMN)
        if column not in lookup_fields
    ]
    if missing:
        # Malformed source: dataset exists but can't yield geo. Skip (contract:
        # not an error), but surface it — load_raw_table's strict projection
        # validation (ADR-0004) would otherwise KeyError here; soft-skip is the
        # geo side's job (ADR-0005).
        logger.debug(
            "skipping %s geo source: lookup %r missing %r",
            source,
            lookup_dataset,
            missing,
        )
        return None
    projection = [id_column, _LOOKUP_GEO_COLUMN]
    if source == "venue":
        lookup = load_venues_lookup(path, columns=projection)
        joined = enrich_with_venues(events[[id_column]], lookup)
    else:
        lookup = load_people_lookup(path, include_properties=False, columns=projection)
        joined = enrich_with_people(events[[id_column]], lookup)
    return joined[geo_column].astype("float64")
