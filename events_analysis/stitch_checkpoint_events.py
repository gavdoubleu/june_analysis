"""Stitch two checkpoint-resumed runs' Events files into one.

Scenario: a run (`--first-run-dir`) wrote checkpoints and was later resumed
from one of them by a second run (`--second-run-dir`, possibly with different
config from that point on — e.g. a different transmissibility). Both share
every simulated day up to and including the checkpointed day and diverge
after it. This script builds one `simulation_events.h5` that is the first run
before the split time, followed by the whole of the second run — a seamless
timeline with no double-counted event.

Where the split falls. JUNE writes a checkpoint at the end of a completed day
and resumes at the next day, re-running nothing of the checkpointed day. Yet
the second run's earliest events fall *inside* the checkpointed day: disease
progression runs at each timestep's start and logs every trajectory
transition since a person's last processed time, stamped with the
transition's own continuous time. So the second run's first timestep (e.g.
day 55, 00:00, after a day-54 checkpoint) logs transitions timed after the
checkpointed day's last timestep start (13:00 = `time` 54.5417). The first
run logged those same transitions on its own day 55, so both runs hold them.
Everything the first run logged during the checkpointed day is timed at or
before 13:00, and the second run holds none of it.

The split time is auto-detected as the second run's earliest event time; the
second run owns everything from there on. That time is necessarily after the
checkpointed day's last timestep start, so `time < split_time` keeps every
first-run row at that timestep (e.g. its 13:00 infections). A whole-day cut
(`time < 54.0`) instead discards the checkpointed day, which the second run
never regenerates — a visible downwards spike on the join day.
`--split-day` exists only to override the auto-detection.

Lookups: `lookups/people` lists only the people a run's events reference, so
it differs between the two runs even with a shared World file. It and
`lookups/people_properties/*` are merged as a union by `person_id` (second run
wins on overlap; a shared person must match exactly, else the stitch fails).
The other lookups are copied from the first run after a shape, dtype and
first/last-chunk check against the second; `metadata/` registries must match
exactly and are copied from the first run. After writing,
every event's `person_id` must appear in the merged people lookup.

Only plain, already-decompressed `.h5` inputs are supported (see each run
dir's `simulation_events.h5.bz2` — decompress with `bunzip2` first).

Usage (defaults match the full_gb_2.0_checkpointed -> full_gb_0.8_day54 pair;
override the arguments below to stitch a different pair):

    python events_analysis/stitch_checkpoint_events.py \
        --first-run-dir data/runs/full_gb_2.0_checkpointed \
        --second-run-dir data/runs/full_gb_0.8_day54 \
        --output-dir data/runs/full_gb_2.0_then_0.8_day54
"""

import argparse
import datetime
import glob
import logging
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.load_data import load_geo_events  # noqa: E402
from core.load_data.june_events import PEOPLE_DATASET  # noqa: E402
from core.load_data.june_events.introspect.scan import inspect_file  # noqa: E402
from events_analysis.people_lookup_merge import (  # noqa: E402
    EXAMPLE_ID_COUNT,
    PERSON_ID_FIELD,
    merge_people_lookups,
    merge_people_property,
)

PEOPLE_PROPERTIES_GROUP_NAME = "people_properties"
PEOPLE_PROPERTIES_GROUP = f"lookups/{PEOPLE_PROPERTIES_GROUP_NAME}"

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

EVENTS_PREFIX = "events/"
REGISTRIES_PREFIX = "metadata/registries/"
TIME_FIELD = "time"
CHUNK_ROWS = 5_000_000  # matches core/load_data/june_events/io/raw_tables.py

# Rows scanned per second-run event table when auto-detecting the resume time.
# Rows are appended in flush order and every rank's first flush is capped at
# `output.max_event_buffer_size` (1e5), so the earliest simulated timestep is
# far inside this window. `stitch_event_type` recomputes the minimum exactly
# over every row as it copies, and `check_boundary` fails if the two disagree.
RESUME_SCAN_ROWS = CHUNK_ROWS

# Tolerance for comparing the split time with the second run's earliest event
# (`check_boundary`, the `--split-day` warning). Any split in (checkpointed
# day's last timestep start, second run's earliest event] yields the same
# stitch, but only the earliest event is readable from the files, so that is
# the split. Auto-detected, the split *is* that event's time, so only float
# noise needs tolerating. The cut itself is an exact `time < split_time`.
TIME_TOLERANCE_DAYS = 1e-6


# --------------------------------------------------------------------------
# Preconditions: the two runs must be resumable from one another at all.
# --------------------------------------------------------------------------

def _read_manifest(run_dir: Path) -> dict:
    with open(run_dir / "manifest.yaml") as fh:
        return yaml.safe_load(fh)


def _read_start_date(run_dir: Path) -> str:
    """Find `time.start_date` in whichever snapshotted config carries it.

    The main simulation config's filename varies between runs (`simulation.yaml`,
    `simulation2.yaml`, ...), so search `configs/*.yaml` for the one with a
    top-level `time:` block rather than assuming a name.
    """
    for config_path in glob.glob(str(run_dir / "configs" / "*.yaml")):
        with open(config_path) as fh:
            config = yaml.safe_load(fh)
        if isinstance(config, dict) and "time" in config:
            return config["time"]["start_date"]
    raise ValueError(f"no config with a 'time.start_date' block found under {run_dir}/configs")


def check_runs_are_stitchable(first_run_dir: Path, second_run_dir: Path) -> None:
    """Hard-fail if the two runs don't share a world and a start date.

    Same start date makes `time` (days since start) comparable across the two
    files; same world file means the World-derived lookups should agree,
    which `check_shared_lookups_match` spot-checks. `lookups/people` is not
    World-determined (each run lists only the people its events reference),
    so `write_lookups` merges it from both runs.
    """
    first_manifest = _read_manifest(first_run_dir)
    second_manifest = _read_manifest(second_run_dir)

    first_world = first_manifest["lineage"]["world_path"]
    second_world = second_manifest["lineage"]["world_path"]
    if first_world != second_world:
        raise ValueError(
            f"world file mismatch: {first_run_dir} used {first_world!r}, "
            f"{second_run_dir} used {second_world!r} — not stitchable"
        )

    first_start = _read_start_date(first_run_dir)
    second_start = _read_start_date(second_run_dir)
    if first_start != second_start:
        raise ValueError(
            f"start_date mismatch: {first_run_dir} started {first_start!r}, "
            f"{second_run_dir} started {second_start!r} — 'time' values aren't comparable"
        )

    logger.info("preconditions OK: same world (%s), same start_date (%s)", first_world, first_start)


def check_registries_match(first_h5: Path, second_h5: Path) -> None:
    """Hard-fail if the two files' registries differ.

    Event tables store registry *indices*, not labels — if a registry's order
    or contents differ between the two runs, pasting index columns together
    would silently mislabel one half once decoded.
    """
    first_registries = inspect_file(str(first_h5)).registries
    second_registries = inspect_file(str(second_h5)).registries

    if first_registries.keys() != second_registries.keys():
        raise ValueError(
            f"registry set mismatch: {first_h5} has {sorted(first_registries)}, "
            f"{second_h5} has {sorted(second_registries)}"
        )
    for name, first_values in first_registries.items():
        second_values = second_registries[name]
        if first_values != second_values:
            raise ValueError(
                f"registry {name!r} differs between files: "
                f"{first_h5} has {first_values}, {second_h5} has {second_values}"
            )

    logger.info("registries OK: %d registries identical across both files", len(first_registries))


def _lookup_dataset_paths(h5: h5py.File) -> set[str]:
    paths = set()
    if "lookups" in h5:
        h5["lookups"].visititems(
            lambda name, obj: paths.add(f"lookups/{name}") if isinstance(obj, h5py.Dataset) else None
        )
    return paths


def _blocks_differ(first_block: np.ndarray, second_block: np.ndarray) -> bool:
    """Element-wise inequality, field by field; NaN counts as equal to NaN."""
    for field in first_block.dtype.names or (None,):
        first_values = first_block if field is None else first_block[field]
        second_values = second_block if field is None else second_block[field]
        differs = first_values != second_values
        if np.issubdtype(first_values.dtype, np.floating):
            differs &= ~(np.isnan(first_values) & np.isnan(second_values))
        if np.any(differs):
            return True
    return False


def check_shared_lookups_match(first_h5: h5py.File, second_h5: h5py.File) -> None:
    """Hard-fail if a lookup copied from the first run differs from the second's.

    `write_lookups` copies every lookup except `people` and `people_properties/*`
    from the first run. Both runs share a World file, so those tables should be
    identical; this checks shape and dtype, then the first and last storage
    chunks element-wise (`CHUNK_ROWS` rows for a contiguous table) — a cheap
    tripwire, not a full comparison.

    Also requires both runs to hold the same set of lookup datasets, including
    `people_properties/*`, which `write_lookups` merges by name.
    """
    first_paths = _lookup_dataset_paths(first_h5)
    second_paths = _lookup_dataset_paths(second_h5)
    for path in sorted(first_paths ^ second_paths):
        holder = first_h5 if path in first_paths else second_h5
        raise ValueError(f"{path} is only in {holder.filename} — the two runs' lookups don't match")

    for path in sorted(first_paths):
        if path == PEOPLE_DATASET or path.startswith(f"{PEOPLE_PROPERTIES_GROUP}/"):
            continue
        first_dset, second_dset = first_h5[path], second_h5[path]
        if first_dset.shape != second_dset.shape or first_dset.dtype != second_dset.dtype:
            raise ValueError(
                f"{path} differs between runs in shape/dtype: {first_h5.filename} has "
                f"{first_dset.shape} {first_dset.dtype}, {second_h5.filename} has "
                f"{second_dset.shape} {second_dset.dtype}"
            )
        if first_dset.ndim == 0 or first_dset.shape[0] == 0:
            continue
        row_count = first_dset.shape[0]
        block_rows = first_dset.chunks[0] if first_dset.chunks else CHUNK_ROWS
        last_start = (row_count - 1) // block_rows * block_rows
        for start in sorted({0, last_start}):
            stop = min(start + block_rows, row_count)
            if _blocks_differ(first_dset[start:stop], second_dset[start:stop]):
                raise ValueError(
                    f"{path} differs between {first_h5.filename} and {second_h5.filename} "
                    f"in rows {start}:{stop} — the two runs don't share this lookup"
                )

    logger.info("shared lookups OK: %d lookup datasets present in both files", len(first_paths))


# --------------------------------------------------------------------------
# The merge itself.
# --------------------------------------------------------------------------

def _event_type_paths(h5_path: Path) -> set[str]:
    summary = inspect_file(str(h5_path))
    return {d.path for d in summary.datasets if d.path.startswith(EVENTS_PREFIX)}


def check_event_types_match(first_h5: Path, second_h5: Path) -> set[str]:
    """Hard-fail if the two files hold different `events/*` tables; return the
    shared set.

    A resumed run records the same event types as the run it resumed from. A
    type in only one file would have no defined join: copied whole from the
    first run it would carry the abandoned timeline past the split.
    """
    first_paths = _event_type_paths(first_h5)
    second_paths = _event_type_paths(second_h5)
    if first_paths != second_paths:
        raise ValueError(
            f"event type mismatch: only in {first_h5}: {sorted(first_paths - second_paths)}, "
            f"only in {second_h5}: {sorted(second_paths - first_paths)}"
        )
    return first_paths


def detect_resume_time(second_h5: h5py.File) -> float:
    """Earliest event time recorded by the resumed run: the split time, from
    which the resumed run owns every event (see the module docstring).

    Scans the head of every `events/*` table rather than every row: see
    `RESUME_SCAN_ROWS`. Minimum is taken across event types because types
    start at different times after the resume. Progression-driven types
    (symptom changes, admissions, deaths, ...) carry continuous transition
    times from just after the checkpointed day's last timestep start, while
    timestep-stamped types (`events/infections`) start at the next day. A cut
    there would keep the first run's progression rows in between and
    double-count them.
    """
    resume_time = None
    for name, dataset in second_h5.get("events", {}).items():
        if TIME_FIELD not in (dataset.dtype.names or ()) or dataset.shape[0] == 0:
            continue
        head_min = float(dataset.fields(TIME_FIELD)[:RESUME_SCAN_ROWS].min())
        resume_time = head_min if resume_time is None else min(resume_time, head_min)
        logger.debug("events/%s: earliest time in second run's first %d rows is %s",
                     name, RESUME_SCAN_ROWS, head_min)

    if resume_time is None:
        raise ValueError(f"{second_h5.filename} has no non-empty event table with a {TIME_FIELD!r} field")
    return resume_time


def _copy_chunks_filtered(
    source_dset: h5py.Dataset, dest_dset: h5py.Dataset, start_offset: int, time_mask_fn
) -> tuple[int, float | None, float | None]:
    """Append `source_dset`'s rows (optionally filtered) onto `dest_dset`, starting
    at row `start_offset` (so a second call appends after a first, rather than
    overwriting it). Returns the row count in `dest_dset` after this call, plus
    the smallest and largest `time` among the rows this call kept (both `None`
    if it kept none).

    Reads in `CHUNK_ROWS`-row blocks so a multi-GB event type never needs to
    fit in memory whole. `time_mask_fn(chunk) -> bool array` selects which
    rows of a chunk to keep; pass `None` to keep every row.

    The min/max are taken over the rows themselves, not over the first and last
    of them: event tables are written in per-rank flush order, so they are only
    loosely time-ordered and their endpoints are not their extremes.
    """
    n_written = start_offset
    kept_min = kept_max = None
    n_rows = source_dset.shape[0]
    for start in range(0, n_rows, CHUNK_ROWS):
        chunk = source_dset[start : start + CHUNK_ROWS]
        if time_mask_fn is not None:
            chunk = chunk[time_mask_fn(chunk)]
        if len(chunk) == 0:
            continue
        chunk_times = chunk[TIME_FIELD]
        chunk_min, chunk_max = float(chunk_times.min()), float(chunk_times.max())
        kept_min = chunk_min if kept_min is None else min(kept_min, chunk_min)
        kept_max = chunk_max if kept_max is None else max(kept_max, chunk_max)
        dest_dset.resize(n_written + len(chunk), axis=0)
        dest_dset[n_written : n_written + len(chunk)] = chunk
        n_written += len(chunk)
    return n_written, kept_min, kept_max


def stitch_event_type(
    first_h5: h5py.File,
    second_h5: h5py.File,
    output_h5: h5py.File,
    event_path: str,
    split_time: float,
) -> float | None:
    """Write one `events/<type>` dataset: first run's rows before `split_time`,
    then all of the second run's rows. Returns this type's earliest second-run
    event time (`None` if the second run has none), for `check_boundary`.
    Both files must hold `event_path` (see `check_event_types_match`).
    """
    first_dset = first_h5[event_path]
    second_dset = second_h5[event_path]

    if TIME_FIELD not in first_dset.dtype.names or TIME_FIELD not in second_dset.dtype.names:
        raise ValueError(f"{event_path} is missing a {TIME_FIELD!r} field in one of the input files")

    output_dset = _create_like(output_h5, event_path, first_dset)

    n_from_first, _, last_kept_time = _copy_chunks_filtered(
        first_dset, output_dset, 0, lambda chunk: chunk[TIME_FIELD] < split_time
    )
    n_total, first_second_time, _ = _copy_chunks_filtered(second_dset, output_dset, n_from_first, None)
    n_from_second = n_total - n_from_first

    logger.info(
        "%s: %d rows from first run (time<%s, last kept %s) + %d rows from second run "
        "(first %s) = %d total",
        event_path, n_from_first, split_time, last_kept_time, n_from_second,
        first_second_time, n_total,
    )
    return first_second_time


def load_stitched_located_events(
    first_run_dir: Path, second_run_dir: Path, event_path: str
) -> tuple[pd.DataFrame, float]:
    """In-memory equivalent of the file-level stitch, for one event type.

    For plotting: joins the two runs the same way `main` does, without writing
    a third `simulation_events.h5` (the two inputs are already 8-9GB each).
    Runs the same preconditions as the CLI path — `check_runs_are_stitchable`,
    `check_registries_match` — auto-detects the resume time via
    `detect_resume_time`, then loads `event_path` from both runs through
    `load_geo_events` and returns `first_run[time < split_time]` concatenated
    with all of `second_run`, plus the split time used.

    Unlike `check_boundary`, this only has one event type loaded, so it can't
    fall back to another type's earliest time if `event_path` happens to be
    silent at the exact resume instant — it warns rather than raises in that
    case, since a silent type at the boundary is expected behaviour, not a
    stitching fault.
    """
    check_runs_are_stitchable(first_run_dir, second_run_dir)
    first_h5_path = first_run_dir / "simulation_events.h5"
    second_h5_path = second_run_dir / "simulation_events.h5"
    check_registries_match(first_h5_path, second_h5_path)
    if event_path not in check_event_types_match(first_h5_path, second_h5_path):
        raise KeyError(f"{event_path} not present in {first_run_dir} or {second_run_dir}")

    with h5py.File(second_h5_path, "r") as second_h5:
        split_time = detect_resume_time(second_h5)

    first_located = load_geo_events(str(first_h5_path), event_path)
    second_located = load_geo_events(str(second_h5_path), event_path)

    first_kept = first_located[first_located[TIME_FIELD] < split_time]
    second_earliest = float(second_located[TIME_FIELD].min())
    if abs(second_earliest - split_time) > TIME_TOLERANCE_DAYS:
        logger.warning(
            "%s: second run's earliest event is %s, not split_time=%s (offset %.4f days) — "
            "expected if this event type is silent at the resume instant",
            event_path, second_earliest, split_time, second_earliest - split_time,
        )

    stitched = pd.concat([first_kept, second_located], ignore_index=True)
    logger.info(
        "%s: %d rows from first run (time<%s) + %d rows from second run = %d total",
        event_path, len(first_kept), split_time, len(second_located), len(stitched),
    )
    return stitched, split_time


def check_boundary(split_time: float, second_run_first_times: dict[str, float], strict: bool = True) -> None:
    """Report on whether the join came out seamless, using the exact per-row
    minima gathered while copying rather than `detect_resume_time`'s head scan.

    The one invariant that makes the timeline continuous: `split_time` is the
    second run's earliest event. Earlier, and the window [earliest, split) is
    kept from both runs and double-counted; later, and the window [split,
    earliest) is kept from neither — the anomalous dip on the join day when
    the split falls at or before the checkpointed day's last timestep start.
    The comparison is against the *global* earliest across event types, since
    types legitimately start at different times after the resume (see
    `detect_resume_time`).

    `strict` raises on a violation; it is off when the caller overrode the split
    time by hand, where a deliberate gap or overlap is the caller's business.
    """
    if not second_run_first_times:
        raise ValueError("no event type has second-run rows — nothing was stitched")

    earliest_path = min(second_run_first_times, key=second_run_first_times.get)
    earliest_time = second_run_first_times[earliest_path]
    offset = earliest_time - split_time

    if abs(offset) > TIME_TOLERANCE_DAYS:
        if offset > 0:
            problem = (f"gap at the join: {offset:.4f} days were trimmed from the first run and "
                       f"never replaced by the second")
        else:
            problem = (f"overlap at the join: {-offset:.4f} days are present from both runs and "
                       f"double-counted")
        message = (
            f"{problem} — split_time={split_time} but the second run's first event is "
            f"{earliest_time} ({earliest_path}); rerun with --split-day {earliest_time!r}, "
            f"or drop --split-day to auto-detect"
        )
        if strict:
            raise ValueError(message)
        logger.warning("%s", message)
        return

    logger.info("boundary OK: second run's first event (%s, %s) sits on split_time=%s",
                earliest_time, earliest_path, split_time)


def check_person_coverage(stitched_h5: h5py.File) -> None:
    """Hard-fail if a stitched event references a person absent from the
    stitched `lookups/people`.

    Such an event would resolve to no person geo and be silently dropped by
    aggregation. Event types without a `person_id` field are skipped. Reads
    each table in `CHUNK_ROWS`-row blocks.
    """
    lookup_ids = np.sort(stitched_h5[PEOPLE_DATASET].fields(PERSON_ID_FIELD)[:])
    for name, dataset in stitched_h5.get("events", {}).items():
        if PERSON_ID_FIELD not in (dataset.dtype.names or ()):
            continue
        missing_ids = set()
        for start in range(0, dataset.shape[0], CHUNK_ROWS):
            chunk_ids = np.unique(dataset.fields(PERSON_ID_FIELD)[start : start + CHUNK_ROWS])
            missing_ids.update(chunk_ids[~np.isin(chunk_ids, lookup_ids, assume_unique=True)].tolist())
        if missing_ids:
            raise ValueError(
                f"events/{name} references {len(missing_ids)} people missing from the stitched "
                f"{PEOPLE_DATASET}, e.g. person_id {sorted(missing_ids)[:EXAMPLE_ID_COUNT]}"
            )
    logger.info("coverage OK: every event's person_id is in %s", PEOPLE_DATASET)


def _create_like(
    output_h5: h5py.File, path: str, template: h5py.Dataset, data: np.ndarray | None = None
) -> h5py.Dataset:
    """Create `path` with `template`'s dtype, chunking and compression, so the
    stitched table reads and sizes like the source one.

    With `data`, write it; the result is resizable only if `template` is.
    Without `data`, create an empty table that is always resizable, for block
    appends. Resizing needs chunks, so a contiguous template falls back to
    automatic chunking with its own (i.e. no) compression.
    """
    resizable = data is None or None in (template.maxshape or ())
    chunks = template.chunks
    if resizable and chunks is None:
        chunks = True
    return output_h5.create_dataset(
        path,
        # A bounded maxshape fits the template's rows, not the stitch's; carry
        # over only whether the table is resizable.
        maxshape=(None,) if resizable else None,
        **({"shape": (0,)} if data is None else {"data": data}),
        dtype=template.dtype,
        chunks=chunks,
        compression=template.compression,
        compression_opts=template.compression_opts,
        shuffle=template.shuffle,
        fletcher32=template.fletcher32,
    )


def write_lookups(first_h5: h5py.File, second_h5: h5py.File, output_h5: h5py.File) -> None:
    """Write every non-event group: the merged people lookup plus everything
    else copied from `first_h5`.

    `lookups/people` is a per-run subset (only the people a run's events
    reference), so it is merged from both runs (`merge_people_lookups`).
    `metadata/` (registries, checked by `check_registries_match`) and the other
    lookups are copied from the first run.

    `lookups/people_properties/*` is positionally aligned with `lookups/people`,
    so each property is merged with the same row selection
    (`merge_people_property`).
    """
    for name in first_h5:
        if name in ("events", "lookups"):
            continue
        first_h5.copy(name, output_h5, name=name)
        logger.info("copied %r from %s", name, first_h5.filename)

    lookups = first_h5.get("lookups", {})
    for name in lookups:
        if name in ("people", PEOPLE_PROPERTIES_GROUP_NAME):
            continue
        first_h5.copy(f"lookups/{name}", output_h5, name=f"lookups/{name}")
        logger.info("copied 'lookups/%s' from %s", name, first_h5.filename)

    if "people" not in lookups:
        return
    first_people = first_h5[PEOPLE_DATASET][:]
    second_people = second_h5[PEOPLE_DATASET][:]
    merged_people = merge_people_lookups(first_people, second_people)
    _create_like(output_h5, PEOPLE_DATASET, first_h5[PEOPLE_DATASET], merged_people)
    shared_count = np.isin(first_people[PERSON_ID_FIELD], second_people[PERSON_ID_FIELD]).sum()
    logger.info(
        "merged %s: %d rows (%d from first run, %d from second run, %d shared)",
        PEOPLE_DATASET, len(merged_people), len(first_people), len(second_people), shared_count,
    )
    # Copies, not field views, so the record arrays are freed below.
    first_person_ids = first_people[PERSON_ID_FIELD].copy()
    second_person_ids = second_people[PERSON_ID_FIELD].copy()
    del first_people, second_people, merged_people

    # One property at a time: full-GB property tables don't all fit in RAM.
    for property_name in lookups.get(PEOPLE_PROPERTIES_GROUP_NAME, {}):
        path = f"{PEOPLE_PROPERTIES_GROUP}/{property_name}"
        merged_values = merge_people_property(
            first_person_ids, second_person_ids, first_h5[path][:], second_h5[path][:],
            property_name=property_name,
        )
        _create_like(output_h5, path, first_h5[path], merged_values)
        logger.info("merged %s: %d rows", path, len(merged_values))


# --------------------------------------------------------------------------
# Provenance.
# --------------------------------------------------------------------------

def write_manifest(
    output_dir: Path,
    first_run_dir: Path,
    second_run_dir: Path,
    split_time: float,
    split_time_auto_detected: bool,
) -> None:
    manifest = {
        "stitched_by": "events_analysis/stitch_checkpoint_events.py",
        "stitched_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "first_run_dir": str(first_run_dir),
        "second_run_dir": str(second_run_dir),
        "split_time": split_time,
        "split_time_auto_detected": split_time_auto_detected,
        "rule": (
            f"events/* = first_run[time < {split_time}] followed by all of second_run; "
            "metadata/ copied from first_run; "
            "lookups/people and lookups/people_properties/* = union of both runs by person_id "
            "(second_run wins on overlap, overlap verified equal); "
            "other lookups/ copied from first_run (shape, dtype and first/last chunk verified "
            "against second_run, not a full comparison)"
        ),
    }
    with open(output_dir / "manifest.yaml", "w") as fh:
        yaml.safe_dump(manifest, fh, sort_keys=False)


# --------------------------------------------------------------------------
# Entry point.
# --------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--first-run-dir", type=Path, default=Path("data/runs/full_gb_2.0_checkpointed"),
                         help="run dir whose tail gets trimmed")
    parser.add_argument("--second-run-dir", type=Path, default=Path("data/runs/full_gb_0.8_day54"),
                         help="run dir resumed from a checkpoint of the first")
    parser.add_argument("--split-day", type=float, default=None,
                         help="override the auto-detected resume time, in days since start_date; "
                              "the first run is trimmed to time < this. The resumed run's first events "
                              "fall inside the checkpointed day, after its last timestep start, so a "
                              "whole number is almost always wrong — leave this unset")
    parser.add_argument("--output-dir", type=Path, default=Path("data/runs/full_gb_2.0_then_0.8_day54"),
                         help="destination run dir for the stitched simulation_events.h5")
    args = parser.parse_args()

    first_h5_path = args.first_run_dir / "simulation_events.h5"
    second_h5_path = args.second_run_dir / "simulation_events.h5"
    for path in (first_h5_path, second_h5_path):
        if not path.exists():
            raise FileNotFoundError(f"{path} not found — decompress its .h5.bz2 first")

    check_runs_are_stitchable(args.first_run_dir, args.second_run_dir)
    check_registries_match(first_h5_path, second_h5_path)
    event_paths = check_event_types_match(first_h5_path, second_h5_path)

    output_h5_path = args.output_dir / "simulation_events.h5"

    with h5py.File(first_h5_path, "r") as first_h5, \
         h5py.File(second_h5_path, "r") as second_h5:
        check_shared_lookups_match(first_h5, second_h5)

        resume_time = detect_resume_time(second_h5)
        logger.info("second run's earliest event at time=%s (day %d, %s of a day in)",
                    resume_time, int(resume_time), round(resume_time % 1, 4))

        split_time = resume_time if args.split_day is None else args.split_day
        if args.split_day is not None and abs(args.split_day - resume_time) > TIME_TOLERANCE_DAYS:
            # Cheap version of check_boundary, before hours of copying.
            logger.warning(
                "--split-day %s disagrees with the detected resume time %s by %.4f days — "
                "the join will gap or overlap; drop --split-day to auto-detect",
                args.split_day, resume_time, abs(args.split_day - resume_time),
            )

        # Only now, with every precondition passed, does anything get written.
        args.output_dir.mkdir(parents=True, exist_ok=True)
        # A manifest left by an earlier stitch would vouch for a failed one.
        (args.output_dir / "manifest.yaml").unlink(missing_ok=True)
        try:
            with h5py.File(output_h5_path, "w") as output_h5:
                write_lookups(first_h5, second_h5, output_h5)

                second_run_first_times = {}
                for event_path in sorted(event_paths):
                    first_time = stitch_event_type(first_h5, second_h5, output_h5, event_path, split_time)
                    if first_time is not None:
                        second_run_first_times[event_path] = first_time
        except BaseException:
            # A half-written file would read as a valid stitch (e.g. after an
            # overlap conflict in write_lookups), so remove it.
            output_h5_path.unlink(missing_ok=True)
            raise

    try:
        check_boundary(split_time, second_run_first_times, strict=args.split_day is None)
        with h5py.File(output_h5_path, "r") as output_h5:
            check_person_coverage(output_h5)
    except BaseException:
        output_h5_path.unlink(missing_ok=True)
        raise
    write_manifest(args.output_dir, args.first_run_dir, args.second_run_dir,
                   split_time, args.split_day is None)
    logger.info("wrote %s", output_h5_path)


if __name__ == "__main__":
    main()
