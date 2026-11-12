"""Merge two runs' `lookups/people` into one covering both runs' people.

`lookups/people` holds only the people a run's events reference, so two runs
sharing a World file still have different people lookups. A Stitched Events
file needs the union. A person in both runs must have identical rows and
property values, else the merge raises. No file I/O here: arrays in, arrays out.
"""

import numpy as np

PERSON_ID_FIELD = "person_id"
# How many conflicting person ids an overlap error lists.
EXAMPLE_ID_COUNT = 5


def merge_people_lookups(first_people: np.ndarray, second_people: np.ndarray) -> np.ndarray:
    """Union of both runs' people records, keyed on `person_id`.

    Row order: every second-run row, then the first-run rows whose `person_id`
    the second run lacks. The second run's row is kept for a shared person,
    since the stitched timeline after the split is the second run's.

    Raises `ValueError` if a shared person differs in any field: the overlap
    must be identical, so which run's row is kept makes no difference.
    """
    first_ids = first_people[PERSON_ID_FIELD]
    second_ids = second_people[PERSON_ID_FIELD]
    for field in first_people.dtype.names:
        _check_overlap(field, first_ids, second_ids, first_people[field], second_people[field])
    return _merge_rows(first_people[PERSON_ID_FIELD], second_people[PERSON_ID_FIELD], first_people, second_people)


def merge_people_property(
    first_person_ids: np.ndarray,
    second_person_ids: np.ndarray,
    first_values: np.ndarray,
    second_values: np.ndarray,
    *,
    property_name: str,
) -> np.ndarray:
    """Merge one `people_properties/*` array with the row selection
    `merge_people_lookups` applies to `people`, so values stay positionally
    aligned with the merged people. One property at a time bounds memory.

    Raises `ValueError`, naming `property_name`, if a shared person's value
    differs between runs.
    """
    _check_overlap(property_name, first_person_ids, second_person_ids, first_values, second_values)
    return _merge_rows(first_person_ids, second_person_ids, first_values, second_values)


def _merge_rows(
    first_person_ids: np.ndarray,
    second_person_ids: np.ndarray,
    first_rows: np.ndarray,
    second_rows: np.ndarray,
) -> np.ndarray:
    """Every second-run row, then the first-run rows whose id the second lacks."""
    first_only = ~np.isin(first_person_ids, second_person_ids)
    return np.concatenate([second_rows, first_rows[first_only]])


def _check_overlap(
    label: str,
    first_person_ids: np.ndarray,
    second_person_ids: np.ndarray,
    first_values: np.ndarray,
    second_values: np.ndarray,
) -> None:
    """Raise if any person in both runs has differing `label` values.

    Rows aren't aligned between runs, so shared ids are matched by a sorted
    join. NaN counts as equal to NaN.
    """
    shared_ids, first_rows, second_rows = np.intersect1d(
        first_person_ids, second_person_ids, assume_unique=True, return_indices=True,
    )
    first_shared = first_values[first_rows]
    second_shared = second_values[second_rows]
    differs = first_shared != second_shared
    if np.issubdtype(first_shared.dtype, np.floating):
        differs &= ~(np.isnan(first_shared) & np.isnan(second_shared))
    if differs.any():
        conflicting_ids = shared_ids[differs]
        raise ValueError(
            f"{label!r} differs between runs for {len(conflicting_ids)} shared people, "
            f"e.g. person_id {conflicting_ids[:EXAMPLE_ID_COUNT].tolist()}"
        )
