"""Boundary behaviour of `stitch_checkpoint_events`.

Regression cover for the split time: the resumed run's earliest events fall
inside the checkpointed day, so cutting the first run on a whole day drops
that day's events and the join day comes out anomalously low.
"""

import sys
from pathlib import Path

import h5py
import numpy as np
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from events_analysis.stitch_checkpoint_events import (  # noqa: E402
    check_boundary,
    check_person_coverage,
    check_shared_lookups_match,
    detect_resume_time,
    main,
    stitch_event_type,
)
from core.load_data import load_geo_events  # noqa: E402
from core.load_data.june_events.io.lookups import load_people_lookup  # noqa: E402
from events_analysis.people_lookup_merge import merge_people_lookups, merge_people_property  # noqa: E402

DEATHS = "events/deaths"
DTYPE = [("person_id", "<i4"), ("venue_id", "<i4"), ("time", "<f8")]

SPLIT_DAY = 54.0
RESUME_TIME = 54.5417  # 13:00 on day 54, as in the full_gb_2.0 -> 0.8 pair
# The timestep grid within a day, matching the real runs' schedules.
SLOTS = [0.0, 0.0417, 0.375, 0.4167, 0.5417]


def _rows(times):
    return np.array([(i, i * 10, t) for i, t in enumerate(times)], dtype=DTYPE)


def _first_run_times():
    """Days 52-55 on the grid. Written out of order within each day, as the
    real per-rank flushes are, so any endpoint-instead-of-extreme bug shows."""
    times = []
    for day in (52, 53, 54, 55):
        times.extend(reversed([day + slot for slot in SLOTS]))
    return times


def _second_run_times():
    """The resumed run: starts at RESUME_TIME, then day 55 onwards."""
    return [RESUME_TIME] + [55 + slot for slot in SLOTS]


def _write(path, event_path, times):
    with h5py.File(path, "w") as fh:
        fh.create_dataset(event_path, data=_rows(times))
    return path


def _stitch(tmp_path, split_time):
    first = _write(tmp_path / "first.h5", DEATHS, _first_run_times())
    second = _write(tmp_path / "second.h5", DEATHS, _second_run_times())
    with h5py.File(first, "r") as first_h5, \
         h5py.File(second, "r") as second_h5, \
         h5py.File(tmp_path / "out.h5", "w") as output_h5:
        earliest = stitch_event_type(first_h5, second_h5, output_h5, DEATHS, split_time)
        stitched = np.sort(output_h5[DEATHS]["time"])
    return stitched, earliest


def test_detect_resume_time_finds_the_mid_day_timestep(tmp_path):
    second = _write(tmp_path / "second.h5", DEATHS, _second_run_times())
    with h5py.File(second, "r") as second_h5:
        assert detect_resume_time(second_h5) == pytest.approx(RESUME_TIME)


def test_detect_resume_time_takes_the_minimum_across_event_types(tmp_path):
    """A type that starts later after the resume must not push the split later."""
    path = tmp_path / "second.h5"
    with h5py.File(path, "w") as fh:
        fh.create_dataset(DEATHS, data=_rows([RESUME_TIME, 55.0]))
        fh.create_dataset("events/infections", data=_rows([55.0, 56.0]))
    with h5py.File(path, "r") as second_h5:
        assert detect_resume_time(second_h5) == pytest.approx(RESUME_TIME)


def test_detect_resume_time_rejects_a_file_with_no_events(tmp_path):
    path = tmp_path / "empty.h5"
    with h5py.File(path, "w") as fh:
        fh.create_dataset(DEATHS, data=np.empty(0, dtype=DTYPE))
    with h5py.File(path, "r") as second_h5, pytest.raises(ValueError, match="no non-empty event table"):
        detect_resume_time(second_h5)


def test_splitting_on_the_resume_time_keeps_every_event_once(tmp_path):
    stitched, _ = _stitch(tmp_path, RESUME_TIME)

    expected = sorted(
        [t for t in _first_run_times() if t < RESUME_TIME] + _second_run_times()
    )
    assert stitched == pytest.approx(expected)
    # The join day is whole: the first run covers it up to the resume, the
    # second run from the resume on.
    assert sum(54 <= t < 55 for t in stitched) == len(SLOTS)


def test_splitting_on_the_whole_day_loses_the_morning_of_the_join_day(tmp_path):
    """The original bug, kept as the contrast case."""
    stitched, _ = _stitch(tmp_path, SPLIT_DAY)

    assert sum(54 <= t < 55 for t in stitched) == 1  # only the resume timestep
    assert not any(SPLIT_DAY <= t < RESUME_TIME for t in stitched)


def test_stitch_event_type_reports_the_second_run_minimum_not_its_first_row(tmp_path):
    first = _write(tmp_path / "first.h5", DEATHS, _first_run_times())
    # Second run written newest-first, so row 0 is not the earliest event.
    second = _write(tmp_path / "second.h5", DEATHS, list(reversed(_second_run_times())))
    with h5py.File(first, "r") as first_h5, \
         h5py.File(second, "r") as second_h5, \
         h5py.File(tmp_path / "out.h5", "w") as output_h5:
        earliest = stitch_event_type(first_h5, second_h5, output_h5, DEATHS, RESUME_TIME)

    assert earliest == pytest.approx(RESUME_TIME)


def test_check_boundary_passes_when_the_second_run_starts_on_the_split():
    check_boundary(RESUME_TIME, {DEATHS: RESUME_TIME, "events/infections": 55.0})


def test_check_boundary_rejects_a_sub_day_gap():
    """The half-day hole the old 1.0-day tolerance let through."""
    with pytest.raises(ValueError, match="gap at the join"):
        check_boundary(SPLIT_DAY, {DEATHS: RESUME_TIME})


def test_check_boundary_rejects_an_overlap():
    with pytest.raises(ValueError, match="overlap at the join"):
        check_boundary(RESUME_TIME, {DEATHS: SPLIT_DAY})


def test_check_boundary_only_warns_when_the_split_was_overridden(caplog):
    with caplog.at_level("WARNING"):
        check_boundary(SPLIT_DAY, {DEATHS: RESUME_TIME}, strict=False)
    assert "gap at the join" in caplog.text


def test_check_boundary_rejects_a_stitch_with_no_shared_event_type():
    with pytest.raises(ValueError, match="nothing was stitched"):
        check_boundary(RESUME_TIME, {})


# --------------------------------------------------------------------------
# Lookups: the stitched file must cover both runs' people.
# --------------------------------------------------------------------------

PEOPLE_DTYPE = [("person_id", "<i4"), ("geo_unit_id", "<i4"), ("is_dead", "<i4"), ("death_time", "<f8")]
VENUES_DTYPE = [("venue_id", "<i4"), ("geo_unit_id", "<i4")]
HOSPITAL_ADMISSIONS = "events/hospital_admissions"
HOSPITAL_DTYPE = [("person_id", "<i4"), ("hospital_id", "<i4"), ("time", "<f8")]
WORLD_PATH = "worlds/fixture_world.h5"
PROPERTY_DTYPE = h5py.string_dtype(encoding="ascii")  # vlen bytes
START_DATE = "2020-03-01"


def _people(person_ids, geo_unit_ids):
    return np.array([(pid, geo, 0, -1.0) for pid, geo in zip(person_ids, geo_unit_ids)], dtype=PEOPLE_DTYPE)


def _write_run(
    run_dir, *, people, deaths, admissions, people_storage=None, events_storage=None, registry=None, properties=None,
):
    """A minimal run dir the CLI accepts: manifest, config and events file."""
    (run_dir / "configs").mkdir(parents=True)
    (run_dir / "manifest.yaml").write_text(f"lineage:\n  world_path: {WORLD_PATH}\n")
    (run_dir / "configs" / "simulation.yaml").write_text(f"time:\n  start_date: '{START_DATE}'\n")
    with h5py.File(run_dir / "simulation_events.h5", "w") as fh:
        fh.create_dataset(DEATHS, data=np.array(deaths, dtype=DTYPE), **(events_storage or {}))
        fh.create_dataset(
            HOSPITAL_ADMISSIONS, data=np.array(admissions, dtype=HOSPITAL_DTYPE), **(events_storage or {}),
        )
        fh.create_dataset("lookups/people", data=people, **(people_storage or {}))
        if registry is not None:
            fh.create_dataset("metadata/registries/symptoms", data=registry, dtype=h5py.string_dtype())
        fh.create_dataset("lookups/venues", data=np.array([(0, 1)], dtype=VENUES_DTYPE))
        # As the real writer does: contiguous, uncompressed vlen bytes.
        for property_name, values in (properties or {}).items():
            fh.create_dataset(
                f"lookups/people_properties/{property_name}",
                data=np.array(values, dtype=object), dtype=PROPERTY_DTYPE,
            )
    return run_dir


def _run_cli(monkeypatch, first_run_dir, second_run_dir, output_dir):
    monkeypatch.setattr(sys, "argv", [
        "stitch_checkpoint_events.py",
        "--first-run-dir", str(first_run_dir),
        "--second-run-dir", str(second_run_dir),
        "--output-dir", str(output_dir),
    ])
    main()
    return output_dir / "simulation_events.h5"


def test_second_run_only_person_resolves_to_a_geo_unit_after_stitching(tmp_path, monkeypatch):
    """The original lookups bug: person 7 exists only in the second run's
    lookup, so a first-run-only lookup left their hospital admission (person
    geo only) with NaN geo_unit_id, silently dropped by aggregation."""
    first_run = _write_run(
        tmp_path / "first", people=_people([1, 2], [10, 20]),
        deaths=[(1, 0, 53.0)], admissions=[(1, 0, 53.0)],
    )
    second_run = _write_run(
        tmp_path / "second", people=_people([2, 7], [20, 70]),
        deaths=[(2, 0, RESUME_TIME)], admissions=[(7, 0, RESUME_TIME)],
    )

    stitched_path = _run_cli(monkeypatch, first_run, second_run, tmp_path / "stitched")

    located = load_geo_events(str(stitched_path), HOSPITAL_ADMISSIONS)
    assert sorted(located["geo_unit_id"]) == [10.0, 70.0]


def test_missing_venue_geo_falls_back_to_a_second_run_only_person(tmp_path, monkeypatch):
    """venue_id < 0 has no venue geo, so the event falls back to person geo,
    which needs the second-run-only person in the stitched lookup."""
    first_run = _write_run(
        tmp_path / "first", people=_people([1], [10]),
        deaths=[(1, 0, 53.0)], admissions=[(1, 0, 53.0)],
    )
    second_run = _write_run(
        tmp_path / "second", people=_people([7], [70]),
        deaths=[(7, -1, RESUME_TIME)], admissions=[(7, 0, RESUME_TIME)],
    )

    stitched_path = _run_cli(monkeypatch, first_run, second_run, tmp_path / "stitched")

    located = load_geo_events(str(stitched_path), DEATHS)
    # Person 1's death resolves through venue 0 (geo 1); person 7's through person geo.
    assert sorted(located["geo_unit_id"]) == [1.0, 70.0]


def test_merged_people_lookup_is_the_union_with_second_run_rows_first():
    first_people = _people([1, 2, 3], [10, 20, 30])
    second_people = _people([3, 7], [30, 70])

    merged = merge_people_lookups(first_people, second_people)

    assert merged["person_id"].tolist() == [3, 7, 1, 2]
    assert merged["geo_unit_id"].tolist() == [30, 70, 10, 20]
    assert merged.dtype == first_people.dtype


def test_shared_person_with_a_different_field_value_is_a_conflict():
    first_people = _people([1, 2, 3, 4], [10, 20, 30, 40])
    second_people = _people([4, 3, 2], [99, 30, 98])

    with pytest.raises(ValueError, match=r"geo_unit_id.*2 shared people.*\[2, 4\]"):
        merge_people_lookups(first_people, second_people)


@pytest.mark.parametrize("field, value", [("is_dead", 1), ("death_time", 55.25)])
def test_shared_person_differing_only_in_death_state_is_a_conflict(field, value):
    first_people = _people([1, 2], [10, 20])
    second_people = _people([2], [20])
    second_people[field] = value

    with pytest.raises(ValueError, match=rf"{field}.*1 shared people.*\[2\]"):
        merge_people_lookups(first_people, second_people)


def test_identical_overlap_merges_cleanly():
    first_people = _people([1, 2], [10, 20])
    first_people["death_time"] = np.nan
    second_people = first_people[::-1].copy()

    merged = merge_people_lookups(first_people, second_people)

    assert merged["person_id"].tolist() == [2, 1]


def test_merged_property_values_follow_their_person():
    first_people = _people([1, 2, 3], [10, 20, 30])
    second_people = _people([3, 7], [30, 70])
    first_ages = np.array([b"a1", b"a2", b"a3"], dtype=object)
    second_ages = np.array([b"a3", b"a7"], dtype=object)

    merged_people = merge_people_lookups(first_people, second_people)
    merged_ages = merge_people_property(
        first_people["person_id"], second_people["person_id"], first_ages, second_ages,
        property_name="age",
    )

    by_person = dict(zip(merged_people["person_id"].tolist(), merged_ages.tolist()))
    assert len(merged_ages) == len(merged_people)
    assert by_person == {1: b"a1", 2: b"a2", 3: b"a3", 7: b"a7"}
    assert merged_ages.dtype == first_ages.dtype


def test_shared_person_with_a_different_property_value_is_a_conflict():
    first_ids = np.array([1, 2, 3], dtype="<i4")
    second_ids = np.array([3, 2], dtype="<i4")
    first_ages = np.array([b"a1", b"a2", b"a3"], dtype=object)
    second_ages = np.array([b"x3", b"a2"], dtype=object)

    with pytest.raises(ValueError, match=r"age_band.*1 shared people.*\[3\]"):
        merge_people_property(first_ids, second_ids, first_ages, second_ages, property_name="age_band")


def test_stitched_lookups_keep_storage_layout_and_first_run_tables(tmp_path, monkeypatch):
    storage = {"chunks": (2,), "maxshape": (None,), "compression": "gzip", "compression_opts": 4}
    symptoms = ["healthy", "dead"]
    first_run = _write_run(
        tmp_path / "first", people=_people([1, 2], [10, 20]), people_storage=storage, registry=symptoms,
        deaths=[(1, 0, 53.0)], admissions=[(1, 0, 53.0)],
    )
    second_run = _write_run(
        tmp_path / "second", people=_people([7], [70]), people_storage=storage, registry=symptoms,
        deaths=[(7, 0, RESUME_TIME)], admissions=[(7, 0, RESUME_TIME)],
    )

    stitched_path = _run_cli(monkeypatch, first_run, second_run, tmp_path / "stitched")

    with h5py.File(stitched_path, "r") as stitched:
        people = stitched["lookups/people"]
        assert people.dtype == np.dtype(PEOPLE_DTYPE)
        assert people.chunks == (2,)
        assert people.compression == "gzip"
        assert people.compression_opts == 4
        assert people.maxshape == (None,)
        assert stitched["lookups/venues"][:].tolist() == [(0, 1)]
        assert [label.decode() for label in stitched["metadata/registries/symptoms"][:]] == symptoms


def test_stitched_event_tables_keep_the_first_run_storage_layout(tmp_path, monkeypatch):
    """Stitched event tables are stored as the first run stores them (as JUNE
    writes them: gzip, no shuffle, fixed-row chunks), not uncompressed."""
    events_storage = {"chunks": (2,), "maxshape": (None,), "compression": "gzip", "compression_opts": 6}
    first_deaths = [(1, 0, 53.0), (2, 0, 54.0), (1, 0, SPLIT_DAY + 0.9)]
    second_deaths = [(7, 0, RESUME_TIME), (7, 0, 55.0), (2, 0, 56.0)]
    first_run = _write_run(
        tmp_path / "first", people=_people([1, 2], [10, 20]), events_storage=events_storage,
        deaths=first_deaths, admissions=[(1, 0, 53.0)],
    )
    second_run = _write_run(
        tmp_path / "second", people=_people([2, 7], [20, 70]), events_storage=events_storage,
        deaths=second_deaths, admissions=[(7, 0, RESUME_TIME)],
    )

    stitched_path = _run_cli(monkeypatch, first_run, second_run, tmp_path / "stitched")

    with h5py.File(first_run / "simulation_events.h5", "r") as first, \
         h5py.File(stitched_path, "r") as stitched:
        for event_path in (DEATHS, HOSPITAL_ADMISSIONS):
            source, output = first[event_path], stitched[event_path]
            assert output.compression == source.compression
            assert output.compression_opts == source.compression_opts
            assert output.shuffle == source.shuffle
            assert output.chunks == source.chunks
            assert output.maxshape == (None,)
        expected_deaths = [row for row in first_deaths if row[2] < RESUME_TIME] + second_deaths
        assert stitched[DEATHS][:].tolist() == expected_deaths
        assert stitched[HOSPITAL_ADMISSIONS][:].tolist() == [(1, 0, 53.0), (7, 0, RESUME_TIME)]


def test_stitched_people_properties_line_up_with_the_merged_people(tmp_path, monkeypatch):
    first_run = _write_run(
        tmp_path / "first", people=_people([1, 2, 3], [10, 20, 30]),
        properties={"age_band": [b"young", b"middle", b"old"]},
        deaths=[(1, 0, 53.0)], admissions=[(1, 0, 53.0)],
    )
    second_run = _write_run(
        tmp_path / "second", people=_people([3, 7], [30, 70]),
        properties={"age_band": [b"old", b"child"]},
        deaths=[(7, 0, RESUME_TIME)], admissions=[(7, 0, RESUME_TIME)],
    )

    stitched_path = _run_cli(monkeypatch, first_run, second_run, tmp_path / "stitched")

    people = load_people_lookup(str(stitched_path))
    assert dict(zip(people["person_id"], people["age_band"])) == {
        1: "young", 2: "middle", 3: "old", 7: "child",
    }
    with h5py.File(stitched_path, "r") as stitched:
        age_band = stitched["lookups/people_properties/age_band"]
        assert age_band.dtype == PROPERTY_DTYPE
        assert age_band.chunks is None
        assert age_band.compression is None


def test_overlap_conflict_leaves_no_stitched_file(tmp_path, monkeypatch):
    first_run = _write_run(
        tmp_path / "first", people=_people([1, 2], [10, 20]),
        deaths=[(1, 0, 53.0)], admissions=[(1, 0, 53.0)],
    )
    second_run = _write_run(
        tmp_path / "second", people=_people([2], [99]),
        deaths=[(2, 0, RESUME_TIME)], admissions=[(2, 0, RESUME_TIME)],
    )

    with pytest.raises(ValueError, match="geo_unit_id"):
        _run_cli(monkeypatch, first_run, second_run, tmp_path / "stitched")

    assert not (tmp_path / "stitched" / "simulation_events.h5").exists()
    assert not (tmp_path / "stitched" / "manifest.yaml").exists()


# --------------------------------------------------------------------------
# Shared lookups: tables copied from the first run must match the second's.
# --------------------------------------------------------------------------

SUMMARY_DTYPE = [("person_id", "<i4"), ("age", "<f8")]
FRIENDSHIPS = "lookups/population_networks/friendships/person_id"


def _shared_lookups(row_count=10, age_overrides=None):
    """`venues`, `population_summary` (chunks of 4 rows) and one network column."""
    summary = np.array([(pid, float(pid)) for pid in range(row_count)], dtype=SUMMARY_DTYPE)
    for row, age in (age_overrides or {}).items():
        summary["age"][row] = age
    return {
        "lookups/venues": (np.array([(0, 1), (1, 2)], dtype=VENUES_DTYPE), {}),
        "lookups/population_summary": (summary, {"chunks": (4,)}),
        FRIENDSHIPS: (np.arange(row_count, dtype="<i4"), {}),
    }


def _write_lookup_files(tmp_path, first_datasets, second_datasets):
    paths = []
    for name, datasets in (("first.h5", first_datasets), ("second.h5", second_datasets)):
        path = tmp_path / name
        with h5py.File(path, "w") as fh:
            for dataset_path, (data, storage) in datasets.items():
                fh.create_dataset(dataset_path, data=data, **storage)
        paths.append(path)
    return paths


def _check_shared(first_path, second_path):
    with h5py.File(first_path, "r") as first_h5, h5py.File(second_path, "r") as second_h5:
        check_shared_lookups_match(first_h5, second_h5)


def test_identical_shared_lookups_pass(tmp_path):
    # NaN counts as equal to NaN.
    first = _shared_lookups(age_overrides={5: np.nan})
    second = _shared_lookups(age_overrides={5: np.nan})

    _check_shared(*_write_lookup_files(tmp_path, first, second))


def test_first_chunk_difference_is_named_with_its_rows(tmp_path):
    paths = _write_lookup_files(tmp_path, _shared_lookups(), _shared_lookups(age_overrides={1: 99.0}))

    with pytest.raises(ValueError, match=r"lookups/population_summary.*rows 0:4"):
        _check_shared(*paths)


def test_last_chunk_difference_is_named_with_its_rows(tmp_path):
    # 10 rows in chunks of 4: the last chunk is the partial one, rows 8:10.
    paths = _write_lookup_files(tmp_path, _shared_lookups(), _shared_lookups(age_overrides={9: 99.0}))

    with pytest.raises(ValueError, match=r"lookups/population_summary.*rows 8:10"):
        _check_shared(*paths)


def test_contiguous_network_column_difference_is_detected(tmp_path):
    second = _shared_lookups()
    second[FRIENDSHIPS][0][-1] = 99

    with pytest.raises(ValueError, match=rf"{FRIENDSHIPS}.*rows 0:10"):
        _check_shared(*_write_lookup_files(tmp_path, _shared_lookups(), second))


def test_shared_lookup_shape_mismatch_is_rejected(tmp_path):
    second = _shared_lookups()
    second["lookups/population_summary"] = _shared_lookups(row_count=11)["lookups/population_summary"]

    with pytest.raises(ValueError, match=r"lookups/population_summary.*shape"):
        _check_shared(*_write_lookup_files(tmp_path, _shared_lookups(), second))


def test_shared_lookup_dtype_mismatch_is_rejected(tmp_path):
    second = _shared_lookups()
    second[FRIENDSHIPS] = (second[FRIENDSHIPS][0].astype("<i8"), {})

    with pytest.raises(ValueError, match=rf"{FRIENDSHIPS}.*dtype"):
        _check_shared(*_write_lookup_files(tmp_path, _shared_lookups(), second))


def test_shared_lookup_missing_from_second_run_is_rejected(tmp_path):
    second = _shared_lookups()
    del second[FRIENDSHIPS]

    with pytest.raises(ValueError, match=rf"{FRIENDSHIPS}.*only in"):
        _check_shared(*_write_lookup_files(tmp_path, _shared_lookups(), second))


def test_people_property_missing_from_second_run_is_rejected(tmp_path):
    first = {"lookups/people_properties/age_band": (np.array([b"old"], dtype=object), {"dtype": PROPERTY_DTYPE})}

    with pytest.raises(ValueError, match=r"people_properties/age_band.*only in"):
        _check_shared(*_write_lookup_files(tmp_path, first, {}))


def test_shared_lookup_mismatch_writes_no_output(tmp_path, monkeypatch):
    first_run = _write_run(
        tmp_path / "first", people=_people([1], [10]),
        deaths=[(1, 0, 53.0)], admissions=[(1, 0, 53.0)],
    )
    second_run = _write_run(
        tmp_path / "second", people=_people([7], [70]),
        deaths=[(7, 0, RESUME_TIME)], admissions=[(7, 0, RESUME_TIME)],
    )
    with h5py.File(second_run / "simulation_events.h5", "a") as fh:
        fh["lookups/venues"][0] = (0, 99)

    with pytest.raises(ValueError, match="lookups/venues"):
        _run_cli(monkeypatch, first_run, second_run, tmp_path / "stitched")

    assert not (tmp_path / "stitched").exists()


def test_event_type_in_only_one_run_is_rejected_before_writing(tmp_path, monkeypatch):
    """Copied whole, a first-run-only type would carry the abandoned timeline
    past the split."""
    first_run = _write_run(
        tmp_path / "first", people=_people([1], [10]),
        deaths=[(1, 0, 53.0)], admissions=[(1, 0, 53.0)],
    )
    second_run = _write_run(
        tmp_path / "second", people=_people([7], [70]),
        deaths=[(7, 0, RESUME_TIME)], admissions=[(7, 0, RESUME_TIME)],
    )
    with h5py.File(first_run / "simulation_events.h5", "a") as fh:
        fh.create_dataset("events/infections", data=_rows([53.0, 56.0]))

    with pytest.raises(ValueError, match=r"event type mismatch.*events/infections"):
        _run_cli(monkeypatch, first_run, second_run, tmp_path / "stitched")

    assert not (tmp_path / "stitched").exists()


# --------------------------------------------------------------------------
# Coverage: every person an event references must be in the stitched lookup.
# --------------------------------------------------------------------------

VENUE_EVENTS = "events/venue_closures"
VENUE_EVENT_DTYPE = [("venue_id", "<i4"), ("time", "<f8")]


def _write_stitched(path, *, person_ids, deaths, admissions):
    with h5py.File(path, "w") as fh:
        fh.create_dataset("lookups/people", data=_people(person_ids, [0] * len(person_ids)))
        fh.create_dataset(DEATHS, data=np.array(deaths, dtype=DTYPE))
        fh.create_dataset(HOSPITAL_ADMISSIONS, data=np.array(admissions, dtype=HOSPITAL_DTYPE))
        fh.create_dataset(VENUE_EVENTS, data=np.array([(5, 1.0)], dtype=VENUE_EVENT_DTYPE))
    return path


def _check_coverage(path):
    with h5py.File(path, "r") as stitched:
        check_person_coverage(stitched)


def test_fully_covered_events_pass(tmp_path):
    # venue_closures has no person_id, so venue 5 isn't looked up as a person.
    path = _write_stitched(
        tmp_path / "stitched.h5", person_ids=[1, 2],
        deaths=[(1, 0, 1.0), (2, 0, 2.0)], admissions=[(2, 0, 2.0)],
    )

    _check_coverage(path)


def test_person_missing_from_the_lookup_is_named_with_event_type_and_count(tmp_path):
    path = _write_stitched(
        tmp_path / "stitched.h5", person_ids=[1],
        deaths=[(1, 0, 1.0)], admissions=[(8, 0, 2.0), (9, 0, 2.0), (8, 0, 3.0)],
    )

    with pytest.raises(ValueError, match=r"events/hospital_admissions.*2 people.*\[8, 9\]"):
        _check_coverage(path)


def test_cli_rejects_events_whose_person_neither_run_lists(tmp_path, monkeypatch):
    first_run = _write_run(
        tmp_path / "first", people=_people([1], [10]),
        deaths=[(1, 0, 53.0)], admissions=[(1, 0, 53.0)],
    )
    second_run = _write_run(
        tmp_path / "second", people=_people([7], [70]),
        deaths=[(7, 0, RESUME_TIME)], admissions=[(8, 0, RESUME_TIME)],
    )

    with pytest.raises(ValueError, match=r"events/hospital_admissions.*1 people.*\[8\]"):
        _run_cli(monkeypatch, first_run, second_run, tmp_path / "stitched")

    assert not (tmp_path / "stitched" / "simulation_events.h5").exists()
    assert not (tmp_path / "stitched" / "manifest.yaml").exists()


# --------------------------------------------------------------------------
# Provenance: the manifest and log say what the stitch proved.
# --------------------------------------------------------------------------

def _stitch_overlapping_runs(tmp_path, monkeypatch):
    """First run lists people 1, 2; second lists 2, 7 — one shared."""
    first_run = _write_run(
        tmp_path / "first", people=_people([1, 2], [10, 20]),
        deaths=[(1, 0, 53.0)], admissions=[(1, 0, 53.0)],
    )
    second_run = _write_run(
        tmp_path / "second", people=_people([2, 7], [20, 70]),
        deaths=[(2, 0, RESUME_TIME)], admissions=[(7, 0, RESUME_TIME)],
    )
    _run_cli(monkeypatch, first_run, second_run, tmp_path / "stitched")
    return tmp_path / "stitched"


def test_manifest_rule_states_the_people_union_and_verified_lookups(tmp_path, monkeypatch):
    output_dir = _stitch_overlapping_runs(tmp_path, monkeypatch)

    rule = yaml.safe_load((output_dir / "manifest.yaml").read_text())["rule"]
    assert "lookups/people and lookups/people_properties/* = union of both runs by person_id" in rule
    assert "second_run wins on overlap, overlap verified equal" in rule
    assert "other lookups/ copied from first_run" in rule
    assert "shape, dtype and first/last chunk verified" in rule


def test_log_reports_people_rows_from_each_run_and_shared(tmp_path, monkeypatch, caplog):
    with caplog.at_level("INFO"):
        _stitch_overlapping_runs(tmp_path, monkeypatch)

    assert "merged lookups/people: 3 rows (2 from first run, 2 from second run, 1 shared)" in caplog.text
