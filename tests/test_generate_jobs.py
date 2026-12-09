"""Tests for the synthetic workload in generate_jobs.py."""
import pytest

from generate_jobs import HORIZON, SLACK_PROFILES, WORKLOAD_TYPES, generate_jobs


def fingerprint(jobs):
    return [(j["type"], j["arrival"], j["runtime"], j["slack"]) for j in jobs]


def test_known_output_for_a_fixed_seed():
    # Pins the generator, so results in the report stay reproducible.
    assert fingerprint(generate_jobs(6, seed=7)) == [
        ("IoT", 2, 1, 1), ("Multimedia", 6, 1, 4), ("Web", 8, 2, 0),
        ("Web", 14, 2, 1), ("Web", 14, 2, 0), ("IoT", 18, 1, 1),
    ]


def test_same_seed_same_jobs_and_different_seed_different_jobs():
    assert generate_jobs(50, seed=1) == generate_jobs(50, seed=1)
    assert generate_jobs(50, seed=1) != generate_jobs(50, seed=2)


def test_string_seeds_work():
    assert generate_jobs(20, seed="42:3") == generate_jobs(20, seed="42:3")


@pytest.mark.parametrize("slack", ["realistic", 0, 24])
def test_slack_choice_changes_only_slack(slack):
    base = generate_jobs(200, seed=5, clip=False)
    other = generate_jobs(200, seed=5, clip=False, slack=slack)
    strip = lambda js: [(j["type"], j["arrival"], j["runtime"]) for j in js]
    assert strip(base) == strip(other)


def test_tight_slack_comes_from_the_workload_types():
    for j in generate_jobs(500, seed=3, clip=False):
        assert j["slack"] in WORKLOAD_TYPES[j["type"]]["slack"]


def test_realistic_slack_is_within_each_types_range():
    jobs = generate_jobs(2000, seed=3, clip=False, slack="realistic")
    for j in jobs:
        assert j["slack"] in SLACK_PROFILES["realistic"][j["type"]]
    web = {j["slack"] for j in jobs if j["type"] == "Web"}
    ml = [j["slack"] for j in jobs if j["type"] == "ML"]
    assert web == {0}
    assert min(ml) >= 24 and max(ml) <= 48


def test_fixed_slack_applies_to_every_job():
    assert {j["slack"] for j in generate_jobs(300, seed=1, clip=False, slack=12)} == {12}


@pytest.mark.parametrize("bad", ["loose", -1, None])
def test_bad_slack_is_rejected(bad):
    with pytest.raises(ValueError):
        generate_jobs(5, slack=bad)


def test_clip_keeps_jobs_inside_the_day():
    for j in generate_jobs(1000, seed=9, slack="realistic"):
        assert j["arrival"] + j["runtime"] <= HORIZON
        assert j["deadline"] <= HORIZON
        assert j["deadline"] == j["arrival"] + j["runtime"] + j["slack"]
        assert j["slack"] >= 0


def test_without_clip_deadlines_may_pass_midnight():
    jobs = generate_jobs(1000, seed=9, slack="realistic", clip=False)
    assert all(j["deadline"] == j["arrival"] + j["runtime"] + j["slack"] for j in jobs)
    assert any(j["deadline"] > HORIZON for j in jobs)


def test_jobs_are_sorted_by_arrival_and_arrivals_are_hours_of_the_day():
    jobs = generate_jobs(500, seed=4, clip=False)
    assert [j["arrival"] for j in jobs] == sorted(j["arrival"] for j in jobs)
    assert all(0 <= j["arrival"] <= 23 for j in jobs)
