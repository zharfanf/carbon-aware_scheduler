"""Tests for the best-possible bound (optimal.py) and moving jobs between
regions (spatial.py)."""
import os
from datetime import date

import pytest

pytest.importorskip("scipy")

from optimal import bound_summary, optimal_bound
from simulator import Config, simulate, summarize
from spatial import MODES, run_spatial


def job(arrival=0, runtime=1, slack=0, id=0):
    return {"id": id, "arrival": arrival, "runtime": runtime, "slack": slack,
            "deadline": arrival + runtime + slack, "power": 1.0}


# --------------------------------------------------------------------- bound

def test_bound_picks_the_cleanest_hour():
    plan = optimal_bound([job(slack=3)], [5, 9, 1, 7, 8, 8], cores=1, hours=6)
    assert plan == {0: [(2, 1.0)]}


def test_bound_shares_a_core_without_overbooking():
    # Two jobs both want hour 1; one core, so one takes the next best hour.
    jobs = [job(slack=2, id=0), job(slack=2, id=1)]
    plan = optimal_bound(jobs, [5, 1, 3, 9], cores=1, hours=4)
    used = sorted(s for parts in plan.values() for s, _ in parts)
    assert used == [1, 2]


def test_bound_meets_deadlines_before_saving_carbon():
    # Job 0 has no slack and needs hour 0; job 1 would like hour 0 too
    # (cleanest) but must take hour 1, so nobody is late.
    jobs = [job(slack=0, id=0), job(slack=1, id=1)]
    plan = optimal_bound(jobs, [1, 9, 9], cores=1, hours=3)
    assert plan == {0: [(0, 1.0)], 1: [(1, 1.0)]}


SMALL = dict(num_jobs=40, days=3, cores=6, slack="realistic", forecast="perfect")


def test_bound_beats_every_policy():
    rows, _ = simulate(Config(**SMALL))
    s = summarize(rows)
    best = bound_summary(Config(**SMALL))
    for policy in ("Threshold", "Carbon-Min", "Hourly"):
        assert best["saving_pct"] >= s[policy]["saving_pct"] - 1e-6
    assert best["miss_pct"] <= min(p["miss_pct"] for p in s.values()) + 1e-6


# ------------------------------------------------------------------- spatial

DE = "data/em_DE_2024_hourly.csv"
FR = "data/em_FR_2024_hourly.csv"
needs_data = pytest.mark.skipif(not (os.path.exists(DE) and os.path.exists(FR)),
                                reason="no carbon data")


def regions(**kw):
    base = dict(num_jobs=40, day=date(2024, 3, 4), days=3, cores=8,
                slack="realistic", forecast="profile")
    base.update(kw)
    return [Config(carbon=DE, **base), Config(carbon=FR, **base)]


@needs_data
def test_home_mode_never_moves_jobs_and_matches_hourly_per_region():
    out = run_spatial(regions(), modes=("home",))
    assert out["home"]["moved_pct"] == 0
    # The same as running the Hourly policy in each region on its own.
    total = fifo = 0
    for cfg in regions():
        s = summarize(simulate(Config(**{**cfg.__dict__, "policies": ("Hourly",)}))[0])
        total += s["Hourly"]["emissions"]
        fifo += s["FIFO"]["emissions"]
    assert out["home"]["emissions"] == pytest.approx(total)
    assert out["FIFO"]["emissions"] == pytest.approx(fifo)


@needs_data
def test_moving_jobs_to_a_cleaner_region_saves_more():
    out = run_spatial(regions())
    assert set(out) == {"FIFO", *MODES}
    assert out["both"]["saving_pct"] > out["home"]["saving_pct"]
    assert out["space"]["saving_pct"] > out["home"]["saving_pct"]
    assert out["both"]["moved_pct"] > 0
    # France is much cleaner, so Germany's share of emissions falls.
    assert out["both"]["by_region"][0] < out["FIFO"]["by_region"][0]


@needs_data
def test_space_mode_does_not_wait_for_clean_hours():
    out = run_spatial(regions(), modes=("space",))
    assert out["space"]["avg_delay"] < 1
