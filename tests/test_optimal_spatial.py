"""Tests for the best-possible bound (optimal.py) and moving jobs between
regions (spatial.py)."""
import os
from datetime import date

import pytest

pytest.importorskip("scipy")

from optimal import bound_summary, optimal_bound
from simulator import Config, simulate, summarize
from spatial import MODES, MOVE_COSTS, MoveCost, hourly_multi, multi_setup, run_spatial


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


@pytest.mark.parametrize("pausable", [False, True])
def test_bound_stays_feasible_when_jobs_queue_past_the_late_window(pausable):
    # 20 one-hour jobs all arrive at hour 0 on one core: the last can only
    # start at hour 19, far past latest start + late_hours. FIFO's start
    # widens its window, so the LP still has a solution.
    jobs = [job(slack=1, id=i) for i in range(20)]
    plan = optimal_bound(jobs, [1.0] * 30, cores=1, hours=30, late_hours=2,
                         pausable=pausable, urgent_slack=0)
    assert set(plan) == set(range(20))


SMALL = dict(num_jobs=40, days=3, cores=6, slack="realistic", forecast="perfect")


def test_bound_beats_every_policy():
    rows, _ = simulate(Config(**SMALL))
    s = summarize(rows)
    best = bound_summary(Config(**SMALL))
    for policy in ("Threshold", "Carbon-Min", "Hourly"):
        assert best["saving_pct"] >= s[policy]["saving_pct"] - 1e-6
    assert best["miss_pct"] <= min(p["miss_pct"] for p in s.values()) + 1e-6
    pausing = bound_summary(Config(**SMALL), pausable=True)
    assert pausing["saving_pct"] >= best["saving_pct"] - 1e-6
    assert pausing["saving_pct"] >= s["Pausable"]["saving_pct"] - 1e-6


def test_pausing_bound_splits_a_flexible_job_around_a_dirty_hour():
    j = job(runtime=2, slack=3)
    plan = optimal_bound([j], [1, 9, 1, 9, 9], cores=1, hours=5, pausable=True)
    assert sorted(h for h, share in plan[0] if share > 0.5) == [0, 2]
    # Urgent jobs (slack <= 1) still run unbroken.
    plan = optimal_bound([job(runtime=2, slack=1)], [1, 9, 1, 9], cores=1, hours=4,
                         pausable=True)
    assert len(plan[0]) == 1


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
def test_pinned_jobs_stay_home_and_fewer_movable_jobs_save_less():
    none = run_spatial(regions(movable=0.0), modes=("home", "both"))
    half = run_spatial(regions(movable=0.5), modes=("both",))
    full = run_spatial(regions(), modes=("both",))
    assert none["both"]["moved_pct"] == 0
    # With no job allowed to move, "both" is time shifting in each region.
    assert none["both"]["emissions"] == pytest.approx(none["home"]["emissions"])
    assert 0 < half["both"]["moved_pct"] < full["both"]["moved_pct"]
    assert none["both"]["saving_pct"] < half["both"]["saving_pct"] < full["both"]["saving_pct"]


@needs_data
def test_start_now_rule_when_moving_cuts_delay():
    base = run_spatial(regions(), modes=("both",))
    rule = run_spatial(regions(min_gain=0.5), modes=("both",))
    assert rule["both"]["avg_delay"] < base["both"]["avg_delay"]
    # Moving to a much cleaner region still clears the bar, so jobs still move.
    assert rule["both"]["moved_pct"] > 0
    paused = run_spatial(regions(min_gain=0.5), modes=("both",), pausable=True)
    assert paused["both"]["avg_delay"] < base["both"]["avg_delay"]


def test_movable_must_be_a_share():
    with pytest.raises(ValueError):
        Config(movable=1.5).check()


@needs_data
def test_space_mode_does_not_wait_for_clean_hours():
    out = run_spatial(regions(), modes=("space",))
    assert out["space"]["avg_delay"] < 1


@needs_data
def test_space_mode_never_moves_a_job_to_a_dirtier_region():
    # France (region 0) is busy and much cleaner than Germany: its jobs wait
    # at home rather than move to Germany just to start sooner.
    cfgs = [Config(carbon=FR, num_jobs=80, day=date(2024, 3, 4), days=3, cores=6,
                   slack="realistic", forecast="perfect"),
            Config(carbon=DE, num_jobs=10, day=date(2024, 3, 4), days=3, cores=40,
                   slack="realistic", forecast="perfect")]
    setups = multi_setup(cfgs)
    for r, s in enumerate(setups):
        for j in s.jobs:
            j["region"] = r
            j["id"] = r * 10_000_000 + j["id"]
    ran = hourly_multi(setups, 6, "space", cost=MOVE_COSTS["free"], guest_reserve=0)
    french = [j["id"] for j in setups[0].jobs]
    assert all(ran[i][0] == 0 for i in french)
    # German jobs do move to France when it has room.
    assert any(ran[j["id"]][0] == 0 for j in setups[1].jobs)


@needs_data
def test_moving_costs_reduce_the_saving_and_are_reported():
    free = run_spatial(regions(), modes=("both",), cost=MOVE_COSTS["free"])
    heavy = run_spatial(regions(), modes=("both",), cost=MOVE_COSTS["heavy"])
    assert free["both"]["transfer_pct"] == 0
    assert heavy["both"]["transfer_pct"] > 0
    assert heavy["both"]["saving_pct"] < free["both"]["saving_pct"]


@needs_data
def test_a_moved_job_waits_for_its_data():
    out = run_spatial(regions(), modes=("space",), cost=MoveCost(delay=5, data_scale=0))
    near = run_spatial(regions(), modes=("space",), cost=MoveCost(delay=0, data_scale=0))
    assert out["space"]["moved_pct"] > 0
    assert out["space"]["avg_delay"] > near["space"]["avg_delay"]


@needs_data
def test_prohibitive_moving_costs_keep_jobs_at_home():
    out = run_spatial(regions(), modes=("both",), cost=MoveCost(delay=0, data_scale=1e6))
    assert out["both"]["moved_pct"] == 0


@needs_data
def test_home_mode_with_pausing_matches_the_pausable_policy_per_region():
    out = run_spatial(regions(), modes=("home",), pausable=True)
    total = 0
    for cfg in regions():
        s = summarize(simulate(Config(**{**cfg.__dict__, "policies": ("Pausable",)}))[0])
        total += s["Pausable"]["emissions"]
    assert out["home"]["emissions"] == pytest.approx(total)
    assert out["home"]["paused_pct"] > 0


@needs_data
def test_regional_power_is_used_for_fifo_and_attributed_to_job_origin():
    from spatial import HardwareProfile

    cfgs = regions()
    baseline = run_spatial(cfgs, modes=())["FIFO"]
    profiles = (HardwareProfile(8, power_multiplier=2), HardwareProfile(8))
    fifo = run_spatial(cfgs, modes=(), profiles=profiles)["FIFO"]
    germany, france = fifo["by_origin"]
    assert germany["emissions"] == pytest.approx(2 * baseline["by_region"][0])
    assert france["emissions"] == pytest.approx(baseline["by_region"][1])
    assert fifo["miss_pct"] == baseline["miss_pct"]
    assert fifo["emissions"] == pytest.approx(germany["emissions"] + france["emissions"])


def test_earliest_finish_uses_destination_runtime_without_consulting_carbon():
    from types import SimpleNamespace
    from spatial import HardwareProfile, hourly_multi
    from simulator import Forecast

    job = {"id": 0, "region": 0, "arrival": 24, "deadline": 30, "slack": 2,
           "runtime": 4, "power": 0.2, "cores": 2, "type": "HPC"}
    home = SimpleNamespace(jobs=[job], hours=40)
    away = SimpleNamespace(jobs=[], hours=40)
    profiles = (HardwareProfile(4), HardwareProfile(4, runtime_multiplier=0.5))
    cost = MoveCost(delay=1)
    earliest = hourly_multi([home, away], 4, "earliest", guest_reserve=2,
                            cost=cost, profiles=profiles)
    assert earliest[0] == (1, [25, 26], 24)
    constrained = hourly_multi([home, away], 4, "earliest", guest_reserve=3,
                               cost=cost, profiles=profiles)
    assert constrained[0] == (0, [24, 25, 26, 27], None)

    home.forecast = Forecast([100] * 40, "perfect")
    away.forecast = Forecast([300] * 40, "perfect")
    carbon_aware = hourly_multi([home, away], 4, "both", guest_reserve=2,
                                cost=cost, profiles=profiles)
    assert carbon_aware[0] == (0, [24, 25, 26, 27], None)


def test_space_compares_emissions_using_each_regions_hardware():
    from types import SimpleNamespace
    from simulator import Forecast
    from spatial import HardwareProfile, _plan_hour

    j = {"id": 0, "region": 0, "arrival": 0, "deadline": 3, "slack": 3,
         "runtime": 4, "power": 1.0, "cores": 1, "type": "HPC"}
    profiles = (HardwareProfile(1), HardwareProfile(1, runtime_multiplier=0.5))
    variants = [{0: profile.job(j)} for profile in profiles]
    timelines = [[0] * 12, [1] * 12]
    home = SimpleNamespace(forecast=Forecast([100] * 12, "perfect"))
    away = SimpleNamespace(forecast=Forecast([150] * 12, "perfect"))
    args = (0, [j], [home, away], timelines, "space", 1, 0)
    assert _plan_hour(*args, cost=MoveCost(delay=1), variants=variants) == [(j, 1, 1)]
    away.forecast = Forecast([250] * 12, "perfect")
    assert _plan_hour(*args, cost=MoveCost(delay=1), variants=variants) == []


@needs_data
def test_moved_pausable_jobs_stay_in_the_region_they_moved_to():
    from spatial import hourly_multi, multi_setup
    setups = multi_setup(regions())
    for r, s in enumerate(setups):
        for j in s.jobs:
            j["region"] = r
            j["id"] = r * 10_000_000 + j["id"]
    cost = MOVE_COSTS["realistic"]
    ran = hourly_multi(setups, 8, "both", cost=cost, pausable=True)
    jobs = {j["id"]: j for s in setups for j in s.jobs}
    used = [[0] * setups[0].hours for _ in setups]
    for jid, (r, hours, moved_at) in ran.items():
        j = jobs[jid]
        assert len(hours) == len(set(hours)) == j["runtime"]
        assert min(hours) >= j["arrival"]
        if moved_at is not None:
            assert r != j["region"] and min(hours) >= moved_at + cost.delay
        for h in hours:
            used[r][h] += 1
    assert max(max(u) for u in used) <= 8
