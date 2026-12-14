"""Tests for the scheduling policies in scheduler.py."""
import random

import pytest

from scheduler import (
    calculate_emissions,
    carbon_min_schedule,
    fifo_schedule,
    hourly_carbon_min,
    hourly_pausable,
    late_schedule,
    pausable_emissions,
    make_timeline,
    threshold_schedule,
    _mark_busy,
)


def job(arrival=0, runtime=1, slack=0, power=1.0, id=0):
    return {"id": id, "arrival": arrival, "runtime": runtime, "slack": slack,
            "deadline": arrival + runtime + slack, "power": power}


# ------------------------------------------------------------------ emissions

def test_emissions_are_power_times_carbon_summed_over_runtime():
    carbon = [100, 200, 300, 400]
    assert calculate_emissions(job(runtime=2, power=0.5), 1, carbon) == 0.5 * (200 + 300)


def test_emissions_outside_the_trace_raise():
    with pytest.raises(ValueError):
        calculate_emissions(job(runtime=2), 3, [1, 2, 3, 4])
    with pytest.raises(ValueError):
        calculate_emissions(job(runtime=1), -1, [1, 2, 3, 4])


# ------------------------------------------------------------------- timeline

def test_make_timeline_counts_free_cores():
    assert make_timeline(3, 4) == [4, 4, 4]
    with pytest.raises(ValueError):
        make_timeline(3, 0)


def test_mark_busy_refuses_a_full_hour():
    timeline = [1, 0, 1]
    with pytest.raises(RuntimeError):
        _mark_busy(timeline, 0, 2)


# ----------------------------------------------------------------------- FIFO

def test_fifo_starts_on_arrival_when_a_core_is_free():
    timeline = make_timeline(10, 1)
    start, em, missed = fifo_schedule(job(arrival=3, runtime=2, slack=4), [5] * 10, timeline)
    assert (start, em, missed) == (3, 10, False)
    assert timeline[3:5] == [0, 0]


def test_fifo_waits_for_the_first_free_window():
    timeline = make_timeline(10, 1)
    _mark_busy(timeline, 3, 2)
    start, _, _ = fifo_schedule(job(arrival=3, runtime=2, slack=4), [5] * 10, timeline)
    assert start == 5


def test_fifo_ignores_carbon():
    carbon = [900, 1, 1, 1, 1]
    start, _, _ = fifo_schedule(job(arrival=0, slack=4), carbon, make_timeline(5, 1))
    assert start == 0


# ----------------------------------------------------------------- Carbon-Min

def test_carbon_min_picks_the_cleanest_window_before_the_deadline():
    carbon = [500, 400, 100, 50, 300, 10]
    # Windows of 2 h ending by hour 5: the cleanest is 2..3 (150).
    j = job(arrival=0, runtime=2, slack=3)
    start, em, missed = carbon_min_schedule(j, carbon, make_timeline(6, 1))
    assert (start, em, missed) == (2, 150, False)


def test_carbon_min_breaks_ties_with_the_earliest_start():
    start, _, _ = carbon_min_schedule(job(arrival=1, slack=3), [7] * 6, make_timeline(6, 1))
    assert start == 1


def test_carbon_min_skips_busy_hours():
    carbon = [500, 10, 400, 300]
    timeline = make_timeline(4, 1)
    _mark_busy(timeline, 1, 1)
    start, _, _ = carbon_min_schedule(job(arrival=0, slack=3), carbon, timeline)
    assert start == 3


# ------------------------------------------------------------------ Threshold

def test_threshold_takes_the_first_window_under_the_cutoff():
    carbon = [500, 250, 100, 50]
    start, _, _ = threshold_schedule(job(slack=3), carbon, make_timeline(4, 1), threshold=300)
    assert start == 1  # not 3, which is cleaner but later


def test_threshold_falls_back_to_the_cleanest_window():
    carbon = [500, 400, 350, 450]
    start, _, _ = threshold_schedule(job(slack=3), carbon, make_timeline(4, 1), threshold=300)
    assert start == 2


def test_threshold_averages_over_the_runtime():
    carbon = [100, 600, 200, 200]
    # Window 0..1 averages 350 > 300; window 2..3 averages 200.
    start, _, _ = threshold_schedule(job(runtime=2, slack=2), carbon,
                                     make_timeline(4, 1), threshold=300)
    assert start == 2


# ------------------------------------------------------------ missed deadlines

@pytest.mark.parametrize("policy", [fifo_schedule, carbon_min_schedule, threshold_schedule])
def test_policies_report_a_miss_and_leave_the_timeline_alone(policy):
    timeline = make_timeline(6, 1)
    _mark_busy(timeline, 0, 3)
    before = list(timeline)
    result = policy(job(arrival=0, runtime=2, slack=0), [1] * 6, timeline)
    assert result == (None, None, True)
    assert timeline == before


def test_late_schedule_uses_the_first_free_window_after_arrival():
    timeline = make_timeline(8, 1)
    _mark_busy(timeline, 0, 4)
    start, em, missed = late_schedule(job(arrival=1, runtime=2), [3] * 8, timeline)
    assert (start, em, missed) == (4, 6, True)


def test_late_schedule_raises_when_the_timeline_is_full():
    timeline = make_timeline(3, 1)
    _mark_busy(timeline, 0, 3)
    with pytest.raises(RuntimeError):
        late_schedule(job(arrival=0), [1] * 3, timeline)


# ------------------------------------------------------------ reserved cores

def test_reserved_cores_are_left_free_for_urgent_jobs():
    carbon = [500, 10, 400, 400]
    timeline = make_timeline(4, 2)
    _mark_busy(timeline, 1, 1)          # hour 1 has one core left
    j = job(arrival=0, slack=3)
    start, _, _ = carbon_min_schedule(j, carbon, timeline, keep_free=1)
    assert start == 2                   # does not take the last core at hour 1
    timeline = make_timeline(4, 2)
    _mark_busy(timeline, 1, 1)
    start, _, _ = carbon_min_schedule(j, carbon, timeline, keep_free=0)
    assert start == 1


def test_reserved_cores_are_used_rather_than_miss_a_deadline():
    timeline = make_timeline(4, 2)
    _mark_busy(timeline, 0, 4)          # one core left in every hour
    start, _, missed = carbon_min_schedule(job(arrival=0, slack=1), [5] * 4,
                                           timeline, keep_free=1)
    assert (start, missed) == (0, False)


# ----------------------------------------------------------------- invariants

@pytest.mark.parametrize("seed", range(20))
def test_random_workloads_never_overbook_a_core(seed):
    rng = random.Random(seed)
    cores = rng.randint(1, 4)
    jobs = [job(arrival=rng.randint(0, 30), runtime=rng.randint(1, 3),
                slack=rng.randint(0, 8), id=i) for i in range(40)]
    # As in the simulator: every deadline, then room for all jobs to run late.
    hours = max(j["deadline"] for j in jobs) + sum(j["runtime"] for j in jobs)
    carbon = [rng.randint(0, 500) for _ in range(hours)]
    jobs.sort(key=lambda j: j["arrival"])
    for policy, kwargs in [(fifo_schedule, {}),
                           (carbon_min_schedule, {"keep_free": 1 if cores > 1 else 0}),
                           (threshold_schedule, {"threshold": 250})]:
        timeline = make_timeline(hours, cores)
        used = [0] * hours
        for j in jobs:
            start, _, missed = policy(j, carbon, timeline, **kwargs)
            if missed:
                start, _, _ = late_schedule(j, carbon, timeline)
            else:
                assert j["arrival"] <= start
                assert start + j["runtime"] <= j["deadline"]
            for h in range(start, start + j["runtime"]):
                used[h] += 1
        assert max(used) <= cores
        assert all(free == cores - u for free, u in zip(timeline, used))


# --------------------------------------------------------------- hour by hour

def view_of(carbon):
    return lambda issued: carbon


def test_hourly_waits_for_the_cleanest_hour():
    carbon = [500, 400, 100, 300, 300, 300]
    starts = hourly_carbon_min([job(arrival=0, slack=4)], view_of(carbon), 1, 6)
    assert starts == {0: 2}


def test_hourly_lets_an_urgent_arrival_displace_a_planned_job():
    # A flexible job plans to start at the clean hour 2. An urgent job then
    # arrives at hour 2 needing the only core. Because nothing was booked,
    # the urgent job runs on time and the flexible one moves to hour 3.
    carbon = [500, 500, 100, 200, 500, 500, 500]
    flexible = job(arrival=0, slack=5, id=0)
    urgent = job(arrival=2, slack=0, id=1)
    starts = hourly_carbon_min([flexible, urgent], view_of(carbon), 1, 7)
    assert starts == {0: 3, 1: 2}
    # Booking at arrival instead makes the urgent job miss its deadline.
    timeline = make_timeline(7, 1)
    assert carbon_min_schedule(flexible, carbon, timeline)[0] == 2
    assert carbon_min_schedule(urgent, carbon, timeline) == (None, None, True)


def test_hourly_uses_newer_forecasts():
    # At hour 0 the forecast says hour 3 is cleanest. From hour 1 on it says
    # hour 1 is cleanest, so the job starts at hour 1, not hour 3.
    def forecast_at(issued):
        if issued == 0:
            return [500, 400, 400, 50, 400, 400]
        return [500, 100, 400, 400, 400, 400]
    assert hourly_carbon_min([job(arrival=0, slack=4)], forecast_at, 1, 6) == {0: 1}


def test_hourly_runs_late_jobs_and_can_drop_them():
    jobs = [job(arrival=0, runtime=2, slack=0, id=0), job(arrival=0, runtime=2, slack=0, id=1)]
    assert hourly_carbon_min(jobs, view_of([1] * 8), 1, 8) == {0: 0, 1: 2}
    assert hourly_carbon_min(jobs, view_of([1] * 8), 1, 8, drop_late=True) == {0: 0, 1: None}


@pytest.mark.parametrize("seed", range(20))
def test_hourly_never_overbooks_and_meets_feasible_deadlines(seed):
    rng = random.Random(seed)
    cores = rng.randint(1, 4)
    jobs = [job(arrival=rng.randint(0, 30), runtime=rng.randint(1, 3),
                slack=rng.randint(0, 8), id=i) for i in range(40)]
    hours = max(j["deadline"] for j in jobs) + sum(j["runtime"] for j in jobs)
    carbon = [rng.randint(0, 500) for _ in range(hours)]
    starts = hourly_carbon_min(jobs, view_of(carbon), cores, hours)
    used = [0] * hours
    for j in jobs:
        assert starts[j["id"]] >= j["arrival"]
        for h in range(starts[j["id"]], starts[j["id"]] + j["runtime"]):
            used[h] += 1
    assert max(used) <= cores


# ----------------------------------------------------------- pause and resume

def test_pausable_job_runs_in_its_cleanest_hours():
    # Hours 1 and 4 are clean; a 2-hour flexible job pauses between them.
    carbon = [500, 50, 500, 500, 50, 500, 500]
    ran = hourly_pausable([job(arrival=0, runtime=2, slack=4)], view_of(carbon), 1, 7)
    assert ran == {0: [1, 4]}
    # Without pausing it would take a window with a dirty hour in it.
    assert hourly_carbon_min([job(arrival=0, runtime=2, slack=4)],
                             view_of(carbon), 1, 7) in ({0: 0}, {0: 3})


def test_pausable_does_not_pause_when_the_overhead_outweighs_the_saving():
    carbon = [100, 100, 500, 95, 500, 500]
    ran = hourly_pausable([job(arrival=0, runtime=2, slack=3)], view_of(carbon), 1, 6,
                          overhead=0.5)
    assert ran == {0: [0, 1]}


def test_urgent_jobs_never_pause():
    carbon = [500, 50, 500, 50, 500, 500]
    ran = hourly_pausable([job(arrival=0, runtime=2, slack=1)], view_of(carbon), 1, 6)
    assert ran[0] in ([0, 1], [1, 2])


def test_pausable_emissions_charge_each_resume():
    j = job(runtime=2, power=2.0)
    carbon = [10, 20, 30, 40]
    assert pausable_emissions(j, [0, 1], carbon, overhead=0.5) == 2.0 * 30
    assert pausable_emissions(j, [0, 3], carbon, overhead=0.5) == 2.0 * (50 + 0.5 * 40)


@pytest.mark.parametrize("seed", range(20))
def test_pausable_never_overbooks_and_runs_every_hour_of_every_job(seed):
    rng = random.Random(seed)
    cores = rng.randint(1, 4)
    jobs = [job(arrival=rng.randint(0, 30), runtime=rng.randint(1, 3),
                slack=rng.randint(0, 8), id=i) for i in range(40)]
    hours = max(j["deadline"] for j in jobs) + sum(j["runtime"] for j in jobs)
    carbon = [rng.randint(0, 500) for _ in range(hours)]
    ran = hourly_pausable(jobs, view_of(carbon), cores, hours)
    used = [0] * hours
    for j in jobs:
        hs = ran[j["id"]]
        assert len(hs) == len(set(hs)) == j["runtime"]
        assert min(hs) >= j["arrival"]
        if j["slack"] <= 1:                       # urgent: one unbroken run
            assert hs == list(range(hs[0], hs[0] + j["runtime"]))
        for h in hs:
            used[h] += 1
    assert max(used) <= cores
    # With every hour free (one job per core), nothing is late.
    if cores >= len(jobs):
        assert all(max(ran[j["id"]]) < j["deadline"] for j in jobs)


def test_pausable_drops_late_jobs_that_have_not_started():
    jobs = [job(arrival=0, runtime=2, slack=0, id=0), job(arrival=0, runtime=2, slack=0, id=1)]
    assert hourly_pausable(jobs, view_of([1] * 8), 1, 8, drop_late=True) == {0: [0, 1], 1: None}


# ------------------------------------------------------------ start-now rule

@pytest.mark.parametrize("min_gain, start", [(0.0, 2), (0.05, 2), (0.2, 0)])
def test_hourly_waits_only_for_a_clearly_cleaner_window(min_gain, start):
    # Hour 2 is 10% cleaner than now: worth waiting for at a 5% minimum
    # gain, not at 20%.
    carbon = [100, 100, 90, 100, 100, 100]
    starts = hourly_carbon_min([job(arrival=0, slack=4)], view_of(carbon), 1, 6,
                               min_gain=min_gain)
    assert starts == {0: start}


def test_start_now_rule_starts_at_the_first_free_hour_when_no_core_is_free_now():
    # The urgent job takes hour 0; the flexible one starts at hour 1, as
    # hour 2 is not clearly cleaner.
    carbon = [100, 100, 90, 100, 100, 100]
    busy = job(arrival=0, runtime=1, slack=0, id=0)
    flexible = job(arrival=0, runtime=1, slack=4, id=1)
    starts = hourly_carbon_min([busy, flexible], view_of(carbon), 1, 6, min_gain=0.5)
    assert starts == {0: 0, 1: 1}


@pytest.mark.parametrize("min_gain, ran", [(0.0, [2, 3]), (0.2, [0, 1])])
def test_pausable_runs_straight_through_unless_later_is_clearly_cleaner(min_gain, ran):
    carbon = [100, 100, 90, 90, 100, 100, 100]
    got = hourly_pausable([job(arrival=0, runtime=2, slack=4)], view_of(carbon), 1, 7,
                          min_gain=min_gain)
    assert got == {0: ran}
