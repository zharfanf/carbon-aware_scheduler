"""Tests for real jobs from Parallel Workloads Archive logs (traces.py) and
for jobs that use several cores."""
import gzip
from datetime import date, datetime, timezone
from zoneinfo import ZoneInfo

import pytest

from scheduler import (carbon_min_schedule, fifo_schedule, hourly_carbon_min,
                       hourly_pausable, make_timeline)
from simulator import Config, hours_between, simulate, summarize
from traces import MAX_SLACK, POWER_PER_CORE, read_swf, trace_jobs

# 2024-01-01 00:00 UTC is a Monday; Europe/Stockholm is UTC+1 in winter.
START = int(datetime(2024, 1, 1, tzinfo=timezone.utc).timestamp())
HEADER = f"""; Version: 2.2
; UnixStartTime: {START}
; TimeZoneString: Europe/Stockholm
; MaxProcs: 16
"""


def swf_line(job, submit, wait, run, procs, status=1):
    # 18 SWF fields; unused ones are -1.
    return (f"{job} {submit} {wait} {run} {procs} -1 -1 {procs} -1 -1 {status} "
            "1 1 -1 1 1 -1 -1\n")


@pytest.fixture
def swf(tmp_path):
    lines = [
        swf_line(1, 0, 0, 1800, 4),                 # Mon 01:00 local, 30 min
        swf_line(2, 3600 * 10, 7200, 3600 * 5, 32),  # Mon 11:00, 5 h, 32 procs
        swf_line(3, 3600 * 30, 0, -1, 2),           # cancelled: no run time
        swf_line(4, 86400 * 7 + 3600 * 2, 0, 3600 * 40, 1),  # next Mon, 40 h
        swf_line(5, 86400 * 14, 0, 60, 1),          # Mon two weeks later
    ]
    path = tmp_path / "tiny.swf.gz"
    with gzip.open(path, "wt") as f:
        f.write(HEADER + "".join(lines))
    return str(path)


def load(swf, first_day=date(2024, 3, 4), days=8, tz="Europe/Berlin", **kw):
    zone = ZoneInfo(tz)
    t0 = datetime(first_day.year, first_day.month, first_day.day, tzinfo=zone)
    t0 = t0.astimezone(timezone.utc)
    return trace_jobs(swf, first_day, days, zone, t0, hours_between, 16, **kw), t0


def test_read_swf_skips_comments_and_jobs_that_never_ran(swf):
    header, records = read_swf(swf)
    assert header["TimeZoneString"] == "Europe/Stockholm"
    assert [int(r[0]) for r in records] == [1, 2, 4, 5]


def test_jobs_keep_their_local_hour_and_weekday(swf):
    jobs, _ = load(swf)                      # 2024-03-04 is a Monday
    assert [j["date"] for j in jobs] == ["2024-03-04", "2024-03-04", "2024-03-11"]
    # Monday 01:00 and 11:00 in Stockholm become 01:00 and 11:00 in Berlin.
    assert [j["arrival"] for j in jobs] == [1, 11, 24 * 7 + 3]


def test_replay_starts_on_the_same_weekday(swf):
    # A Wednesday start skips ahead to the trace's first Wednesday (Jan 3),
    # so the trace's second Monday (Jan 8) lands on a simulated Monday.
    jobs, _ = load(swf, first_day=date(2024, 3, 6), days=7)
    assert [j["date"] for j in jobs] == ["2024-03-11"]
    assert date(2024, 3, 11).weekday() == date(2024, 1, 8).weekday() == 0
    assert jobs[0]["arrival"] == 5 * 24 + 3


def test_runtime_rounds_up_and_cores_are_capped(swf):
    jobs, _ = load(swf)
    assert [j["runtime"] for j in jobs] == [1, 5, 40]
    assert [j["cores"] for j in jobs] == [4, 16, 1]          # 32 capped at 16
    assert jobs[1]["power"] == pytest.approx(POWER_PER_CORE * 16)


def test_stretch_and_wait_slack(swf):
    stretch, _ = load(swf, slack="stretch", stretch=2.0)
    assert [j["slack"] for j in stretch] == [1, 5, min(40, MAX_SLACK)]
    wait, _ = load(swf, slack="wait")
    assert [j["slack"] for j in wait] == [0, 2, 0]
    for j in stretch + wait:
        assert j["deadline"] == j["arrival"] + j["runtime"] + j["slack"]


def test_a_trace_too_short_is_an_error(swf):
    with pytest.raises(ValueError, match="covers fewer"):
        load(swf, days=60)


def test_simulating_a_trace(swf):
    cfg = Config(num_jobs=1, trace=swf, day=date(2024, 3, 4), days=7, warmup=0,
                 cores=16, forecast="perfect", policies=("Hourly", "Pausable"))
    rows, _ = simulate(cfg)
    s = summarize(rows)
    assert s["FIFO"]["n"] == 2                          # the scored week's jobs
    assert s["Hourly"]["emissions"] <= s["FIFO"]["emissions"]
    assert {r["type"] for r in rows} == {"HPC"}


def test_config_rejects_a_missing_trace():
    with pytest.raises(ValueError, match="not found"):
        Config(trace="no/such/file.swf").check()


# ---------------------------------------------------------- multi-core jobs

def wide(arrival=0, runtime=1, slack=0, cores=1, id=0):
    return {"id": id, "arrival": arrival, "runtime": runtime, "slack": slack,
            "deadline": arrival + runtime + slack, "power": 1.0, "cores": cores}


def test_a_wide_job_waits_until_enough_cores_are_free():
    timeline = make_timeline(4, 4)
    timeline[0] = 2                                    # only 2 of 4 free at hour 0
    assert fifo_schedule(wide(runtime=1, slack=3, cores=3), [1] * 4, timeline)[0] == 1
    assert timeline == [2, 1, 4, 4]


def test_carbon_min_respects_core_counts():
    timeline = make_timeline(3, 4)
    carbon = [9, 1, 9]
    assert carbon_min_schedule(wide(slack=2, cores=3), carbon, timeline)[0] == 1
    # A second 3-core job cannot share hour 1 and takes the next best hour.
    assert carbon_min_schedule(wide(slack=2, cores=3, id=1), carbon, timeline)[0] == 0


@pytest.mark.parametrize("policy", [hourly_carbon_min, hourly_pausable])
def test_hourly_policies_never_overbook_wide_jobs(policy):
    import random
    rng = random.Random(3)
    jobs = [wide(arrival=rng.randint(0, 20), runtime=rng.randint(1, 4),
                 slack=rng.randint(0, 6), cores=rng.randint(1, 6), id=i)
            for i in range(40)]
    hours = max(j["deadline"] for j in jobs) + sum(j["runtime"] for j in jobs)
    carbon = [rng.randint(0, 500) for _ in range(hours)]
    out = policy(jobs, lambda t: carbon, 8, hours)
    used = [0] * hours
    for j in jobs:
        start = out[j["id"]]
        run = start if isinstance(start, list) else range(start, start + j["runtime"])
        for h in run:
            used[h] += j["cores"]
    assert max(used) <= 8


# ------------------------------------- traces in the bound and between regions

import os

HPC2N = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "data", "traces", "HPC2N-2002-2.2-cln.swf.gz")
CARBON = {z: os.path.join(os.path.dirname(HPC2N), "..", f)
          for z, f in (("DE", "em_DE_2024_hourly.csv"), ("FR", "em_FR_2024_hourly.csv"))}
needs_hpc2n = pytest.mark.skipif(
    not (os.path.exists(HPC2N) and all(os.path.exists(f) for f in CARBON.values())),
    reason="no HPC2N log or carbon data")


def hpc2n(zone="DE", skip=0, **kw):
    base = dict(num_jobs=1, trace=HPC2N, trace_skip_days=skip, carbon=CARBON[zone],
                day=date(2024, 3, 4), days=3, cores=360, forecast="perfect")
    base.update(kw)
    return Config(**base)


@needs_hpc2n
def test_the_bounds_hold_for_multi_core_trace_jobs():
    pytest.importorskip("scipy")
    from optimal import bound_summary
    s = summarize(simulate(hpc2n(policies=("Hourly", "Pausable")))[0])
    best = bound_summary(hpc2n())
    pausing = bound_summary(hpc2n(), pausable=True)
    assert best["saving_pct"] >= s["Hourly"]["saving_pct"] - 1e-6
    assert pausing["saving_pct"] >= max(best["saving_pct"], s["Pausable"]["saving_pct"]) - 1e-6


@needs_hpc2n
@pytest.mark.parametrize("pausable", [False, True])
def test_moving_trace_jobs_respects_each_regions_cores(pausable):
    from spatial import MOVE_COSTS, hourly_multi, multi_setup, run_spatial
    cfgs = [hpc2n("DE", 0, forecast="profile"), hpc2n("FR", 7, forecast="profile")]
    setups = multi_setup(cfgs)
    for r, s in enumerate(setups):
        for j in s.jobs:
            j["region"] = r
            j["id"] = r * 10_000_000 + j["id"]
    ran = hourly_multi(setups, 360, "both", cost=MOVE_COSTS["realistic"],
                       pausable=pausable)
    jobs = {j["id"]: j for s in setups for j in s.jobs}
    used = [[0] * setups[0].hours for _ in setups]
    for jid, (r, hours, _) in ran.items():
        assert len(hours) == jobs[jid]["runtime"]
        for h in hours:
            used[r][h] += jobs[jid]["cores"]
    assert max(max(u) for u in used) <= 360
    out = run_spatial(cfgs, modes=("home", "both"), pausable=pausable)
    assert out["both"]["saving_pct"] > out["home"]["saving_pct"]
    assert out["both"]["transfer_pct"] > 0
