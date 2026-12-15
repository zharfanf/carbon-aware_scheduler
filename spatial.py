# spatial.py
"""
Shifting jobs between regions as well as in time.

Each region has its own data centre (`cores` cores) and its own jobs, which
arrive at local hours in that region. All regions share one UTC timeline.
Urgent jobs (slack <= urgent_slack, i.e. Web and IoT) always run in their
home region; flexible jobs may run anywhere, depending on the mode:

  home   time shifting only: the Hourly policy in each region on its own
  space  no waiting for cleaner hours: start now, in the region whose
         forecast is cleanest among those with a free core now, but move
         only to a region cleaner than home; otherwise wait at home for
         a free core, as FIFO would
  both   any region and any start time: Hourly over all regions' cores
  earliest  same planner as both, choosing the earliest finish without carbon

Every mode re-plans each hour like the Hourly policy (see
scheduler.hourly_carbon_min); with pausable=True, flexible jobs may also
pause and resume as in the Pausable policy (home and both modes; a moved
job stays in the region it moved to). With Config.movable < 1, only that
share of the flexible jobs may move (chosen at random per seed); the rest
are pinned to their home region, as data-residency rules can require, but
still shift in time. A region takes in other regions' jobs only
while it keeps `guest_reserve` cores free for its own urgent jobs. FIFO in
each home region is the baseline.

Moving a job has a cost (MoveCost): its input data must be sent first,
which takes `delay` hours, and the network uses energy for each GB sent
(NETWORK_KWH_PER_GB), charged at the mean carbon intensity of the two
regions at the hour of the move. The scheduler weighs that against the
carbon it saves. Data sizes per job type (DATA_GB) are assumptions; the
MOVE_COSTS scenarios scale them, from free to five times larger.

Jobs may use several cores (job["cores"], as trace jobs do): they need that
many free cores, and their data scales with their cores. With traces, give
each region a different trace_skip_days, or every region replays the same
jobs.
"""
import random
from dataclasses import dataclass
from math import ceil, isfinite

from scheduler import (PAUSE_OVERHEAD, fifo_schedule, make_timeline, _mark_busy,
                       _pausable_hours, pausable_emissions, width)
from simulator import hours_between, run_policy, setup

MODES = ("home", "space", "both")
GUEST_RESERVE = 6

# Input data a job must send to run elsewhere, in GB per core it uses
# (assumed; synthetic jobs use one core). Urgent jobs never move.
DATA_GB = {"IoT": 0.0, "Web": 0.0, "Multimedia": 1.0, "DataAnalytics": 5.0,
           "ML": 10.0, "HPC": 2.0}
# Network energy per GB sent. Aslan et al. (J. Industrial Ecology, 2018)
# found 0.06 kWh/GB in 2015, halving about every two years; 0.01 is a
# middle estimate for 2024 that includes the data centres' own networks.
NETWORK_KWH_PER_GB = 0.01


@dataclass(frozen=True)
class HardwareProfile:
    cores: int
    runtime_multiplier: float = 1.0
    power_multiplier: float = 1.0

    def __post_init__(self):
        if type(self.cores) is not int or self.cores < 1:
            raise ValueError("hardware cores must be a positive integer")
        for value in (self.runtime_multiplier, self.power_multiplier):
            if not isfinite(value) or value <= 0:
                raise ValueError("hardware multipliers must be finite and positive")

    def runtime(self, job):
        return ceil(job["runtime"] * self.runtime_multiplier)

    def job(self, job):
        return {**job, "runtime": self.runtime(job),
                "power": job["power"] * self.power_multiplier}


@dataclass(frozen=True)
class MoveCost:
    delay: int = 0             # hours from deciding to move to the earliest start
    data_scale: float = 0.0    # data sent, as a multiple of DATA_GB

    def kwh(self, job):
        return (self.data_scale * DATA_GB[job["type"]] * width(job)
                * NETWORK_KWH_PER_GB)


MOVE_COSTS = {
    "free": MoveCost(0, 0.0),          # the upper estimate: moving costs nothing
    "realistic": MoveCost(1, 1.0),
    "heavy": MoveCost(3, 5.0),         # slow links and five times the data
}


def multi_setup(cfgs, profiles=None, move_delay=0):
    """Setups for several zones on one shared timeline."""
    alone = [setup(c) for c in cfgs]
    t0 = min(s.t0 for s in alone)
    hours = max(hours_between(t0, s.t0) + s.hours for s in alone)
    if profiles is not None:
        slowest = max(profiles, key=lambda p: p.runtime_multiplier)
        end = max(hours_between(t0, s.t0) + max(
            s.scored[1], max(j["deadline"] for j in s.jobs)) for s in alone)
        hours = max(hours, end + move_delay +
                    sum(slowest.runtime(j) for s in alone for j in s.jobs) + 1)
    return [setup(c, t0=t0, hours=hours) for c in cfgs]


def _plan_hour(t, waiting, setups, timelines, mode, urgent_slack, guest_reserve,
               cost=MOVE_COSTS["free"], pausable=False, remaining=None,
               committed=None, running=(), overhead=PAUSE_OVERHEAD, variants=None,
               min_gain=0.0):
    """As scheduler._plan_hour, with a choice of region. Returns
    [(job, region, start)] to act on at hour t: jobs that run now in their
    home region (or the region they moved to), and jobs that move now to
    another region, where they can start `cost.delay` hours from now
    (start is an offset from t).

    With pausable, flexible jobs may pause (as scheduler.hourly_pausable,
    except in "space" mode, which never waits): `remaining` holds their
    hours still to run, `committed` maps the jobs already moved to
    (region, first hour they can run there), and `running` the jobs that
    ran in hour t - 1.

    With min_gain > 0 (the start-now rule, "both" mode only), a job that
    can run straight through from now where it is (home, or the region it
    moved to) does so unless its best plan, in any region, is forecast to
    be at least min_gain cleaner."""
    remaining = remaining or {}
    committed = committed or {}

    def left(j, r):
        if j["id"] in remaining:
            return remaining[j["id"]]
        return variants[r][j["id"]]["runtime"] if variants is not None else j["runtime"]

    def options(j):
        home = j["region"]
        if j["id"] in committed:
            r, avail = committed[j["id"]]
            return [(r, max(0, avail - t))]
        if j["slack"] > urgent_slack and mode != "home" and not j.get("pinned"):
            return [(r, cost.delay if r != home else 0) for r in range(len(setups))]
        return [(home, 0)]

    on_time, late = [], []
    latest_start = {}
    for j in waiting:
        jid = j["id"]
        need = j["runtime"] if variants is None else min(
            left(j, r) + delay for r, delay in options(j))
        if jid in remaining:
            need = remaining[jid]
        latest_start[jid] = j["deadline"] - need
        (on_time if latest_start[jid] >= t else late).append(j)
    on_time.sort(key=lambda j: (latest_start[j["id"]], j["arrival"], j["id"]))
    late.sort(key=lambda j: (j["deadline"], j["arrival"], j["id"]))

    fallback = waiting if variants is not None else late
    end = max([j["deadline"] for j in on_time] +
              [t + left(j, committed.get(j["id"], (j["region"],))[0]) for j in fallback])
    if mode == "space" and variants is not None:
        end = max([end] + [t + cost.delay + left(j, j["region"]) for j in waiting])
    end = min(end, len(timelines[0]))
    plans = [tl[t:end] for tl in timelines]
    cums, here, carbs = [], [], []
    for s in setups if mode != "earliest" else ():
        f = s.forecast.at(t)
        carb = f[t:end]
        cum = [0.0]
        for v in carb:
            cum.append(cum[-1] + v)
        cums.append(cum)
        carbs.append(carb)
        here.append(f[t])
    delay = cost.delay

    def transfer(j, r):
        return cost.kwh(j) * (here[j["region"]] + here[r]) / 2

    def emissions(j, r, s):
        e = j["power"] * (cums[r][s + j["runtime"]] - cums[r][s])
        if r != j["region"]:
            e += transfer(j, r)
        return e

    def free(r, s, runtime, keep=0, w=1):
        plan = plans[r]
        return s + runtime <= len(plan) and all(
            plan[h] >= w + keep for h in range(s, s + runtime))

    now, leftover = [], []
    for j in on_time:
        w = width(j)
        home = j["region"]
        flexible = j["slack"] > urgent_slack and mode != "home" and not j.get("pinned")
        pause = pausable and j["slack"] > urgent_slack and mode in ("home", "both")
        moved = j["id"] in committed
        best = None
        if mode == "space" and flexible and not moved:
            # Start as soon as possible in the cleanest region with a core
            # free then, moving only if it is cleaner than home, including transfer.
            for r, s in options(j):
                away = r != home
                job = variants[r][j["id"]] if variants is not None else j
                rt = job["runtime"]
                latest = j["deadline"] - t - rt
                if s <= latest and free(r, s, rt, guest_reserve if away else 0, w):
                    e = emissions(job, r, s)
                    home_job = variants[home][j["id"]] if variants is not None else j
                    if away and e >= emissions(home_job, home, s):
                        continue
                    key = (e, s)
                    if best is None or key < best[0]:
                        best = (key, r, list(range(s, s + rt)))
            # ... or wait at home for the first free core, as FIFO.
            if best is None:
                rt = left(j, home)
                latest = j["deadline"] - t - rt
                s = next((s for s in range(latest + 1) if free(home, s, rt, 0, w)),
                         None)
                if s is not None:
                    best = (None, home, list(range(s, s + rt)))
        else:
            for r, earliest in options(j):
                job = variants[r][j["id"]] if variants is not None else j
                rt = left(j, r)
                latest = j["deadline"] - t - rt
                keep = guest_reserve if r != home else 0
                if pause:
                    hours = [h for h in range(earliest, j["deadline"] - t)
                             if plans[r][h] >= w + keep]
                    hs = _pausable_hours(hours, carbs[r], rt, overhead,
                                         j["id"] in running and earliest == 0)
                    if hs is None:
                        continue
                    e = pausable_emissions(job, hs, carbs[r], overhead)
                    if r != home and not moved:
                        e += transfer(j, r)
                    key = (e, hs[0])
                    if best is None or key < best[0]:
                        best = (key, r, hs)
                    continue
                for s in range(earliest, latest + 1):
                    if not free(r, s, rt, keep, w):
                        continue
                    if mode == "earliest":
                        key = (s + rt, r != home, s)
                        if best is None or key < best[0]:
                            best = (key, r, list(range(s, s + rt)))
                        break
                    key = (emissions(job, r, s), s)
                    if best is None or key < best[0]:
                        best = (key, r, list(range(s, s + rt)))
        if min_gain and best is not None and mode == "both":
            r0, avail = committed.get(j["id"], (home, t))
            rt0 = left(j, r0)
            if avail <= t and (best[1] != r0 or best[2] != list(range(rt0))) \
                    and rt0 <= j["deadline"] - t and free(r0, 0, rt0, 0, w):
                job0 = variants[r0][j["id"]] if variants is not None else j
                e0 = job0["power"] * (cums[r0][rt0] - cums[r0][0])
                if best[0][0] > (1 - min_gain) * e0:
                    best = ((e0, 0), r0, list(range(rt0)))
        if best is None:
            leftover.append(j)
            continue
        _, r, hs = best
        for h in hs:
            plans[r][h] -= w
        if hs[0] == (delay if r != home and not moved else 0):
            now.append((j, r, hs[0]))   # run now, or move now

    for j in late + sorted(leftover, key=lambda j: (j["deadline"], j["id"])):
        r, avail = committed.get(j["id"], (j["region"], t))
        if avail > t:
            continue                    # still waiting for its data
        pause = pausable and j["slack"] > urgent_slack and mode in ("home", "both")
        need = 1 if pause else left(j, r)
        if free(r, 0, need, 0, width(j)):
            for h in range(need):
                plans[r][h] -= width(j)
            now.append((j, r, 0))
    return now


def hourly_multi(setups, cores, mode, urgent_slack=1, guest_reserve=GUEST_RESERVE,
                 cost=MOVE_COSTS["free"], pausable=False, overhead=PAUSE_OVERHEAD,
                 profiles=None, min_gain=0.0):
    """Returns {job id: (region, [hours it ran], hour moved or None)} for all
    regions' jobs."""
    hours = setups[0].hours
    order = sorted((j for s in setups for j in s.jobs),
                   key=lambda j: (j["arrival"], j["id"]))
    timelines = [make_timeline(hours, p.cores) for p in profiles] if profiles else [
        make_timeline(hours, cores) for _ in setups]
    variants = [{j["id"]: p.job(j) for j in order} for p in profiles] if profiles else None
    ran, remaining, committed, running = {}, {}, {}, set()
    waiting = []
    i, t = 0, 0
    while i < len(order) or waiting:
        if not waiting:
            t = max(t, order[i]["arrival"])
        while i < len(order) and order[i]["arrival"] <= t:
            waiting.append(order[i])
            i += 1
        if t >= hours:
            raise RuntimeError("timeline too short")
        now = _plan_hour(t, waiting, setups, timelines, mode, urgent_slack,
                         guest_reserve, cost, pausable, remaining, committed,
                         running, overhead, variants, min_gain)
        running = set()
        for j, r, s in now:
            jid = j["id"]
            job = variants[r][jid] if variants is not None else j
            left = remaining.get(jid, job["runtime"])
            pause = pausable and j["slack"] > urgent_slack and mode in ("home", "both")
            if r != j["region"] and jid not in committed:      # moves now
                if pause:
                    # Runs from t + s on, in region r, pausing as needed.
                    committed[jid] = (r, t + s)
                    ran[jid] = (r, [], t)
                    if s:
                        continue
                else:
                    if t + s + left > hours:
                        raise RuntimeError("timeline too short")
                    _mark_busy(timelines[r], t + s, left, width(j))
                    ran[jid] = (r, list(range(t + s, t + s + left)), t)
                    waiting.remove(j)
                    continue
            run = 1 if pause else left
            if pause:
                committed.setdefault(jid, (r, t))   # once started, it stays put
            if t + run > hours:
                raise RuntimeError("timeline too short")
            _mark_busy(timelines[r], t, run, width(j))
            ran.setdefault(jid, (r, [], None))[1].extend(range(t, t + run))
            remaining[jid] = left - run
            running.add(jid)
            if not remaining[jid]:
                waiting.remove(j)
        t += 1
    return ran


def run_spatial(cfgs, modes=MODES, guest_reserve=GUEST_RESERVE,
                cost=MOVE_COSTS["realistic"], pausable=False, profiles=None):
    """Run FIFO (home) and each mode over the regions in `cfgs` (one Config
    per zone, same days and cores), with `cost` for each move, and, if
    pausable, pause and resume for flexible jobs (not in "space" mode).
    Returns {mode: metrics}, with savings against FIFO over all regions
    together; transfer_pct is the share of a mode's emissions spent moving
    data. Pass one HardwareProfile per region to vary runtime, power and
    capacity, and add "earliest" to modes for the carbon-blind baseline."""
    hardware = tuple(profiles) if profiles is not None else None
    if hardware is not None and len(hardware) != len(cfgs):
        raise ValueError("give one hardware profile per region")
    profiles = hardware or tuple(HardwareProfile(cfgs[0].cores) for _ in cfgs)
    setups = multi_setup(cfgs, profiles if hardware is not None or "earliest" in modes
                         else None, cost.delay)
    pin = random.Random(f"movable-{cfgs[0].seed}")
    for r, s in enumerate(setups):
        for j in s.jobs:
            if width(j) > profiles[r].cores:
                raise ValueError(f"job {j['id']} cannot fit in its home region {r}")
            j["region"] = r
            j["id"] = r * 10_000_000 + j["id"]
            # Draw for every job, so a job pinned at one share stays pinned
            # at every smaller share (nested subsets across settings).
            j["pinned"] = pin.random() >= cfgs[0].movable
    cores, urgent = cfgs[0].cores, cfgs[0].urgent_slack

    def transfer(j, r, moved_at):
        if moved_at is None:
            return 0.0
        home = setups[j["region"]].actual[moved_at]
        return cost.kwh(j) * (home + setups[r].actual[moved_at]) / 2

    placed = {"FIFO": {}}
    for r, s in enumerate(setups):
        jobs = [profiles[r].job(j) for j in s.jobs]
        fifo = run_policy(fifo_schedule, jobs, s.forecast, profiles[r].cores, s.hours,
                          None, 30)
        rt = {j["id"]: j["runtime"] for j in jobs}
        placed["FIFO"].update({k: (r, list(range(v, v + rt[k])), None)
                               for k, v in fifo.items()})
    for mode in modes:
        placed[mode] = hourly_multi(setups, cores, mode, urgent, guest_reserve,
                                    cost, pausable, profiles=hardware,
                                    min_gain=cfgs[0].min_gain)

    scored = [j for s in setups for j in s.jobs if j["scored"]]
    out = {}
    for name, starts in placed.items():
        total = misses = moved = delay = sent = paused = 0
        by_region = [0.0] * len(setups)
        by_origin = [{"emissions": 0.0, "misses": 0, "n": 0} for _ in setups]
        for j in scored:
            r, hours_run, moved_at = starts[j["id"]]
            e = pausable_emissions(profiles[r].job(j), hours_run, setups[r].actual)
            x = transfer(j, r, moved_at)
            sent += x
            total += e + x
            by_region[r] += e
            missed = hours_run[-1] + 1 > j["deadline"]
            misses += missed
            origin = by_origin[j["region"]]
            origin["emissions"] += e + x
            origin["misses"] += missed
            origin["n"] += 1
            moved += r != j["region"]
            delay += hours_run[0] - j["arrival"]
            paused += hours_run[-1] - hours_run[0] + 1 > len(hours_run)
        out[name] = {"emissions": total, "miss_pct": 100 * misses / len(scored),
                     "moved_pct": 100 * moved / len(scored),
                     "paused_pct": 100 * paused / len(scored),
                     "avg_delay": delay / len(scored), "n": len(scored),
                     "by_region": by_region, "by_origin": by_origin,
                     "transfer_pct": 100 * sent / total if total else 0.0}
    baseline = out["FIFO"]
    for m in out.values():
        m["saving_pct"] = (100 * (1 - m["emissions"] / baseline["emissions"])
                           if baseline["emissions"] else None)
        for origin, ref in zip(m["by_origin"], baseline["by_origin"]):
            origin["miss_pct"] = 100 * origin["misses"] / origin["n"] if origin["n"] else None
            origin["saving_pct"] = (100 * (1 - origin["emissions"] / ref["emissions"])
                                    if ref["emissions"] else None)
    return out
