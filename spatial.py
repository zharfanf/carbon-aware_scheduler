# spatial.py
"""
Shifting jobs between regions as well as in time.

Each region has its own data centre (`cores` cores) and its own jobs, which
arrive at local hours in that region. All regions share one UTC timeline.
Urgent jobs (slack <= urgent_slack, i.e. Web and IoT) always run in their
home region; flexible jobs may run anywhere, depending on the mode:

  home   time shifting only: the Hourly policy in each region on its own
  space  no waiting for cleaner hours: start now, in the region whose
         forecast is cleanest among those with a free core now; if none
         has one, wait at home as FIFO would
  both   any region and any start time: Hourly over all regions' cores

Every mode re-plans each hour like the Hourly policy (see
scheduler.hourly_carbon_min). A region takes in other regions' jobs only
while it keeps `guest_reserve` cores free for its own urgent jobs. FIFO in
each home region is the baseline.

This ignores the cost of moving a job (data transfer, latency), so the
savings are an upper estimate of what moving work between regions offers.
"""
from dataclasses import replace

from scheduler import fifo_schedule, make_timeline, _mark_busy
from simulator import hours_between, run_policy, setup

MODES = ("home", "space", "both")
GUEST_RESERVE = 6


def multi_setup(cfgs):
    """Setups for several zones on one shared timeline."""
    alone = [setup(c) for c in cfgs]
    t0 = min(s.t0 for s in alone)
    hours = max(hours_between(t0, s.t0) + s.hours for s in alone)
    return [setup(c, t0=t0, hours=hours) for c in cfgs]


def _plan_hour(t, waiting, setups, timelines, mode, urgent_slack, guest_reserve):
    """As scheduler._plan_hour, with a choice of region. Returns
    [(job, region)] to start at hour t."""
    on_time, late = [], []
    for j in waiting:
        (on_time if j["deadline"] - j["runtime"] >= t else late).append(j)
    on_time.sort(key=lambda j: (j["deadline"] - j["runtime"], j["arrival"], j["id"]))
    late.sort(key=lambda j: (j["deadline"], j["arrival"], j["id"]))

    end = max([j["deadline"] for j in on_time] + [t + j["runtime"] for j in late])
    end = min(end, len(timelines[0]))
    plans = [tl[t:end] for tl in timelines]
    cums = []
    for s in setups:
        cum = [0.0]
        for v in s.forecast.at(t)[t:end]:
            cum.append(cum[-1] + v)
        cums.append(cum)

    def free(r, s, runtime, keep=0):
        plan = plans[r]
        return s + runtime <= len(plan) and all(
            plan[h] > keep for h in range(s, s + runtime))

    def take(r, s, runtime):
        for h in range(s, s + runtime):
            plans[r][h] -= 1

    now, leftover = [], []
    for j in on_time:
        rt, latest = j["runtime"], j["deadline"] - j["runtime"] - t
        flexible = j["slack"] > urgent_slack and mode != "home"
        regions = range(len(setups)) if flexible else [j["region"]]
        best = None
        if mode == "space" and flexible:
            # Start now in the cleanest region with a core free now ...
            for r in regions:
                keep = guest_reserve if r != j["region"] else 0
                if free(r, 0, rt, keep):
                    key = (cums[r][rt] - cums[r][0], 0)
                    if best is None or key < best[0]:
                        best = (key, r, 0)
            # ... or wait at home for the first free core, as FIFO.
            if best is None:
                r = j["region"]
                s = next((s for s in range(latest + 1) if free(r, s, rt)), None)
                if s is not None:
                    best = (None, r, s)
        else:
            for r in regions:
                keep = guest_reserve if r != j["region"] else 0
                for s in range(latest + 1):
                    if not free(r, s, rt, keep):
                        continue
                    key = (cums[r][s + rt] - cums[r][s], s)
                    if best is None or key < best[0]:
                        best = (key, r, s)
        if best is None:
            leftover.append(j)
            continue
        _, r, s = best
        take(r, s, rt)
        if s == 0:
            now.append((j, r))

    for j in late + sorted(leftover, key=lambda j: (j["deadline"], j["id"])):
        if free(j["region"], 0, j["runtime"]):
            take(j["region"], 0, j["runtime"])
            now.append((j, j["region"]))
    return now


def hourly_multi(setups, cores, mode, urgent_slack=1, guest_reserve=GUEST_RESERVE):
    """Returns {job id: (region, start)} for all regions' jobs."""
    hours = setups[0].hours
    timelines = [make_timeline(hours, cores) for _ in setups]
    order = sorted((j for s in setups for j in s.jobs),
                   key=lambda j: (j["arrival"], j["id"]))
    starts, waiting = {}, []
    i, t = 0, 0
    while i < len(order) or waiting:
        if not waiting:
            t = max(t, order[i]["arrival"])
        while i < len(order) and order[i]["arrival"] <= t:
            waiting.append(order[i])
            i += 1
        if t >= hours:
            raise RuntimeError("timeline too short")
        for j, r in _plan_hour(t, waiting, setups, timelines, mode, urgent_slack,
                               guest_reserve):
            _mark_busy(timelines[r], t, j["runtime"])
            starts[j["id"]] = (r, t)
            waiting.remove(j)
        t += 1
    return starts


def run_spatial(cfgs, modes=MODES, guest_reserve=GUEST_RESERVE):
    """Run FIFO (home) and each mode over the regions in `cfgs` (one Config
    per zone, same days and cores). Returns {mode: metrics}, with savings
    against FIFO over all regions together."""
    setups = multi_setup(cfgs)
    for r, s in enumerate(setups):
        for j in s.jobs:
            j["region"] = r
            j["id"] = r * 10_000_000 + j["id"]
    cores, urgent = cfgs[0].cores, cfgs[0].urgent_slack

    def emissions(j, r, start):
        return j["power"] * sum(setups[r].actual[start:start + j["runtime"]])

    placed = {"FIFO": {}}
    for r, s in enumerate(setups):
        fifo = run_policy(fifo_schedule, s.jobs, s.forecast, cores, s.hours,
                          None, 30)
        placed["FIFO"].update({k: (r, v) for k, v in fifo.items()})
    for mode in modes:
        placed[mode] = hourly_multi(setups, cores, mode, urgent, guest_reserve)

    scored = [j for s in setups for j in s.jobs if j["scored"]]
    out = {}
    for name, starts in placed.items():
        total = misses = moved = delay = 0
        by_region = [0.0] * len(setups)
        for j in scored:
            r, start = starts[j["id"]]
            e = emissions(j, r, start)
            total += e
            by_region[r] += e
            misses += start + j["runtime"] > j["deadline"]
            moved += r != j["region"]
            delay += start - j["arrival"]
        out[name] = {"emissions": total, "miss_pct": 100 * misses / len(scored),
                     "moved_pct": 100 * moved / len(scored),
                     "avg_delay": delay / len(scored), "n": len(scored),
                     "by_region": by_region}
    for m in out.values():
        m["saving_pct"] = 100 * (1 - m["emissions"] / out["FIFO"]["emissions"])
    return out
