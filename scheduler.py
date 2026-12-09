# scheduler.py
"""
Carbon-aware scheduling policies.

All policies are timeline-aware: they accept a shared `timeline` list
(one int per hour) holding the number of FREE cores in that hour, and
they return (start_time, emissions, deadline_miss). Each job occupies one
core for every hour of its runtime. Build a fresh timeline with
`make_timeline(hours, cores)`.

Tracking only per-hour counts is enough: jobs are single-core and
non-preemptive intervals, so if no hour exceeds `cores`, the jobs can
always be assigned to fixed cores (interval-graph colouring).

`carbon_intensity` is the carbon curve the policy decides on. In the
simulator that is a forecast, so the emissions a policy returns are
forecast emissions; the simulator scores the chosen start times against
the actual carbon.

The carbon-aware policies take `keep_free`: the number of cores they must
leave free in every hour they use, so that urgent jobs arriving later still
find a core. If a job has no on-time window that respects it, the policy
falls back to using those cores rather than miss the deadline.

A policy that cannot find any feasible window returns
(None, None, True) to signal a deadline miss explicitly. The caller then
runs the job late with `late_schedule`, so every policy does the same work.
"""


def _valid_window(start, runtime, carbon_intensity):
    return 0 <= start and start + runtime <= len(carbon_intensity)


def calculate_emissions(job, start_time, carbon_intensity):
    """Sum gCO2 over [start_time, start_time + runtime). Hourly steps."""
    if not _valid_window(start_time, job["runtime"], carbon_intensity):
        raise ValueError(
            f"Window {start_time}..{start_time + job['runtime']} "
            f"outside carbon trace (len={len(carbon_intensity)})"
        )
    return job["power"] * sum(
        carbon_intensity[start_time:start_time + job["runtime"]]
    )


def make_timeline(hours, cores=1):
    if cores < 1:
        raise ValueError("cores must be >= 1")
    return [cores] * hours


def _window_free(timeline, start, runtime, keep_free=0):
    """True if every hour in [start, start + runtime) has a free core beyond
    the `keep_free` cores held back."""
    end = start + runtime
    return end <= len(timeline) and all(
        timeline[h] > keep_free for h in range(start, end))


def _mark_busy(timeline, start, runtime):
    for h in range(start, start + runtime):
        if timeline[h] <= 0:
            raise RuntimeError(f"hour {h} has no free core")
        timeline[h] -= 1


def _first_free_hour(timeline, arrival, keep_free=0):
    h = arrival
    while h < len(timeline) and timeline[h] <= keep_free:
        h += 1
    return h


def _feasible_starts(job, timeline, keep_free=0):
    """Yield all start times where the window is free and the deadline is met."""
    earliest = max(job["arrival"],
                   _first_free_hour(timeline, job["arrival"], keep_free))
    latest = job["deadline"] - job["runtime"]
    if latest < earliest:
        return
    for s in range(earliest, latest + 1):
        if _window_free(timeline, s, job["runtime"], keep_free):
            yield s


def _candidates(job, timeline, keep_free):
    """On-time start times that leave `keep_free` cores spare, or, if there
    are none, any on-time start times."""
    starts = list(_feasible_starts(job, timeline, keep_free))
    if not starts and keep_free:
        starts = list(_feasible_starts(job, timeline))
    return starts


def fifo_schedule(job, carbon_intensity, timeline):
    """Run as soon as a core is free for the whole runtime (baseline)."""
    start = next(_feasible_starts(job, timeline), None)
    if start is None:
        return None, None, True
    _mark_busy(timeline, start, job["runtime"])
    return start, calculate_emissions(job, start, carbon_intensity), False


def threshold_schedule(job, carbon_intensity, timeline, threshold=300,
                       keep_free=0):
    """Earliest feasible window with avg CI <= threshold; else cleanest window."""
    candidates = _candidates(job, timeline, keep_free)
    if not candidates:
        return None, None, True

    for s in candidates:
        avg = sum(carbon_intensity[s:s + job["runtime"]]) / job["runtime"]
        if avg <= threshold:
            _mark_busy(timeline, s, job["runtime"])
            return s, calculate_emissions(job, s, carbon_intensity), False

    # Fallback: cleanest feasible window (NOT latest start — that was the bug)
    best = min(candidates, key=lambda s: calculate_emissions(job, s, carbon_intensity))
    _mark_busy(timeline, best, job["runtime"])
    return best, calculate_emissions(job, best, carbon_intensity), False


def carbon_min_schedule(job, carbon_intensity, timeline, keep_free=0):
    """Cleanest feasible window; tie-break to earliest start (reduces contention)."""
    candidates = _candidates(job, timeline, keep_free)
    if not candidates:
        return None, None, True

    best = min(
        candidates,
        key=lambda s: (calculate_emissions(job, s, carbon_intensity), s),
    )
    _mark_busy(timeline, best, job["runtime"])
    return best, calculate_emissions(job, best, carbon_intensity), False


def late_schedule(job, carbon_intensity, timeline):
    """Run a job that missed its deadline in the first free window.

    Call this only after all on-time jobs are placed, so that late jobs use
    leftover capacity. Returns (start_time, emissions, True).
    """
    for start in range(job["arrival"], len(timeline) - job["runtime"] + 1):
        if _window_free(timeline, start, job["runtime"]):
            _mark_busy(timeline, start, job["runtime"])
            return start, calculate_emissions(job, start, carbon_intensity), True
    raise RuntimeError(f"no room for late job {job['id']}; extend the carbon trace")


# ------------------------------------------------------------ hour by hour

def _plan_hour(t, waiting, forecast, timeline, reserve, urgent_slack):
    """Plan every waiting job on the forecast issued at hour `t` and return
    the jobs planned to start at `t`.

    The plan is a scratch copy of the free cores from `t` on, so nothing is
    booked: next hour, the jobs still waiting are planned again. Jobs that
    can still meet their deadline are planned first, tightest latest start
    first, each in its cleanest window (as Carbon-Min, leaving `reserve`
    cores free unless the job is urgent or has no other window). Jobs that
    can no longer finish on time start now if a core is left over.
    """
    on_time, late = [], []
    for j in waiting:
        (on_time if j["deadline"] - j["runtime"] >= t else late).append(j)
    on_time.sort(key=lambda j: (j["deadline"] - j["runtime"], j["arrival"], j["id"]))
    late.sort(key=lambda j: (j["deadline"], j["arrival"], j["id"]))

    end = max([j["deadline"] for j in on_time] + [t + j["runtime"] for j in late])
    end = min(end, len(timeline))
    plan = timeline[t:end]
    carbon = forecast[t:end]
    cum = [0.0]
    for v in carbon:
        cum.append(cum[-1] + v)

    def free(s, runtime, keep):
        return s + runtime <= len(plan) and all(
            plan[h] > keep for h in range(s, s + runtime))

    def take(s, runtime):
        for h in range(s, s + runtime):
            plan[h] -= 1

    now, leftover = [], []
    for j in on_time:
        r, latest = j["runtime"], j["deadline"] - j["runtime"] - t
        keep = reserve if j["slack"] > urgent_slack else 0
        best = None
        for k in ((keep, 0) if keep else (0,)):
            for s in range(latest + 1):
                if free(s, r, k) and (best is None or cum[s + r] - cum[s] < best[0]):
                    best = (cum[s + r] - cum[s], s)
            if best:
                break
        if best is None:
            leftover.append(j)          # no on-time window left
            continue
        take(best[1], r)
        if best[1] == 0:
            now.append(j)

    for j in late + sorted(leftover, key=lambda j: (j["deadline"], j["id"])):
        if free(0, j["runtime"], 0):
            take(0, j["runtime"])
            now.append(j)
    return now


def hourly_carbon_min(jobs, forecast_at, cores, hours, reserve=0,
                      urgent_slack=1, drop_late=False):
    """Carbon-Min re-planned every hour. Returns {job id: start hour}.

    At each hour, all jobs that have arrived and not started are planned
    again on the forecast issued that hour (`forecast_at(t)`, list-like),
    and those planned for this hour start. Unlike the other policies, a
    job's start is not fixed when it arrives, so later forecasts and later
    arrivals can change it.

    A job that can no longer meet its deadline runs as soon as a core is
    free; with drop_late=True it is dropped instead (start None).
    """
    timeline = make_timeline(hours, cores)
    order = sorted(jobs, key=lambda j: (j["arrival"], j["id"]))
    starts, waiting = {}, []
    i, t = 0, 0
    while i < len(order) or waiting:
        if not waiting:
            t = max(t, order[i]["arrival"])      # skip idle hours
        while i < len(order) and order[i]["arrival"] <= t:
            waiting.append(order[i])
            i += 1
        if t >= hours:
            raise RuntimeError("timeline too short for the hourly scheduler")
        if drop_late:
            for j in [j for j in waiting if j["deadline"] - j["runtime"] < t]:
                starts[j["id"]] = None
                waiting.remove(j)
        if waiting:
            for j in _plan_hour(t, waiting, forecast_at(t), timeline,
                                reserve, urgent_slack):
                _mark_busy(timeline, t, j["runtime"])
                starts[j["id"]] = t
                waiting.remove(j)
        t += 1
    return starts
