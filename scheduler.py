# scheduler.py
"""
Carbon-aware scheduling policies.

All policies are timeline-aware: they accept a shared `timeline` list
(one int per hour) holding the number of FREE cores in that hour, and
they return (start_time, emissions, deadline_miss). Each job occupies
job["cores"] cores (1 if not given) for every hour of its runtime. Build a
fresh timeline with `make_timeline(hours, cores)`.

Tracking only per-hour counts is enough for single-core jobs: they are
intervals, so if no hour exceeds `cores`, the jobs can always be assigned
to fixed cores (interval-graph colouring). Jobs from cluster traces use
several cores; for them the cores are treated as one shared pool.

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


def width(job):
    """Cores a job uses (1 unless the job says otherwise)."""
    return job.get("cores", 1)


def _window_free(timeline, start, runtime, keep_free=0, cores=1):
    """True if every hour in [start, start + runtime) has `cores` free cores
    beyond the `keep_free` cores held back."""
    end = start + runtime
    return end <= len(timeline) and all(
        timeline[h] >= cores + keep_free for h in range(start, end))


def _mark_busy(timeline, start, runtime, cores=1):
    for h in range(start, start + runtime):
        if timeline[h] < cores:
            raise RuntimeError(f"hour {h} has no free core")
        timeline[h] -= cores


def _first_free_hour(timeline, arrival, keep_free=0, cores=1):
    h = arrival
    while h < len(timeline) and timeline[h] < cores + keep_free:
        h += 1
    return h


def _feasible_starts(job, timeline, keep_free=0):
    """Yield all start times where the window is free and the deadline is met."""
    w = width(job)
    earliest = max(job["arrival"],
                   _first_free_hour(timeline, job["arrival"], keep_free, w))
    latest = job["deadline"] - job["runtime"]
    if latest < earliest:
        return
    for s in range(earliest, latest + 1):
        if _window_free(timeline, s, job["runtime"], keep_free, w):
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
    _mark_busy(timeline, start, job["runtime"], width(job))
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
            _mark_busy(timeline, s, job["runtime"], width(job))
            return s, calculate_emissions(job, s, carbon_intensity), False

    # Fallback: cleanest feasible window (NOT latest start — that was the bug)
    best = min(candidates, key=lambda s: calculate_emissions(job, s, carbon_intensity))
    _mark_busy(timeline, best, job["runtime"], width(job))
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
    _mark_busy(timeline, best, job["runtime"], width(job))
    return best, calculate_emissions(job, best, carbon_intensity), False


def late_schedule(job, carbon_intensity, timeline):
    """Run a job that missed its deadline in the first free window.

    Call this only after all on-time jobs are placed, so that late jobs use
    leftover capacity. Returns (start_time, emissions, True).
    """
    for start in range(job["arrival"], len(timeline) - job["runtime"] + 1):
        if _window_free(timeline, start, job["runtime"], 0, width(job)):
            _mark_busy(timeline, start, job["runtime"], width(job))
            return start, calculate_emissions(job, start, carbon_intensity), True
    raise RuntimeError(f"no room for late job {job['id']}; extend the carbon trace")


# ------------------------------------------------------------ hour by hour

def _plan_hour(t, waiting, forecast, timeline, reserve, urgent_slack, min_gain=0.0):
    """Plan every waiting job on the forecast issued at hour `t` and return
    the jobs planned to start at `t`.

    The plan is a scratch copy of the free cores from `t` on, so nothing is
    booked: next hour, the jobs still waiting are planned again. Jobs that
    can still meet their deadline are planned first, tightest latest start
    first, each in its cleanest window (as Carbon-Min, leaving `reserve`
    cores free unless the job is urgent or has no other window). Jobs that
    can no longer finish on time start now if a core is left over.

    With min_gain > 0, a job that could start now waits only if its best
    later window is forecast to be at least that fraction cleaner (the
    start-now rule): small forecast gains are not worth the delay, and are
    often within the forecast's error.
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

    def free(s, runtime, keep, w=1):
        return s + runtime <= len(plan) and all(
            plan[h] >= w + keep for h in range(s, s + runtime))

    def take(s, runtime, w=1):
        for h in range(s, s + runtime):
            plan[h] -= w

    now, leftover = [], []
    for j in on_time:
        r, latest, w = j["runtime"], j["deadline"] - j["runtime"] - t, width(j)
        keep = reserve if j["slack"] > urgent_slack else 0
        best = None
        for k in ((keep, 0) if keep else (0,)):
            for s in range(latest + 1):
                if free(s, r, k, w) and (best is None or cum[s + r] - cum[s] < best[0]):
                    best = (cum[s + r] - cum[s], s)
            if best:
                break
        if best is None:
            leftover.append(j)          # no on-time window left
            continue
        if min_gain and best[1] > 0 and free(0, r, k, w) \
                and best[0] > (1 - min_gain) * cum[r]:
            best = (cum[r], 0)          # later is not clearly cleaner
        take(best[1], r, w)
        if best[1] == 0:
            now.append(j)

    for j in late + sorted(leftover, key=lambda j: (j["deadline"], j["id"])):
        if free(0, j["runtime"], 0, width(j)):
            take(0, j["runtime"], width(j))
            now.append(j)
    return now


def hourly_carbon_min(jobs, forecast_at, cores, hours, reserve=0,
                      urgent_slack=1, drop_late=False, min_gain=0.0):
    """Carbon-Min re-planned every hour. Returns {job id: start hour}.

    At each hour, all jobs that have arrived and not started are planned
    again on the forecast issued that hour (`forecast_at(t)`, list-like),
    and those planned for this hour start. Unlike the other policies, a
    job's start is not fixed when it arrives, so later forecasts and later
    arrivals can change it.

    A job that can no longer meet its deadline runs as soon as a core is
    free; with drop_late=True it is dropped instead (start None). See
    _plan_hour for min_gain.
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
                                reserve, urgent_slack, min_gain):
                _mark_busy(timeline, t, j["runtime"], width(j))
                starts[j["id"]] = t
                waiting.remove(j)
        t += 1
    return starts


# ---------------------------------------------------------- pause and resume

PAUSE_OVERHEAD = 0.1    # extra hours of energy to save and reload a job's state


def _pausable_hours(free_hours, carbon, remaining, overhead, running=False,
                    min_gain=0.0):
    """The cheapest hours to run `remaining` hours of a pausable job, from
    the plan hours in `free_hours` (sorted), on `carbon`. Each resume after a
    pause costs `overhead` hours of energy, so the job pauses only where that
    pays; `running` says the job ran in the hour before hour 0, so not going
    on at hour 0 is a pause too. With min_gain > 0, the job runs straight
    through from hour 0 unless the best plan is at least that fraction
    cleaner. Returns a sorted list of hours, or None if too few are free."""
    if len(free_hours) < remaining:
        return None
    cleanest = sorted(sorted(free_hours, key=lambda h: (carbon[h], h))[:remaining])

    def cost(hs):
        resumes = [b for a, b in zip([-1 if running else None] + hs, hs)
                   if a is not None and b != a + 1]
        return sum(carbon[h] for h in hs) + overhead * sum(carbon[h] for h in resumes)

    best = cleanest
    free = set(free_hours)
    for s in free_hours:                    # the cleanest unbroken window
        window = list(range(s, s + remaining))
        if all(h in free for h in window) and cost(window) <= cost(best):
            best = window
    now = list(range(remaining))
    if min_gain and best != now and all(h in free for h in now) \
            and cost(best) > (1 - min_gain) * cost(now):
        best = now
    return best


def _plan_hour_pausable(t, waiting, forecast, timeline, urgent_slack, overhead,
                        remaining, running=(), min_gain=0.0):
    """As _plan_hour, but jobs with slack > urgent_slack may pause: they take
    their cleanest free hours before the deadline, not one unbroken window.
    `running` holds the ids of jobs that ran in hour t - 1. Returns the jobs
    to run at hour `t`."""
    def latest(j):
        return j["deadline"] - remaining[j["id"]]

    on_time = sorted((j for j in waiting if latest(j) >= t),
                     key=lambda j: (latest(j), j["arrival"], j["id"]))
    late = sorted((j for j in waiting if latest(j) < t),
                  key=lambda j: (j["deadline"], j["arrival"], j["id"]))

    end = max([j["deadline"] for j in on_time]
              + [t + remaining[j["id"]] for j in late])
    end = min(end, len(timeline))
    plan = timeline[t:end]
    carbon = forecast[t:end]

    now, leftover = [], []
    for j in on_time:
        left, w = remaining[j["id"]], width(j)
        horizon = j["deadline"] - t
        if j["slack"] > urgent_slack:
            hs = _pausable_hours([h for h in range(horizon) if plan[h] >= w],
                                 carbon, left, overhead, j["id"] in running,
                                 min_gain)
        else:
            cum = [0.0]
            for v in carbon[:horizon]:
                cum.append(cum[-1] + v)
            starts = [s for s in range(horizon - left + 1)
                      if all(plan[h] >= w for h in range(s, s + left))]
            s = min(starts, key=lambda s: (cum[s + left] - cum[s], s), default=None)
            if min_gain and s and starts[0] == 0 \
                    and cum[s + left] - cum[s] > (1 - min_gain) * cum[left]:
                s = 0                       # later is not clearly cleaner
            hs = None if s is None else list(range(s, s + left))
        if hs is None:
            leftover.append(j)
            continue
        for h in hs:
            plan[h] -= w
        if hs[0] == 0:
            now.append(j)

    for j in late + sorted(leftover, key=lambda j: (j["deadline"], j["id"])):
        need, w = (1 if j["slack"] > urgent_slack else remaining[j["id"]]), width(j)
        if need <= len(plan) and all(plan[h] >= w for h in range(need)):
            for h in range(need):
                plan[h] -= w
            now.append(j)
    return now


def hourly_pausable(jobs, forecast_at, cores, hours, urgent_slack=1,
                    overhead=PAUSE_OVERHEAD, drop_late=False, min_gain=0.0):
    """The Hourly policy, with pause and resume. Returns {job id: [hours the
    job ran]}.

    Flexible jobs (slack > urgent_slack) can be paused at the end of any
    hour and resumed later, as batch jobs that checkpoint can be. Each hour
    they are planned again in their cleanest free hours before the deadline,
    and run one hour at a time. Urgent jobs run without a break, as in
    hourly_carbon_min. A late pausable job runs whenever a core is free.
    With drop_late=True, a job that can no longer meet its deadline and has
    not started is dropped instead (None); one already started finishes.
    min_gain is the start-now rule (see _plan_hour).
    """
    timeline = make_timeline(hours, cores)
    order = sorted(jobs, key=lambda j: (j["arrival"], j["id"]))
    ran = {j["id"]: [] for j in jobs}
    remaining = {j["id"]: j["runtime"] for j in jobs}
    waiting, running = [], set()
    i, t = 0, 0
    while i < len(order) or waiting:
        if not waiting:
            t = max(t, order[i]["arrival"])
        while i < len(order) and order[i]["arrival"] <= t:
            waiting.append(order[i])
            i += 1
        if t >= hours:
            raise RuntimeError("timeline too short for the hourly scheduler")
        if drop_late:
            for j in [j for j in waiting if not ran[j["id"]]
                      and j["deadline"] - j["runtime"] < t]:
                ran[j["id"]] = None
                waiting.remove(j)
        now = _plan_hour_pausable(t, waiting, forecast_at(t), timeline,
                                  urgent_slack, overhead, remaining,
                                  running, min_gain) if waiting else []
        running = {j["id"] for j in now}
        for j in now:
            run = 1 if j["slack"] > urgent_slack else remaining[j["id"]]
            _mark_busy(timeline, t, run, width(j))
            ran[j["id"]] += list(range(t, t + run))
            remaining[j["id"]] -= run
            if not remaining[j["id"]]:
                waiting.remove(j)
        t += 1
    return ran


def pausable_emissions(job, hours_run, carbon, overhead=PAUSE_OVERHEAD):
    """gCO2 of a job that ran in `hours_run`, with `overhead` hours of extra
    energy at each resume."""
    resumes = [b for a, b in zip(hours_run, hours_run[1:]) if b != a + 1]
    return job["power"] * (sum(carbon[h] for h in hours_run)
                           + overhead * sum(carbon[h] for h in resumes))
