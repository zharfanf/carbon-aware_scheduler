# optimal.py
"""
A lower bound on the emissions any scheduler could reach.

The bound knows the actual carbon intensity and every job in advance, and
solves the scheduling problem as a linear program (LP):

    choose x[j, s] >= 0, the share of job j that starts at hour s,
    with each job's shares summing to 1,
    and at most `cores` jobs running in any hour,
    minimising   emissions + LATE_PENALTY * hours late.

The penalty is large enough that the LP first minimises lateness and then
emissions, so it never trades a deadline for carbon. Because shares may be
fractional (a job split across start times), the LP can only do as well as
or better than any real schedule: its emissions are a lower bound, not a
schedule to run. In practice few jobs are split.

With pausable=True, jobs with slack > urgent_slack may also pause and
resume: for them the LP chooses y[j, h] in [0, 1], the share of hour h the
job runs in, summing to its runtime. That is the bound for the Pausable
policy (it leaves out the small cost of each resume).

Needs scipy (pip install scipy), which includes the HiGHS solver.
"""
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from scheduler import fifo_schedule, late_schedule, make_timeline
from simulator import Config, setup, simulate, summarize

LATE_HOURS = 12          # how late a job may start, past its latest start
                         # (or later, if FIFO starts it later)


def fifo_starts(jobs, carbon, cores, hours):
    """FIFO's start hour for each job, late jobs placed after the rest.
    FIFO always finds a schedule, so letting each job start as late as
    FIFO does keeps the LP feasible on a congested cluster (real traces)."""
    timeline = make_timeline(hours, cores)
    starts = {j["id"]: fifo_schedule(j, carbon, timeline)[0] for j in jobs}
    for j in jobs:
        if starts[j["id"]] is None:
            starts[j["id"]] = late_schedule(j, carbon, timeline)[0]
    return starts


def optimal_bound(jobs, carbon, cores, hours, late_hours=LATE_HOURS,
                  pausable=False, urgent_slack=1):
    """Solve the LP. Returns {job id: [(start, share), ...]}; with pausable,
    a pausable job's entries are (hour, share of that hour) instead, and its
    shares sum to its runtime."""
    late_penalty = 10 * max(carbon) * max(j["runtime"] for j in jobs)
    cum = np.concatenate([[0.0], np.cumsum(carbon)])
    fifo = fifo_starts(jobs, carbon, cores, hours)
    var_job, var_start, var_len, var_eq, cost = [], [], [], [], []
    for k, j in enumerate(jobs):
        latest = j["deadline"] - j["runtime"]
        if pausable and j["slack"] > urgent_slack:
            # One variable per hour; each runs for one hour, weight 1/runtime
            # in the job's "scheduled once" row.
            end = max(j["deadline"] + late_hours, fifo[j["id"]] + j["runtime"])
            for h in range(j["arrival"], min(end, hours)):
                var_job.append(k)
                var_start.append(h)
                var_len.append(1)
                var_eq.append(1 / j["runtime"])
                cost.append(j["power"] * carbon[h]
                            + late_penalty * max(0, h + 1 - j["deadline"]) / j["runtime"])
            continue
        last = min(max(latest + late_hours, fifo[j["id"]]), hours - j["runtime"])
        for s in range(j["arrival"], last + 1):
            var_job.append(k)
            var_start.append(s)
            var_len.append(j["runtime"])
            var_eq.append(1.0)
            cost.append(j["power"] * (cum[s + j["runtime"]] - cum[s])
                        + late_penalty * max(0, s - latest))
    var_job, var_start = np.array(var_job), np.array(var_start)
    n = len(var_job)
    runtime = np.array(var_len)
    cores_used = np.array([jobs[k].get("cores", 1) for k in var_job], dtype=float)
    upper = [(0, 1 if length == 1 and eq < 1 else None)
             for length, eq in zip(var_len, var_eq)]

    # Each job is scheduled exactly once (shares sum to 1).
    a_eq = coo_matrix((np.array(var_eq), (var_job, np.arange(n))),
                      shape=(len(jobs), n))
    # At most `cores` jobs run in each hour.
    # Variable (j, s) uses a core in hours s .. s + runtime - 1.
    # Built offset by offset from only the variables still running, so long
    # jobs (trace jobs run for days) do not need n x max-runtime arrays.
    idx = np.arange(n)
    parts = [(var_start[runtime > h] + h, idx[runtime > h], cores_used[runtime > h])
             for h in range(runtime.max())]
    rows, cols, data = (np.concatenate(p) for p in zip(*parts))
    a_ub = coo_matrix((data, (rows, cols)), shape=(hours, n))

    res = linprog(np.array(cost), A_ub=a_ub.tocsr(), b_ub=np.full(hours, cores),
                  A_eq=a_eq.tocsr(), b_eq=np.ones(len(jobs)),
                  bounds=upper, method="highs")
    if res.status != 0:
        raise RuntimeError(f"LP failed: {res.message}")
    plan = {}
    for k, s, share in zip(var_job, var_start, res.x):
        if share > 1e-9:
            plan.setdefault(jobs[k]["id"], []).append((int(s), float(share)))
    return plan


def bound_summary(cfg, pausable=False):
    """Run the bound and FIFO on the same jobs and carbon. Returns
    {saving_pct, miss_pct, split_pct}: the bound's emissions saved vs FIFO,
    its share of missed deadlines (fractional), and the share of scored jobs
    the LP split across start times (or, if pausable, ran with a pause)."""
    s = setup(cfg)
    plan = optimal_bound(s.jobs, s.actual, cfg.cores, s.hours,
                         pausable=pausable, urgent_slack=cfg.urgent_slack)
    emissions = misses = split = scored = delay = 0
    for j in s.jobs:
        if not j["scored"]:
            continue
        scored += 1
        parts = plan[j["id"]]
        if pausable and j["slack"] > cfg.urgent_slack:
            hours_used = sorted(h for h, _ in parts)
            split += hours_used[-1] - hours_used[0] + 1 > j["runtime"]
            emissions += sum(share * j["power"] * s.actual[h] for h, share in parts)
            misses += min(1.0, sum(share for h, share in parts if h >= j["deadline"]))
            delay += min(hours_used) - j["arrival"]
            continue
        split += len(parts) > 1
        for start, share in parts:
            emissions += share * j["power"] * sum(s.actual[start:start + j["runtime"]])
            misses += share * (start + j["runtime"] > j["deadline"])
            delay += share * (start - j["arrival"])
    fifo_rows, _ = simulate(Config(**{**cfg.__dict__, "policies": ()}))
    fifo = summarize(fifo_rows)["FIFO"]["emissions"]
    return {"emissions": emissions,
            "saving_pct": 100 * (1 - emissions / fifo),
            "miss_pct": 100 * misses / scored,
            "avg_delay": delay / scored,
            "split_pct": 100 * split / scored,
            "n": scored}
