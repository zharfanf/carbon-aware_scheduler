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

Needs scipy (pip install scipy), which includes the HiGHS solver.
"""
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from simulator import Config, setup, simulate, summarize

LATE_HOURS = 12          # how late a job may start, past its latest start


def optimal_bound(jobs, carbon, cores, hours, late_hours=LATE_HOURS):
    """Solve the LP. Returns {job id: [(start, share), ...]}."""
    late_penalty = 10 * max(carbon) * max(j["runtime"] for j in jobs)
    cum = np.concatenate([[0.0], np.cumsum(carbon)])
    var_job, var_start, cost = [], [], []
    for k, j in enumerate(jobs):
        latest = j["deadline"] - j["runtime"]
        last = min(latest + late_hours, hours - j["runtime"])
        for s in range(j["arrival"], last + 1):
            var_job.append(k)
            var_start.append(s)
            cost.append(j["power"] * (cum[s + j["runtime"]] - cum[s])
                        + late_penalty * max(0, s - latest))
    var_job, var_start = np.array(var_job), np.array(var_start)
    n = len(var_job)
    runtime = np.array([jobs[k]["runtime"] for k in var_job])

    # Each job is scheduled exactly once (shares sum to 1).
    a_eq = coo_matrix((np.ones(n), (var_job, np.arange(n))), shape=(len(jobs), n))
    # At most `cores` jobs run in each hour.
    # Variable (j, s) uses a core in hours s .. s + runtime - 1.
    offsets = range(runtime.max())
    rows = np.concatenate([var_start + h for h in offsets])
    cols = np.concatenate([np.arange(n) for _ in offsets])
    keep = np.concatenate([runtime > h for h in offsets])
    a_ub = coo_matrix((np.ones(keep.sum()), (rows[keep], cols[keep])), shape=(hours, n))

    res = linprog(np.array(cost), A_ub=a_ub.tocsr(), b_ub=np.full(hours, cores),
                  A_eq=a_eq.tocsr(), b_eq=np.ones(len(jobs)),
                  bounds=(0, None), method="highs")
    if res.status != 0:
        raise RuntimeError(f"LP failed: {res.message}")
    plan = {}
    for k, s, share in zip(var_job, var_start, res.x):
        if share > 1e-9:
            plan.setdefault(jobs[k]["id"], []).append((int(s), float(share)))
    return plan


def bound_summary(cfg):
    """Run the bound and FIFO on the same jobs and carbon. Returns
    {saving_pct, miss_pct, split_pct}: the bound's emissions saved vs FIFO,
    its share of missed deadlines (fractional), and the share of scored jobs
    the LP split across start times."""
    s = setup(cfg)
    plan = optimal_bound(s.jobs, s.actual, cfg.cores, s.hours)
    emissions = misses = split = scored = delay = 0
    for j in s.jobs:
        if not j["scored"]:
            continue
        scored += 1
        parts = plan[j["id"]]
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
