# evaluate.py
"""
Evaluation for the report: runs the simulator over several zones, seeds and
settings, then writes summary tables and figures.

    python evaluate.py                      # everything, full year, 5 seeds
    python evaluate.py --quick              # 4 weeks, 2 seeds: a fast check
    python evaluate.py --only pitfalls reserve
    python evaluate.py --plot-only          # redraw figures from saved CSVs

Experiments (each varies one thing from BASE, in every zone):
  pitfalls  naive evaluation fixed one step at a time
  reserve   cores kept free for urgent jobs: savings against missed deadlines
  slack     the same slack for every job, from 0 h to a week
  forecast  perfect, noisy, profile and persistence forecasts
  load      jobs per day, i.e. how busy the cores are (Carbon-Min and Hourly)
  improve   the profile and learned forecasts, hour-by-hour scheduling, and
            pause and resume (Pausable), alone and together
  accuracy  forecast error by hours ahead (no simulation); also, from
            March 1, the weather forecast with day-ahead runs against the
            latest run (weather_check.csv)
  history   how many past days the profile forecast averages (1 to 14):
            forecast error, and the Hourly policy's savings
  bound     the best possible schedule, from a linear program that knows the
            future (optimal.py); slow, so it runs on at most 3 processes
  spatial   moving jobs between regions as well as in time (spatial.py),
            with realistic transfer costs
  movecost  moving jobs in Europe with free, realistic and heavy transfer costs
  spatial_improve  moving jobs in Europe with the profile, learned and perfect
            forecasts, with and without pause and resume
  spatial_history  moving jobs in Europe, profile forecast averaging 1 to 14 days
  startnow  the start-now rule: Hourly and Pausable (learned forecast) wait
            only for a window forecast to be 2-20% cleaner than now
  weather   the learned forecast with and without weather forecasts (wind,
            sun, temperature; fetch_weather.py), Hourly and Pausable, from
            March 1 (when day-ahead weather runs are archived) to Dec 29
  trace     real jobs (HPC2N log by default, or --trace pik; Parallel
            Workloads Archive; see traces.py):
            the policies and forecasts of `improve`, and slack = real wait
  trace_bound    the best possible schedule for the real jobs
  trace_spatial  moving the real jobs between Germany, France and Great Britain
            The trace experiments split the year into 4 quarters, each
            replaying a different part of the log, in place of seeds.
  timeline  figure only: one sample day of each policy's schedule
  stats     paired significance tests between configurations, from the saved
            *_runs.csv files (significance.py; writes stats_tests.csv)
  summary   figures only, from the saved CSVs: the whole story per zone
            (fig_headline), 2023 vs 2024 (fig_holdout), and savings against
            missed deadlines for every configuration (fig_tradeoff)

Use --year 2023 to repeat the evaluation on another year (data/*_2023_*.csv,
written to results/eval_2023 by default): the profile forecast's settings
were chosen on 2024, so 2023 checks that the gains are not tuned to it.

Every setting runs with each seed; the tables give the mean and standard
deviation over seeds. Savings are against FIFO on the same jobs, so each
seed is a paired comparison.

Output in --out (default results/eval):
  <experiment>_runs.csv     one row per zone, setting, seed and policy
  <experiment>_summary.csv  mean and standard deviation over seeds
  fig_*.png                 figures (also fig_daily_profile.png, from data)
"""
import argparse
import csv
import os
import sys
import textwrap
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from statistics import mean, stdev
from zoneinfo import ZoneInfo

from generate_jobs import DEFAULT_MIX, WORKLOAD_TYPES
from simulator import (Config, Forecast, read_carbon_csv, simulate, summarize,
                       weather_file, weather_series)

ZONES = {
    "DE": ("Germany", "data/em_DE_{year}_hourly.csv"),
    "FR": ("France", "data/em_FR_{year}_hourly.csv"),
    "GB": ("Great Britain", "data/uk_{year}_hourly.csv"),
    "CA": ("California", "data/em_US-CAL-CISO_{year}_hourly.csv"),
    # Only in the spatial experiments: a hydro grid and a coal grid.
    "NO": ("Norway", "data/em_NO-NO1_{year}_hourly.csv"),
    "PL": ("Poland", "data/em_PL_{year}_hourly.csv"),
}
DEFAULT_ZONES = ("DE", "FR", "GB", "CA")    # zones of the one-region experiments
ZONE_TZ = {"DE": "Europe/Berlin", "FR": "Europe/Paris", "GB": "Europe/London",
           "CA": "America/Los_Angeles", "NO": "Europe/Oslo", "PL": "Europe/Warsaw"}
# Groups of regions that share work in the spatial experiments.
REGION_SETS = {
    "Europe": ("DE", "FR", "GB"),
    "All four": ("DE", "FR", "GB", "CA"),
    "Europe + NO, PL": ("DE", "FR", "GB", "NO", "PL"),
    "Poland + Norway": ("PL", "NO"),
}
SPATIAL_EXPS = ("spatial", "movecost", "spatial_improve", "spatial_history",
                "trace_spatial", "movable", "spatial_extra")
BOUND_EXPS = ("bound", "trace_bound")
# Real jobs from the Parallel Workloads Archive (see README, "Real job
# traces"): name -> (file, cores, label, days skipped at the start of the
# log). Cores are 1.5x the machine's, since run times are rounded up to
# whole hours; both logs then keep about a third of the cores busy. The PIK
# log starts on Sep 1, 2009: before that the machine was still ramping up
# (816 jobs in May 2009, against 15,000-30,000 a month later on).
# Choose with --trace.
TRACE_EXPS = ("trace", "trace_bound", "trace_spatial", "trace_stretch", "trace_extra")
MOVABLE = (0, 25, 50, 75, 100)              # % of flexible jobs allowed to move
STRETCHES = (1.5, 3, 4)                     # trace deadlines (2 is in `trace`)
TRACES = {
    "hpc2n": ("data/traces/HPC2N-2002-2.2-cln.swf.gz", 360, "HPC2N", 0),     # 240 procs
    "pik": ("data/traces/PIK-IPLEX-2009-1.swf.gz", 3840, "PIK-IPLEX", 145),  # 2560 cores
}
TRACE_FILE, TRACE_CORES, TRACE_NAME, TRACE_SKIP = TRACES["hpc2n"]
TRACE_QUARTERS = 4       # the year in 4 parts, each a different part of the log
TRACE_REGION_OFFSET = 7  # days between the parts of the log each region replays
BOUND_WORKERS = 3                           # each LP needs a few GB of memory
MOVECOST_SET = "Europe"                     # regions in the movecost experiment
HISTORY_DAYS = (1, 2, 3, 5, 7, 14)          # profile lengths in the history experiment
MIN_GAINS = (0, 2, 5, 10, 20)               # start-now rule, % cleaner to wait for
WEATHER_FROM = (3, 1)                       # day-ahead weather runs archived from Mar 1
WEATHER_WARMUP = 14                         # so the learned models have 2 weeks


def zone_file(zone, year):
    return ZONES[zone][1].format(year=year)


def year_range(year):
    """Jan 2 .. Dec 29: inside the year's data in every time zone."""
    first = date(year, 1, 2)
    return first, (date(year, 12, 29) - first).days + 1


# 2024-01-02 .. 2024-12-29 stays inside the 2024 data in every time zone.
# The base is the design before the improvements: decisions on arrival,
# yesterday's carbon as the forecast, 6 cores reserved for urgent jobs.
BASE = Config(num_jobs=100, day=date(2024, 1, 2), days=363, warmup=1,
              slack="realistic", cores=16, reserve=6, forecast="persistence",
              policies=("Threshold", "Carbon-Min"))
QUICK_DAYS = 28
SEEDS = 5
ACCURACY_LEADS = 48                         # hours ahead for the accuracy table

# Mean core-hours per job, for turning jobs per day into utilisation.
MEAN_RUNTIME = sum(share * mean(WORKLOAD_TYPES[t]["runtime"])
                   for t, share in DEFAULT_MIX.items())


def utilisation(num_jobs, cores):
    return 100 * num_jobs * MEAN_RUNTIME / (cores * 24)


# Each setting: (label, x value for plots, series, Config changes from BASE).
# In bar charts, a series naming a policy picks that policy's results;
# otherwise Carbon-Min is shown.
def weather_window(base):
    """(first day, days) of the weather experiment: from WEATHER_FROM, or
    the base days if they end before it (as with --quick)."""
    first = date(base.day.year, *WEATHER_FROM)
    skip = (first - base.day).days
    if skip <= 0 or base.days - skip < 7:
        return base.day, base.days
    return first, base.days - skip


def experiments(base):
    slack_days = max(1, base.days - 7)   # leave room for a week of slack
    w_day, w_days = weather_window(base)
    w = dict(day=w_day, days=w_days, warmup=WEATHER_WARMUP)
    return {
        "pitfalls": [
            ("Naive", 0, "", dict(tz="UTC", forecast="perfect",
                                  midnight_cutoff=True, misses="drop")),
            ("+ late jobs counted", 1, "", dict(tz="UTC", forecast="perfect",
                                                 midnight_cutoff=True)),
            ("+ local time", 2, "", dict(forecast="perfect", midnight_cutoff=True)),
            ("+ no midnight cutoff", 3, "", dict(forecast="perfect")),
            ("+ realistic forecast", 4, "", dict()),
        ],
        "reserve": [(f"{r} reserved", r, "", dict(reserve=r))
                    for r in (0, 2, 4, 6, 8, 10)],
        "slack": [(f"{h} h {fc}", h, fc,
                   dict(slack=h, forecast=fc, cores=1000, reserve=0, days=slack_days))
                  for fc in ("perfect", "persistence")
                  for h in (0, 1, 2, 4, 8, 12, 24, 48, 96, 168)],
        "forecast": [
            ("Perfect", 0, "", dict(forecast="perfect")),
            ("Noisy 10%", 1, "", dict(forecast="noisy", forecast_error=0.1)),
            ("Noisy 20%", 2, "", dict(forecast="noisy", forecast_error=0.2)),
            ("Noisy 30%", 3, "", dict(forecast="noisy", forecast_error=0.3)),
            ("Profile", 4, "", dict(forecast="profile")),
            ("Learned", 5, "", dict(forecast="learned")),
            ("Persistence", 6, "", dict(forecast="persistence")),
        ],
        "load": [(f"{n} jobs/day", n, "",
                  dict(num_jobs=n, policies=("Carbon-Min", "Hourly")))
                 for n in (50, 75, 100, 125, 150, 175)],
        "improve": [
            ("Carbon-Min, yesterday", 0, "Carbon-Min", dict(policies=("Carbon-Min",))),
            ("Carbon-Min, profile", 1, "Carbon-Min",
             dict(forecast="profile", policies=("Carbon-Min",))),
            ("Hourly, yesterday", 2, "Hourly", dict(policies=("Hourly",))),
            ("Hourly, profile", 3, "Hourly",
             dict(forecast="profile", policies=("Hourly",))),
            ("Hourly, learned", 4, "Hourly",
             dict(forecast="learned", policies=("Hourly",))),
            ("Pausable, profile", 5, "Pausable",
             dict(forecast="profile", policies=("Pausable",))),
            ("Pausable, learned", 6, "Pausable",
             dict(forecast="learned", policies=("Pausable",))),
            ("Hourly, perfect", 7, "Hourly",
             dict(forecast="perfect", policies=("Hourly",))),
            ("Pausable, perfect", 8, "Pausable",
             dict(forecast="perfect", policies=("Pausable",))),
        ],
        # The bound knows the future; it is shown with the improvements.
        # "pausing" in the label lets flexible jobs pause, as Pausable does.
        "bound": [("Best possible", 9, "Optimal", dict(policies=())),
                  ("Best possible, pausing", 10, "Optimal", dict(policies=()))],
        # zone is a region set here; the profile forecast throughout.
        "spatial": [(name, i, "", dict(forecast="profile"))
                    for i, name in enumerate(REGION_SETS)],
        "history": [(f"{d} days", d, "Hourly",
                     dict(forecast="profile", profile_days=d, policies=("Hourly",)))
                    for d in HISTORY_DAYS],
        # zone is MOVECOST_SET; series names the transfer-cost scenario.
        "movecost": [(name, i, name, dict(forecast="profile"))
                     for i, name in enumerate(("free", "realistic", "heavy"))],
        # zone is MOVECOST_SET; "pausing" in the label lets flexible jobs pause.
        "spatial_improve": [
            (f"{fc}{', pausing' if p else ''}", i, "", dict(forecast=fc))
            for i, (fc, p) in enumerate((("profile", False), ("learned", False),
                                         ("learned", True), ("perfect", False),
                                         ("perfect", True)))],
        "spatial_history": [(f"{d} days", d, "",
                             dict(forecast="profile", profile_days=d))
                            for d in HISTORY_DAYS],
        # zone is MOVECOST_SET: only some jobs may change region.
        "movable": [(f"{m}% movable", m, "", dict(forecast="profile", movable=m / 100))
                    for m in MOVABLE],
        # zone is MOVECOST_SET: the start-now rule and the weather forecast
        # when jobs can move ("pausing" in the label lets them pause).
        "spatial_extra": [
            ("learned, 5%", 0, "", dict(forecast="learned", min_gain=0.05)),
            ("learned, pausing, 5%", 1, "", dict(forecast="learned", min_gain=0.05)),
            ("learned, from Mar", 2, "", dict(forecast="learned", **w)),
            ("weather, from Mar", 3, "", dict(forecast="weather", **w)),
        ],
        # Real jobs with other deadlines: deadline = arrival + x * runtime.
        "trace_stretch": [(f"Pausable, learned, {x:g}x", x, "Pausable",
                           dict(forecast="learned", trace_stretch=x, policies=("Pausable",)))
                          for x in STRETCHES],
        # Real jobs with the start-now rule and the weather forecast. The
        # first quarter's weather runs are not archived (latest run used).
        "trace_extra": [
            ("Pausable, learned, 5%", 0, "Pausable",
             dict(forecast="learned", min_gain=0.05, policies=("Pausable",))),
            ("Pausable, weather", 1, "Pausable",
             dict(forecast="weather", policies=("Pausable",))),
        ],
        # Real jobs; see make_tasks for how the year is split.
        "trace": [
            ("Carbon-Min, yesterday", 0, "Carbon-Min", dict(policies=("Carbon-Min",))),
            ("Hourly, profile", 1, "Hourly",
             dict(forecast="profile", policies=("Hourly",))),
            ("Hourly, learned", 2, "Hourly",
             dict(forecast="learned", policies=("Hourly",))),
            ("Pausable, learned", 3, "Pausable",
             dict(forecast="learned", policies=("Pausable",))),
            ("Hourly, perfect", 4, "Hourly",
             dict(forecast="perfect", policies=("Hourly",))),
            ("Pausable, perfect", 5, "Pausable",
             dict(forecast="perfect", policies=("Pausable",))),
            ("Pausable, learned, slack = real wait", 6, "Pausable",
             dict(forecast="learned", trace_slack="wait", policies=("Pausable",))),
        ],
        "trace_bound": [("Best possible", 7, "Optimal", dict(policies=())),
                        ("Best possible, pausing", 8, "Optimal", dict(policies=()))],
        "trace_spatial": [(label, i, "", dict(forecast="learned"))
                          for i, label in enumerate(("learned", "learned, pausing"))],
        # series names the policy; x is the minimum gain in %.
        "startnow": [(f"{policy}, {g}%", g, policy,
                      dict(forecast="learned", min_gain=g / 100, policies=(policy,)))
                     for policy in ("Hourly", "Pausable") for g in MIN_GAINS],
        "weather": [
            ("Hourly, learned", 0, "Hourly", dict(forecast="learned", policies=("Hourly",), **w)),
            ("Hourly, weather", 1, "Hourly", dict(forecast="weather", policies=("Hourly",), **w)),
            ("Pausable, learned", 2, "Pausable",
             dict(forecast="learned", policies=("Pausable",), **w)),
            ("Pausable, weather", 3, "Pausable",
             dict(forecast="weather", policies=("Pausable",), **w)),
            ("Hourly, perfect", 4, "Hourly", dict(forecast="perfect", policies=("Hourly",), **w)),
            ("Pausable, perfect", 5, "Pausable",
             dict(forecast="perfect", policies=("Pausable",), **w)),
        ],
    }


DESCRIPTIONS = {
    "pitfalls": "naive evaluation, fixed one step at a time",
    "reserve": "cores kept free for urgent jobs",
    "slack": "same slack for every job (1000 cores, no reserve)",
    "forecast": "forecast the policies decide on",
    "load": f"jobs per day on {BASE.cores} cores",
    "improve": "better forecast and hour-by-hour scheduling "
               "(Carbon-Min keeps 6 cores reserved; Hourly reserves none)",
    "bound": "best possible schedule (LP with the actual carbon and all jobs "
             "known in advance)",
    "spatial": "moving flexible jobs between regions (16 cores and 100 jobs/day "
               "each, profile forecast, realistic transfer costs); home = time "
               "only, space = region only, both = region and time",
    "history": "days of history the profile forecast averages (Hourly policy)",
    "spatial_improve": "moving jobs in Europe (realistic transfer costs) with "
                       "better forecasts and pause and resume; home = time "
                       "only, both = region and time",
    "spatial_history": "moving jobs in Europe: days the profile forecast averages",
    "trace": f"real jobs (trace log; mean over {TRACE_QUARTERS} quarters of "
             "the year)",
    "trace_bound": "best possible schedule for the real jobs",
    "trace_spatial": f"moving real jobs in {MOVECOST_SET} (realistic transfer "
                     "costs, learned forecast); home = time only, both = "
                     "region and time",
    "movecost": "moving jobs in Europe: free, realistic (1 h, 1x data) and "
                "heavy (3 h, 5x data) transfers",
    "startnow": "start-now rule: wait only for a window forecast to be at least "
                "x% cleaner (learned forecast, no reserve)",
    "weather": "learned forecast with and without weather forecasts "
               "(from March 1)",
    "movable": "moving jobs in Europe when only some flexible jobs may change "
               "region (profile forecast, realistic transfer costs)",
    "spatial_extra": "moving jobs in Europe with the start-now rule (5%) and "
                     "the weather forecast (from March 1)",
    "trace_stretch": "real jobs with deadlines at 1.5x, 3x and 4x their run time",
    "trace_extra": "real jobs with the start-now rule (5%) and the weather forecast",
}


# ------------------------------------------------------------------- running

def run_one(task):
    """Worker: one simulation; returns a row per policy."""
    exp, zone, label, x, series, seed, cfg = task
    if exp in BOUND_EXPS:
        from optimal import bound_summary
        metrics = {"Optimal": bound_summary(cfg, pausable="pausing" in label)}
    elif exp in SPATIAL_EXPS:
        from spatial import MODES, MOVE_COSTS, run_spatial
        # With a trace, each region replays a different part of the log.
        cfgs = [replace(cfg, carbon=zone_file(z, cfg.day.year),
                        trace_skip_days=cfg.trace_skip_days
                        + (TRACE_REGION_OFFSET * i if cfg.trace else 0))
                for i, z in enumerate(REGION_SETS[zone])]
        modes = MODES if exp in ("spatial", "movecost", "movable") else ("home", "both")
        metrics = run_spatial(cfgs, modes=modes,
                              cost=MOVE_COSTS[series or "realistic"],
                              pausable="pausing" in label)
    else:
        results, _ = simulate(cfg)
        metrics = summarize(results)
    rows = []
    for policy, s in metrics.items():
        if policy == "FIFO":
            continue
        rows.append({
            "experiment": exp, "zone": zone, "setting": label, "x": x,
            "series": series, "seed": seed, "policy": policy,
            "saving_pct": round(s["saving_pct"], 4),
            "miss_pct": round(s["miss_pct"], 4),
            "avg_delay_h": round(s["avg_delay"], 4),
            "emissions_g": round(s["emissions"], 2),
            "jobs": s["n"],
            "moved_pct": round(s.get("moved_pct", 0.0), 4),
            "transfer_pct": round(s.get("transfer_pct", 0.0), 4),
            "paused_pct": round(s.get("paused_pct", 0.0), 4),
        })
    return rows


def make_tasks(exp, settings, base, zones, seeds):
    tasks = []
    if exp in TRACE_EXPS:
        # The log is fixed, so seeds would repeat the same jobs. Instead the
        # days are split into TRACE_QUARTERS parts ("seed" q), part q
        # replaying the log from day q * part on.
        part = max(1, base.days // TRACE_QUARTERS)
        names = [MOVECOST_SET] if exp == "trace_spatial" else zones
        if exp == "trace_spatial" and not set(REGION_SETS[MOVECOST_SET]) <= set(zones):
            return tasks
        for zone in names:
            for label, x, series, changes in settings:
                for q in range(TRACE_QUARTERS):
                    cfg = replace(base, num_jobs=1, trace=TRACE_FILE, cores=TRACE_CORES,
                                  day=base.day + timedelta(days=part * q), days=part,
                                  trace_skip_days=TRACE_SKIP + part * q, seed=q,
                                  carbon=None if exp == "trace_spatial"
                                  else zone_file(zone, base.day.year), **changes)
                    tasks.append((exp, zone, label, x, series, q, cfg))
        return tasks
    if exp in SPATIAL_EXPS:
        # One task per region set; `zone` holds the set's name. A set runs
        # if its regions are among --zones, or are spatial-only zones.
        allowed = set(zones) | (set(ZONES) - set(DEFAULT_ZONES))
        for label, x, series, changes in settings:
            name = label if exp == "spatial" else MOVECOST_SET
            if not set(REGION_SETS[name]) <= allowed:
                continue
            for seed in range(seeds):
                cfg = replace(base, seed=seed, **changes)
                tasks.append((exp, name, label, x, series, seed, cfg))
        return tasks
    for zone in zones:
        for label, x, series, changes in settings:
            for seed in range(seeds):
                cfg = replace(base, carbon=zone_file(zone, base.day.year),
                              seed=seed, **changes)
                tasks.append((exp, zone, label, x, series, seed, cfg))
    return tasks


def summarise_runs(rows):
    groups = {}
    for r in rows:
        key = (r["experiment"], r["zone"], r["setting"], r["x"], r["series"], r["policy"])
        groups.setdefault(key, []).append(r)
    out = []
    for (exp, zone, label, x, series, policy), rs in groups.items():
        row = {"experiment": exp, "zone": zone, "setting": label, "x": x,
               "series": series, "policy": policy, "seeds": len(rs)}
        for m in ("saving_pct", "miss_pct", "avg_delay_h", "moved_pct",
                  "transfer_pct", "paused_pct"):
            if m not in rs[0]:
                continue
            vals = [float(r[m]) for r in rs]
            row[m] = round(mean(vals), 3)
            row[m + "_sd"] = round(stdev(vals), 3) if len(vals) > 1 else 0.0
        out.append(row)
    return out


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def read_csv(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("x", "saving_pct", "miss_pct", "avg_delay_h", "moved_pct",
                  "transfer_pct", "paused_pct", "saving_pct_sd", "miss_pct_sd",
                  "avg_delay_h_sd", "moved_pct_sd", "transfer_pct_sd",
                  "paused_pct_sd"):
            if k in r:
                r[k] = float(r[k])
    return rows


def print_table(exp, summary):
    print(f"\n{exp}: {DESCRIPTIONS[exp]}\n  (% saved vs FIFO +- sd over seeds, "
          f"% of deadlines missed)")
    zones = list(dict.fromkeys(r["zone"] for r in summary))
    keys = list(dict.fromkeys((r["setting"], r["series"], r["policy"]) for r in summary))
    print(f"  {'setting':24s} {'policy':11s}" + "".join(f"{z:>20s}" for z in zones))
    for label, series, policy in keys:
        cells = []
        for z in zones:
            got = pick(summary, zone=z, setting=label, series=series, policy=policy)
            r = got[0] if got else None
            cells.append(f"{r['saving_pct']:5.1f}+-{r['saving_pct_sd']:.1f} "
                         f"{r['miss_pct']:5.1f}%" if r else "-")
        print(f"  {label:24s} {policy:11s}" + "".join(f"{c:>20s}" for c in cells))


# ------------------------------------------------------------------ accuracy

# Forecasts in the accuracy table. "weather, latest run" uses the latest
# weather run for every hour ahead, as if the weather were known: it shows
# how much using it where day-ahead runs are missing flatters the forecast.
ACCURACY_METHODS = ("persistence", "profile", "learned", "weather")
WEATHER_LATEST = "weather, latest run"


def forecast_accuracy(zones, year, methods=ACCURACY_METHODS, profile_days=None,
                      since=None):
    """Mean absolute error of each forecast by hours ahead, over a year, as a
    percentage of the zone's mean carbon intensity. A forecast is issued at
    every hour from the 8th day on (so the profile has a week of history),
    or from the date `since`. Weather forecasts are left out of a zone with
    no weather file."""
    rows = []
    for zone in zones:
        path = zone_file(zone, year)
        by_hour = read_carbon_csv(path)
        hours = sorted(by_hour)
        actual = [by_hour[t] for t in hours]
        tz = ZoneInfo(ZONE_TZ[zone])
        weekend = [t.astimezone(tz).weekday() >= 5 for t in hours]
        level = mean(actual)
        wpath = weather_file(path)
        weather = weather_series(wpath, hours) if os.path.exists(wpath) else None
        first = 24 * 7
        if since:
            start = datetime(since.year, since.month, since.day, tzinfo=timezone.utc)
            first = max(first, next(i for i, t in enumerate(hours) if t >= start))
        for method in methods:
            if method in ("weather", WEATHER_LATEST) and weather is None:
                continue
            if method == WEATHER_LATEST:
                f = Forecast(actual, "weather", weekend=weekend, weather=weather,
                             lead_matched=False)
            else:
                f = Forecast(actual, method, weekend=weekend, profile_days=profile_days,
                             weather=weather)
            err = [0.0] * ACCURACY_LEADS
            issues = range(first, len(actual) - ACCURACY_LEADS)
            for t in issues:
                ahead = f.at(t)[t:t + ACCURACY_LEADS]
                for k in range(ACCURACY_LEADS):
                    err[k] += abs(ahead[k] - actual[t + k])
            for k in range(ACCURACY_LEADS):
                mae = err[k] / len(issues)
                rows.append({"zone": zone, "method": method, "hours_ahead": k + 1,
                             "mae_gco2": round(mae, 3),
                             "mae_pct": round(100 * mae / level, 3)})
    return rows


def history_accuracy(zones, year):
    """Profile-forecast error for each length of history in HISTORY_DAYS."""
    rows = []
    for d in HISTORY_DAYS:
        for r in forecast_accuracy(zones, year, ("profile",), profile_days=d):
            rows.append({"days": d, **r})
    return rows


def print_history(rows):
    print("\nhistory: profile forecast error (% of the zone's mean) by days averaged")
    leads = (1, 6, 24)
    zones = list(dict.fromkeys(r["zone"] for r in rows))
    print(f"  {'days':>4s}" + "".join(f"{f'{z} {h}h':>10s}" for z in zones for h in leads))
    for d in HISTORY_DAYS:
        got = {(r["zone"], r["hours_ahead"]): r["mae_pct"] for r in rows if r["days"] == d}
        print(f"  {d:4d}" + "".join(f"{got[z, h]:10.1f}" for z in zones for h in leads))


def print_accuracy(rows):
    print("\naccuracy: mean absolute forecast error, % of the zone's mean")
    leads = (1, 6, 12, 24, 48)
    print(f"  {'zone':6s} {'method':20s}" + "".join(f"{f'{h} h':>8s}" for h in leads))
    for zone in dict.fromkeys(r["zone"] for r in rows):
        for method in dict.fromkeys(r["method"] for r in rows):
            got = {r["hours_ahead"]: r["mae_pct"]
                   for r in pick(rows, zone=zone, method=method)}
            print(f"  {zone:6s} {method:20s}" + "".join(f"{got[h]:8.1f}" for h in leads))


# ------------------------------------------------------------------- figures
# Colours: validated categorical slots 1-4, in a fixed zone order, with
# distinct markers and direct labels so identity never rests on colour.

INK, MUTED, GRID = "#191919", "#666666", "#e5e5e5"
ZONE_STYLE = {
    "DE": ("#257de0", "o"),
    "FR": ("#f47230", "s"),
    "GB": ("#00b894", "^"),
    "CA": ("#f2a600", "D"),
}
BAR = "#257de0"


def setup_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID,
        "grid.linewidth": 0.8, "axes.axisbelow": True,
        "legend.frameon": False, "lines.linewidth": 2, "lines.markersize": 5,
    })
    return plt


def pick(summary, **match):
    return [r for r in summary if all(r[k] == v for k, v in match.items())]


def zone_lines(ax, summary, x_key, y_key, policy="Carbon-Min", label_end=True, **match):
    for zone, (colour, marker) in ZONE_STYLE.items():
        rows = sorted(pick(summary, zone=zone, policy=policy, **match),
                      key=lambda r: r[x_key])
        if not rows:
            continue
        xs = [r[x_key] for r in rows]
        ys = [r[y_key] for r in rows]
        err = [r[y_key + "_sd"] for r in rows]
        ax.errorbar(xs, ys, yerr=err, color=colour, marker=marker,
                    markeredgecolor="white", markeredgewidth=1, capsize=2,
                    elinewidth=1, label=ZONES[zone][0])
        if label_end:
            ax.annotate(ZONES[zone][0], (xs[-1], ys[-1]), xytext=(5, 0),
                        textcoords="offset points", va="center", fontsize=8,
                        color=INK)


def bars_per_zone(plt, summary, title, path):
    """Small multiples: CO2 saved (top row) and deadlines missed (bottom row)
    for each setting, one column per zone."""
    zones = [z for z in ZONE_STYLE if pick(summary, zone=z)]
    bars = len({(r["setting"], r["series"]) for r in summary})
    # Many bars: put the zones on two rows of panels, so it stays readable.
    per_row = len(zones) if bars * len(zones) <= 28 else (len(zones) + 1) // 2
    rows_of_zones = (len(zones) + per_row - 1) // per_row
    fig, grid = plt.subplots(2 * rows_of_zones, per_row,
                             figsize=(max(2.6, 0.7 * bars) * per_row, 4.6 * rows_of_zones),
                             sharey="row", sharex="col", squeeze=False,
                             gridspec_kw={"height_ratios": [3, 1.4] * rows_of_zones})
    axes = [[grid[2 * (i // per_row) + k][i % per_row] for i in range(len(zones))]
            for k in (0, 1)]
    for col, zone in enumerate(zones):
        rows = sorted((r for r in pick(summary, zone=zone)
                       if r["policy"] == (r["series"] or "Carbon-Min")),
                      key=lambda r: r["x"])
        xs = list(range(len(rows)))
        for ax, metric, colour in ((axes[0][col], "saving_pct", BAR),
                                   (axes[1][col], "miss_pct", MUTED)):
            ys = [r[metric] for r in rows]
            ax.bar(xs, ys, width=0.7, color=colour, edgecolor="white", linewidth=2,
                   yerr=[r[metric + "_sd"] for r in rows], capsize=2,
                   error_kw={"elinewidth": 1, "ecolor": INK})
            for x, y, r in zip(xs, ys, rows):
                ax.annotate(f"{y:.1f}", (x, max(y, 0) + r[metric + "_sd"]), xytext=(0, 2),
                            textcoords="offset points", ha="center", fontsize=7)
            ax.axhline(0, color=MUTED, linewidth=0.8)
            ax.margins(y=0.2)
        axes[0][col].set_title(ZONES[zone][0])
        # Wrap at word breaks only, so "Noisy 10%" stacks and long words stay whole.
        axes[1][col].set_xticks(xs, [textwrap.fill(r["setting"], 6, break_long_words=False)
                                     for r in rows], fontsize=7)
    for k in range(rows_of_zones):
        grid[2 * k][0].set_ylabel("CO₂ saved vs FIFO (%)")
        grid[2 * k + 1][0].set_ylabel("missed\ndeadlines (%)")
    for i in range(len(zones), rows_of_zones * per_row):     # unused panels
        grid[2 * (i // per_row)][i % per_row].set_visible(False)
        grid[2 * (i // per_row) + 1][i % per_row].set_visible(False)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


MODE_LABELS = {"home": "time only\n(Hourly at home)",
               "space": "region only\n(start now)",
               "both": "region\nand time"}


def fig_spatial(plt, summary, path):
    """CO2 saved and deadlines missed for each mode, per region set."""
    sets = [n for n in REGION_SETS if pick(summary, zone=n)]
    fig, axes = plt.subplots(2, len(sets), figsize=(3.4 * len(sets), 4.4),
                             sharey="row", squeeze=False,
                             gridspec_kw={"height_ratios": [3, 1.4]})
    for col, name in enumerate(sets):
        rows = [pick(summary, zone=name, policy=m)[0] for m in MODE_LABELS
                if pick(summary, zone=name, policy=m)]
        xs = list(range(len(rows)))
        for ax, metric, colour in ((axes[0][col], "saving_pct", BAR),
                                   (axes[1][col], "miss_pct", MUTED)):
            ys = [r[metric] for r in rows]
            ax.bar(xs, ys, width=0.65, color=colour, edgecolor="white", linewidth=2,
                   yerr=[r[metric + "_sd"] for r in rows], capsize=2,
                   error_kw={"elinewidth": 1, "ecolor": INK})
            for x, y, r in zip(xs, ys, rows):
                ax.annotate(f"{y:.1f}", (x, y + r[metric + "_sd"]), xytext=(0, 2),
                            textcoords="offset points", ha="center", fontsize=7)
            ax.margins(y=0.2)
            ax.set_xticks(xs, [MODE_LABELS[r["policy"]] for r in rows] if ax is axes[1][col]
                          else [""] * len(xs), fontsize=7)
        axes[0][col].set_title(f"{name} ({', '.join(REGION_SETS[name])})")
    axes[0][0].set_ylabel("CO₂ saved vs FIFO (%)")
    axes[1][0].set_ylabel("missed\ndeadlines (%)")
    fig.suptitle("Moving flexible jobs between regions", fontsize=11)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


SPATIAL_MODE_STYLE = {"home": ("time only", "#f47230", "s"),
                      "both": ("region and time", BAR, "o")}


def fig_spatial_improve(plt, summary, path, title=None):
    """Saved and missed, for each forecast and pausing choice, time only vs
    region and time."""
    labels = list(dict.fromkeys(r["setting"] for r in sorted(summary, key=lambda r: r["x"])))
    fig, axes = plt.subplots(2, 1, figsize=(6.4, 5.0), sharex=True,
                             gridspec_kw={"height_ratios": [3, 1.4]})
    width = 0.38
    for k, (mode, (name, colour, _)) in enumerate(SPATIAL_MODE_STYLE.items()):
        rows = [pick(summary, setting=l, policy=mode) for l in labels]
        rows = [r[0] for r in rows if r]
        xs = [i + (k - 0.5) * width for i in range(len(rows))]
        for ax, metric in ((axes[0], "saving_pct"), (axes[1], "miss_pct")):
            ys = [r[metric] for r in rows]
            ax.bar(xs, ys, width=width, color=colour, edgecolor="white", linewidth=2,
                   label=name if ax is axes[0] else None,
                   yerr=[r[metric + "_sd"] for r in rows], capsize=2,
                   error_kw={"elinewidth": 1, "ecolor": INK})
            for x, y, r in zip(xs, ys, rows):
                ax.annotate(f"{y:.1f}", (x, y + r[metric + "_sd"]), xytext=(0, 2),
                            textcoords="offset points", ha="center", fontsize=7)
            ax.margins(y=0.2)
    axes[1].set_xticks(range(len(labels)), [l.replace(", ", ",\n") for l in labels],
                       fontsize=8)
    axes[0].set_ylabel("CO₂ saved vs FIFO (%)")
    axes[1].set_ylabel("missed\ndeadlines (%)")
    axes[0].legend(fontsize=8, loc="upper left")
    axes[0].set_title(title or f"Moving jobs ({MOVECOST_SET}, realistic transfer "
                      "costs): forecast and pause and resume", fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_startnow(plt, summary, path):
    """Savings and delay against the start-now rule's minimum gain."""
    policies = [p for p in ("Hourly", "Pausable") if pick(summary, series=p)]
    fig, axes = plt.subplots(3, len(policies), figsize=(4.6 * len(policies), 7.6),
                             sharex=True, sharey="row", squeeze=False)
    for col, policy in enumerate(policies):
        for row, (metric, ylabel) in enumerate((
                ("saving_pct", "CO₂ saved vs FIFO (%)"),
                ("miss_pct", "deadlines missed (%)"),
                ("avg_delay_h", "average delay (h)"))):
            ax = axes[row][col]
            zone_lines(ax, summary, "x", metric, policy=policy, label_end=False,
                       series=policy)
            ax.set_xticks(list(MIN_GAINS))
            if col == 0:
                ax.set_ylabel(ylabel)
        axes[0][col].set_title(f"{policy}, learned forecast")
        axes[2][col].set_xlabel("wait only if later is at least x% cleaner")
        axes[1][col].set_ylim(bottom=0)
        axes[2][col].set_ylim(bottom=0)
    # The Pausable misses panel is empty at the top: the legend goes there.
    axes[1][-1].legend(*axes[1][0].get_legend_handles_labels(), fontsize=8,
                       loc="upper right")
    fig.suptitle("Start now unless a later window is clearly cleaner", fontsize=11)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_spatial_history(plt, summary, path):
    """Savings against the days the profile forecast averages, time only vs
    region and time."""
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    for mode, (name, colour, marker) in SPATIAL_MODE_STYLE.items():
        rows = sorted(pick(summary, policy=mode), key=lambda r: r["x"])
        xs, ys = [r["x"] for r in rows], [r["saving_pct"] for r in rows]
        ax.errorbar(xs, ys, yerr=[r["saving_pct_sd"] for r in rows], color=colour,
                    marker=marker, markeredgecolor="white", markeredgewidth=1,
                    capsize=2, elinewidth=1)
        ax.annotate(name, (xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=8, color=INK)
    ax.axvline(Forecast.PROFILE_DAYS, color=MUTED, linewidth=1, linestyle="--")
    ax.set_xscale("log")
    ax.set_xticks(HISTORY_DAYS, [str(d) for d in HISTORY_DAYS])
    ax.minorticks_off()
    ax.set_xlim(right=40)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("days the profile forecast averages")
    ax.set_ylabel("CO₂ saved vs FIFO (%)")
    ax.set_title(f"Moving jobs ({MOVECOST_SET}): how much history the forecast "
                 f"needs\n(dashed: {Forecast.PROFILE_DAYS} days, the default)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_movecost(plt, summary, path):
    """CO2 saved by moving jobs, for each transfer-cost scenario, with the
    share of emissions spent on moving data."""
    modes = [("space", "region only", "#f47230"), ("both", "region and time", BAR)]
    scenarios = [n for n in ("free", "realistic", "heavy") if pick(summary, setting=n)]
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    width = 0.38
    for k, (mode, label, colour) in enumerate(modes):
        rows = [pick(summary, setting=n, policy=mode)[0] for n in scenarios]
        xs = [i + (k - 0.5) * width for i in range(len(rows))]
        ax.bar(xs, [r["saving_pct"] for r in rows], width=width, color=colour,
               edgecolor="white", linewidth=2, label=label,
               yerr=[r["saving_pct_sd"] for r in rows], capsize=2,
               error_kw={"elinewidth": 1, "ecolor": INK})
        for x, r in zip(xs, rows):
            top = r["saving_pct"] + r["saving_pct_sd"]
            ax.annotate(f"{r['saving_pct']:.1f}", (x, top), xytext=(0, 11),
                        textcoords="offset points", ha="center", fontsize=7.5)
            ax.annotate(f"{r.get('transfer_pct', 0):.0f}% transfer", (x, top),
                        xytext=(0, 2), textcoords="offset points", ha="center",
                        fontsize=5.5, color=MUTED)
    home = pick(summary, setting=scenarios[0], policy="home")
    if home:
        ax.axhline(home[0]["saving_pct"], color=MUTED, linewidth=1, linestyle="--")
        ax.annotate(f"time only: {home[0]['saving_pct']:.1f}",
                    (len(scenarios) - 0.5, home[0]["saving_pct"]), xytext=(0, 3),
                    textcoords="offset points", ha="right", fontsize=7, color=MUTED)
    names = {"free": "free\n(no delay, no data)", "realistic": "realistic\n(1 h, 1x data)",
             "heavy": "heavy\n(3 h, 5x data)"}
    ax.set_xticks(range(len(scenarios)), [names[n] for n in scenarios], fontsize=8)
    ax.set_ylabel("CO₂ saved vs FIFO (%)")
    ax.margins(y=0.2)
    ax.legend(fontsize=8, loc="upper right")
    ax.set_title(f"Cost of moving jobs between regions ({MOVECOST_SET}); "
                 "transfer = share of\nemissions from sending data", fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_history(plt, acc, sims, path, base):
    """How many past days the profile forecast averages: its error a day
    ahead, and the Hourly policy's savings, per zone."""
    for r in acc:
        r["days"], r["hours_ahead"] = int(r["days"]), int(r["hours_ahead"])
        r["mae_pct"] = float(r["mae_pct"])
    panels = 2 if sims else 1
    fig, axes = plt.subplots(1, panels, figsize=(4.8 * panels, 3.6), squeeze=False)
    ax = axes[0][0]
    for zone, (colour, marker) in ZONE_STYLE.items():
        for lead, style in ((24, "-"), (6, ":")):
            got = sorted((r for r in acc if r["zone"] == zone and r["hours_ahead"] == lead),
                         key=lambda r: r["days"])
            if not got:
                continue
            xs, ys = [r["days"] for r in got], [r["mae_pct"] for r in got]
            ax.plot(xs, ys, color=colour, marker=marker, linestyle=style,
                    markeredgecolor="white", markeredgewidth=1,
                    label=ZONES[zone][0] if lead == 24 else None)
    ax.axvline(Forecast.PROFILE_DAYS, color=MUTED, linewidth=1, linestyle="--")
    ax.set_xscale("log")
    ax.set_xticks(HISTORY_DAYS, [str(d) for d in HISTORY_DAYS])
    ax.minorticks_off()
    ax.set_xlabel("days averaged (1 = same as yesterday)")
    ax.set_ylabel("mean abs. error (% of zone mean)")
    ax.set_ylim(bottom=0)
    ax.set_title("Forecast error (solid: 24 h ahead, dotted: 6 h)", fontsize=9)
    ax.legend(fontsize=7, loc="lower left")
    if sims:
        ax = axes[0][1]
        zone_lines(ax, sims, "x", "saving_pct", policy="Hourly", label_end=False)
        ax.axvline(Forecast.PROFILE_DAYS, color=MUTED, linewidth=1, linestyle="--")
        ax.set_xscale("log")
        ax.set_xticks(HISTORY_DAYS, [str(d) for d in HISTORY_DAYS])
        ax.minorticks_off()
        ax.set_xlabel("days averaged")
        ax.set_ylabel("CO₂ saved vs FIFO (%)")
        ax.set_ylim(bottom=0)
        ax.set_title("Hourly policy's savings", fontsize=9)
    fig.suptitle(f"How much history the profile forecast needs, {base.day.year} "
                 f"(dashed line: {Forecast.PROFILE_DAYS} days, the default)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


TIMELINE_ZONE = "CA"
TIMELINE_DAYS = 2


def fig_timeline(plt, base, path):
    """Cores in use each hour under each policy, over a sample of days, with
    the actual carbon intensity on top."""
    year = base.day.year
    day = date(year, 6, 12)
    cfg = replace(base, carbon=zone_file(TIMELINE_ZONE, year), day=day,
                  days=TIMELINE_DAYS, seed=0)
    runs = [("FIFO", "FIFO", cfg),
            ("Carbon-Min (yesterday's forecast, 6 reserved)", "Carbon-Min",
             replace(cfg, policies=("Carbon-Min",))),
            ("Hourly (profile forecast)", "Hourly",
             replace(cfg, policies=("Hourly",), forecast="profile"))]
    hours = 24 * TIMELINE_DAYS
    fig, axes = plt.subplots(1 + len(runs), 1, figsize=(8, 1.5 * (1 + len(runs)) + 0.6),
                             sharex=True,
                             gridspec_kw={"height_ratios": [1.2] + [1] * len(runs)})
    carbon = None
    for ax, (title, policy, c) in zip(axes[1:], runs):
        rows, info = simulate(c)
        carbon = info["scored_carbon"][:hours]
        urgent = [0] * hours
        flexible = [0] * hours
        for r in rows:
            if r["policy"] != policy or r["start_time"] is None:
                continue
            target = urgent if r["slack"] <= c.urgent_slack else flexible
            for h in range(r["start_time"], r["completion_time"]):
                if 0 <= h < hours:
                    target[h] += 1
        xs = range(hours)
        ax.bar(xs, urgent, width=1, color=MUTED, edgecolor="white", linewidth=0.5,
               label="urgent (Web, IoT)")
        ax.bar(xs, flexible, width=1, bottom=urgent, color=BAR, edgecolor="white",
               linewidth=0.5, label="flexible")
        ax.axhline(c.cores, color=INK, linewidth=0.8, linestyle=":")
        ax.set_ylim(0, c.cores + 1)
        ax.set_ylabel("cores\nin use")
        ax.set_title(title, fontsize=9, loc="left")
    handles, labels = axes[1].get_legend_handles_labels()
    axes[0].legend(handles, labels, fontsize=7, loc="upper right",
                   bbox_to_anchor=(1, 1.35), ncols=2)
    axes[0].plot(range(len(carbon)), carbon, color="#f2a600")
    axes[0].set_ylabel("gCO₂/kWh")
    axes[0].set_ylim(bottom=0)
    axes[0].set_title(f"Actual carbon intensity, {ZONES[TIMELINE_ZONE][0]}",
                      fontsize=9, loc="left")
    ticks = list(range(0, hours + 1, 6))
    axes[-1].set_xticks(ticks, [f"{t % 24:02d}:00" for t in ticks], fontsize=7)
    axes[-1].set_xlabel(f"local time, {day:%b %d} – "
                        f"{day + timedelta(days=TIMELINE_DAYS - 1):%b %d} {year} "
                        f"({base.num_jobs} jobs/day; dotted line: all {base.cores} cores)")
    fig.suptitle("When each policy runs jobs", fontsize=11)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_daily_profile(plt, out, base):
    """Mean carbon intensity by local hour of day, with the 25-75 % range."""
    fig, axes = plt.subplots(1, 4, figsize=(10.4, 2.8), squeeze=False)
    for ax, zone in zip(axes[0], ZONE_STYLE):
        name, path = ZONES[zone][0], zone_file(zone, base.day.year)
        if not os.path.exists(path):
            continue
        cfg = replace(base, carbon=path)
        tz = cfg.time_zone()
        by_hour = [[] for _ in range(24)]
        for t, v in read_carbon_csv(path).items():
            local = t.astimezone(tz)
            if local.year == base.day.year:
                by_hour[local.hour].append(v)
        q = lambda vs, p: sorted(vs)[int(p * (len(vs) - 1))]
        colour = ZONE_STYLE[zone][0]
        hrs = range(24)
        ax.fill_between(hrs, [q(v, .25) for v in by_hour], [q(v, .75) for v in by_hour],
                        color=colour, alpha=0.2, linewidth=0)
        ax.plot(hrs, [mean(v) for v in by_hour], color=colour)
        ax.set_title(name)
        ax.set_xticks([0, 6, 12, 18, 23])
        ax.set_xlabel("local hour")
        ax.set_ylim(bottom=0)
    axes[0][0].set_ylabel("gCO₂/kWh")
    fig.suptitle(f"Carbon intensity by hour of day, {base.day.year} "
                 "(line: mean; band: 25–75 %)",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_daily_profile.png"))
    plt.close(fig)


# The stages of the headline figure: (label, experiment, setting, policy).
STAGES = [
    ("Naive", "pitfalls", "Naive", "Carbon-Min"),
    ("Before", "improve", "Carbon-Min, yesterday", "Carbon-Min"),
    ("+ profile\nforecast", "improve", "Carbon-Min, profile", "Carbon-Min"),
    ("+ hour\nby hour", "improve", "Hourly, profile", "Hourly"),
    ("+ learned\nforecast", "improve", "Hourly, learned", "Hourly"),
    ("+ pause\nand resume", "improve", "Pausable, learned", "Pausable"),
    ("Best\npossible", "bound", "Best possible, pausing", "Optimal"),
]
# Configurations in the trade-off figure: (experiment, setting, policy,
# forecast, colour key). Colour shows the scheduler (black for the bound
# without pausing) and the marker shows the forecast.
CONFIGS = [
    ("improve", "Carbon-Min, yesterday", "Carbon-Min", "yesterday", "Carbon-Min"),
    ("improve", "Carbon-Min, profile", "Carbon-Min", "profile", "Carbon-Min"),
    ("improve", "Hourly, yesterday", "Hourly", "yesterday", "Hourly"),
    ("improve", "Hourly, profile", "Hourly", "profile", "Hourly"),
    ("improve", "Hourly, learned", "Hourly", "learned", "Hourly"),
    ("improve", "Hourly, perfect", "Hourly", "perfect", "Hourly"),
    ("improve", "Pausable, profile", "Pausable", "profile", "Pausable"),
    ("improve", "Pausable, learned", "Pausable", "learned", "Pausable"),
    ("improve", "Pausable, perfect", "Pausable", "perfect", "Pausable"),
    ("bound", "Best possible", "Optimal", "future known", "Optimal"),
    ("bound", "Best possible, pausing", "Optimal", "future known", "Pausable"),
]
POLICY_COLOURS = {"Carbon-Min": "#257de0", "Hourly": "#f47230",
                  "Pausable": "#00b894", "Optimal": INK}
FORECAST_MARKERS = {"yesterday": "o", "profile": "s", "learned": "D",
                    "perfect": "^", "future known": "*"}
NAIVE_COLOUR = "#b6d5f8"          # light step of the bar hue: not a real result
BEST_COLOUR = "#1757ac"           # dark step: a bound, not a schedule
YEAR_COLOURS = {2023: "#f47230", 2024: "#257de0"}


def _summary_rows(folder):
    rows = []
    for exp in ("pitfalls", "improve", "bound", "spatial", "movecost"):
        path = os.path.join(folder, f"{exp}_summary.csv")
        if os.path.exists(path):
            rows += read_csv(path)
    return rows


def _get(rows, zone, exp, setting, policy):
    got = [r for r in rows if r["zone"] == zone and r["experiment"] == exp
           and r["setting"] == setting and r["policy"] == policy]
    return got[0] if got else None


def summary_figures(plt, out, base):
    rows = _summary_rows(out)
    if not rows:
        return
    zones = [z for z in ZONE_STYLE if any(r["zone"] == z for r in rows)]

    # --- headline: the story per zone, plus moving jobs between regions.
    spatial = [r for r in rows if r["experiment"] == "spatial" and r["zone"] == "Europe"]
    panels = len(zones) + (1 if spatial else 0)
    fig, axes = plt.subplots(1, panels, figsize=(3.7 * panels, 3.9), squeeze=False)
    top = max(r["saving_pct"] for r in rows if r["experiment"] != "spatial") * 1.3

    def label_bars(ax, xs, got):
        # Saving on top; missed deadlines underneath, in the muted ink.
        for x, (_, r) in zip(xs, got):
            ax.annotate(f"{r['saving_pct']:.1f}", (x, r["saving_pct"]), xytext=(0, 11),
                        textcoords="offset points", ha="center", fontsize=7.5)
            ax.annotate(f"{r['miss_pct']:.1f}% miss", (x, r["saving_pct"]),
                        xytext=(0, 2), textcoords="offset points", ha="center",
                        fontsize=5.5, color=MUTED)

    for ax, zone in zip(axes[0], zones):
        got = [(label, _get(rows, zone, e, st, p)) for label, e, st, p in STAGES]
        got = [(label, r) for label, r in got if r]
        xs = list(range(len(got)))
        colours = [NAIVE_COLOUR if l == "Naive" else BEST_COLOUR if "Best" in l else BAR
                   for l, _ in got]
        ax.bar(xs, [r["saving_pct"] for _, r in got], width=0.7, color=colours,
               edgecolor="white", linewidth=2)
        label_bars(ax, xs, got)
        ax.set_xticks(xs, [l for l, _ in got], fontsize=6.5)
        ax.set_ylim(0, top)
        ax.set_title(ZONES[zone][0])
    axes[0][0].set_ylabel("CO₂ saved vs FIFO (%)")
    if spatial:
        ax = axes[0][-1]
        order = [("home", "time\nonly"), ("space", "region\nonly"),
                 ("both", "region\nand time")]
        got = [(label, next(r for r in spatial if r["policy"] == m))
               for m, label in order if any(r["policy"] == m for r in spatial)]
        xs = list(range(len(got)))
        ax.bar(xs, [r["saving_pct"] for _, r in got], width=0.7, color=BAR,
               edgecolor="white", linewidth=2)
        label_bars(ax, xs, got)
        ax.set_xticks(xs, [l for l, _ in got], fontsize=6.5)
        ax.set_ylim(0, max(r["saving_pct"] for _, r in got) * 1.25)
        ax.set_title("Europe, moving jobs between\nregions (with transfer costs)",
                     fontsize=9)
        ax.set_facecolor("#f7f7f7")
    fig.suptitle(f"What a carbon-aware scheduler saves, {base.day.year} "
                 "(light: naive evaluation; dark: best possible, future known; "
                 "note the different scale on the right)", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_headline.png"))
    plt.close(fig)

    # --- trade-off: savings against missed deadlines, per zone.
    fig, axes = plt.subplots(1, len(zones), figsize=(3.2 * len(zones), 3.4),
                             squeeze=False)
    for ax, zone in zip(axes[0], zones):
        for e, st, p, fc, ck in CONFIGS:
            r = _get(rows, zone, e, st, p)
            if not r:
                continue
            ax.plot(r["miss_pct"], r["saving_pct"], marker=FORECAST_MARKERS[fc],
                    markersize=12 if fc == "future known" else 7, linestyle="none",
                    color=POLICY_COLOURS[ck], markeredgecolor="white",
                    markeredgewidth=1.2)
        ax.set_title(ZONES[zone][0])
        ax.set_xlabel("missed deadlines (%)")
        ax.set_xlim(-0.4, max(ax.get_xlim()[1], 1) * 1.1)
        ax.set_ylim(bottom=0)
        ax.grid(axis="x", color=GRID)
    axes[0][0].set_ylabel("CO₂ saved vs FIFO (%)")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=c, marker="o", linestyle="none", markersize=7,
                      label=("Best possible" if p == "Optimal" else p))
               for p, c in POLICY_COLOURS.items() if p != "Optimal"]
    handles += [Line2D([], [], color=MUTED, marker=m, linestyle="none", markersize=7,
                       label=f"{fc} forecast")
                for fc, m in FORECAST_MARKERS.items() if fc != "future known"]
    handles += [Line2D([], [], color=INK, marker="*", linestyle="none", markersize=10,
                       label="best possible"),
                Line2D([], [], color=POLICY_COLOURS["Pausable"], marker="*",
                       linestyle="none", markersize=10,
                       label="best possible, pausing")]
    fig.legend(handles=handles, loc="lower center", ncols=5, fontsize=7,
               bbox_to_anchor=(0.5, -0.12))
    fig.suptitle(f"Savings against missed deadlines, {base.day.year}: "
                 "up and to the left is better", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_tradeoff.png"))
    plt.close(fig)

    # --- hold-out: the same stages in 2023 and 2024.
    other = os.path.join(os.path.dirname(out.rstrip("/\\")), "eval_2023")
    if base.day.year != 2024 or not os.path.isdir(other):
        return
    years = {2024: rows, 2023: _summary_rows(other)}
    stages = STAGES[1:]
    fig, axes = plt.subplots(1, len(zones), figsize=(2.9 * len(zones), 3.4),
                             sharey=True, squeeze=False)
    width = 0.38
    for ax, zone in zip(axes[0], zones):
        for k, (year, yrows) in enumerate(sorted(years.items())):
            ys = [(_get(yrows, zone, e, st, p) or {}).get("saving_pct", 0)
                  for _, e, st, p in stages]
            xs = [i + (k - 0.5) * width for i in range(len(stages))]
            ax.bar(xs, ys, width=width, color=YEAR_COLOURS[year],
                   edgecolor="white", linewidth=1.5, label=str(year))
            for x, y in zip(xs, ys):
                ax.annotate(f"{y:.1f}", (x, y), xytext=(0, 2), textcoords="offset points",
                            ha="center", fontsize=5.5)
        ax.set_xticks(range(len(stages)), [l for l, *_ in stages], fontsize=6.5)
        ax.set_title(ZONES[zone][0])
    axes[0][0].set_ylabel("CO₂ saved vs FIFO (%)")
    axes[0][0].legend(fontsize=7, loc="upper left")
    fig.suptitle("The improvements hold on 2023, a year the forecast was not "
                 "tuned on", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_holdout.png"))
    plt.close(fig)


def make_figures(out, base, exps):
    plt = setup_matplotlib()
    fig_daily_profile(plt, out, base)
    load = lambda e: read_csv(os.path.join(out, f"{e}_summary.csv")) \
        if os.path.exists(os.path.join(out, f"{e}_summary.csv")) else None

    s = load("pitfalls") if "pitfalls" in exps else None
    if s:
        bars_per_zone(plt, s, "Carbon-Min savings as each naive assumption is removed",
                      os.path.join(out, "fig_pitfalls.png"))

    s = load("forecast") if "forecast" in exps else None
    if s:
        bars_per_zone(plt, s, "Carbon-Min savings by forecast",
                      os.path.join(out, "fig_forecast.png"))

    s = load("reserve") if "reserve" in exps else None
    if s:
        fig, ax = plt.subplots(figsize=(5.6, 3.6))
        zone_lines(ax, s, "miss_pct", "saving_pct", label_end=False)
        reserves = sorted({int(r["x"]) for r in s})
        ax.set_xlabel("jobs that miss their deadline (%)")
        ax.set_ylabel("CO₂ saved vs FIFO (%)")
        ax.set_title("Reserved cores trade savings for deadlines (Carbon-Min)\n"
                     f"points on each line: {reserves[0]} (right) to {reserves[-1]} "
                     f"(left) of {base.cores} cores reserved", fontsize=9)
        ax.legend(loc="best", fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "fig_reserve.png"))
        plt.close(fig)

    s = load("slack") if "slack" in exps else None
    if s:
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
        for ax, fc in zip(axes, ("perfect", "persistence")):
            zone_lines(ax, s, "x", "saving_pct", series=fc)
            ax.set_xscale("symlog", linthresh=1)
            ticks = [0, 1, 2, 4, 8, 12, 24, 48, 96, 168]
            ax.set_xticks(ticks, [str(t) for t in ticks])
            ax.set_xlabel("slack for every job (hours)")
            ax.set_title(f"{fc.capitalize()} forecast")
            ax.set_xlim(right=600)
        axes[0].set_ylabel("CO₂ saved vs FIFO (%)")
        fig.suptitle("More slack saves more, but a day-old forecast cannot use "
                     "more than 24 h (Carbon-Min, 1000 cores)", fontsize=11)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "fig_slack.png"))
        plt.close(fig)

    s = load("load") if "load" in exps else None
    if s:
        for r in s:
            r["util"] = utilisation(r["x"], base.cores)
        policies = [p for p in ("Carbon-Min", "Hourly") if pick(s, policy=p)]
        fig, axes = plt.subplots(2, len(policies), figsize=(4.6 * len(policies), 6),
                                 sharey="row", sharex=True, squeeze=False)
        for col, policy in enumerate(policies):
            for row, (metric, ylabel) in enumerate((
                    ("saving_pct", "CO₂ saved vs FIFO (%)"),
                    ("miss_pct", "jobs that miss their deadline (%)"))):
                ax = axes[row][col]
                zone_lines(ax, s, "util", metric, policy=policy, label_end=False)
                if col == 0:
                    ax.set_ylabel(ylabel)
            axes[0][col].set_title(f"{policy} ({base.reserve} reserved)"
                                   if policy == "Carbon-Min" else
                                   f"{policy} (none reserved)")
            axes[1][col].set_xlabel(f"core utilisation (%; {base.cores} cores)")
        axes[0][0].legend(fontsize=8)
        fig.suptitle("Busier cores leave less room to shift work", fontsize=11)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "fig_load.png"))
        plt.close(fig)

    s = load("improve") if "improve" in exps or "bound" in exps else None
    if s:
        s += load("bound") or []        # the best possible schedule, if run
        bars_per_zone(plt, s, "Better forecast and hour-by-hour scheduling "
                      "(yesterday = persistence forecast)",
                      os.path.join(out, "fig_improve.png"))

    s = load("spatial") if "spatial" in exps else None
    if s:
        fig_spatial(plt, s, os.path.join(out, "fig_spatial.png"))

    s = load("movecost") if "movecost" in exps else None
    if s:
        fig_movecost(plt, s, os.path.join(out, "fig_movecost.png"))

    s = load("spatial_improve") if "spatial_improve" in exps else None
    if s:
        fig_spatial_improve(plt, s, os.path.join(out, "fig_spatial_improve.png"))

    s = load("trace") if "trace" in exps or "trace_bound" in exps else None
    if s:
        s += load("trace_bound") or []
        bars_per_zone(plt, s, f"Real jobs ({TRACE_NAME} log, {TRACE_CORES} cores): "
                      "policies, forecasts and the best possible schedule",
                      os.path.join(out, "fig_trace.png"))

    s = load("trace_spatial") if "trace_spatial" in exps else None
    if s:
        fig_spatial_improve(plt, s, os.path.join(out, "fig_trace_spatial.png"),
                            f"Moving real jobs ({TRACE_NAME} log) in {MOVECOST_SET}, "
                            "realistic transfer costs")

    s = load("spatial_history") if "spatial_history" in exps else None
    if s:
        fig_spatial_history(plt, s, os.path.join(out, "fig_spatial_history.png"))

    s = load("startnow") if "startnow" in exps else None
    if s:
        fig_startnow(plt, s, os.path.join(out, "fig_startnow.png"))

    s = load("weather") if "weather" in exps else None
    if s:
        w_day, w_days = weather_window(base)
        bars_per_zone(plt, s, "Weather forecasts in the learned forecast "
                      f"({w_day:%b %d} to {w_day + timedelta(days=w_days - 1):%b %d})",
                      os.path.join(out, "fig_weather.png"))

    if "summary" in exps:
        summary_figures(plt, out, base)

    if "timeline" in exps:
        fig_timeline(plt, base, os.path.join(out, "fig_timeline.png"))

    path = os.path.join(out, "history_accuracy.csv")
    if "history" in exps and os.path.exists(path):
        fig_history(plt, read_csv(path), load("history"),
                    os.path.join(out, "fig_history.png"), base)

    path = os.path.join(out, "forecast_accuracy.csv")
    if "accuracy" in exps and os.path.exists(path):
        rows = read_csv(path)
        for r in rows:
            r["hours_ahead"], r["mae_pct"] = int(r["hours_ahead"]), float(r["mae_pct"])
        zones = [z for z in ZONE_STYLE if pick(rows, zone=z)]
        styles = {"persistence": ("#257de0", "-", "yesterday (persistence)"),
                  "profile": ("#f47230", "-", "profile"),
                  "learned": ("#00b894", "-", "learned"),
                  "weather": ("#f2a600", "-", "learned + weather")}
        fig, axes = plt.subplots(1, len(zones), figsize=(2.6 * len(zones), 2.9),
                                 squeeze=False)
        for ax, zone in zip(axes[0], zones):
            for method, (colour, ls, label) in styles.items():
                got = sorted(pick(rows, zone=zone, method=method),
                             key=lambda r: r["hours_ahead"])
                if got:
                    ax.plot([r["hours_ahead"] for r in got],
                            [r["mae_pct"] for r in got],
                            color=colour, linestyle=ls, label=label)
            ax.set_title(ZONES[zone][0])
            ax.set_xticks([1, 12, 24, 36, 48])
            ax.set_xlabel("hours ahead")
            ax.set_ylim(bottom=0)
        axes[0][0].set_ylabel("mean abs. error\n(% of zone mean)")
        axes[0][0].legend(fontsize=7, loc="lower right")
        fig.suptitle(f"Forecast error by hours ahead, {base.day.year}", fontsize=11)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "fig_forecast_accuracy.png"))
        plt.close(fig)


# ------------------------------------------------------------------------ CLI

def main():
    all_exps = list(experiments(BASE)) + ["accuracy", "timeline", "summary", "stats"]
    # history runs simulations (in experiments) and an accuracy table.
    p = argparse.ArgumentParser(description="Run the evaluation and draw figures")
    p.add_argument("--only", nargs="+", choices=all_exps, default=all_exps,
                   help="experiments to run (default: all)")
    p.add_argument("--zones", nargs="+", choices=list(ZONES), default=list(DEFAULT_ZONES),
                   help="zones of the one-region experiments (default: "
                        + " ".join(DEFAULT_ZONES) + "); Norway and Poland are "
                        "used in the spatial experiments")
    p.add_argument("--seeds", type=int, default=SEEDS,
                   help=f"seeds per setting (default {SEEDS})")
    p.add_argument("--year", type=int, default=BASE.day.year,
                   help=f"year of carbon data (default {BASE.day.year})")
    p.add_argument("--days", type=int,
                   help="scored days from Jan 2 (default: to Dec 29)")
    p.add_argument("--quick", action="store_true",
                   help=f"{QUICK_DAYS} days and 2 seeds, to check that it works")
    p.add_argument("--workers", type=int, default=os.cpu_count(),
                   help="parallel processes (default: all CPUs)")
    p.add_argument("--plot-only", action="store_true",
                   help="redraw figures from the CSVs already in --out")
    p.add_argument("--trace", choices=list(TRACES), default="hpc2n",
                   help="job log of the trace experiments (default hpc2n; pik "
                        "writes to results/eval_pik by default)")
    p.add_argument("--out", help="output folder (default results/eval, or "
                                 "results/eval_YEAR for other years)")
    args = p.parse_args()
    global TRACE_FILE, TRACE_CORES, TRACE_NAME, TRACE_SKIP
    TRACE_FILE, TRACE_CORES, TRACE_NAME, TRACE_SKIP = TRACES[args.trace]
    first, full = year_range(args.year)
    args.days = args.days or full
    if args.quick:
        args.days, args.seeds = QUICK_DAYS, min(args.seeds, 2)
    if args.seeds < 1 or not 1 <= args.days <= full:
        p.error(f"--seeds must be >= 1 and --days 1..{full}")
    args.out = args.out or os.path.join(
        "results", ("eval" if args.year == BASE.day.year else f"eval_{args.year}")
        + ("" if args.trace == "hpc2n" else f"_{args.trace}"))
    os.makedirs(args.out, exist_ok=True)
    base = replace(BASE, day=first, days=args.days)

    if not args.plot_only:
        for zone in set(args.zones) | set(z for e in args.only if e in SPATIAL_EXPS
                                          for z in ZONES if z not in DEFAULT_ZONES):
            if not os.path.exists(zone_file(zone, args.year)):
                sys.exit(f"error: missing {zone_file(zone, args.year)}; see "
                         f"README for how to download it")
        if set(args.only) & {"weather", "accuracy"}:
            missing = [weather_file(zone_file(z, args.year)) for z in args.zones
                       if not os.path.exists(weather_file(zone_file(z, args.year)))]
            if missing and "weather" in args.only:
                sys.exit(f"error: missing {', '.join(missing)}; run "
                         f"python fetch_weather.py")
        if set(args.only) & set(TRACE_EXPS) and not os.path.exists(TRACE_FILE):
            sys.exit(f"error: missing {TRACE_FILE}; see README, \"Real job "
                     f"traces\", for how to download it")
        exps = experiments(base)
        print(f"Base: {base.num_jobs} jobs/day, {base.cores} cores "
              f"({utilisation(base.num_jobs, base.cores):.0f}% busy), "
              f"{base.reserve} reserved, {base.slack} slack, {base.forecast} "
              f"forecast; {args.days} days from {base.day}; {args.seeds} seeds")
        if "accuracy" in args.only:
            rows = forecast_accuracy(args.zones, args.year)
            write_csv(os.path.join(args.out, "forecast_accuracy.csv"), rows)
            print_accuracy(rows)
            # Only from WEATHER_FROM on are day-ahead weather runs archived.
            rows = forecast_accuracy(args.zones, args.year,
                                     ("learned", "weather", WEATHER_LATEST),
                                     since=date(args.year, *WEATHER_FROM))
            if rows:
                write_csv(os.path.join(args.out, "weather_check.csv"), rows)
                print("\nFrom " + f"{date(args.year, *WEATHER_FROM):%b %d}:", end="")
                print_accuracy(rows)
        if "history" in args.only:
            rows = history_accuracy(args.zones, args.year)
            write_csv(os.path.join(args.out, "history_accuracy.csv"), rows)
            print_history(rows)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for exp in args.only:
                if exp in ("accuracy", "timeline", "summary", "stats"):
                    continue
                tasks = make_tasks(exp, exps[exp], base, args.zones, args.seeds)
                if not tasks:
                    continue
                t = time.time()
                print(f"\nRunning {exp}: {len(tasks)} simulations ...", flush=True)
                if exp in BOUND_EXPS:
                    with ProcessPoolExecutor(max_workers=min(
                            args.workers, BOUND_WORKERS)) as small:
                        rows = [r for rs in small.map(run_one, tasks) for r in rs]
                else:
                    rows = [r for rs in pool.map(run_one, tasks) for r in rs]
                summary = summarise_runs(rows)
                write_csv(os.path.join(args.out, f"{exp}_runs.csv"), rows)
                write_csv(os.path.join(args.out, f"{exp}_summary.csv"), summary)
                print(f"done in {time.time() - t:.0f} s")
                print_table(exp, summary)

    if "stats" in args.only:
        from significance import print_tests, run_tests, write_tests
        rows = run_tests(args.out)
        if rows:
            print_tests(rows)
            write_tests(args.out, rows)

    try:
        make_figures(args.out, base, args.only)
    except ImportError:
        print("\nmatplotlib is not installed, so no figures were drawn "
              "(pip install -r requirements.txt)")
        return
    print(f"\nTables and figures written to {args.out}")


if __name__ == "__main__":
    main()
