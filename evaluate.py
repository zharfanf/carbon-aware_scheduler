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
  forecast  perfect, persistence and noisy forecasts
  load      jobs per day, i.e. how busy the cores are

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
from simulator import Config, read_carbon_csv, simulate, summarize

ZONES = {
    "DE": ("Germany", "data/em_DE_2024_hourly.csv"),
    "FR": ("France", "data/em_FR_2024_hourly.csv"),
    "GB": ("Great Britain", "data/uk_2024_hourly.csv"),
    "CA": ("California", "data/em_US-CAL-CISO_2024_hourly.csv"),
}

# 2024-01-02 .. 2024-12-29 stays inside the 2024 data in every time zone.
BASE = Config(num_jobs=100, day=date(2024, 1, 2), days=363, warmup=1,
              slack="realistic", cores=16, reserve=6, forecast="persistence")
QUICK_DAYS = 28
SEEDS = 5
POLICIES = ["Threshold", "Carbon-Min"]      # FIFO is the baseline (0 %)

# Mean core-hours per job, for turning jobs per day into utilisation.
MEAN_RUNTIME = sum(share * mean(WORKLOAD_TYPES[t]["runtime"])
                   for t, share in DEFAULT_MIX.items())


def utilisation(num_jobs, cores):
    return 100 * num_jobs * MEAN_RUNTIME / (cores * 24)


# Each setting: (label, x value for plots, series, Config changes from BASE).
def experiments(base):
    slack_days = max(1, base.days - 7)   # leave room for a week of slack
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
            ("Persistence", 4, "", dict(forecast="persistence")),
        ],
        "load": [(f"{n} jobs/day", n, "", dict(num_jobs=n))
                 for n in (50, 75, 100, 125, 150, 175)],
    }


DESCRIPTIONS = {
    "pitfalls": "naive evaluation, fixed one step at a time",
    "reserve": "cores kept free for urgent jobs",
    "slack": "same slack for every job (1000 cores, no reserve)",
    "forecast": "forecast the policies decide on",
    "load": f"jobs per day on {BASE.cores} cores",
}


# ------------------------------------------------------------------- running

def run_one(task):
    """Worker: one simulation; returns a row per policy."""
    exp, zone, label, x, series, seed, cfg = task
    results, _ = simulate(cfg)
    rows = []
    for policy, s in summarize(results).items():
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
        })
    return rows


def make_tasks(exp, settings, base, zones, seeds):
    tasks = []
    for zone in zones:
        for label, x, series, changes in settings:
            for seed in range(seeds):
                cfg = replace(base, carbon=ZONES[zone][1], seed=seed, **changes)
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
        for m in ("saving_pct", "miss_pct", "avg_delay_h"):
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
        for k in ("x", "saving_pct", "miss_pct", "avg_delay_h",
                  "saving_pct_sd", "miss_pct_sd", "avg_delay_h_sd"):
            if k in r:
                r[k] = float(r[k])
    return rows


def print_table(exp, summary):
    print(f"\n{exp}: {DESCRIPTIONS[exp]}  (Carbon-Min / Threshold: % saved vs "
          f"FIFO +- sd, % missed)")
    zones = list(dict.fromkeys(r["zone"] for r in summary))
    labels = list(dict.fromkeys((r["setting"], r["series"]) for r in summary))
    print(f"  {'setting':24s}" + "".join(f"{z:>28s}" for z in zones))
    for label, series in labels:
        cells = []
        for z in zones:
            got = {r["policy"]: r for r in summary
                   if r["zone"] == z and r["setting"] == label and r["series"] == series}
            cm, th = got.get("Carbon-Min"), got.get("Threshold")
            cells.append(f"{cm['saving_pct']:5.1f}+-{cm['saving_pct_sd']:.1f} "
                         f"{cm['miss_pct']:4.1f}% / {th['saving_pct']:5.1f}")
        print(f"  {label:24s}" + "".join(f"{c:>28s}" for c in cells))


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
    fig, axes = plt.subplots(2, len(zones), figsize=(2.6 * len(zones), 4.6),
                             sharey="row", sharex="col", squeeze=False,
                             gridspec_kw={"height_ratios": [3, 1.4]})
    for col, zone in enumerate(zones):
        rows = sorted(pick(summary, zone=zone, policy="Carbon-Min"), key=lambda r: r["x"])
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
        axes[1][col].set_xticks(xs, [textwrap.fill(r["setting"], 10) for r in rows],
                                fontsize=7)
    axes[0][0].set_ylabel("CO₂ saved vs FIFO (%)")
    axes[1][0].set_ylabel("missed\ndeadlines (%)")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_daily_profile(plt, out, base):
    """Mean carbon intensity by local hour of day, with the 25-75 % range."""
    fig, axes = plt.subplots(1, 4, figsize=(10.4, 2.8), squeeze=False)
    for ax, zone in zip(axes[0], ZONE_STYLE):
        name, path = ZONES[zone]
        if not os.path.exists(path):
            continue
        cfg = replace(base, carbon=path)
        tz = cfg.time_zone()
        by_hour = [[] for _ in range(24)]
        for t, v in read_carbon_csv(path).items():
            local = t.astimezone(tz)
            if local.year == 2024:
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
    fig.suptitle("Carbon intensity by hour of day, 2024 (line: mean; band: 25–75 %)",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_daily_profile.png"))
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
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
        for ax, metric, ylabel in ((axes[0], "saving_pct", "CO₂ saved vs FIFO (%)"),
                                   (axes[1], "miss_pct", "jobs that miss their deadline (%)")):
            zone_lines(ax, s, "util", metric, label_end=False)
            ax.set_xlabel(f"core utilisation (%; {base.cores} cores)")
            ax.set_ylabel(ylabel)
        axes[0].legend(fontsize=8)
        fig.suptitle("Busier cores leave less room to shift work (Carbon-Min)", fontsize=11)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "fig_load.png"))
        plt.close(fig)


# ------------------------------------------------------------------------ CLI

def main():
    all_exps = list(experiments(BASE))
    p = argparse.ArgumentParser(description="Run the evaluation and draw figures")
    p.add_argument("--only", nargs="+", choices=all_exps, default=all_exps,
                   help="experiments to run (default: all)")
    p.add_argument("--zones", nargs="+", choices=list(ZONES), default=list(ZONES))
    p.add_argument("--seeds", type=int, default=SEEDS,
                   help=f"seeds per setting (default {SEEDS})")
    p.add_argument("--days", type=int, default=BASE.days,
                   help=f"scored days from {BASE.day} (default {BASE.days})")
    p.add_argument("--quick", action="store_true",
                   help=f"{QUICK_DAYS} days and 2 seeds, to check that it works")
    p.add_argument("--workers", type=int, default=os.cpu_count(),
                   help="parallel processes (default: all CPUs)")
    p.add_argument("--plot-only", action="store_true",
                   help="redraw figures from the CSVs already in --out")
    p.add_argument("--out", default=os.path.join("results", "eval"))
    args = p.parse_args()
    if args.quick:
        args.days, args.seeds = QUICK_DAYS, min(args.seeds, 2)
    if args.seeds < 1 or args.days < 1:
        p.error("--seeds and --days must be >= 1")
    os.makedirs(args.out, exist_ok=True)
    base = replace(BASE, days=args.days)

    if not args.plot_only:
        for zone in args.zones:
            if not os.path.exists(ZONES[zone][1]):
                sys.exit(f"error: missing {ZONES[zone][1]}; see README for how "
                         f"to download it")
        exps = experiments(base)
        print(f"Base: {base.num_jobs} jobs/day, {base.cores} cores "
              f"({utilisation(base.num_jobs, base.cores):.0f}% busy), "
              f"{base.reserve} reserved, {base.slack} slack, {base.forecast} "
              f"forecast; {args.days} days from {base.day}; {args.seeds} seeds")
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for exp in args.only:
                tasks = make_tasks(exp, exps[exp], base, args.zones, args.seeds)
                t = time.time()
                print(f"\nRunning {exp}: {len(tasks)} simulations ...", flush=True)
                rows = [r for rs in pool.map(run_one, tasks) for r in rs]
                summary = summarise_runs(rows)
                write_csv(os.path.join(args.out, f"{exp}_runs.csv"), rows)
                write_csv(os.path.join(args.out, f"{exp}_summary.csv"), summary)
                print(f"done in {time.time() - t:.0f} s")
                print_table(exp, summary)

    try:
        make_figures(args.out, base, args.only)
    except ImportError:
        print("\nmatplotlib is not installed, so no figures were drawn "
              "(pip install -r requirements.txt)")
        return
    print(f"\nTables and figures written to {args.out}")


if __name__ == "__main__":
    main()
