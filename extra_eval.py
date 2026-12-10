# extra_eval.py
"""
Extra evaluation, built on simulate():

  1. headline savings with a 95% block-bootstrap CI (weekly blocks), so the
     uncertainty reflects day-to-day variation of the grid, not just seeds
  2. savings by month (seasonality)
  3. savings by job type (is a handful of ML jobs producing all the savings?)
  4. delay metrics: mean and p95 delay, and gCO2 saved per extra job-hour of delay
  5. grid variability (coefficient of variation) next to each zone's savings
  6. optional Threshold percentile sweep (--threshold-sweep), to show the
     baseline was not under-tuned

    python extra_eval.py --quick                 # 28 days, 1 seed
    python extra_eval.py                         # full year, 3 seeds
    python extra_eval.py --threshold-sweep --quick

Writes CSVs to results/extra/. Daily emissions are summed over seeds, then
grouped into 7-day blocks, which are resampled with replacement (paired
across policies, so FIFO and the policy share the same resampled weeks).
"""
import argparse
import csv
import os
import random
from collections import defaultdict
from dataclasses import replace
from statistics import mean, pstdev

from evaluate import BASE, DEFAULT_ZONES, ZONES, year_range, zone_file
from simulator import simulate

POLICIES = ("Threshold", "Carbon-Min", "Hourly", "Pausable")   # default; see --policies
POLS = POLICIES      # set from --policies in main()
BLOCK_DAYS = 7
BOOT = 2000

# These helpers calculate percentile values and confidence intervals from
# repeated weekly-block samples. The paired version compares two policies
# using the same sampled weeks, making the comparison fairer.
def nearest_rank(values, pct):
    values = sorted(values)
    if not values:
        return float("nan")
    k = max(0, min(len(values) - 1, round(pct / 100 * len(values)) - 1))
    return values[k]


def boot_ci(policy_blocks, fifo_blocks, seed=0):
    rng = random.Random(seed)
    k = len(policy_blocks)
    vals = []
    for _ in range(BOOT):
        idx = [rng.randrange(k) for _ in range(k)]
        f = sum(fifo_blocks[i] for i in idx)
        p = sum(policy_blocks[i] for i in idx)
        vals.append(100 * (1 - p / f))
    vals.sort()
    return vals[int(0.025 * BOOT)], vals[int(0.975 * BOOT) - 1]


def boot_paired(fifo_em, em_a, em_b, miss_a, miss_b, jobs, seed=0):
    """Paired block bootstrap of policy A minus policy B.

    All series are per-block lists over the same weekly blocks, and one set
    of resampled blocks is used for FIFO, A and B, so job mix and grid
    conditions cancel. Returns point estimates and 95% CIs for
      saving diff (percentage points of FIFO emissions; + means A saves more)
      miss diff   (percentage points of jobs; - means A misses fewer).
    """
    def stats(idx):
        f = sum(fifo_em[i] for i in idx)
        n = sum(jobs[i] for i in idx)
        sav = 100 * (sum(em_b[i] for i in idx) - sum(em_a[i] for i in idx)) / f
        mis = 100 * (sum(miss_a[i] for i in idx) - sum(miss_b[i] for i in idx)) / n
        return sav, mis

    k = len(fifo_em)
    point = stats(range(k))
    rng = random.Random(seed)
    sav, mis = [], []
    for _ in range(BOOT):
        s_, m_ = stats([rng.randrange(k) for _ in range(k)])
        sav.append(s_)
        mis.append(m_)
    sav.sort()
    mis.sort()
    lo, hi = int(0.025 * BOOT), int(0.975 * BOOT) - 1
    return point, (sav[lo], sav[hi]), (mis[lo], mis[hi])

# Build the simulator settings for one zone/seed, run the requested policies,
# and save the resulting rows in CSV format for later analysis.
def write_csv(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        fields = list(dict.fromkeys(k for r in rows for k in r))   # union of keys
        w = csv.DictWriter(f, fieldnames=fields, restval="")
        w.writeheader()
        w.writerows(rows)
    print(f"  wrote {path}")


def make_cfg(zone, seed, args, **changes):
    first, days = year_range(args.year)
    days = min(days, args.days) if args.days else days
    return replace(BASE, carbon=zone_file(zone, args.year), day=first, days=days,
                   seed=seed, forecast=args.forecast, **changes)


def collect(zone, args):
    """Run all seeds for a zone; return per-job rows (seed-tagged) and a
    list of scored carbon values (from the first seed)."""
    rows, carbon = [], None
    for seed in range(args.seeds):
        r, info = simulate(make_cfg(zone, seed, args, policies=tuple(args.policies)))
        rows += r
        carbon = carbon or list(info["scored_carbon"])
    return rows, carbon

# Group job results by policy, then calculate emissions savings, deadline
# misses, delays, grid variability, confidence intervals, and comparisons.
# The same collected results are also broken down by month and job type.
def analyse_zone(zone, rows, carbon, out):
    by_pol = defaultdict(list)
    for r in rows:
        by_pol[r["policy"]].append(r)

    dates = sorted({str(r["date"]) for r in rows})
    block_of = {d: i // BLOCK_DAYS for d, i in zip(dates, range(len(dates)))}
    nblocks = max(block_of.values()) + 1

    def blocks(policy):
        b = [0.0] * nblocks
        for r in by_pol[policy]:
            b[block_of[str(r["date"])]] += r["emissions_gco2"]
        return b

    fifo_blocks = blocks("FIFO")
    fifo_total = sum(fifo_blocks)
    fifo_delay = sum(r["delay"] for r in by_pol["FIFO"] if r["delay"] is not None)

    cv = pstdev(carbon) / mean(carbon)
    daily_range = mean(
        (max(carbon[i:i + 24]) - min(carbon[i:i + 24])) / mean(carbon[i:i + 24])
        for i in range(0, len(carbon) - 23, 24))
    
    # Headline metrics: compare each policy with FIFO, the immediate-run baseline.
    for pol in ("FIFO",) + tuple(POLS):
        pr = by_pol[pol]
        total = sum(r["emissions_gco2"] for r in pr)
        delays = [r["delay"] for r in pr if r["delay"] is not None]
        misses = sum(bool(r["deadline_miss"]) for r in pr)
        row = {"zone": zone, "policy": pol, "jobs": len(pr),
               "saving_pct": round(100 * (1 - total / fifo_total), 3),
               "miss_pct": round(100 * misses / len(pr), 3),
               "mean_delay_h": round(mean(delays), 3),
               "p95_delay_h": nearest_rank(delays, 95),
               "grid_cv": round(cv, 3), "grid_daily_range": round(daily_range, 3)}
        if pol != "FIFO" and nblocks >= 4:
            lo, hi = boot_ci(blocks(pol), fifo_blocks)
            row["ci_low"], row["ci_high"] = round(lo, 3), round(hi, 3)
            extra_delay = sum(delays) - fifo_delay
            row["g_saved_per_extra_delay_h"] = (
                round((fifo_total - total) / extra_delay, 3) if extra_delay > 0 else "")
        out["headline"].append(row)

    # paired policy-vs-policy differences (same weeks, same jobs)
    def per_block(pol):
        em, miss, jobs = [0.0] * nblocks, [0] * nblocks, [0] * nblocks
        for r in by_pol[pol]:
            b = block_of[str(r["date"])]
            em[b] += r["emissions_gco2"]
            miss[b] += bool(r["deadline_miss"])
            jobs[b] += 1
        return em, miss, jobs

    if nblocks >= 4:
        pb = {pol: per_block(pol) for pol in ("FIFO",) + tuple(POLS)}
        order = list(POLS)
        for i, a in enumerate(order):
            for b in order[:i]:               # a is later in the list than b
                (ps, pm), (slo, shi), (mlo, mhi) = boot_paired(
                    pb["FIFO"][0], pb[a][0], pb[b][0], pb[a][1], pb[b][1],
                    pb["FIFO"][2])
                out["paired"].append({
                    "zone": zone, "A": a, "B": b,
                    "saving_diff_pp": round(ps, 3),
                    "saving_ci_low": round(slo, 3), "saving_ci_high": round(shi, 3),
                    "saving_excludes_0": slo > 0 or shi < 0,
                    "miss_diff_pp": round(pm, 3),
                    "miss_ci_low": round(mlo, 3), "miss_ci_high": round(mhi, 3),
                    "miss_excludes_0": mlo > 0 or mhi < 0})

    # monthly
    months = sorted({str(r["date"])[:7] for r in rows})
    for pol in POLS:
        for m in months:
            f = sum(r["emissions_gco2"] for r in by_pol["FIFO"] if str(r["date"])[:7] == m)
            p = sum(r["emissions_gco2"] for r in by_pol[pol] if str(r["date"])[:7] == m)
            out["monthly"].append({"zone": zone, "policy": pol, "month": m,
                                   "saving_pct": round(100 * (1 - p / f), 3) if f else ""})

    # by type
    types = sorted({r["type"] for r in rows})
    for pol in POLS:
        for t in types:
            f = sum(r["emissions_gco2"] for r in by_pol["FIFO"] if r["type"] == t)
            sub = [r for r in by_pol[pol] if r["type"] == t]
            p = sum(r["emissions_gco2"] for r in sub)
            out["by_type"].append({
                "zone": zone, "policy": pol, "type": t,
                "share_of_fifo_emissions_pct": round(100 * f / fifo_total, 2),
                "saving_pct": round(100 * (1 - p / f), 3) if f else "",
                "saved_g_share_pct": round(
                    100 * (f - p) / (fifo_total - sum(r["emissions_gco2"] for r in by_pol[pol])), 2)
                if fifo_total != sum(r["emissions_gco2"] for r in by_pol[pol]) else "",
                "miss_pct": round(100 * sum(bool(r["deadline_miss"]) for r in sub)
                                  / max(1, len(sub)), 3)})

# Try several Threshold-policy percentile settings to check whether the
# chosen baseline setting is representative rather than poorly tuned.
def threshold_sweep(zones, args, out):
    for zone in zones:
        for pct in (10, 20, 30, 40, 50, 60, 70):
            sav, miss = [], []
            for seed in range(args.seeds):
                cfg = make_cfg(zone, seed, args, policies=("Threshold",),
                               threshold_pct=pct)
                rows, _ = simulate(cfg)
                f = sum(r["emissions_gco2"] for r in rows if r["policy"] == "FIFO")
                t = [r for r in rows if r["policy"] == "Threshold"]
                sav.append(100 * (1 - sum(r["emissions_gco2"] for r in t) / f))
                miss.append(100 * sum(bool(r["deadline_miss"]) for r in t) / len(t))
            out.append({"zone": zone, "threshold_pct": pct,
                        "saving_pct": round(mean(sav), 3),
                        "miss_pct": round(mean(miss), 3)})
            print(f"  {zone} pct={pct:>2}: saved {mean(sav):5.2f}%  missed {mean(miss):5.2f}%")

# Print selected result columns in a readable table. main() parses options,
# runs the analysis for each requested zone, and writes the CSV result files.
def show(rows, cols, title):
    print(f"\n{title}")
    width = {c: max(14, len(c), *(len(str(r.get(c, ""))) for r in rows)) for c in cols}
    print("  " + "  ".join(f"{c:>{width[c]}s}" for c in cols))
    for r in rows:
        print("  " + "  ".join(f"{str(r.get(c, '')):>{width[c]}s}" for c in cols))


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--zones", nargs="+", choices=list(ZONES), default=list(DEFAULT_ZONES))
    p.add_argument("--year", type=int, default=BASE.day.year)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--days", type=int, help="limit the number of scored days")
    p.add_argument("--forecast", default="profile")
    p.add_argument("--policies", nargs="+", choices=list(POLICIES),
                   default=list(POLICIES),
                   help="Pausable is by far the slowest; drop it for quick looks")
    p.add_argument("--quick", action="store_true", help="28 days, 1 seed")
    p.add_argument("--threshold-sweep", action="store_true")
    p.add_argument("--out", default=os.path.join("results", "extra"))
    args = p.parse_args()
    if args.quick:
        args.days, args.seeds = 28, 1

    global POLS
    POLS = tuple(args.policies)
    out = {"headline": [], "monthly": [], "by_type": [], "paired": []}
    for zone in args.zones:
        print(f"{zone}: simulating {args.seeds} seed(s)...")
        rows, carbon = collect(zone, args)
        analyse_zone(zone, rows, carbon, out)

    show([r for r in out["headline"] if r["policy"] != "FIFO"],
         ["zone", "policy", "saving_pct", "ci_low", "ci_high", "miss_pct",
          "mean_delay_h", "p95_delay_h", "grid_cv"],
         "Headline (saving vs FIFO, 95% block-bootstrap CI)")
    if out["paired"]:
        for r in out["paired"]:
            r["A - B"] = f"{r['A']} - {r['B']}"
            r["saving diff (95% CI)"] = (f"{r['saving_diff_pp']:+.2f} "
                                         f"[{r['saving_ci_low']:+.2f},{r['saving_ci_high']:+.2f}]"
                                         + (" *" if r["saving_excludes_0"] else ""))
            r["miss diff (95% CI)"] = (f"{r['miss_diff_pp']:+.2f} "
                                       f"[{r['miss_ci_low']:+.2f},{r['miss_ci_high']:+.2f}]"
                                       + (" *" if r["miss_excludes_0"] else ""))
        show(out["paired"], ["zone", "A - B", "saving diff (95% CI)", "miss diff (95% CI)"],
             "Paired differences A - B in percentage points (* = CI excludes 0).\n"
             "  saving: + means A saves more; missed: - means A misses fewer")
        for r in out["paired"]:
            for k in ("A - B", "saving diff (95% CI)", "miss diff (95% CI)"):
                del r[k]
    for name, rows in out.items():
        if rows:
            write_csv(os.path.join(args.out, f"{name}.csv"), rows)

    if args.threshold_sweep:
        print("\nThreshold percentile sweep")
        sweep = []
        threshold_sweep(args.zones, args, sweep)
        write_csv(os.path.join(args.out, "threshold_sweep.csv"), sweep)


if __name__ == "__main__":
    main()
