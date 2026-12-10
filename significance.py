# significance.py
"""
Paired significance tests for the evaluation results.

Each comparison asks whether configuration A differs from configuration B
on a metric (CO2 saved, deadlines missed). Runs are paired: the same seed
(synthetic jobs) or quarter (trace jobs) and the same zone give A and B the
same jobs and carbon, so only the policy or setting differs. For each
comparison this reports, per zone and pooled over zones:

  diff       mean of A - B over the pairs (percentage points; hours for
             the average delay)
  ci95       95% confidence interval of that mean (t distribution)
  p          two-sided paired t-test
  p_holm     p adjusted with Holm's method over all comparisons of the same
             metric and scope (per zone, or pooled), as many are tested

With 5 seeds a single zone has little power; the pooled test (4 zones x 5
seeds = 20 pairs) is the main one. Pooling treats zones as independent
samples, which they are not quite (same jobs, different carbon), so read
pooled p-values as indicative.

    python significance.py                  # results/eval
    python significance.py results/eval_2023
or as part of `python evaluate.py --only stats`.
"""
import csv
import math
import os
import sys
from statistics import mean, stdev

# (name, metric, A, B), with A and B as (experiment, setting, policy).
# "Better" is A - B > 0 for saving_pct, A - B < 0 for miss_pct.
COMPARISONS = [
    ("profile vs yesterday forecast (Carbon-Min)",
     ("improve", "Carbon-Min, profile", "Carbon-Min"),
     ("improve", "Carbon-Min, yesterday", "Carbon-Min")),
    ("hour by hour vs on arrival (profile forecast)",
     ("improve", "Hourly, profile", "Hourly"),
     ("improve", "Carbon-Min, profile", "Carbon-Min")),
    ("learned vs profile forecast (Hourly)",
     ("improve", "Hourly, learned", "Hourly"),
     ("improve", "Hourly, profile", "Hourly")),
    ("pause and resume vs not (learned forecast)",
     ("improve", "Pausable, learned", "Pausable"),
     ("improve", "Hourly, learned", "Hourly")),
    ("pause and resume vs not (perfect forecast)",
     ("improve", "Pausable, perfect", "Pausable"),
     ("improve", "Hourly, perfect", "Hourly")),
    ("best possible vs Pausable, learned (gap left)",
     ("bound", "Best possible, pausing", "Optimal"),
     ("improve", "Pausable, learned", "Pausable")),
    ("best possible with vs without pausing",
     ("bound", "Best possible, pausing", "Optimal"),
     ("bound", "Best possible", "Optimal")),
    ("7 vs 1 days of history (Hourly)",
     ("history", "7 days", "Hourly"), ("history", "1 days", "Hourly")),
    ("14 vs 7 days of history (Hourly)",
     ("history", "14 days", "Hourly"), ("history", "7 days", "Hourly")),
    ("moving: region and time vs time only",
     ("spatial", "Europe", "both"), ("spatial", "Europe", "home")),
    ("moving: realistic vs free transfers",
     ("movecost", "realistic", "both"), ("movecost", "free", "both")),
    ("moving: heavy vs realistic transfers",
     ("movecost", "heavy", "both"), ("movecost", "realistic", "both")),
    ("moving: pausing vs not (learned forecast)",
     ("spatial_improve", "learned, pausing", "both"),
     ("spatial_improve", "learned", "both")),
    ("moving: learned vs profile forecast",
     ("spatial_improve", "learned", "both"),
     ("spatial_improve", "profile", "both")),
    ("trace: Pausable vs Hourly (learned forecast)",
     ("trace", "Pausable, learned", "Pausable"),
     ("trace", "Hourly, learned", "Hourly")),
    ("trace: Hourly, learned vs Carbon-Min, yesterday",
     ("trace", "Hourly, learned", "Hourly"),
     ("trace", "Carbon-Min, yesterday", "Carbon-Min")),
    ("trace: best possible with vs without pausing",
     ("trace_bound", "Best possible, pausing", "Optimal"),
     ("trace_bound", "Best possible", "Optimal")),
    ("trace: moving, region and time vs time only",
     ("trace_spatial", "learned", "both"), ("trace_spatial", "learned", "home")),
    ("start now unless 5% cleaner vs always wait (Hourly)",
     ("startnow", "Hourly, 5%", "Hourly"), ("startnow", "Hourly, 0%", "Hourly")),
    ("start now unless 10% cleaner vs always wait (Hourly)",
     ("startnow", "Hourly, 10%", "Hourly"), ("startnow", "Hourly, 0%", "Hourly")),
    ("start now unless 10% cleaner vs always wait (Pausable)",
     ("startnow", "Pausable, 10%", "Pausable"), ("startnow", "Pausable, 0%", "Pausable")),
    ("weather vs learned forecast (Hourly)",
     ("weather", "Hourly, weather", "Hourly"), ("weather", "Hourly, learned", "Hourly")),
    ("weather vs learned forecast (Pausable)",
     ("weather", "Pausable, weather", "Pausable"),
     ("weather", "Pausable, learned", "Pausable")),
]
METRICS = ("saving_pct", "miss_pct", "avg_delay_h")


def t_ppf(q, df):
    """Quantile of Student's t (scipy if available, else a close
    approximation good to about 1% for df >= 3)."""
    try:
        from scipy.stats import t
        return float(t.ppf(q, df))
    except ImportError:
        z = 1.959963984540054 if q == 0.975 else math.sqrt(2) * _erfinv(2 * q - 1)
        g1 = (z ** 3 + z) / 4
        g2 = (5 * z ** 5 + 16 * z ** 3 + 3 * z) / 96
        return z + g1 / df + g2 / df ** 2


def _erfinv(y):
    a = 0.147
    ln = math.log(1 - y * y)
    first = 2 / (math.pi * a) + ln / 2
    return math.copysign(math.sqrt(math.sqrt(first ** 2 - ln / a) - first), y)


def t_sf2(t_stat, df):
    """Two-sided p-value of a t statistic."""
    try:
        from scipy.stats import t
        return float(2 * t.sf(abs(t_stat), df))
    except ImportError:              # normal approximation
        return math.erfc(abs(t_stat) / math.sqrt(2))


def paired(diffs):
    """(mean, ci_low, ci_high, p) of paired differences."""
    n = len(diffs)
    m = mean(diffs)
    if n < 2:
        return m, float("nan"), float("nan"), float("nan")
    sd = stdev(diffs)
    if sd == 0:
        return m, m, m, (1.0 if m == 0 else 0.0)
    se = sd / math.sqrt(n)
    half = t_ppf(0.975, n - 1) * se
    return m, m - half, m + half, t_sf2(m / se, n - 1)


def holm(pvalues):
    """Holm-adjusted p-values, in the input order (NaN stays NaN)."""
    idx = sorted((i for i, p in enumerate(pvalues) if p == p), key=lambda i: pvalues[i])
    adjusted = list(pvalues)
    running = 0.0
    for rank, i in enumerate(idx):
        running = max(running, min(1.0, (len(idx) - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def load_runs(folder):
    """All *_runs.csv rows, keyed by (experiment, setting, policy)."""
    by_config = {}
    for name in sorted(os.listdir(folder)):
        if not name.endswith("_runs.csv"):
            continue
        with open(os.path.join(folder, name), newline="") as f:
            for r in csv.DictReader(f):
                key = (r["experiment"], r["setting"], r["policy"])
                by_config.setdefault(key, {})[(r["zone"], r["seed"])] = r
    return by_config


def run_tests(folder, comparisons=COMPARISONS, metrics=METRICS):
    """Returns result rows (one per comparison, metric and scope), with
    Holm-adjusted p-values. Comparisons whose runs are missing are left out."""
    runs = load_runs(folder)
    rows = []
    for name, a, b in comparisons:
        ra, rb = runs.get(a), runs.get(b)
        if not ra or not rb:
            continue
        pairs = sorted(set(ra) & set(rb))
        if not pairs:
            continue
        zones = list(dict.fromkeys(z for z, _ in pairs))
        for metric in metrics:
            if any(metric not in r for r in (ra[pairs[0]], rb[pairs[0]])):
                continue                    # older run files lack this metric
            diffs = {z: [float(ra[k][metric]) - float(rb[k][metric])
                         for k in pairs if k[0] == z] for z in zones}
            scopes = [(z, d) for z, d in diffs.items()]
            if len(zones) > 1:
                scopes.append(("pooled", [x for d in diffs.values() for x in d]))
            for scope, d in scopes:
                m, lo, hi, p = paired(d)
                rows.append({"comparison": name, "metric": metric, "scope": scope,
                             "n": len(d), "diff": round(m, 3), "ci_low": round(lo, 3),
                             "ci_high": round(hi, 3), "p": p})
    for metric in metrics:
        for pooled in (True, False):
            group = [r for r in rows if r["metric"] == metric
                     and (r["scope"] == "pooled") == pooled]
            for r, adj in zip(group, holm([r["p"] for r in group])):
                r["p_holm"] = adj
    for r in rows:
        r["p"] = _fmt_p(r["p"])
        r["p_holm"] = _fmt_p(r["p_holm"])
    return rows


def _fmt_p(p):
    return "" if p != p else float(f"{p:.3g}")


def _stars(p):
    if p == "":
        return ""
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


def print_tests(rows):
    print("\nstats: paired differences A - B (percentage points), 95% CI, "
          "Holm-adjusted p\n  (* p<0.05, ** p<0.01, *** p<0.001; saving: "
          "+ is better for A; missed and delay (h): - is better for A)")
    for metric, label in (("saving_pct", "CO2 saved"), ("miss_pct", "missed"),
                          ("avg_delay_h", "average delay (h)")):
        if not any(r["metric"] == metric for r in rows):
            continue
        print(f"\n  {label}")
        print(f"  {'comparison':50s} {'pooled':>26s}   per zone")
        for name in dict.fromkeys(r["comparison"] for r in rows):
            got = [r for r in rows if r["comparison"] == name and r["metric"] == metric]
            if not got:
                continue
            pooled = [r for r in got if r["scope"] == "pooled"]
            zones = [r for r in got if r["scope"] != "pooled"]
            main = pooled[0] if pooled else zones[0]
            cell = (f"{main['diff']:+6.2f} [{main['ci_low']:+.2f},{main['ci_high']:+.2f}]"
                    f"{_stars(main['p_holm']):3s}")
            per = "  ".join(f"{r['scope']} {r['diff']:+.2f}{_stars(r['p_holm'])}"
                            for r in zones) if pooled else f"(n={main['n']})"
            print(f"  {name:50s} {cell:>26s}   {per}")


def write_tests(folder, rows):
    path = os.path.join(folder, "stats_tests.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return path


def main():
    folder = sys.argv[1] if len(sys.argv) > 1 else os.path.join("results", "eval")
    rows = run_tests(folder)
    if not rows:
        sys.exit(f"no matching runs in {folder}")
    print_tests(rows)
    print(f"\nWritten to {write_tests(folder, rows)}")


if __name__ == "__main__":
    main()
