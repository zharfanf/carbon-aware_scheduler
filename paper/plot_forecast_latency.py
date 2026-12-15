"""Regenerate selected paper figures from the repository root."""
import csv
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import accumulate
from pathlib import Path

from evaluate import BASE, ZONE_STYLE, forecast_accuracy, setup_matplotlib, zone_file
from simulator import simulate

FIGURES = Path(__file__).resolve().parent / "figures"
ZONES = {"DE": "Germany", "FR": "France", "GB": "Great Britain", "CA": "California"}
METHODS = {
    "persistence": ("Persistence", "#555555", "--"),
    "profile": ("Profile", "#0072B2", "-."),
    "learned": ("Learned", "#D55E00", "-"),
    "weather": ("Learned + weather", "#009E73", ":"),
}
POLICIES = {
    "FIFO": ("#555555", "--"),
    "Hourly": ("#0072B2", "-."),
    "Pausable": ("#D55E00", "-"),
    "Pausable, 5% rule": ("#009E73", ":"),
}
START_NOW_GAIN = 0.05       # the start-now rule shown in the latency CDF


def plot_forecasts(plt):
    rows = forecast_accuracy(ZONES, 2024, tuple(METHODS))
    series = {}
    for row in rows:
        series.setdefault((row["zone"], row["method"]), []).append(row)
    fig, axes = plt.subplots(1, 4, figsize=(7.1, 2.4), sharey=True)
    for ax, (zone, name) in zip(axes, ZONES.items()):
        for method, (label, color, style) in METHODS.items():
            points = series[zone, method]
            ax.plot([p["hours_ahead"] for p in points], [p["mae_pct"] for p in points],
                    color=color, linestyle=style, label=label)
        ax.set_title(name)
        ax.set_xticks([1, 12, 24, 36, 48])
        ax.set_xlabel("Hours ahead")
    axes[0].set_ylim(bottom=0)
    axes[0].set_ylabel("MAE (% of zone mean)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(METHODS), frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.85))
    fig.savefig(FIGURES / "fig_forecast_accuracy.pdf")
    plt.close(fig)


def plot_temporal(plt):
    source = FIGURES.parent.parent / "results/eval/improve_summary.csv"
    with source.open(newline="") as file:
        rows = list(csv.DictReader(file))

    fig, axes = plt.subplots(2, 1, figsize=(7.15, 3.35), sharex=True)
    for zone, label in ZONES.items():
        series = sorted((r for r in rows if r["zone"] == zone), key=lambda r: int(r["x"]))
        if not series:
            raise ValueError(f"no temporal results for {zone}")
        x = [int(r["x"]) for r in series]
        settings = [r["setting"].replace(", ", "\n").replace("yesterday", "persistence")
                    for r in series]
        color, marker = ZONE_STYLE[zone]
        for ax, metric, ylabel in (
                (axes[0], "saving_pct", "CO₂ saved vs FIFO (%)"),
                (axes[1], "miss_pct", "Deadline misses (%)")):
            ax.errorbar(x, [float(r[metric]) for r in series],
                        yerr=[float(r[metric + "_sd"]) for r in series],
                        color=color, marker=marker, linestyle="none", markersize=4,
                        elinewidth=0.8, capsize=1.8, label=label)
            ax.set(ylabel=ylabel, ylim=(0, None))
    axes[1].set_xticks(x, settings, fontsize=7.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(FIGURES / "fig_improve.pdf")
    plt.close(fig)


def plot_hardware(plt):
    source = (FIGURES.parent.parent / "results/paper_6963f37/current_2024"
              / "heterogeneity_summary.csv")
    with source.open(newline="") as file:
        rows = {(r["scenario"], r["policy"]): r for r in csv.DictReader(file)
                if r["home_region"] == "all"}
    scenarios = {"uniform": "Uniform", "fast_in_DE": "Fast\nDE", "fast_in_FR": "Fast\nFR"}
    policies = {"local_fifo": ("FIFO", "#777777"),
                "earliest_finish": ("Earliest finish", "#0072B2"),
                "carbon_aware": ("Carbon-aware", "#009E73")}
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 2.1))
    for ax, metric, ylabel in zip(axes, ("emissions_kgco2", "miss_pct"),
                                  ("CO₂ (kg)", "Deadline misses (%)")):
        for offset, (policy, (label, color)) in enumerate(policies.items(), -1):
            values = [rows[scenario, policy] for scenario in scenarios]
            ax.bar([i + 0.24 * offset for i in range(3)], [float(r[metric]) for r in values],
                   yerr=[float(r[f"{metric}_sd"]) for r in values], width=0.24,
                   color=color, label=label, capsize=1.2, error_kw={"elinewidth": 0.7})
        ax.set_ylabel(ylabel, fontsize=8)
        ax.set_xticks(range(3), list(scenarios.values()), fontsize=7)
        ax.tick_params(axis="y", labelsize=7)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=7)
    fig.tight_layout(rect=(0, 0, 1, 0.89), pad=0.55)
    fig.savefig(FIGURES / "fig_heterogeneity.pdf")
    plt.close(fig)


TRACE_LOGS = {"HPC2N": "results/eval", "PIK IPLEX": "results/eval_pik"}
TRACE_BARS = {
    ("Hourly, learned", "Hourly"): ("Hourly, learned", "#0072B2"),
    ("Pausable, learned", "Pausable"): ("Pausable, learned", "#D55E00"),
    ("Best possible", "Optimal"): ("Offline bound", "#BBBBBB"),
    ("Best possible, pausing", "Optimal"): ("Offline bound, pausing", "#555555"),
}


def plot_traces(plt):
    """Savings on the two real job logs, per region: the best online policies
    against the offline bound with and without pausing."""
    root = FIGURES.parent.parent
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 2.3), sharey=True)
    for ax, (log, folder) in zip(axes, TRACE_LOGS.items()):
        rows = {}
        for exp in ("trace", "trace_bound"):
            with (root / folder / f"{exp}_summary.csv").open(newline="") as file:
                rows.update({(r["zone"], r["setting"], r["policy"]): r
                             for r in csv.DictReader(file)})
        n = len(TRACE_BARS)
        width = 0.8 / n
        for k, ((setting, policy), (label, color)) in enumerate(TRACE_BARS.items()):
            got = [rows[zone, setting, policy] for zone in ZONES]
            ax.bar([i + width * (k - (n - 1) / 2) for i in range(len(ZONES))],
                   [float(r["saving_pct"]) for r in got],
                   yerr=[float(r["saving_pct_sd"]) for r in got], width=width,
                   color=color, label=label, capsize=1.0, error_kw={"elinewidth": 0.6})
        ax.set_title(log, fontsize=8)
        ax.set_xticks(range(len(ZONES)), list(ZONES), fontsize=7)
        ax.tick_params(axis="y", labelsize=7)
    axes[0].set_ylabel("CO₂ saved vs FIFO (%)", fontsize=8)
    axes[0].set_ylim(bottom=0)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=7)
    fig.tight_layout(rect=(0, 0, 1, 0.8), pad=0.5)
    fig.savefig(FIGURES / "fig_traces.pdf")
    plt.close(fig)


def latency_counts(seed):
    cfg = replace(BASE, seed=seed, carbon=zone_file("DE", 2024),
                  forecast="learned", policies=("Hourly", "Pausable"))
    counts = {policy: Counter() for policy in POLICIES}
    runs = [(cfg, "")]
    # Pausable again with the start-now rule; its FIFO rows repeat the first run's.
    runs.append((replace(cfg, policies=("Pausable",), min_gain=START_NOW_GAIN),
                 ", 5% rule"))
    for run_cfg, suffix in runs:
        rows, _ = simulate(run_cfg)
        for row in rows:
            if suffix and row["policy"] == "FIFO":
                continue
            latency = row["completion_time"] - row["arrival"]
            counts[row["policy"] + suffix][latency] += 1
    return counts


def plot_latency(plt):
    counts = {policy: Counter() for policy in POLICIES}
    with ProcessPoolExecutor(max_workers=5) as pool:
        for run in pool.map(latency_counts, range(5)):
            for policy, counter in run.items():
                counts[policy].update(counter)

    fig, ax = plt.subplots(figsize=(3.45, 2.4))
    last_hour = max(max(counter) for counter in counts.values())
    with (FIGURES / "latency_cdf.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["policy", "latency_h", "jobs_at_latency", "fraction_completed"])
        for policy, (color, style) in POLICIES.items():
            hours = sorted(counts[policy])
            total = counts[policy].total()
            fractions = [n / total for n in accumulate(counts[policy][h] for h in hours)]
            writer.writerows((policy, h, counts[policy][h], f)
                             for h, f in zip(hours, fractions))
            ax.step([0, *hours, last_hour], [0, *fractions, 1], where="post", color=color,
                    linestyle=style, label=policy)
            quantiles = [next(h for h, f in zip(hours, fractions) if f >= q)
                         for q in (0.5, 0.9, 0.95)]
            print(f"{policy}: {total} jobs, p50/p90/p95 completion latency = {quantiles} h")
    ax.set(xlabel="Arrival-to-completion latency (h)", ylabel="Fraction of jobs",
           xlim=(0, None), ylim=(0, 1.02))
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_latency_cdf.pdf")
    plt.close(fig)


def plot_startnow(plt):
    """Pausable with the learned forecast against the start-now threshold."""
    source = FIGURES.parent.parent / "results/eval/startnow_summary.csv"
    with source.open(newline="") as file:
        rows = [r for r in csv.DictReader(file) if r["policy"] == "Pausable"]
    fig, axes = plt.subplots(3, 1, figsize=(3.45, 4.0), sharex=True)
    for zone, label in ZONES.items():
        series = sorted((r for r in rows if r["zone"] == zone), key=lambda r: float(r["x"]))
        if not series:
            raise ValueError(f"no start-now results for {zone}")
        x = [float(r["x"]) for r in series]
        color, marker = ZONE_STYLE[zone]
        for ax, metric in zip(axes, ("saving_pct", "miss_pct", "avg_delay_h")):
            ax.errorbar(x, [float(r[metric]) for r in series],
                        yerr=[float(r[metric + "_sd"]) for r in series],
                        color=color, marker=marker, markersize=3.5, linewidth=1.2,
                        elinewidth=0.7, capsize=1.5, label=label)
    for ax, ylabel in zip(axes, ("CO₂ saved (%)", "Deadline\nmisses (%)", "Mean start\ndelay (h)")):
        ax.set_ylabel(ylabel, fontsize=8)
        ax.set_ylim(bottom=0)
        ax.tick_params(labelsize=7)
    axes[-1].set_xticks(x)
    axes[-1].set_xlabel("Minimum forecast gain to defer (%)", fontsize=8)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, fontsize=7,
               handlelength=1.5, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.95), pad=0.5, h_pad=0.4)
    fig.savefig(FIGURES / "fig_startnow.pdf")
    plt.close(fig)


if __name__ == "__main__":
    import sys
    plt = setup_matplotlib()
    plt.rcParams["pdf.fonttype"] = 42
    # Pass figure names (forecasts temporal hardware startnow traces latency)
    # to redraw only those.
    chosen = set(sys.argv[1:]) or {"forecasts", "temporal", "hardware", "startnow",
                                   "traces", "latency"}
    for name, plot in (("forecasts", plot_forecasts), ("temporal", plot_temporal),
                       ("hardware", plot_hardware), ("startnow", plot_startnow),
                       ("traces", plot_traces), ("latency", plot_latency)):
        if name in chosen:
            plot(plt)
