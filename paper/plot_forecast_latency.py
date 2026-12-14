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
}
POLICIES = {
    "FIFO": ("#555555", "--"),
    "Hourly": ("#0072B2", "-."),
    "Pausable": ("#D55E00", "-"),
}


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
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False)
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


def latency_counts(seed):
    cfg = replace(BASE, seed=seed, carbon=zone_file("DE", 2024),
                  forecast="learned", policies=("Hourly", "Pausable"))
    rows, _ = simulate(cfg)
    counts = {policy: Counter() for policy in POLICIES}
    for row in rows:
        latency = row["completion_time"] - row["arrival"]
        counts[row["policy"]][latency] += 1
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


if __name__ == "__main__":
    plt = setup_matplotlib()
    plt.rcParams["pdf.fonttype"] = 42
    plot_forecasts(plt)
    plot_temporal(plt)
    plot_hardware(plt)
    plot_latency(plt)
