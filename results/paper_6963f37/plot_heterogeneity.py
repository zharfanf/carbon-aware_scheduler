import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path

import evaluate

parser = argparse.ArgumentParser()
parser.add_argument("folder", type=Path)
args = parser.parse_args()
folder = args.folder
plt = evaluate.setup_matplotlib()
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42

scenarios = {"uniform": "Uniform\nhardware", "fast_in_DE": "Faster in\nGermany",
             "fast_in_FR": "Faster in\nFrance"}
policies = {"local_fifo": ("Local FIFO", "#808080"),
            "earliest_finish": ("Earliest finish", "#0072B2"),
            "carbon_aware": ("Carbon-aware", "#009E73")}
groups = defaultdict(list)
with (folder / "heterogeneity_runs.csv").open(newline="") as file:
    for row in csv.DictReader(file):
        groups[row["scenario"], row["policy"], row["home_region"]].append(row)

summary = []
for (scenario, policy, origin), rows in groups.items():
    record = {"scenario": scenario, "policy": policy, "home_region": origin,
              "seeds": len(rows), "jobs_per_seed": rows[0]["jobs"]}
    for key, source, factor in (("emissions_kgco2", "emissions_gco2", 0.001),
                                ("miss_pct", "miss_pct", 1.0)):
        vals = [float(row[source]) * factor for row in rows]
        record[key] = statistics.mean(vals)
        record[f"{key}_sd"] = statistics.stdev(vals) if len(vals) > 1 else 0.0
    summary.append(record)
with (folder / "heterogeneity_summary.csv").open("w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=list(summary[0]))
    writer.writeheader()
    writer.writerows(summary)

labels = [("emissions_kgco2", "Modeled emissions (kg CO₂)"),
          ("miss_pct", "Jobs missing deadlines (%)")]
for scopes, stem in [(("all",), "fig_heterogeneity"),
                     (("DE", "FR"), "fig_heterogeneity_by_origin")]:
    fig, axes = plt.subplots(len(scopes), 2, figsize=(7.2, 1.2 + 2.05 * len(scopes)),
                             squeeze=False, sharey="col")
    lookup = {(r["scenario"], r["policy"], r["home_region"]): r for r in summary}
    width = 0.25
    for i, scope in enumerate(scopes):
        for ax, (metric, label) in zip(axes[i], labels):
            for offset, (policy, (name, color)) in enumerate(policies.items(), -1):
                records = [lookup[s, policy, scope] for s in scenarios]
                ax.bar([j + offset * width for j in range(3)], [r[metric] for r in records],
                       yerr=[r[f"{metric}_sd"] for r in records], width=width,
                       label=name, color=color, capsize=2, error_kw={"elinewidth": 0.8})
            ax.set_xticks(range(3), list(scenarios.values()))
            ax.set_ylabel(label)
            if scope != "all":
                ax.set_title({"DE": "Jobs originating in Germany",
                              "FR": "Jobs originating in France"}[scope])
            ax.set_ylim(bottom=0)
    handles, legend = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, legend, loc="upper center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.88 if len(scopes) == 1 else 0.94))
    for ext in ("pdf", "png"):
        fig.savefig(folder / f"{stem}.{ext}")
    plt.close(fig)
