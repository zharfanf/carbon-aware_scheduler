# Carbon-aware scheduler paper figures

Code revision `6963f370753e5c55094dbe120b6c956af54db857`. Figures are provided as vector PDFs and 300-dpi PNGs. CSVs contain the underlying runs and summaries.

| Folder | Data and provenance |
|---|---|
| `archived_2024/` | Re-rendered from the 2024 benchmark CSVs committed with this revision. Includes the full experiment suite and the cross-year figure. |
| `eval_2023/` | Re-rendered from the committed 2023 holdout benchmark CSVs. |
| `current_2024/` | Fresh full-period runs on this revision. Temporal scheduling, forecast accuracy, and hardware heterogeneity have completed. Additional full-period replications write into this folder as they complete. |
| `validation/` | Fresh 28-day runs. The hardware test begins March 4 and uses five seeds. The scheduler cross-check starts January 2 with two seeds for synthetic jobs. |

## Figure guide

- `fig_improve` and `fig_tradeoff` show the temporal-scheduling tradeoff between emissions saved versus FIFO and deadline misses.
- `fig_spatial` compares time-only, region-only, and combined shifting with realistic transfer costs. `fig_movecost` varies the modeled cost of transferring inputs.
- `fig_trace` and `fig_trace_spatial` show the results for replayed HPC2N jobs. Variation is across quarters for full-period trace runs.
- `fig_holdout` compares 2023 and 2024 using the archived benchmark runs.
- `fig_heterogeneity` compares local FIFO, earliest-finish routing, and carbon-aware routing under uniform hardware and with the same faster hardware placed in Germany or France. `fig_heterogeneity_by_origin` splits results by the job's home region.

For the hardware experiment, each region has 16 cores and 100 synthetic jobs per day. The faster hardware takes half the reference runtime, rounded up to one-hour slots, and draws 1.5 times the reference active power. Transfers use the simulator's realistic cost setting. Error bars give one sample standard deviation across seeds. The plots use absolute modeled emissions because the FIFO reference changes when the hardware changes.

All emissions are modeled using historical grid carbon intensity. Hardware runtime and power multipliers are scenario assumptions.

## Fresh full-period results

The 2024 temporal benchmark reproduced the archived savings and deadline-miss
rates across all 36 configuration/region combinations. Forecast mean absolute
error also matched the archived values for all 768 method/region/horizon
combinations.

The hardware benchmark covers January 2 through December 29, 2024, with 72,600
jobs per seed across Germany and France. The results below are for carbon-aware
routing and average five seeds.

| Hardware placement | Modeled emissions (kg CO₂) | Deadline misses |
|---|---:|---:|
| Uniform | 3,096.8 | 2.21% |
| Faster in Germany | 3,140.1 | 1.39% |
| Faster in France | 2,800.4 | 0.24% |

With the same faster hardware in France instead of Germany, modeled emissions
fell by 10.8% and deadline misses fell by 1.16 percentage points. Earliest-finish
routing missed 0.10% under either heterogeneous hardware placement. This
comparison shows the emissions and deadline tradeoff under the assumed
hardware profiles.

## Reproduce the hardware figures

From the repository root with the project dependencies installed:

```sh
paper=results/paper_6963f37
python heterogeneity.py --day 2024-01-02 --days 363 --seeds 42 43 44 45 46 \
  --out "$paper/current_2024/heterogeneity_runs.csv"
PYTHONPATH=. python "$paper/plot_heterogeneity.py" "$paper/current_2024"
```

The supplied PDF exporter reads the evaluation CSVs in the selected folder and
writes PNG and PDF pairs. For example:

```sh
PYTHONPATH=. python "$paper/export_figures.py" --year 2024 --out "$paper/archived_2024"
```
