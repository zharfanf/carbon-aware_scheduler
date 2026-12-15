# reproduce.py
"""
Re-run every experiment behind the paper, in order, then the significance
tests and the figures. Each step is skipped when its results already exist,
so the script can be stopped and started again.

    python reproduce.py                 # everything (about a day on 16 cores)
    python reproduce.py --workers 8     # fewer processes (less memory)
    python reproduce.py --dry-run       # list the steps and what is done

The carbon, weather and HPC2N files are in data/. The PIK IPLEX log is
downloaded on first use (10 MB, Parallel Workloads Archive). Results go to
results/eval (2024), results/eval_2023, results/eval_pik and
results/extra_learned; paper figures to paper/figures.
"""
import argparse
import os
import subprocess
import sys
import urllib.request

PIK = "data/traces/PIK-IPLEX-2009-1.swf.gz"
PIK_URL = ("https://www.cs.huji.ac.il/labs/parallel/workload/l_pik_iplex/"
           "PIK-IPLEX-2009-1.swf.gz")
ZONES = ("DE", "FR", "GB", "CA")
# One-region and spatial experiments of evaluate.py (the bound runs on few
# processes, since each linear program needs several GB).
SYNTHETIC = ("pitfalls", "reserve", "slack", "forecast", "load", "improve",
             "history", "spatial", "movecost", "spatial_improve",
             "spatial_history", "startnow", "weather", "movable", "spatial_extra")
TRACE = ("trace", "trace_bound", "trace_spatial", "trace_stretch", "trace_extra")


def steps(workers):
    py = sys.executable
    out = []
    for year, folder in ((2024, "results/eval"), (2023, "results/eval_2023")):
        exps = SYNTHETIC + ("bound",) + TRACE if year == 2024 else \
            ("improve", "history", "bound", "startnow", "weather", "trace",
             "trace_bound", "trace_spatial")
        for exp in exps:
            out.append((f"{year} {exp}", f"{folder}/{exp}_runs.csv",
                        [py, "evaluate.py", "--year", str(year), "--only", exp,
                         "--workers", str(workers)]))
        out.append((f"{year} accuracy", f"{folder}/forecast_accuracy.csv",
                    [py, "evaluate.py", "--year", str(year), "--only", "accuracy"]))
    # PIK IPLEX: one region at a time (its runs are long), merged below.
    for zone in ZONES:
        for exp in ("trace", "trace_bound", "trace_stretch", "trace_extra"):
            w = 1 if exp == "trace_bound" else workers
            out.append((f"PIK {zone} {exp}", f"results/eval_pik_{zone}/{exp}_runs.csv",
                        [py, "evaluate.py", "--trace", "pik", "--only", exp,
                         "--zones", zone, "--workers", str(w),
                         "--out", f"results/eval_pik_{zone}"]))
    out.append(("PIK trace_spatial", "results/eval_pik/trace_spatial_runs.csv",
                [py, "evaluate.py", "--trace", "pik", "--only", "trace_spatial",
                 "--workers", str(min(workers, 4))]))
    # Block-bootstrap intervals (extra_eval.py), one process per region.
    for zone in ZONES:
        out.append((f"bootstrap {zone}", f"results/extra_learned/{zone}/paired.csv",
                    [py, "extra_eval.py", "--forecast", "learned", "--policies",
                     "Hourly", "Pausable", "--seeds", "5", "--zones", zone,
                     "--out", f"results/extra_learned/{zone}"]))
    return out


def merge_pik():
    """Combine the per-region PIK results into results/eval_pik."""
    sys.path.insert(0, os.getcwd())
    import evaluate as E
    for exp in ("trace", "trace_bound", "trace_stretch", "trace_extra"):
        parts = [f"results/eval_pik_{z}/{exp}_runs.csv" for z in ZONES]
        if all(os.path.exists(p) for p in parts):
            rows = [r for p in parts for r in E.read_csv(p)]
            E.write_csv(f"results/eval_pik/{exp}_runs.csv", rows)
            E.write_csv(f"results/eval_pik/{exp}_summary.csv", E.summarise_runs(rows))


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    if not os.path.exists(PIK) and not args.dry_run:
        print(f"downloading {PIK_URL}")
        os.makedirs(os.path.dirname(PIK), exist_ok=True)
        urllib.request.urlretrieve(PIK_URL, PIK)
    for name, done, cmd in steps(args.workers):
        if os.path.exists(done):
            print(f"[done] {name}")
            continue
        print(f"[run ] {name}: {' '.join(cmd[1:])}", flush=True)
        if not args.dry_run:
            subprocess.run(cmd, check=True)
    if args.dry_run:
        return
    merge_pik()
    py = sys.executable
    for cmd in ([py, "evaluate.py", "--only", "stats"],
                [py, "evaluate.py", "--year", "2023", "--only", "stats"],
                [py, "evaluate.py", "--trace", "pik", "--only", "stats"],
                [py, "evaluate.py", "--plot-only"],
                [py, "paper/plot_forecast_latency.py"]):
        print(f"[run ] {' '.join(cmd[1:])}", flush=True)
        subprocess.run(cmd, check=True, env={**os.environ, "PYTHONPATH": os.getcwd()})


if __name__ == "__main__":
    main()
