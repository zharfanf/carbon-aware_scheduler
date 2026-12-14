"""Compare routing policies on the same workloads with swapped regional hardware."""
import argparse
import csv
import sys
from datetime import date

from simulator import Config
from spatial import HardwareProfile, MOVE_COSTS, run_spatial


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--day", type=date.fromisoformat, default=date(2024, 3, 4))
    parser.add_argument("--days", type=int, default=7)
    parser.add_argument("--jobs", type=int, default=100, help="synthetic jobs per region per day")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--trace", help="SWF trace to replay in place of synthetic jobs")
    parser.add_argument("--cores", type=int, help="reference machine cores (16 synthetic, 360 trace)")
    parser.add_argument("--fast-cores", type=int, help="fast machine cores (defaults to reference)")
    parser.add_argument("--fast-runtime", type=float, default=0.5)
    parser.add_argument("--fast-power", type=float, default=1.5)
    parser.add_argument("--guest-reserve", type=int, default=6)
    parser.add_argument("--move-cost", choices=MOVE_COSTS, default="realistic")
    parser.add_argument("--out", default="-", help="CSV path (default: standard output)")
    args = parser.parse_args()
    cores = args.cores if args.cores is not None else (360 if args.trace else 16)
    fast_cores = args.fast_cores if args.fast_cores is not None else cores
    try:
        reference = HardwareProfile(cores)
        fast = HardwareProfile(fast_cores, args.fast_runtime, args.fast_power)
        if args.guest_reserve < 0:
            raise ValueError("guest reserve must be nonnegative")
        rows = evaluate(args, reference, fast)
    except ValueError as exc:
        parser.error(str(exc))
    if args.out == "-":
        write_csv(sys.stdout, rows)
    else:
        with open(args.out, "w", newline="") as out:
            write_csv(out, rows)


def evaluate(args, reference, fast):
    zones = ("DE", "FR")
    scenarios = {
        "uniform": (reference, reference),
        "fast_in_DE": (fast, reference),
        "fast_in_FR": (reference, fast),
    }
    policies = {"FIFO": "local_fifo", "earliest": "earliest_finish", "both": "carbon_aware"}
    rows = []
    for seed in args.seeds:
        cfgs = [
            Config(carbon=f"data/em_{zone}_{args.day.year}_hourly.csv",
                   day=args.day, days=args.days, num_jobs=args.jobs,
                   seed=seed, cores=reference.cores, slack="realistic", forecast="profile",
                   trace=args.trace, trace_skip_days=i * ((args.days + 7) // 7 * 7))
            for i, zone in enumerate(zones)
        ]
        for scenario, profiles in scenarios.items():
            metrics = run_spatial(cfgs, modes=("earliest", "both"), profiles=profiles,
                                  guest_reserve=args.guest_reserve,
                                  cost=MOVE_COSTS[args.move_cost])
            for mode, result in metrics.items():
                for origin, value in zip(("all", *zones), (result, *result["by_origin"])):
                    rows.append({
                        "scenario": scenario, "seed": seed, "policy": policies[mode],
                        "home_region": origin, "jobs": value["n"],
                        "emissions_gco2": value["emissions"], "saving_pct": value["saving_pct"],
                        "miss_pct": value["miss_pct"],
                    })
    return rows


def write_csv(out, rows):
    writer = csv.DictWriter(out, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
