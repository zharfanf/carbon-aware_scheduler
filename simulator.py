import argparse
import csv
import sys

from generate_jobs import generate_jobs
from scheduler import (
    fifo_schedule,
    threshold_schedule,
    carbon_min_schedule,
    make_timeline,
)


# Synthetic fallback curve (gCO2/kWh), used when --carbon is not given.
SYNTHETIC_CARBON = [
    400, 390, 380, 370, 360, 350,
    340, 330, 350, 400, 450, 500,
    520, 500, 450, 400, 350, 300,
    250, 200, 180, 220, 280, 350,
]

SYNTHETIC_THRESHOLD = 300        # absolute gCO2/kWh, for the synthetic curve
DEFAULT_THRESHOLD_PCT = 30       # percentile of the day, for real data

POLICIES = ["FIFO", "Threshold", "Carbon-Min"]
TYPES = ["IoT", "Web", "Multimedia", "DataAnalytics", "ML"]

FIELDNAMES = [
    "job_id", "type", "policy", "arrival", "runtime", "slack", "deadline",
    "start_time", "completion_time", "delay", "emissions_gco2",
    "deadline_miss",
]


def load_carbon_day(path, day):
    """Return the 24 hourly values for `day` (YYYY-MM-DD, UTC) from a CSV
    with columns datetime_utc, carbon_intensity_gco2_kwh."""
    values = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            if row["datetime_utc"].startswith(day):
                values.append(float(row["carbon_intensity_gco2_kwh"]))
    if len(values) != 24:
        sys.exit(f"error: {path} has {len(values)} hours for {day}, need 24")
    return values


def percentile(values, pct):
    """Nearest-rank percentile."""
    ordered = sorted(values)
    k = max(0, min(len(ordered) - 1, round(pct / 100 * len(ordered)) - 1))
    return ordered[k]


def parse_args():
    p = argparse.ArgumentParser(description="Carbon-aware scheduling simulator")
    p.add_argument("num_jobs", type=int, help="number of jobs to generate")
    p.add_argument("--seed", type=int, default=42, help="job generator seed")
    p.add_argument("--cores", type=int, default=1,
                   help="parallel cores available each hour (default 1)")
    p.add_argument("--carbon", metavar="CSV",
                   help="hourly carbon CSV, e.g. data/uk_2024_hourly.csv "
                        "(default: built-in synthetic curve)")
    p.add_argument("--day", metavar="YYYY-MM-DD",
                   help="UTC day to take from --carbon")
    t = p.add_mutually_exclusive_group()
    t.add_argument("--threshold", type=float,
                   help="absolute Threshold-policy cutoff in gCO2/kWh")
    t.add_argument("--threshold-pct", type=float,
                   help="Threshold-policy cutoff as a percentile of the day's "
                        f"carbon (default {DEFAULT_THRESHOLD_PCT} with --carbon)")
    p.add_argument("--out", default="results.csv", help="output CSV path")
    args = p.parse_args()
    if args.carbon and not args.day:
        p.error("--day is required with --carbon")
    if args.day and not args.carbon:
        p.error("--day needs --carbon")
    if args.cores < 1:
        p.error("--cores must be >= 1")
    return args


def record_result(results, job, policy, start_time, emissions, deadline_miss):
    if start_time is None:
        completion_time = None
        delay = None
    else:
        completion_time = start_time + job["runtime"]
        delay = start_time - job["arrival"]

    results.append({
        "job_id": job["id"],
        "type": job["type"],
        "policy": policy,
        "arrival": job["arrival"],
        "runtime": job["runtime"],
        "slack": job["slack"],
        "deadline": job["deadline"],
        "start_time": start_time,
        "completion_time": completion_time,
        "delay": delay,
        "emissions_gco2": emissions if emissions is not None else 0.0,
        "deadline_miss": deadline_miss,
    })


def run_policy(results, policy_name, policy_fn, jobs, carbon_intensity,
               threshold, cores):
    timeline = make_timeline(len(carbon_intensity), cores)
    for job in jobs:
        if policy_fn is threshold_schedule:
            start, em, miss = policy_fn(
                job, carbon_intensity, timeline, threshold=threshold
            )
        else:
            start, em, miss = policy_fn(job, carbon_intensity, timeline)
        record_result(results, job, policy_name, start, em, miss)


def print_summary(results):
    print("\n--- Summary ---")
    for policy in POLICIES:
        policy_results = [r for r in results if r["policy"] == policy]

        total_emissions = sum(r["emissions_gco2"] for r in policy_results)
        valid_delays = [r["delay"] for r in policy_results if r["delay"] is not None]
        average_delay = sum(valid_delays) / len(valid_delays) if valid_delays else 0.0
        deadline_misses = sum(r["deadline_miss"] for r in policy_results)

        print(f"\n{policy}")
        print(f"Total emissions: {total_emissions:.2f} gCO2")
        print(f"Average delay:   {average_delay:.2f} hours")
        print(f"Deadline misses: {deadline_misses}")

        # Per-class breakdown
        print(f"  {'type':15s} {'n':>3s} {'emissions':>11s} {'avg_delay':>10s} {'misses':>6s}")
        for t in TYPES:
            sub = [r for r in policy_results if r["type"] == t]
            if not sub:
                continue
            em = sum(r["emissions_gco2"] for r in sub)
            dl = [r["delay"] for r in sub if r["delay"] is not None]
            avg_d = sum(dl) / len(dl) if dl else 0.0
            ms = sum(r["deadline_miss"] for r in sub)
            print(f"  {t:15s} {len(sub):>3d} {em:>9.1f}g {avg_d:>8.2f}h {ms:>6d}")


def main():
    args = parse_args()

    if args.carbon:
        carbon_intensity = load_carbon_day(args.carbon, args.day)
        source = f"{args.carbon} @ {args.day} (UTC)"
    else:
        carbon_intensity = SYNTHETIC_CARBON
        source = "built-in synthetic curve"

    if args.threshold is not None:
        threshold = args.threshold
        how = "absolute"
    elif args.threshold_pct is not None or args.carbon:
        pct = args.threshold_pct if args.threshold_pct is not None else DEFAULT_THRESHOLD_PCT
        threshold = percentile(carbon_intensity, pct)
        how = f"{pct:g}th percentile of day"
    else:
        threshold = SYNTHETIC_THRESHOLD
        how = "absolute"

    print(f"Carbon:    {source}")
    print(f"           min {min(carbon_intensity):g}, max {max(carbon_intensity):g}, "
          f"mean {sum(carbon_intensity) / 24:.1f} gCO2/kWh")
    print(f"Threshold: {threshold:g} gCO2/kWh ({how})")
    print(f"Jobs:      {args.num_jobs} (seed {args.seed})")
    print(f"Cores:     {args.cores}")

    jobs = generate_jobs(args.num_jobs, seed=args.seed)

    results = []
    run_policy(results, "FIFO", fifo_schedule, jobs, carbon_intensity, threshold, args.cores)
    run_policy(results, "Threshold", threshold_schedule, jobs, carbon_intensity, threshold, args.cores)
    run_policy(results, "Carbon-Min", carbon_min_schedule, jobs, carbon_intensity, threshold, args.cores)

    with open(args.out, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(results)

    print_summary(results)
    print(f"\nResults written to {args.out}")


if __name__ == "__main__":
    main()
