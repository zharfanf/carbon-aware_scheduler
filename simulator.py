import argparse
import csv
import sys
from datetime import datetime, timedelta

from generate_jobs import generate_jobs
from scheduler import (
    fifo_schedule,
    threshold_schedule,
    carbon_min_schedule,
    late_schedule,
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
    "deadline_miss", "lateness",
]


def load_carbon_day(path, day):
    """Return hourly values from 00:00 UTC on `day` (YYYY-MM-DD) up to the end
    of the CSV or its first gap. The first 24 values are the day itself.

    CSV columns: datetime_utc, carbon_intensity_gco2_kwh.
    """
    with open(path, newline="") as f:
        by_hour = {r["datetime_utc"]: float(r["carbon_intensity_gco2_kwh"])
                   for r in csv.DictReader(f)}
    try:
        t = datetime.strptime(day, "%Y-%m-%d")
    except ValueError:
        sys.exit(f"error: --day must be YYYY-MM-DD, got {day!r}")
    values = []
    while (stamp := f"{t:%Y-%m-%dT%H:00:00Z}") in by_hour:
        values.append(by_hour[stamp])
        t += timedelta(hours=1)
    if len(values) < 24:
        sys.exit(f"error: {path} does not have all 24 hours for {day}")
    return values


def extend_trace(values, hours):
    """Cut or pad `values` to `hours`, padding by repeating the first day."""
    return [values[h] if h < len(values) else values[h % 24]
            for h in range(hours)]


def load_carbon_latest(path):
    """Return (values, first, last) for the newest 24 hours in the CSV.

    Values are indexed by UTC hour of day, because job arrivals are hours of
    the day. A window crossing midnight therefore joins two calendar days.
    """
    with open(path, newline="") as f:
        rows = sorted(
            (datetime.strptime(r["datetime_utc"], "%Y-%m-%dT%H:%M:%SZ"),
             float(r["carbon_intensity_gco2_kwh"]))
            for r in csv.DictReader(f)
        )[-24:]
    if len(rows) != 24 or rows[-1][0] - rows[0][0] != timedelta(hours=23):
        sys.exit(f"error: the newest 24 hours in {path} are incomplete")
    values = [v for _, v in sorted(rows, key=lambda r: r[0].hour)]
    return values, rows[0][0], rows[-1][0]


def percentile(values, pct):
    """Nearest-rank percentile."""
    ordered = sorted(values)
    k = max(0, min(len(ordered) - 1, round(pct / 100 * len(ordered)) - 1))
    return ordered[k]


def parse_args():
    p = argparse.ArgumentParser(description="Carbon-aware scheduling simulator")
    p.add_argument("num_jobs", type=int, help="number of jobs to generate")
    p.add_argument("--seed", type=int, default=42, help="job generator seed")
    p.add_argument("--arrival-model", choices=("diurnal", "poisson"), default="diurnal",
                   help="class-specific arrivals or Poisson arrivals conditioned on the job count")
    p.add_argument("--cores", type=int, default=1,
                   help="parallel cores available each hour (default 1)")
    p.add_argument("--carbon", metavar="CSV",
                   help="hourly carbon CSV, e.g. data/uk_2024_hourly.csv "
                        "(default: built-in synthetic curve)")
    d = p.add_mutually_exclusive_group()
    d.add_argument("--day", metavar="YYYY-MM-DD",
                   help="UTC day to take from --carbon")
    d.add_argument("--latest", action="store_true",
                   help="use the newest 24 hours in --carbon")
    t = p.add_mutually_exclusive_group()
    t.add_argument("--threshold", type=float,
                   help="absolute Threshold-policy cutoff in gCO2/kWh")
    t.add_argument("--threshold-pct", type=float,
                   help="Threshold-policy cutoff as a percentile of the day's "
                        f"carbon (default {DEFAULT_THRESHOLD_PCT} with --carbon)")
    p.add_argument("--out", default="results.csv", help="output CSV path")
    args = p.parse_args()
    if args.carbon and not (args.day or args.latest):
        p.error("--carbon needs --day or --latest")
    if (args.day or args.latest) and not args.carbon:
        p.error("--day and --latest need --carbon")
    if args.cores < 1:
        p.error("--cores must be >= 1")
    return args


def record_result(results, job, policy, start_time, emissions, deadline_miss):
    completion_time = start_time + job["runtime"]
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
        "delay": start_time - job["arrival"],
        "emissions_gco2": emissions,
        "deadline_miss": deadline_miss,
        "lateness": max(0, completion_time - job["deadline"]),
    })


def run_policy(results, policy_name, policy_fn, jobs, carbon_intensity,
               threshold, cores):
    timeline = make_timeline(len(carbon_intensity), cores)
    placed = {}

    # Pass 1: place every job that can meet its deadline.
    for job in jobs:
        if policy_fn is threshold_schedule:
            placed[job["id"]] = policy_fn(
                job, carbon_intensity, timeline, threshold=threshold
            )
        else:
            placed[job["id"]] = policy_fn(job, carbon_intensity, timeline)

    # Pass 2: run the missed jobs late, in whatever capacity is left.
    for job in jobs:
        if placed[job["id"]][0] is None:
            placed[job["id"]] = late_schedule(job, carbon_intensity, timeline)

    for job in jobs:
        record_result(results, job, policy_name, *placed[job["id"]])


def mean(values):
    return sum(values) / len(values) if values else 0.0


def print_summary(results):
    print("\n--- Summary (all jobs run; late jobs included) ---")
    baseline = sum(r["emissions_gco2"] for r in results if r["policy"] == "FIFO")
    for policy in POLICIES:
        rows = [r for r in results if r["policy"] == policy]
        total = sum(r["emissions_gco2"] for r in rows)
        late = [r["lateness"] for r in rows if r["deadline_miss"]]
        saving = 100 * (1 - total / baseline) if baseline else 0.0

        print(f"\n{policy}")
        print(f"Total emissions: {total:.2f} gCO2 ({saving:.1f}% saved vs FIFO)")
        print(f"Average delay:   {mean([r['delay'] for r in rows]):.2f} hours")
        print(f"Deadline misses: {len(late)} "
              f"(late by {mean(late):.1f} h on average, {max(late, default=0)} h at most)")

        # Per-class breakdown
        print(f"  {'type':15s} {'n':>3s} {'emissions':>11s} {'avg_delay':>10s} {'misses':>6s}")
        for t in TYPES:
            sub = [r for r in rows if r["type"] == t]
            if not sub:
                continue
            em = sum(r["emissions_gco2"] for r in sub)
            ms = sum(r["deadline_miss"] for r in sub)
            print(f"  {t:15s} {len(sub):>3d} {em:>10.1f}g "
                  f"{mean([r['delay'] for r in sub]):>9.2f}h {ms:>6d}")


def main():
    args = parse_args()

    if args.latest:
        trace, first, last = load_carbon_latest(args.carbon)
        source = f"{args.carbon} @ {first:%Y-%m-%d %H:%M} .. {last:%Y-%m-%d %H:%M} (UTC)"
    elif args.carbon:
        trace = load_carbon_day(args.carbon, args.day)
        source = f"{args.carbon} @ {args.day} (UTC)"
    else:
        trace = SYNTHETIC_CARBON
        source = "built-in synthetic curve"

    day = trace[:24]

    if args.threshold is not None:
        threshold = args.threshold
        how = "absolute"
    elif args.threshold_pct is not None or args.carbon:
        pct = args.threshold_pct if args.threshold_pct is not None else DEFAULT_THRESHOLD_PCT
        threshold = percentile(day, pct)
        how = f"{pct:g}th percentile of day"
    else:
        threshold = SYNTHETIC_THRESHOLD
        how = "absolute"

    print(f"Carbon:    {source}")
    print(f"           min {min(day):g}, max {max(day):g}, "
          f"mean {mean(day):.1f} gCO2/kWh")
    print(f"Threshold: {threshold:g} gCO2/kWh ({how})")
    print(f"Jobs:      {args.num_jobs} (seed {args.seed})")
    print(f"Arrivals:  {args.arrival_model}")
    print(f"Cores:     {args.cores}")

    jobs = generate_jobs(args.num_jobs, seed=args.seed, arrival_model=args.arrival_model)

    # After the last deadline, reserve enough time for all late jobs on one core.
    last_deadline = max((j["deadline"] for j in jobs), default=24)
    horizon = max(24, last_deadline) + sum(j["runtime"] for j in jobs)
    carbon_intensity = extend_trace(trace, horizon)

    results = []
    run_policy(results, "FIFO", fifo_schedule, jobs, carbon_intensity, threshold, args.cores)
    run_policy(results, "Threshold", threshold_schedule, jobs, carbon_intensity, threshold, args.cores)
    run_policy(results, "Carbon-Min", carbon_min_schedule, jobs, carbon_intensity, threshold, args.cores)

    last_hour = max((r["completion_time"] for r in results), default=0)
    if last_hour > len(trace):
        print(f"Note:      jobs ran past the carbon data, so hours after "
              f"{len(trace)} repeat the first day")

    with open(args.out, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(results)

    print_summary(results)
    print(f"\nResults written to {args.out}")


if __name__ == "__main__":
    main()
