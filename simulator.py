import csv
import sys

from generate_jobs import generate_jobs
from scheduler import (
    fifo_schedule,
    threshold_schedule,
    carbon_min_schedule,
)


carbon_intensity = [
    400, 390, 380, 370, 360, 350,
    340, 330, 350, 400, 450, 500,
    520, 500, 450, 400, 350, 300,
    250, 200, 180, 220, 280, 350,
]


THRESHOLD = 300


if len(sys.argv) != 2:
    print("usage: python simulator.py [NumOfJobs]")
    exit()

jobs = generate_jobs(int(sys.argv[1]))

results = []


def record_result(job, policy, start_time, emissions, deadline_miss):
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


def run_policy(policy_name, policy_fn, jobs, carbon_intensity):
    timeline = [False] * len(carbon_intensity)
    for job in jobs:
        if policy_fn is threshold_schedule:
            start, em, miss = policy_fn(
                job, carbon_intensity, timeline, threshold=THRESHOLD
            )
        else:
            start, em, miss = policy_fn(job, carbon_intensity, timeline)
        record_result(job, policy_name, start, em, miss)


run_policy("FIFO", fifo_schedule, jobs, carbon_intensity)
run_policy("Threshold", threshold_schedule, jobs, carbon_intensity)
run_policy("Carbon-Min", carbon_min_schedule, jobs, carbon_intensity)


fieldnames = [
    "job_id",
    "type",
    "policy",
    "arrival",
    "runtime",
    "slack",
    "deadline",
    "start_time",
    "completion_time",
    "delay",
    "emissions_gco2",
    "deadline_miss",
]

with open("results.csv", "w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(results)


policies = ["FIFO", "Threshold", "Carbon-Min"]
types = ["IoT", "Web", "Multimedia", "DataAnalytics", "ML"]

print("\n--- Summary ---")

for policy in policies:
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
    for t in types:
        sub = [r for r in policy_results if r["type"] == t]
        if not sub:
            continue
        em = sum(r["emissions_gco2"] for r in sub)
        dl = [r["delay"] for r in sub if r["delay"] is not None]
        avg_d = sum(dl) / len(dl) if dl else 0.0
        ms = sum(r["deadline_miss"] for r in sub)
        print(f"  {t:15s} {len(sub):>3d} {em:>9.1f}g {avg_d:>8.2f}h {ms:>6d}")


print("\nResults written to results.csv")