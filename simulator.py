import csv
import sys

from generate_jobs import generate_jobs
from scheduler import (
    fifo_schedule,
    threshold_schedule,
    carbon_min_schedule
)


carbon_intensity = [
    400, 390, 380, 370, 360, 350,
    340, 330, 350, 400, 450, 500,
    520, 500, 450, 400, 350, 300,
    250, 200, 180, 220, 280, 350
]


THRESHOLD = 300

if(len(sys.argv) != 2):
    print("usage: python simulator.py [NumOfJobs]")
    exit()
jobs = generate_jobs(int(sys.argv[1]))

results = []


def record_result(job, policy, start_time, emissions):
    completion_time = start_time + job["runtime"]
    delay = start_time - job["arrival"]

    deadline_miss = completion_time > job["deadline"]

    results.append({
        "job_id": job["id"],
        "policy": policy,
        "arrival": job["arrival"],
        "runtime": job["runtime"],
        "slack": job["slack"],
        "deadline": job["deadline"],
        "start_time": start_time,
        "completion_time": completion_time,
        "delay": delay,
        "emissions_gco2": emissions,
        "deadline_miss": deadline_miss,
    })


for job in jobs:

    # FIFO
    start, emissions = fifo_schedule(
        job,
        carbon_intensity
    )

    record_result(
        job,
        "FIFO",
        start,
        emissions
    )

    # Threshold
    start, emissions = threshold_schedule(
        job,
        carbon_intensity,
        threshold=THRESHOLD
    )

    record_result(
        job,
        "Threshold",
        start,
        emissions
    )

    # Carbon-Min
    start, emissions = carbon_min_schedule(
        job,
        carbon_intensity
    )

    record_result(
        job,
        "Carbon-Min",
        start,
        emissions
    )


# Write per-job results to CSV
fieldnames = [
    "job_id",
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

    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames
    )

    writer.writeheader()
    writer.writerows(results)


# Print summary
policies = [
    "FIFO",
    "Threshold",
    "Carbon-Min"
]


print("\n--- Summary ---")

for policy in policies:

    policy_results = [
        r for r in results
        if r["policy"] == policy
    ]

    total_emissions = sum(
        r["emissions_gco2"]
        for r in policy_results
    )

    average_delay = sum(
        r["delay"]
        for r in policy_results
    ) / len(policy_results)

    deadline_misses = sum(
        r["deadline_miss"]
        for r in policy_results
    )

    print(f"\n{policy}")
    print(f"Total emissions: {total_emissions:.2f} gCO2")
    print(f"Average delay:   {average_delay:.2f} hours")
    print(f"Deadline misses: {deadline_misses}")


print("\nResults written to results.csv")