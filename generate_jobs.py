import random


def generate_jobs(n=10, seed=42):
    random.seed(seed)

    jobs = []

    for job_id in range(n):
        arrival = random.randint(0, 18)
        runtime = random.choice([1, 2, 3])
        slack = random.choice([0, 1, 2, 4])

        deadline = arrival + runtime + slack

        # Prevent jobs from going beyond our 24-hour trace
        if deadline > 24:
            deadline = 24
            slack = deadline - arrival - runtime

        jobs.append({
            "id": job_id,
            "arrival": arrival,
            "runtime": runtime,
            "deadline": deadline,
            "slack": slack,
            "power": 0.2,  # kW
        })

    return jobs
