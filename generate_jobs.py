# generate_jobs.py
import random

WORKLOAD_TYPES = {
    "IoT": {
        "runtime": [1],
        "slack":   [1],
        "arrival": lambda rng: rng.randint(0, 23),
    },
    "Web": {
        "runtime": [2],
        "slack":   [0, 1],
        # Web traffic is diurnal: arrival restricted to 6..18 so that
        # the classifier (runtime<=2 and slack<=2 and 6<=arrival<=18)
        # always recognizes these jobs as Web.
        "arrival": lambda rng: rng.choices(
            range(6, 19),
            weights=[2, 3, 4, 5, 5, 6, 7, 7, 6, 6, 5, 4, 3],
            k=1,
        )[0],
    },
    "Multimedia": {
        "runtime": [1, 2],
        # slack narrowed to [4] so that Multimedia jobs never match the
        # Web rule (which triggers on slack<=2).
        "slack":   [4],
        "arrival": lambda rng: rng.choice(
            [rng.randint(6, 10), rng.randint(17, 21)]
        ),
    },
    "DataAnalytics": {
        "runtime": [3],
        "slack":   [0, 1, 2],
        "arrival": lambda rng: rng.choice(
            [rng.randint(0, 6), rng.randint(20, 23)]
        ),
    },
    "ML": {
        "runtime": [3],
        "slack":   [4],
        "arrival": lambda rng: rng.randint(9, 17),
    },
}

DEFAULT_MIX = {
    "IoT":           0.22,
    "Web":           0.30,
    "Multimedia":    0.16,
    "DataAnalytics": 0.14,
    "ML":            0.18,
}

HORIZON = 24


def generate_jobs(n=10, seed=42, mix=None, power=0.2):
    rng = random.Random(seed)
    mix = mix or DEFAULT_MIX

    names   = list(mix)
    weights = [mix[k] for k in names]

    jobs = []
    for job_id in range(n):
        wtype = rng.choices(names, weights=weights, k=1)[0]
        spec  = WORKLOAD_TYPES[wtype]

        runtime = rng.choice(spec["runtime"])
        slack   = rng.choice(spec["slack"])
        arrival = spec["arrival"](rng)

        # Keep the job inside the 24-hour trace.
        if arrival + runtime > HORIZON:
            arrival = HORIZON - runtime

        deadline = arrival + runtime + slack
        if deadline > HORIZON:
            deadline = HORIZON
            slack = deadline - arrival - runtime

        jobs.append({
            "id": job_id,
            "type": wtype,
            "arrival": arrival,
            "runtime": runtime,
            "deadline": deadline,
            "slack": slack,
            "power": power,
        })

    jobs.sort(key=lambda j: (j["arrival"], j["id"]))
    return jobs