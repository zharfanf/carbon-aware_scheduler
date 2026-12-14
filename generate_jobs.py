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

# Slack (hours a job may wait and still finish on time) by profile.
#   tight      the original values in WORKLOAD_TYPES (at most 4 h)
#   realistic  based on published practice: user-facing work is never
#              delayed (Google's carbon-aware scheduler leaves Search, Maps
#              and YouTube alone), nightly batch work can finish by the next
#              morning (Wiesner et al., Middleware 2021), and delay-tolerant
#              batch work within 24 h or more (Google, Radovanovic et al.
#              2021; Sukprasert et al., EuroSys 2024).
SLACK_PROFILES = {
    "tight": {name: spec["slack"] for name, spec in WORKLOAD_TYPES.items()},
    "realistic": {
        "IoT":           [0, 1],
        "Web":           [0],
        "DataAnalytics": list(range(6, 13)),
        "Multimedia":    list(range(12, 25)),
        "ML":            list(range(24, 49)),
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


def generate_jobs(n=10, seed=42, mix=None, power=0.2, clip=None, slack="tight",
                  *, arrival_model="diurnal"):
    """Generate `n` jobs for one day. Arrivals are hours of the day (0-23).

    With clip=True (the original behaviour), jobs are squeezed so that they
    finish and are due by hour 24. With clip=False, runtime and slack are
    kept and deadlines may fall after midnight, for continuous simulation.
    By default, diurnal jobs are clipped and Poisson jobs are not.

    `slack` picks a profile from SLACK_PROFILES, or is a whole number of
    hours given to every job. Only slack differs between these choices: the
    same seed gives the same types, runtimes and arrivals.
    """
    if isinstance(slack, int) and not isinstance(slack, bool):
        if slack < 0:
            raise ValueError("slack must be >= 0")
    elif slack not in SLACK_PROFILES:
        raise ValueError(f"unknown slack profile {slack!r}")
    if arrival_model not in ("diurnal", "poisson"):
        raise ValueError(f"unknown arrival model {arrival_model!r}")
    if clip is None:
        clip = arrival_model == "diurnal"
    profile = slack
    rng = random.Random(seed)
    # A separate stream, so other profiles leave the main draws unchanged.
    slack_rng = random.Random(f"{seed}:slack")
    arrival_rng = random.Random(f"arrivals:{seed}")
    mix = mix or DEFAULT_MIX

    names   = list(mix)
    weights = [mix[k] for k in names]

    jobs = []
    for job_id in range(n):
        wtype = rng.choices(names, weights=weights, k=1)[0]
        spec  = WORKLOAD_TYPES[wtype]

        runtime = rng.choice(spec["runtime"])
        job_slack = rng.choice(spec["slack"])
        if isinstance(profile, int):
            job_slack = profile
        elif profile != "tight":
            job_slack = slack_rng.choice(SLACK_PROFILES[profile][wtype])
        arrival = spec["arrival"](rng)
        if arrival_model == "poisson":
            # Conditional on the daily count, arrivals are uniform. Keep the
            # diurnal draw above so types and runtimes match across models.
            arrival = arrival_rng.randrange(HORIZON)

        # Keep the job inside the 24-hour trace.
        if clip and arrival + runtime > HORIZON:
            arrival = HORIZON - runtime

        deadline = arrival + runtime + job_slack
        if clip and deadline > HORIZON:
            deadline = HORIZON
            job_slack = deadline - arrival - runtime

        jobs.append({
            "id": job_id,
            "type": wtype,
            "arrival": arrival,
            "runtime": runtime,
            "deadline": deadline,
            "slack": job_slack,
            "power": power,
        })

    jobs.sort(key=lambda j: (j["arrival"], j["id"]))
    return jobs
