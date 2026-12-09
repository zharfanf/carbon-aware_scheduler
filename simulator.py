# simulator.py
"""
Carbon-aware scheduling simulator.

Simulates `--days` consecutive days on one continuous hourly timeline, after
`--warmup` days whose jobs occupy cores but are not scored. Jobs arrive at
local hours of the day in the carbon zone's time zone; carbon data is UTC.
Policies decide using a carbon forecast, and emissions are scored with the
actual carbon intensity.
"""
import argparse
import csv
import os
import random
import re
import sys
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from generate_jobs import SLACK_PROFILES, generate_jobs
from scheduler import (
    calculate_emissions,
    fifo_schedule,
    threshold_schedule,
    carbon_min_schedule,
    late_schedule,
    make_timeline,
)


# Synthetic fallback curve (gCO2/kWh) by hour of day, used without --carbon.
SYNTHETIC_CARBON = [
    400, 390, 380, 370, 360, 350,
    340, 330, 350, 400, 450, 500,
    520, 500, 450, 400, 350, 300,
    250, 200, 180, 220, 280, 350,
]

SYNTHETIC_THRESHOLD = 300        # absolute gCO2/kWh, for the synthetic curve
DEFAULT_THRESHOLD_PCT = 30       # percentile of the next 24 h, for real data

# Local time zone for each carbon zone, used when --tz is not given.
ZONE_TIMEZONES = {
    "DE": "Europe/Berlin",
    "FR": "Europe/Paris",
    "GB": "Europe/London",
    "US-CAL-CISO": "America/Los_Angeles",
}

HOUR = timedelta(hours=1)
POLICIES = {
    "FIFO": fifo_schedule,
    "Threshold": threshold_schedule,
    "Carbon-Min": carbon_min_schedule,
}
TYPES = ["IoT", "Web", "Multimedia", "DataAnalytics", "ML"]

# Times in the output are hours since local midnight of the first scored day.
FIELDNAMES = [
    "job_id", "date", "type", "policy", "arrival", "runtime", "slack",
    "deadline", "start_time", "completion_time", "delay", "emissions_gco2",
    "forecast_emissions_gco2", "deadline_miss", "lateness",
]


# ---------------------------------------------------------------- carbon data

def read_carbon_csv(path):
    """Map each UTC hour to gCO2/kWh. Columns: datetime_utc,
    carbon_intensity_gco2_kwh."""
    with open(path, newline="") as f:
        return {
            datetime.strptime(r["datetime_utc"], "%Y-%m-%dT%H:%M:%SZ")
            .replace(tzinfo=timezone.utc): float(r["carbon_intensity_gco2_kwh"])
            for r in csv.DictReader(f)
        }


def build_trace(by_hour, t0, hours, scored):
    """Return (actual, filled) for `hours` hours from the UTC instant `t0`.

    Every hour in the scored range must be in the data. Other hours missing
    from the data (history before it starts, or after it ends) are filled
    from the same hour a day earlier or later; `filled[i]` marks them.
    """
    actual = [by_hour.get(t0 + i * HOUR) for i in range(hours)]
    missing = [i for i in range(*scored) if actual[i] is None]
    if missing:
        first = t0 + missing[0] * HOUR
        sys.exit(f"error: carbon data is missing {len(missing)} hours of the "
                 f"scored days, starting {first:%Y-%m-%d %H:%M} UTC")
    filled = [v is None for v in actual]
    for i in range(24, hours):
        if actual[i] is None:
            actual[i] = actual[i - 24]
    for i in reversed(range(hours - 24)):
        if actual[i] is None:
            actual[i] = actual[i + 24]
    if any(v is None for v in actual):
        sys.exit("error: not enough carbon data to fill the simulation")
    return actual, filled


def zone_timezone(path):
    """Guess the time zone from a file name like em_DE_2024_hourly.csv."""
    name = os.path.basename(path)
    if name.startswith("uk_"):
        return ZONE_TIMEZONES["GB"]
    m = re.match(r"em_(.+?)(_\d{4})?_hourly\.csv$", name)
    return ZONE_TIMEZONES.get(m.group(1)) if m else None


# ------------------------------------------------------------------ forecasts

class Forecast:
    """Carbon intensity as the scheduler sees it at a given hour.

    Hours before the decision hour are known actual values. Later hours come
    from the forecast method:
      perfect      the actual values (no forecast error)
      persistence  the same hour on the most recent day already observed
      noisy        actual values times (1 + Gaussian error)
    """

    def __init__(self, actual, method, error=0.0, seed=0):
        self.actual = actual
        self.method = method
        if method == "noisy":
            rng = random.Random(f"forecast:{seed}")
            self.noisy = [max(0.0, v * (1 + rng.gauss(0, error))) for v in actual]

    def value(self, hour, issued):
        if hour < issued or self.method == "perfect":
            return self.actual[hour]
        if self.method == "persistence":
            return self.actual[hour - 24 * ((hour - issued) // 24 + 1)]
        return self.noisy[hour]

    def at(self, issued):
        return ForecastView(self, issued)


class ForecastView:
    """List-like view of a forecast issued at one hour, for the policies."""

    def __init__(self, forecast, issued):
        self.forecast = forecast
        self.issued = issued

    def __len__(self):
        return len(self.forecast.actual)

    def __getitem__(self, key):
        if isinstance(key, slice):
            return [self.forecast.value(h, self.issued)
                    for h in range(*key.indices(len(self)))]
        return self.forecast.value(key, self.issued)


# ----------------------------------------------------------------- simulation

def percentile(values, pct):
    """Nearest-rank percentile."""
    ordered = sorted(values)
    k = max(0, min(len(ordered) - 1, round(pct / 100 * len(ordered)) - 1))
    return ordered[k]


def mean(values):
    return sum(values) / len(values) if values else 0.0


def local_midnight(day, tz):
    return datetime(day.year, day.month, day.day, tzinfo=tz).astimezone(timezone.utc)


def hours_between(t0, t):
    n, rest = divmod(t - t0, HOUR)
    if rest:
        sys.exit("error: time zones with non-whole-hour offsets are not supported")
    return n


def make_jobs(args, tz, t0, first_day):
    """Jobs for the warm-up and scored days, with arrival and deadline as
    hour indexes from t0. Each day's jobs come from their own seed, so a day
    gets the same jobs whatever the zone or the number of days simulated."""
    jobs = []
    for d in range(-args.warmup, args.days):
        day = first_day + timedelta(days=d)
        for j in generate_jobs(args.num_jobs, seed=f"{args.seed}:{d}",
                               clip=False, slack=args.slack,
                               arrival_model=args.arrival_model):
            local = datetime(day.year, day.month, day.day, j["arrival"], tzinfo=tz)
            arrival = hours_between(t0, local.astimezone(timezone.utc))
            jobs.append({
                **j,
                "id": len(jobs),
                "date": day.isoformat(),
                "scored": d >= 0,
                "arrival": arrival,
                "deadline": arrival + j["runtime"] + j["slack"],
            })
    jobs.sort(key=lambda j: (j["arrival"], j["id"]))
    return jobs


def run_policy(policy_fn, jobs, forecast, cores, hours, threshold, threshold_pct,
               reserve=0, urgent_slack=1):
    """Return {job id: start hour}. Pass 1 places every job that can meet its
    deadline, deciding on the forecast issued at its arrival. Pass 2 runs the
    rest late, in the first free slot.

    The carbon-aware policies keep `reserve` cores free for urgent jobs
    (slack <= urgent_slack); FIFO ignores the reserve."""
    timeline = make_timeline(hours, cores)
    starts = {}
    for job in jobs:
        view = forecast.at(job["arrival"])
        extra = {}
        if policy_fn is not fifo_schedule:
            extra["keep_free"] = reserve if job["slack"] > urgent_slack else 0
        if policy_fn is threshold_schedule:
            if threshold is None:
                upcoming = view[job["arrival"]:job["arrival"] + 24]
                cutoff = percentile(upcoming, threshold_pct)
            else:
                cutoff = threshold
            start, _, _ = policy_fn(job, view, timeline, threshold=cutoff, **extra)
        else:
            start, _, _ = policy_fn(job, view, timeline, **extra)
        starts[job["id"]] = start

    for job in jobs:
        if starts[job["id"]] is None:
            view = forecast.at(job["arrival"])
            starts[job["id"]] = late_schedule(job, view, timeline)[0]
    return starts


def score(policy, jobs, starts, forecast, offset):
    """Result rows for the scored jobs, with emissions from actual carbon."""
    rows = []
    for job in jobs:
        if not job["scored"]:
            continue
        start = starts[job["id"]]
        end = start + job["runtime"]
        rows.append({
            "job_id": job["id"],
            "date": job["date"],
            "type": job["type"],
            "policy": policy,
            "arrival": job["arrival"] - offset,
            "runtime": job["runtime"],
            "slack": job["slack"],
            "deadline": job["deadline"] - offset,
            "start_time": start - offset,
            "completion_time": end - offset,
            "delay": start - job["arrival"],
            "emissions_gco2": round(
                calculate_emissions(job, start, forecast.actual), 4),
            "forecast_emissions_gco2": round(
                calculate_emissions(job, start, forecast.at(job["arrival"])), 4),
            "deadline_miss": end > job["deadline"],
            "lateness": max(0, end - job["deadline"]),
        })
    return rows


def print_summary(results):
    print("\n--- Summary (scored days only; all jobs run, late ones included) ---")
    baseline = sum(r["emissions_gco2"] for r in results if r["policy"] == "FIFO")
    for policy in POLICIES:
        rows = [r for r in results if r["policy"] == policy]
        total = sum(r["emissions_gco2"] for r in rows)
        late = [r["lateness"] for r in rows if r["deadline_miss"]]
        saving = 100 * (1 - total / baseline) if baseline else 0.0

        print(f"\n{policy}")
        print(f"Total emissions: {total:.2f} gCO2 ({saving:.1f}% saved vs FIFO)")
        print(f"Average delay:   {mean([r['delay'] for r in rows]):.2f} hours")
        print(f"Deadline misses: {len(late)} of {len(rows)} "
              f"({100 * len(late) / len(rows):.1f}%; late by {mean(late):.1f} h "
              f"on average, {max(late, default=0)} h at most)")

        print(f"  {'type':15s} {'n':>5s} {'emissions':>11s} {'avg_delay':>10s} {'misses':>6s}")
        for t in TYPES:
            sub = [r for r in rows if r["type"] == t]
            if not sub:
                continue
            em = sum(r["emissions_gco2"] for r in sub)
            ms = sum(r["deadline_miss"] for r in sub)
            print(f"  {t:15s} {len(sub):>5d} {em:>10.1f}g "
                  f"{mean([r['delay'] for r in sub]):>9.2f}h {ms:>6d}")


# ------------------------------------------------------------------------ CLI

def parse_args():
    p = argparse.ArgumentParser(description="Carbon-aware scheduling simulator")
    p.add_argument("num_jobs", type=int, help="jobs arriving each day")
    p.add_argument("--carbon", metavar="CSV",
                   help="hourly carbon CSV, e.g. data/em_DE_2024_hourly.csv "
                        "(default: built-in synthetic curve)")
    p.add_argument("--day", metavar="YYYY-MM-DD",
                   help="first scored day, in local time (required with --carbon)")
    p.add_argument("--days", type=int, default=1,
                   help="number of consecutive days to score (default 1)")
    p.add_argument("--warmup", type=int, default=1,
                   help="unscored days simulated first (default 1)")
    p.add_argument("--tz", help="time zone of job arrivals, e.g. Europe/Berlin "
                                "(default: from the carbon file name)")
    p.add_argument("--forecast", choices=["persistence", "perfect", "noisy"],
                   default="persistence",
                   help="carbon forecast the policies decide on (default: "
                        "persistence, i.e. the same hour on the last observed day)")
    p.add_argument("--forecast-error", type=float, default=0.1,
                   help="standard deviation of the relative error for "
                        "--forecast noisy (default 0.1)")
    p.add_argument("--slack", choices=list(SLACK_PROFILES), default="tight",
                   help="how long jobs may wait: tight (at most 4 h, the "
                        "default) or realistic (0 for Web, up to 12 h for "
                        "DataAnalytics, 12-24 h for Multimedia, 24-48 h for ML)")
    p.add_argument("--seed", type=int, default=42, help="random seed (default 42)")
    p.add_argument("--arrival-model", choices=("diurnal", "poisson"), default="diurnal",
                   help="class-specific arrivals or uniform hourly arrivals "
                        "from a Poisson process conditioned on the daily count")
    p.add_argument("--cores", type=int, default=1,
                   help="parallel cores available each hour (default 1)")
    p.add_argument("--reserve", type=int, default=0,
                   help="cores the carbon-aware policies keep free in every "
                        "hour for urgent jobs (default 0)")
    p.add_argument("--urgent-slack", type=int, default=1,
                   help="jobs with at most this many hours of slack are "
                        "urgent and may use reserved cores (default 1)")
    t = p.add_mutually_exclusive_group()
    t.add_argument("--threshold", type=float,
                   help="absolute Threshold-policy cutoff in gCO2/kWh")
    t.add_argument("--threshold-pct", type=float,
                   help="Threshold-policy cutoff as a percentile of the "
                        "forecast for the 24 h after each job arrives "
                        f"(default {DEFAULT_THRESHOLD_PCT} with --carbon)")
    p.add_argument("--out", default="results.csv", help="output CSV path")
    args = p.parse_args()

    if args.carbon and not args.day:
        p.error("--carbon needs --day")
    if args.num_jobs < 1 or args.days < 1 or args.warmup < 0 or args.cores < 1:
        p.error("num_jobs, --days and --cores must be >= 1, --warmup >= 0")
    if not 0 <= args.reserve < args.cores:
        p.error("--reserve must be at least 0 and less than --cores")
    if args.forecast_error < 0:
        p.error("--forecast-error must be >= 0")
    if args.day:
        try:
            args.day = date.fromisoformat(args.day)
        except ValueError:
            p.error(f"--day must be YYYY-MM-DD, got {args.day!r}")
    else:
        args.day = date(2024, 1, 1)

    tz_name = args.tz or (zone_timezone(args.carbon) if args.carbon else "UTC")
    if not tz_name:
        p.error("cannot tell the time zone from the file name; pass --tz")
    try:
        args.tz = ZoneInfo(tz_name)
    except (ZoneInfoNotFoundError, ValueError):
        p.error(f"unknown time zone {tz_name!r}")
    return args


def main():
    args = parse_args()
    tz = args.tz

    # Hour 0 is local midnight one day before the warm-up, so the
    # persistence forecast has a day of history when the first job arrives.
    t0 = local_midnight(args.day - timedelta(days=args.warmup + 1), tz)
    jobs = make_jobs(args, tz, t0, args.day)
    scored = (hours_between(t0, local_midnight(args.day, tz)),
              hours_between(t0, local_midnight(args.day + timedelta(days=args.days), tz)))

    # Room for every deadline, then for late jobs: past the last deadline the
    # timeline holds only late jobs, so their total runtime is always enough.
    hours = max(scored[1], max(j["deadline"] for j in jobs)) \
        + sum(j["runtime"] for j in jobs) + 1

    if args.carbon:
        actual, filled = build_trace(read_carbon_csv(args.carbon), t0, hours, scored)
        source = args.carbon
    else:
        actual = [SYNTHETIC_CARBON[(t0 + i * HOUR).hour] for i in range(hours)]
        filled = [False] * hours
        source = "built-in synthetic curve (repeats daily)"
    forecast = Forecast(actual, args.forecast, args.forecast_error, args.seed)

    threshold, threshold_pct = args.threshold, args.threshold_pct
    if threshold is None and threshold_pct is None:
        if args.carbon:
            threshold_pct = DEFAULT_THRESHOLD_PCT
        else:
            threshold = SYNTHETIC_THRESHOLD
    if threshold is not None:
        how = f"{threshold:g} gCO2/kWh"
    else:
        how = f"{threshold_pct:g}th percentile of the forecast for the next 24 h"

    last_day = args.day + timedelta(days=args.days - 1)
    scored_carbon = actual[scored[0]:scored[1]]
    forecast_desc = args.forecast + (
        f" (error {args.forecast_error:g})" if args.forecast == "noisy" else "")
    print(f"Carbon:    {source}")
    print(f"           scored hours: min {min(scored_carbon):g}, "
          f"max {max(scored_carbon):g}, mean {mean(scored_carbon):.1f} gCO2/kWh")
    print(f"Days:      {args.day} .. {last_day} ({args.days} scored, "
          f"{args.warmup} warm-up), local time {tz.key}")
    print(f"Forecast:  {forecast_desc}")
    print(f"Threshold: {how}")
    print(f"Jobs:      {args.num_jobs} per day (seed {args.seed}, {args.slack} slack)")
    print(f"Arrivals:  {args.arrival_model}")
    print(f"Cores:     {args.cores}" + (
        f", {args.reserve} kept free by the carbon-aware policies for jobs "
        f"with slack <= {args.urgent_slack} h" if args.reserve else ""))

    results = []
    used_filled = 0
    offset = scored[0]
    for name, fn in POLICIES.items():
        starts = run_policy(fn, jobs, forecast, args.cores, hours,
                            threshold, threshold_pct,
                            args.reserve, args.urgent_slack)
        rows = score(name, jobs, starts, forecast, offset)
        results += rows
        used_filled += sum(filled[r["start_time"] + offset + k]
                           for r in rows for k in range(r["runtime"]))
    if used_filled:
        print(f"Note:      {used_filled} job-hours ran past the carbon data and "
              f"were scored with the same hour from a nearby day")

    with open(args.out, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(results)

    print_summary(results)
    print(f"\nResults written to {args.out}")


if __name__ == "__main__":
    main()
