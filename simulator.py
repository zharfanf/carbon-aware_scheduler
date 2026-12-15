# simulator.py
"""
Carbon-aware scheduling simulator.

Simulates `--days` consecutive days on one continuous hourly timeline, after
`--warmup` days whose jobs occupy cores but are not scored. Jobs arrive at
local hours of the day in the carbon zone's time zone; carbon data is UTC.
Policies decide using a carbon forecast, and emissions are scored with the
actual carbon intensity.

Run it from the command line (see --help), or from Python:

    from simulator import Config, simulate, summarize
    results, info = simulate(Config(num_jobs=100, carbon="data/em_DE_2024_hourly.csv",
                                    day=date(2024, 1, 2), days=7, cores=16))
    summarize(results)["Carbon-Min"]["saving_pct"]
"""
import argparse
import csv
import functools
import os
import random
import re
import sys
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from generate_jobs import SLACK_PROFILES, generate_jobs
from scheduler import (
    calculate_emissions,
    fifo_schedule,
    threshold_schedule,
    carbon_min_schedule,
    hourly_carbon_min,
    hourly_pausable,
    late_schedule,
    pausable_emissions,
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
    "NO-NO1": "Europe/Oslo",
    "PL": "Europe/Warsaw",
}

HOUR = timedelta(hours=1)
POLICIES = {
    "FIFO": fifo_schedule,
    "Threshold": threshold_schedule,
    "Carbon-Min": carbon_min_schedule,
    "Hourly": hourly_carbon_min,         # Carbon-Min, re-planned every hour
    "Pausable": hourly_pausable,         # Hourly, with pause and resume
}
FORECASTS = ("persistence", "profile", "learned", "weather", "perfect", "noisy")
# Weather-forecast file code for each carbon zone (fetch_weather.py).
WEATHER_ZONES = {"DE": "DE", "FR": "FR", "GB": "GB", "US-CAL-CISO": "CA",
                 "NO-NO1": "NO", "PL": "PL"}
TYPES = ["IoT", "Web", "Multimedia", "DataAnalytics", "ML", "HPC"]   # HPC: traces

# Times in the output are hours since local midnight of the first scored day.
FIELDNAMES = [
    "job_id", "date", "type", "policy", "arrival", "runtime", "slack",
    "deadline", "start_time", "completion_time", "delay", "emissions_gco2",
    "forecast_emissions_gco2", "deadline_miss", "lateness", "pauses",
]


# ---------------------------------------------------------------- carbon data

@functools.lru_cache(maxsize=None)
def read_carbon_csv(path):
    """Map each UTC hour to gCO2/kWh. Columns: datetime_utc,
    carbon_intensity_gco2_kwh. Cached; do not modify the result."""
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
        raise ValueError(f"carbon data is missing {len(missing)} hours of the "
                         f"scored days, starting {first:%Y-%m-%d %H:%M} UTC")
    filled = [v is None for v in actual]
    for i in range(24, hours):
        if actual[i] is None:
            actual[i] = actual[i - 24]
    for i in reversed(range(hours - 24)):
        if actual[i] is None:
            actual[i] = actual[i + 24]
    if any(v is None for v in actual):
        raise ValueError("not enough carbon data to fill the simulation")
    return actual, filled


def weather_file(carbon_path):
    """data/weather_<ZONE>_<year>.csv for a carbon file like
    data/em_DE_2024_hourly.csv, or None if the name has no zone and year."""
    name = os.path.basename(carbon_path)
    m = re.match(r"(?:em_(.+?)|uk)_(\d{4})_hourly\.csv$", name)
    if not m:
        return None
    zone = "GB" if m.group(1) is None else WEATHER_ZONES.get(m.group(1))
    if zone is None:
        return None
    return os.path.join(os.path.dirname(carbon_path), f"weather_{zone}_{m.group(2)}.csv")


@functools.lru_cache(maxsize=16)
def read_weather_csv(path):
    """{column: {UTC hour: value}} from a fetch_weather.py file. Cached."""
    out = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            t = datetime.strptime(r.pop("datetime_utc"), "%Y-%m-%dT%H:%M:%SZ") \
                .replace(tzinfo=timezone.utc)
            for k, v in r.items():
                if v != "":
                    out.setdefault(k, {})[t] = float(v)
    return out


def weather_series(path, times):
    """The weather forecast for the UTC hours `times`, as learned.py wants
    it: {wind, solar, temp: array (runs, len(times))}. The latest run
    (_d0) is filled from the nearest hour if missing; older runs stay NaN
    where they were not archived."""
    import numpy as np
    from learned import WEATHER_DAYS
    data = read_weather_csv(path)
    out = {}
    for key in ("wind", "solar", "temp"):
        arr = np.full((WEATHER_DAYS, len(times)), np.nan)
        for d in range(WEATHER_DAYS):
            col = data.get(f"{key}_d{d}", {})
            arr[d] = [col.get(t, np.nan) for t in times]
        latest = arr[0]
        if np.isnan(latest).all():
            raise ValueError(f"{path} has no {key} data for these hours")
        for i in range(1, len(latest)):              # fill forward, then back
            if np.isnan(latest[i]):
                latest[i] = latest[i - 1]
        for i in reversed(range(len(latest) - 1)):
            if np.isnan(latest[i]):
                latest[i] = latest[i + 1]
        out[key] = arr
    return out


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
      profile      the average of that hour over the last 7 observed days,
                   plus the latest hour's difference from its own average,
                   which fades by 2% an hour (so it matters for the next
                   hours and little a day later)
      learned      a linear model for each number of hours ahead, refitted
                   every week on the last 8 weeks of observed data only
                   (see learned_forecasts); profile until it has 2 weeks
      weather      learned, with wind, sun and temperature forecasts as
                   well (`weather`, from weather_series)
      noisy        actual values times (1 + Gaussian error)

    `weekend` (optional) marks the hours that fall on a local Saturday or
    Sunday, for the learned forecast.
    """

    PROFILE_DAYS = 7
    PROFILE_FADE = 0.98

    def __init__(self, actual, method, error=0.0, seed=0, weekend=None,
                 profile_days=None, weather=None, lead_matched=True):
        self.actual = actual
        self.method = method
        self.profile_days = profile_days or self.PROFILE_DAYS
        if method == "noisy":
            rng = random.Random(f"forecast:{seed}")
            self.noisy = [max(0.0, v * (1 + rng.gauss(0, error))) for v in actual]
        if method == "profile":
            # profile[h]: mean of hour h and the same hour on the days before
            # it (fewer days at the start of the trace).
            k = self.profile_days
            self.profile = [
                sum(actual[h - 24 * i] for i in range(min(k, h // 24 + 1)))
                / min(k, h // 24 + 1)
                for h in range(len(actual))
            ]
        if method in ("learned", "weather"):
            from learned import learned_forecasts, LEADS
            if method == "weather" and weather is None:
                raise ValueError("the weather forecast needs weather data")
            self.profile = Forecast(actual, "profile").profile
            self.leads = LEADS
            self.learned = learned_forecasts(
                actual, self.profile, weekend,
                weather if method == "weather" else None, lead_matched)

    def _latest_observed(self, hour, issued):
        """The same hour of day on the most recent day observed at `issued`."""
        return hour - 24 * ((hour - issued) // 24 + 1)

    def value(self, hour, issued):
        if hour < issued or self.method == "perfect":
            return self.actual[hour]
        if self.method == "persistence":
            return self.actual[self._latest_observed(hour, issued)]
        if self.method in ("learned", "weather"):
            k = hour - issued + 1
            if k <= self.leads:
                v = self.learned[k - 1][issued]
                if v == v:                       # not NaN: the model has a fit
                    return v
        if self.method in ("profile", "learned", "weather"):
            last = issued - 1
            anomaly = self.actual[last] - self.profile[last] if last >= 0 else 0.0
            return (self.profile[self._latest_observed(hour, issued)]
                    + anomaly * self.PROFILE_FADE ** (hour - last))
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

@dataclass
class Config:
    """One simulation run. The defaults match the command-line defaults."""
    num_jobs: int = 100              # jobs arriving each day
    carbon: str = None               # hourly carbon CSV; None = synthetic curve
    day: date = date(2024, 1, 1)     # first scored day, in local time
    days: int = 1                    # scored days
    warmup: int = 1                  # unscored days simulated first
    tz: str = None                   # None = from the carbon file name, else UTC
    forecast: str = "persistence"    # one of FORECASTS
    forecast_error: float = 0.1      # relative error for the noisy forecast
    profile_days: int = Forecast.PROFILE_DAYS  # days the profile forecast averages
    slack: object = "tight"          # profile name or whole hours for all jobs
    seed: int = 42
    cores: int = 1
    reserve: int = 0                 # cores kept free for urgent jobs
    urgent_slack: int = 1            # jobs with slack <= this are urgent
    min_gain: float = 0.0            # Hourly/Pausable wait only if later is
                                     # forecast this fraction cleaner (start-now rule)
    movable: float = 1.0             # spatial.py: share of flexible jobs that
                                     # may change region (the rest are pinned,
                                     # e.g. by data residency)
    threshold: float = None          # absolute Threshold cutoff, gCO2/kWh
    threshold_pct: float = None      # or a percentile of the next 24 h
    # Real jobs from a Parallel Workloads Archive log instead of synthetic
    # ones (see traces.py); num_jobs and slack are then not used.
    trace: str = None                # SWF file, e.g. data/traces/HPC2N-...swf.gz
    trace_slack: str = "stretch"     # "stretch" or "wait"
    trace_stretch: float = 2.0       # deadline = arrival + stretch * runtime
    trace_skip_days: int = 0         # start this many days into the log
    # Switches that bring back the naive evaluation, for comparison only:
    policies: tuple = tuple(POLICIES)  # which to run; FIFO is always run
    misses: str = "late"             # "drop": missed jobs never run (0 g)
    midnight_cutoff: bool = False    # deadlines cut at the end of the day
    arrival_model: str = "diurnal"   # synthetic jobs only

    def check(self):
        """Raise ValueError if the settings are invalid."""
        if self.num_jobs < 1 or self.days < 1 or self.cores < 1:
            raise ValueError("num_jobs, days and cores must be >= 1")
        if self.warmup < 0:
            raise ValueError("warmup must be >= 0")
        if not 0 <= self.reserve < self.cores:
            raise ValueError("reserve must be at least 0 and less than cores")
        unknown = set(self.policies) - set(POLICIES)
        if unknown:
            raise ValueError(f"unknown policies {sorted(unknown)}")
        if self.forecast not in FORECASTS:
            raise ValueError(f"unknown forecast {self.forecast!r}")
        if self.forecast == "weather":
            path = weather_file(self.carbon) if self.carbon else None
            if not path or not os.path.exists(path):
                raise ValueError("the weather forecast needs a carbon file with "
                                 "a zone and year in its name, and its weather "
                                 "file (python fetch_weather.py): "
                                 f"{path or 'none for this carbon file'}")
        if self.profile_days < 1:
            raise ValueError("profile_days must be >= 1")
        if self.forecast_error < 0:
            raise ValueError("forecast_error must be >= 0")
        if not 0 <= self.min_gain < 1:
            raise ValueError("min_gain must be at least 0 and less than 1")
        if not 0 <= self.movable <= 1:
            raise ValueError("movable must be between 0 and 1")
        if self.misses not in ("late", "drop"):
            raise ValueError(f"misses must be 'late' or 'drop'")
        if self.threshold is not None and self.threshold_pct is not None:
            raise ValueError("give threshold or threshold_pct, not both")
        if self.trace is not None:
            if not os.path.exists(self.trace):
                raise ValueError(f"trace file not found: {self.trace}")
            if self.trace_slack not in ("stretch", "wait"):
                raise ValueError("trace_slack must be 'stretch' or 'wait'")
            if self.trace_stretch < 1:
                raise ValueError("trace_stretch must be >= 1")
            if self.midnight_cutoff:
                raise ValueError("midnight_cutoff does not apply to traces")
        if not (isinstance(self.slack, int) or self.slack in SLACK_PROFILES):
            raise ValueError(f"unknown slack profile {self.slack!r}")
        self.time_zone()

    def time_zone(self):
        name = self.tz or (zone_timezone(self.carbon) if self.carbon else "UTC")
        if not name:
            raise ValueError("cannot tell the time zone from the carbon file "
                             "name; set tz")
        try:
            return ZoneInfo(name)
        except (ZoneInfoNotFoundError, ValueError):
            raise ValueError(f"unknown time zone {name!r}") from None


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
        raise ValueError("time zones with non-whole-hour offsets are not supported")
    return n


def make_jobs(cfg, tz, t0):
    """Jobs for the warm-up and scored days, with arrival and deadline as
    hour indexes from t0. Each day's jobs come from their own seed, so a day
    gets the same jobs whatever the zone or the number of days simulated.
    With cfg.trace, the jobs come from that log instead (traces.py)."""
    if cfg.trace:
        from traces import trace_jobs
        jobs = trace_jobs(cfg.trace, cfg.day - timedelta(days=cfg.warmup),
                          cfg.days + cfg.warmup, tz, t0, hours_between, cfg.cores,
                          cfg.trace_slack, cfg.trace_stretch, cfg.trace_skip_days)
        first = cfg.day.isoformat()
        for i, j in enumerate(jobs):
            j["id"] = i
            j["scored"] = j["date"] >= first
        return jobs
    jobs = []
    for d in range(-cfg.warmup, cfg.days):
        day = cfg.day + timedelta(days=d)
        day_end = hours_between(t0, local_midnight(day + timedelta(days=1), tz))
        for j in generate_jobs(cfg.num_jobs, seed=f"{cfg.seed}:{d}",
                               clip=False, slack=cfg.slack,
                               arrival_model=cfg.arrival_model):
            local = datetime(day.year, day.month, day.day, j["arrival"], tzinfo=tz)
            arrival = hours_between(t0, local.astimezone(timezone.utc))
            deadline = arrival + j["runtime"] + j["slack"]
            if cfg.midnight_cutoff:
                # The old per-day simulation: slack ends at midnight, but a
                # job may still finish after it if it starts on arrival.
                deadline = min(deadline, max(day_end, arrival + j["runtime"]))
            jobs.append({
                **j,
                "id": len(jobs),
                "date": day.isoformat(),
                "scored": d >= 0,
                "arrival": arrival,
                "slack": deadline - arrival - j["runtime"],
                "deadline": deadline,
            })
    jobs.sort(key=lambda j: (j["arrival"], j["id"]))
    return jobs


def run_policy(policy_fn, jobs, forecast, cores, hours, threshold, threshold_pct,
               reserve=0, urgent_slack=1, misses="late"):
    """Return {job id: start hour}. Pass 1 places every job that can meet its
    deadline, deciding on the forecast issued at its arrival. Pass 2 runs the
    rest late, in the first free slot (or, with misses="drop", leaves their
    start as None).

    Threshold and Carbon-Min keep `reserve` cores free for urgent jobs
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

    if misses == "late":
        for job in jobs:
            if starts[job["id"]] is None:
                view = forecast.at(job["arrival"])
                starts[job["id"]] = late_schedule(job, view, timeline)[0]
    return starts


def score(policy, jobs, starts, forecast, offset):
    """Result rows for the scored jobs, with emissions from actual carbon.
    A job that never ran (start None) gets 0 g and empty times. A start may
    also be the list of hours a paused job ran in."""
    rows = []
    for job in jobs:
        if not job["scored"]:
            continue
        start = starts[job["id"]]
        ran = start if isinstance(start, list) else None
        if ran is not None:
            start = ran[0]
        row = {
            "job_id": job["id"],
            "date": job["date"],
            "type": job["type"],
            "policy": policy,
            "arrival": job["arrival"] - offset,
            "runtime": job["runtime"],
            "slack": job["slack"],
            "deadline": job["deadline"] - offset,
        }
        if start is None:
            row.update(start_time=None, completion_time=None, delay=None,
                       emissions_gco2=0.0, forecast_emissions_gco2=0.0,
                       deadline_miss=True, lateness=None, pauses=0)
        else:
            if ran is None:
                ran = list(range(start, start + job["runtime"]))
            end = ran[-1] + 1
            planned = forecast.at(job["arrival"])
            row.update(
                start_time=start - offset,
                completion_time=end - offset,
                delay=start - job["arrival"],
                emissions_gco2=round(
                    pausable_emissions(job, ran, forecast.actual), 4),
                forecast_emissions_gco2=round(
                    pausable_emissions(job, ran, planned), 4),
                deadline_miss=end > job["deadline"],
                lateness=max(0, end - job["deadline"]),
                pauses=sum(b != a + 1 for a, b in zip(ran, ran[1:])),
            )
        rows.append(row)
    return rows


@dataclass
class Setup:
    """Everything a run needs: jobs and carbon on one hourly timeline."""
    jobs: list          # warm-up and scored jobs; times are hours from t0
    actual: list        # actual carbon intensity for each hour
    filled: list        # True where `actual` was filled from a nearby day
    forecast: Forecast
    hours: int          # length of the timeline
    scored: tuple       # (first, last + 1) hour of the scored days
    t0: datetime        # UTC instant of hour 0
    tz: ZoneInfo
    source: str


def setup(cfg, t0=None, hours=None):
    """Build the jobs and the carbon trace for `cfg`. `t0` and `hours` may
    be given to put several zones on one timeline (they must cover the
    defaults)."""
    cfg.check()
    tz = cfg.time_zone()

    # Hour 0 is local midnight one day before the warm-up, so the
    # persistence forecast has a day of history when the first job arrives.
    t0 = t0 or local_midnight(cfg.day - timedelta(days=cfg.warmup + 1), tz)
    jobs = make_jobs(cfg, tz, t0)
    scored = (hours_between(t0, local_midnight(cfg.day, tz)),
              hours_between(t0, local_midnight(cfg.day + timedelta(days=cfg.days), tz)))

    # Room for every deadline, then for late jobs: past the last deadline the
    # timeline holds only late jobs, so their total runtime is always enough.
    hours = hours or max(scored[1], max(j["deadline"] for j in jobs)) \
        + sum(j["runtime"] for j in jobs) + 1

    if cfg.carbon:
        actual, filled = build_trace(read_carbon_csv(cfg.carbon), t0, hours, scored)
        source = cfg.carbon
    else:
        actual = [SYNTHETIC_CARBON[(t0 + i * HOUR).hour] for i in range(hours)]
        filled = [False] * hours
        source = "built-in synthetic curve (repeats daily)"
    weekend = [(t0 + i * HOUR).astimezone(tz).weekday() >= 5 for i in range(hours)]
    weather = None
    if cfg.forecast == "weather":
        weather = weather_series(weather_file(cfg.carbon),
                                 [t0 + i * HOUR for i in range(hours)])
    forecast = Forecast(actual, cfg.forecast, cfg.forecast_error, cfg.seed, weekend,
                        cfg.profile_days, weather)
    return Setup(jobs, actual, filled, forecast, hours, scored, t0, tz, source)


def simulate(cfg):
    """Run every policy on the same jobs and carbon. Returns (rows, info):
    one result row per scored job and policy, and a dict describing the run."""
    s = setup(cfg)
    jobs, actual, filled, forecast = s.jobs, s.actual, s.filled, s.forecast
    hours, scored, tz, source = s.hours, s.scored, s.tz, s.source

    threshold, threshold_pct = cfg.threshold, cfg.threshold_pct
    if threshold is None and threshold_pct is None:
        if cfg.carbon:
            threshold_pct = DEFAULT_THRESHOLD_PCT
        else:
            threshold = SYNTHETIC_THRESHOLD

    results = []
    runs = {}
    used_filled = 0
    offset = scored[0]
    for name, fn in POLICIES.items():
        if name != "FIFO" and name not in cfg.policies:
            continue
        if fn is hourly_carbon_min:
            # No reserve: re-planning lets urgent jobs displace planned
            # ones, and reserving cores only pushes flexible jobs later.
            starts = fn(jobs, forecast.at, cfg.cores, hours, 0,
                        cfg.urgent_slack, drop_late=cfg.misses == "drop",
                        min_gain=cfg.min_gain)
        elif fn is hourly_pausable:
            starts = fn(jobs, forecast.at, cfg.cores, hours, cfg.urgent_slack,
                        drop_late=cfg.misses == "drop", min_gain=cfg.min_gain)
        else:
            starts = run_policy(fn, jobs, forecast, cfg.cores, hours,
                                threshold, threshold_pct,
                                cfg.reserve, cfg.urgent_slack, cfg.misses)
        rows = score(name, jobs, starts, forecast, offset)
        results += rows
        # Hours each scored job ran in (a paused job's are not contiguous).
        runs[name] = {}
        for job in jobs:
            start = starts[job["id"]]
            if not job["scored"] or start is None:
                continue
            ran = start if isinstance(start, list) else range(start, start + job["runtime"])
            runs[name][job["id"]] = [h - offset for h in ran]
        used_filled += sum(filled[r["start_time"] + offset + k]
                           for r in rows if r["start_time"] is not None
                           for k in range(r["completion_time"] - r["start_time"]))

    info = {
        "source": source,
        "tz": tz.key,
        "scored_carbon": actual[scored[0]:scored[1]],
        "threshold": threshold,
        "threshold_pct": threshold_pct,
        "used_filled": used_filled,
        # For plotting (the Streamlit app): hours from the first scored hour.
        "runs": runs,
        "carbon": actual[offset:],
        "cores": {j["id"]: j.get("cores", 1) for j in jobs if j["scored"]},
    }
    return results, info


def summarize(results):
    """Per-policy metrics: {policy: {n, emissions, saving_pct, misses,
    miss_pct, avg_delay, avg_lateness, by_type}}. Savings are against FIFO.
    Delay and lateness average over jobs that ran."""
    baseline = sum(r["emissions_gco2"] for r in results if r["policy"] == "FIFO")
    out = {}
    for policy in POLICIES:
        rows = [r for r in results if r["policy"] == policy]
        if not rows:
            continue
        total = sum(r["emissions_gco2"] for r in rows)
        late = [r["lateness"] for r in rows
                if r["deadline_miss"] and r["lateness"] is not None]
        misses = sum(bool(r["deadline_miss"]) for r in rows)
        by_type = {}
        for t in TYPES:
            sub = [r for r in rows if r["type"] == t]
            if sub:
                by_type[t] = {
                    "n": len(sub),
                    "emissions": sum(r["emissions_gco2"] for r in sub),
                    "avg_delay": mean([r["delay"] for r in sub
                                       if r["delay"] is not None]),
                    "misses": sum(bool(r["deadline_miss"]) for r in sub),
                }
        out[policy] = {
            "n": len(rows),
            "emissions": total,
            "saving_pct": 100 * (1 - total / baseline) if baseline else 0.0,
            "misses": misses,
            "miss_pct": 100 * misses / len(rows),
            "dropped": sum(r["start_time"] is None for r in rows),
            "avg_delay": mean([r["delay"] for r in rows if r["delay"] is not None]),
            "avg_lateness": mean(late),
            "max_lateness": max(late, default=0),
            "paused_pct": 100 * sum(r["pauses"] > 0 for r in rows) / len(rows),
            "by_type": by_type,
        }
    return out


def print_summary(results):
    summary = summarize(results)
    dropped = any(s["dropped"] for s in summary.values())
    print("\n--- Summary (scored days only; "
          + ("missed jobs were dropped and count as 0 g) ---" if dropped
             else "all jobs run, late ones included) ---"))
    for policy, s in summary.items():
        print(f"\n{policy}")
        print(f"Total emissions: {s['emissions']:.2f} gCO2 "
              f"({s['saving_pct']:.1f}% saved vs FIFO)")
        print(f"Average delay:   {s['avg_delay']:.2f} hours")
        if s["dropped"]:
            print(f"Deadline misses: {s['misses']} of {s['n']} "
                  f"({s['miss_pct']:.1f}%; dropped, never run)")
        else:
            print(f"Deadline misses: {s['misses']} of {s['n']} "
                  f"({s['miss_pct']:.1f}%; late by {s['avg_lateness']:.1f} h "
                  f"on average, {s['max_lateness']} h at most)")

        print(f"  {'type':15s} {'n':>5s} {'emissions':>11s} {'avg_delay':>10s} {'misses':>6s}")
        for t, b in s["by_type"].items():
            print(f"  {t:15s} {b['n']:>5d} {b['emissions']:>10.1f}g "
                  f"{b['avg_delay']:>9.2f}h {b['misses']:>6d}")


# ------------------------------------------------------------------------ CLI

def slack_arg(value):
    if value in SLACK_PROFILES:
        return value
    try:
        hours = int(value)
    except ValueError:
        hours = -1
    if hours < 0:
        raise argparse.ArgumentTypeError(
            f"expected {' or '.join(SLACK_PROFILES)} or a whole number of "
            f"hours, got {value!r}")
    return hours


def parse_args(argv=None):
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
    p.add_argument("--forecast", choices=FORECASTS,
                   default="persistence",
                   help="carbon forecast the policies decide on (default: "
                        "persistence, i.e. the same hour on the last observed "
                        "day; profile: 7-day average for each hour, adjusted "
                        "by the latest hour; learned: a linear model refitted "
                        "weekly on the last 8 weeks; weather: learned, with "
                        "wind, sun and temperature forecasts, needs "
                        "python fetch_weather.py)")
    p.add_argument("--forecast-error", type=float, default=0.1,
                   help="standard deviation of the relative error for "
                        "--forecast noisy (default 0.1)")
    p.add_argument("--slack", type=slack_arg, default="tight",
                   metavar="{" + ",".join(SLACK_PROFILES) + ",HOURS}",
                   help="how long jobs may wait: tight (at most 4 h, the "
                        "default), realistic (0 for Web, up to 12 h for "
                        "DataAnalytics, 12-24 h for Multimedia, 24-48 h for "
                        "ML), or the same number of hours for every job")
    p.add_argument("--seed", type=int, default=42, help="random seed (default 42)")
    p.add_argument("--arrival-model", choices=("diurnal", "poisson"), default="diurnal",
                   help="class-specific arrivals or uniform hourly arrivals "
                        "from a Poisson process conditioned on the daily count")
    p.add_argument("--cores", type=int, default=1,
                   help="parallel cores available each hour (default 1)")
    p.add_argument("--reserve", type=int, default=0,
                   help="cores Threshold and Carbon-Min keep free in every "
                        "hour for urgent jobs (default 0; FIFO, Hourly and Pausable "
                        "ignore it)")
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
    p.add_argument("--trace", metavar="SWF",
                   help="real jobs from a Parallel Workloads Archive log (.swf "
                        "or .swf.gz) instead of synthetic ones; NUM_JOBS and "
                        "--slack are then ignored (see traces.py)")
    p.add_argument("--trace-slack", choices=("stretch", "wait"), default="stretch",
                   help="slack for trace jobs: stretch (may finish up to "
                        "--trace-stretch times their runtime after arriving, "
                        "default) or wait (the time they waited on the real "
                        "machine)")
    p.add_argument("--trace-stretch", type=float, default=2.0,
                   help="with --trace-slack stretch: deadline = arrival + "
                        "STRETCH x runtime (default 2)")
    p.add_argument("--min-gain", type=float, default=0.0,
                   help="start-now rule for Hourly and Pausable: a job that "
                        "could start now waits only if a later window is "
                        "forecast to be at least this fraction cleaner, e.g. "
                        "0.05 (default 0: always take the cleanest window)")
    p.add_argument("--policies", nargs="+", choices=list(POLICIES)[1:],
                   default=list(POLICIES)[1:], metavar="POLICY",
                   help="policies to compare with FIFO (default: all of "
                        + ", ".join(list(POLICIES)[1:]) + ")")
    p.add_argument("--drop-misses", action="store_true",
                   help="naive scoring, for comparison: jobs that miss their "
                        "deadline never run and count as 0 g")
    p.add_argument("--midnight-cutoff", action="store_true",
                   help="naive scheduling, for comparison: slack ends at "
                        "local midnight of the arrival day")
    p.add_argument("--out", default="results.csv", help="output CSV path")
    args = p.parse_args(argv)

    if args.carbon and not args.day:
        p.error("--carbon needs --day")
    if args.day:
        try:
            day = date.fromisoformat(args.day)
        except ValueError:
            p.error(f"--day must be YYYY-MM-DD, got {args.day!r}")
    else:
        day = date(2024, 1, 1)

    cfg = Config(
        num_jobs=args.num_jobs, carbon=args.carbon, day=day, days=args.days,
        warmup=args.warmup, tz=args.tz, forecast=args.forecast,
        forecast_error=args.forecast_error, slack=args.slack, seed=args.seed,
        cores=args.cores, reserve=args.reserve, urgent_slack=args.urgent_slack,
        min_gain=args.min_gain,
        threshold=args.threshold, threshold_pct=args.threshold_pct,
        policies=tuple(args.policies), trace=args.trace,
        trace_slack=args.trace_slack, trace_stretch=args.trace_stretch,
        misses="drop" if args.drop_misses else "late",
        midnight_cutoff=args.midnight_cutoff, arrival_model=args.arrival_model,
    )
    try:
        cfg.check()
    except ValueError as e:
        p.error(str(e))
    return cfg, args.out


def main():
    cfg, out = parse_args()
    try:
        results, info = simulate(cfg)
    except ValueError as e:
        sys.exit(f"error: {e}")

    if info["threshold"] is not None:
        how = f"{info['threshold']:g} gCO2/kWh"
    else:
        how = f"{info['threshold_pct']:g}th percentile of the forecast for the next 24 h"
    last_day = cfg.day + timedelta(days=cfg.days - 1)
    carbon = info["scored_carbon"]
    forecast_desc = cfg.forecast + (
        f" (error {cfg.forecast_error:g})" if cfg.forecast == "noisy" else "")
    slack_desc = (f"{cfg.slack} h slack for every job" if isinstance(cfg.slack, int)
                  else f"{cfg.slack} slack")
    print(f"Carbon:    {info['source']}")
    print(f"           scored hours: min {min(carbon):g}, "
          f"max {max(carbon):g}, mean {mean(carbon):.1f} gCO2/kWh")
    print(f"Days:      {cfg.day} .. {last_day} ({cfg.days} scored, "
          f"{cfg.warmup} warm-up), local time {info['tz']}")
    print(f"Forecast:  {forecast_desc}")
    print(f"Threshold: {how}")
    if cfg.trace:
        rule = (f"deadline at {cfg.trace_stretch:g}x runtime" if cfg.trace_slack == "stretch"
                else "slack = time waited on the real machine")
        print(f"Jobs:      from {cfg.trace} ({rule})")
    else:
        print(f"Jobs:      {cfg.num_jobs} per day (seed {cfg.seed}, {slack_desc})")
        print(f"Arrivals:  {cfg.arrival_model}")
    print(f"Cores:     {cfg.cores}" + (
        f", {cfg.reserve} kept free by Threshold and Carbon-Min for jobs "
        f"with slack <= {cfg.urgent_slack} h" if cfg.reserve else ""))
    if cfg.misses == "drop" or cfg.midnight_cutoff:
        naive = [n for n, on in [("missed jobs dropped", cfg.misses == "drop"),
                                 ("midnight cutoff", cfg.midnight_cutoff)] if on]
        print(f"Naive:     {', '.join(naive)} (for comparison only)")
    if info["used_filled"]:
        print(f"Note:      {info['used_filled']} job-hours ran past the carbon "
              f"data and were scored with the same hour from a nearby day")

    with open(out, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(results)

    print_summary(results)
    print(f"\nResults written to {out}")


if __name__ == "__main__":
    main()
