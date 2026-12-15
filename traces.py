# traces.py
"""
Real jobs from the Parallel Workloads Archive (Feitelson et al.), in place
of the synthetic jobs from generate_jobs.py.

The archive (https://www.cs.huji.ac.il/labs/parallel/workload/) holds
accounting logs of real parallel machines in the Standard Workload Format
(SWF): one line per job, with its submit time, wait, run time and
processors, and a header giving the log's start time and time zone. Files
may be gzipped.

The logs are from other years than the carbon data, so the jobs are
replayed: trace day k is mapped to simulated day k, starting from the
first trace day (after `skip_days`) on the same weekday as the first
simulated day. Each job keeps its local hour of day and weekday, moved to
the carbon zone's time zone. Times are rounded to whole hours: a job
arrives in the hour it was submitted and runs for its run time rounded up.

The logs do not say how long a job could have waited. With slack="stretch"
a job may finish up to `stretch` times its run time after it arrives, at
most MAX_SLACK hours later (a common way to set deadlines for HPC jobs);
with slack="wait" its slack is the time it actually waited in the queue
on the real machine (rounded down), which delays nobody more than they
were delayed anyway.

Each job uses as many cores as it had processors (at most `cores`); its
power is POWER_PER_CORE per core. Savings in % do not depend on the power.
"""
import gzip
import math
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

POWER_PER_CORE = 0.1     # kW
MAX_SLACK = 48           # hours
TRACE_TYPE = "HPC"

# SWF columns (1-based in the format description, 0-based here).
SUBMIT, WAIT, RUN, PROCS, REQ_PROCS, STATUS = 1, 2, 3, 4, 7, 10


def read_swf(path):
    """Returns (header, records). header maps keys such as "UnixStartTime"
    and "TimeZoneString" to strings; records are lists of numbers, one per
    job, with run time > 0."""
    opener = gzip.open if path.endswith(".gz") else open
    header, records = {}, []
    with opener(path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(";"):
                key, sep, value = line[1:].partition(":")
                if sep:
                    header.setdefault(key.strip(), value.strip())
                continue
            fields = line.split()
            if len(fields) >= 11 and float(fields[RUN]) > 0:
                # Only the first 11 columns are used; tuples keep large logs
                # (PIK-IPLEX: 717,000 jobs) small in each worker process.
                records.append(tuple(float(x) for x in fields[:STATUS + 1]))
    if "UnixStartTime" not in header:
        raise ValueError(f"{path}: no UnixStartTime in the SWF header")
    return header, records


def trace_tz(header):
    name = header.get("TimeZoneString")
    if name:
        return ZoneInfo(name)
    return timezone(timedelta(seconds=float(header.get("TimeZone", 0))))


def trace_jobs(path, first_day, days, tz, t0, hours_between, cores,
               slack="stretch", stretch=2.0, skip_days=0):
    """Jobs for simulated days first_day .. first_day + days - 1 (local
    time in `tz`), with arrival and deadline as hour indexes from t0 (use
    simulator.hours_between). Raises ValueError if the trace is too short."""
    header, records = read_swf(path)
    start = int(float(header["UnixStartTime"]))
    ttz = trace_tz(header)

    def local(rec):
        return datetime.fromtimestamp(start + rec[SUBMIT], ttz)

    first_trace = local(min(records, key=lambda r: r[SUBMIT])).date()
    first_trace += timedelta(days=skip_days)
    first_trace += timedelta(days=(first_day.weekday() - first_trace.weekday()) % 7)
    last_trace = first_trace + timedelta(days=days)
    if local(max(records, key=lambda r: r[SUBMIT])).date() < last_trace - timedelta(days=1):
        raise ValueError(f"{path} covers fewer than {days} days from {first_trace}")

    jobs = []
    for rec in records:
        when = local(rec)
        if not first_trace <= when.date() < last_trace:
            continue
        day = first_day + (when.date() - first_trace)
        arrive = datetime(day.year, day.month, day.day, when.hour, tzinfo=tz)
        arrival = hours_between(t0, arrive.astimezone(timezone.utc))
        runtime = max(1, math.ceil(rec[RUN] / 3600))
        procs = int(rec[PROCS] if rec[PROCS] > 0 else rec[REQ_PROCS])
        procs = min(max(procs, 1), cores)
        if slack == "wait":
            job_slack = min(MAX_SLACK, int(max(0.0, rec[WAIT]) // 3600))
        else:
            job_slack = min(MAX_SLACK, math.floor((stretch - 1) * runtime))
        jobs.append({
            "type": TRACE_TYPE,
            "arrival": arrival,
            "runtime": runtime,
            "slack": job_slack,
            "deadline": arrival + runtime + job_slack,
            "power": POWER_PER_CORE * procs,
            "cores": procs,
            "date": day.isoformat(),
        })
    jobs.sort(key=lambda j: (j["arrival"], j["runtime"]))
    return jobs
