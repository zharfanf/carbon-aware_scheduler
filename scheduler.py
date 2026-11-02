# scheduler.py
"""
Carbon-aware scheduling policies.

All policies are timeline-aware: they accept a shared `timeline` list
(one boolean per hour) that tracks whether each hour is already occupied,
and they return (start_time, emissions, deadline_miss).

A policy that cannot find any feasible window returns
(None, None, True) to signal a deadline miss explicitly.
"""


def _valid_window(start, runtime, carbon_intensity):
    return 0 <= start and start + runtime <= len(carbon_intensity)


def calculate_emissions(job, start_time, carbon_intensity):
    """Sum gCO2 over [start_time, start_time + runtime). Hourly steps."""
    if not _valid_window(start_time, job["runtime"], carbon_intensity):
        raise ValueError(
            f"Window {start_time}..{start_time + job['runtime']} "
            f"outside carbon trace (len={len(carbon_intensity)})"
        )
    return job["power"] * sum(
        carbon_intensity[start_time:start_time + job["runtime"]]
    )


def _window_free(timeline, start, runtime):
    return all(not timeline[h] for h in range(start, start + runtime))


def _mark_busy(timeline, start, runtime):
    for h in range(start, start + runtime):
        timeline[h] = True


def _first_free_hour(timeline, arrival):
    h = arrival
    while h < len(timeline) and timeline[h]:
        h += 1
    return h


def _feasible_starts(job, timeline):
    """Yield all start times where the window is free and the deadline is met."""
    earliest = max(job["arrival"], _first_free_hour(timeline, job["arrival"]))
    latest = job["deadline"] - job["runtime"]
    if latest < earliest:
        return
    for s in range(earliest, latest + 1):
        if _window_free(timeline, s, job["runtime"]):
            yield s


def fifo_schedule(job, carbon_intensity, timeline):
    """Run as soon as the machine is free (baseline)."""
    start = _first_free_hour(timeline, job["arrival"])
    if start + job["runtime"] > job["deadline"]:
        return None, None, True
    _mark_busy(timeline, start, job["runtime"])
    return start, calculate_emissions(job, start, carbon_intensity), False


def threshold_schedule(job, carbon_intensity, timeline, threshold=300):
    """Earliest feasible window with avg CI <= threshold; else cleanest window."""
    candidates = list(_feasible_starts(job, timeline))
    if not candidates:
        return None, None, True

    for s in candidates:
        avg = sum(carbon_intensity[s:s + job["runtime"]]) / job["runtime"]
        if avg <= threshold:
            _mark_busy(timeline, s, job["runtime"])
            return s, calculate_emissions(job, s, carbon_intensity), False

    # Fallback: cleanest feasible window (NOT latest start — that was the bug)
    best = min(candidates, key=lambda s: calculate_emissions(job, s, carbon_intensity))
    _mark_busy(timeline, best, job["runtime"])
    return best, calculate_emissions(job, best, carbon_intensity), False


def carbon_min_schedule(job, carbon_intensity, timeline):
    """Cleanest feasible window; tie-break to earliest start (reduces contention)."""
    candidates = list(_feasible_starts(job, timeline))
    if not candidates:
        return None, None, True

    best = min(
        candidates,
        key=lambda s: (calculate_emissions(job, s, carbon_intensity), s),
    )
    _mark_busy(timeline, best, job["runtime"])
    return best, calculate_emissions(job, best, carbon_intensity), False