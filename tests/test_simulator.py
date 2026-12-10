"""Tests for simulator.py: forecasts, time handling and whole runs."""
import os
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pytest

from generate_jobs import generate_jobs
from simulator import (
    POLICIES,
    Config,
    Forecast,
    build_trace,
    hours_between,
    local_midnight,
    parse_args,
    percentile,
    simulate,
    summarize,
    zone_timezone,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DE = os.path.join(ROOT, "data", "em_DE_2024_hourly.csv")
needs_de = pytest.mark.skipif(not os.path.exists(DE), reason="no German carbon data")


# ------------------------------------------------------------------ forecasts

ACTUAL = [float(i) for i in range(100)]


def test_perfect_forecast_is_the_actual_carbon():
    f = Forecast(ACTUAL, "perfect")
    assert f.at(30)[0:100] == ACTUAL


def test_persistence_repeats_the_last_observed_day():
    f = Forecast(ACTUAL, "persistence").at(50)
    assert f[49] == 49          # the past is known
    assert f[50] == 26          # 24 h earlier
    assert f[73] == 49          # still the last observed day
    assert f[74] == 26          # two days ahead: same observed day again


@pytest.mark.parametrize("method", ["persistence", "profile", "learned"])
def test_forecasts_never_use_values_from_the_future(method):
    issued = 40
    changed = ACTUAL[:issued] + [9999.0] * (len(ACTUAL) - issued)
    a = Forecast(ACTUAL, method).at(issued)
    b = Forecast(changed, method).at(issued)
    assert a[issued:100] == b[issued:100]


DAILY = [100.0 + 50 * (h % 24 >= 12) for h in range(24 * 12)]   # same every day


def test_learned_forecast_never_uses_the_future_over_a_long_trace():
    import random
    rng = random.Random(0)
    actual = [200 + 100 * (h % 24 < 8) + rng.gauss(0, 30) for h in range(24 * 40)]
    issued = 24 * 30 + 7
    changed = actual[:issued] + [9999.0] * (len(actual) - issued)
    a = Forecast(actual, "learned").at(issued)
    b = Forecast(changed, "learned").at(issued)
    assert a[issued:issued + 60] == b[issued:issued + 60]


def test_learned_forecast_falls_back_to_the_profile_at_first():
    f, p = Forecast(DAILY, "learned").at(30), Forecast(DAILY, "profile").at(30)
    assert f[30:80] == p[30:80]


def test_learned_forecast_learns_a_weekly_pattern():
    # Weekends are 100 lower; after a few weeks the learned forecast knows
    # that, while the 7-day profile only averages it in.
    days = 24 * 7 * 8
    weekend = [(h // 24) % 7 >= 5 for h in range(days)]
    actual = [300.0 - 100 * w + 50 * (h % 24 >= 12) for h, w in enumerate(weekend)]
    issued = 24 * (7 * 6 + 5)                  # a Saturday, 00:00
    learned = Forecast(actual, "learned", weekend=weekend).at(issued)
    profile = Forecast(actual, "profile").at(issued)
    err = lambda f: sum(abs(f[h] - actual[h]) for h in range(issued, issued + 24))
    assert err(learned) < 0.2 * err(profile)


def test_profile_forecast_is_exact_for_a_repeating_day():
    f = Forecast(DAILY, "profile").at(24 * 8 + 5)
    assert f[24 * 8 + 5:24 * 11] == DAILY[24 * 8 + 5:24 * 11]


def test_profile_forecast_carries_a_fading_anomaly():
    actual = list(DAILY)
    issued = 24 * 8 + 5
    actual[issued - 1] += 70           # the latest hour is 70 above normal
    f = Forecast(actual, "profile").at(issued)
    profile = Forecast(actual, "profile").profile
    anomaly = actual[issued - 1] - profile[issued - 1]
    assert 0 < anomaly < 70            # the hour itself is part of the average
    assert f[issued] == pytest.approx(DAILY[issued] + anomaly * 0.98)
    assert f[issued + 30] == pytest.approx(DAILY[issued + 30] + anomaly * 0.98 ** 31)
    assert f[issued] - DAILY[issued] > f[issued + 30] - DAILY[issued + 30] > 0


def test_noisy_forecast_is_reproducible_and_non_negative():
    a = Forecast(ACTUAL, "noisy", error=0.5, seed=1).at(0)[0:100]
    b = Forecast(ACTUAL, "noisy", error=0.5, seed=1).at(0)[0:100]
    c = Forecast(ACTUAL, "noisy", error=0.5, seed=2).at(0)[0:100]
    assert a == b != c
    assert min(a) >= 0
    assert Forecast(ACTUAL, "noisy", error=0.0).at(0)[0:100] == ACTUAL


def test_forecast_view_behaves_like_a_list():
    view = Forecast(ACTUAL, "perfect").at(0)
    assert len(view) == 100
    assert view[10:13] == [10, 11, 12]


# ---------------------------------------------------------------- small utils

def test_percentile_nearest_rank():
    values = [5, 1, 4, 2, 3]
    assert percentile(values, 0) == 1
    assert percentile(values, 40) == 2
    assert percentile(values, 100) == 5


@pytest.mark.parametrize("day, hours", [
    (date(2024, 3, 31), 23),   # clocks go forward
    (date(2024, 10, 27), 25),  # clocks go back
    (date(2024, 6, 1), 24),
])
def test_local_days_have_the_right_length_across_dst(day, hours):
    tz = ZoneInfo("Europe/Berlin")
    start = local_midnight(day, tz)
    assert hours_between(start, local_midnight(day + timedelta(days=1), tz)) == hours


def test_local_midnight_is_in_utc():
    t = local_midnight(date(2024, 1, 2), ZoneInfo("America/Los_Angeles"))
    assert t == datetime(2024, 1, 2, 8, tzinfo=timezone.utc)


@pytest.mark.parametrize("name, tz", [
    ("em_DE_2024_hourly.csv", "Europe/Berlin"),
    ("em_US-CAL-CISO_hourly.csv", "America/Los_Angeles"),
    ("data/uk_2024_hourly.csv", "Europe/London"),
    ("em_XX_2024_hourly.csv", None),
    ("something.csv", None),
])
def test_zone_timezone_from_file_names(name, tz):
    assert zone_timezone(name) == tz


def test_build_trace_fills_from_neighbouring_days():
    t0 = datetime(2024, 1, 1, tzinfo=timezone.utc)
    by_hour = {t0 + timedelta(hours=h): float(h) for h in range(24, 48)}
    actual, filled = build_trace(by_hour, t0, 72, scored=(24, 48))
    assert actual[0:24] == actual[24:48] == actual[48:72]
    assert filled == [True] * 24 + [False] * 24 + [True] * 24


def test_build_trace_rejects_gaps_in_the_scored_days():
    t0 = datetime(2024, 1, 1, tzinfo=timezone.utc)
    by_hour = {t0 + timedelta(hours=h): 1.0 for h in range(48) if h != 30}
    with pytest.raises(ValueError, match="missing 1 hours"):
        build_trace(by_hour, t0, 48, scored=(24, 48))


# ------------------------------------------------------------------ whole runs

SMALL = dict(num_jobs=30, days=3, cores=3, slack="realistic")


def by_policy(rows):
    out = {}
    for r in rows:
        out.setdefault(r["policy"], []).append(r)
    return out


def test_every_scored_job_is_scored_once_per_policy():
    rows, _ = simulate(Config(**SMALL))
    groups = by_policy(rows)
    assert set(groups) == set(POLICIES)
    for policy_rows in groups.values():
        assert len(policy_rows) == 30 * 3
        assert len({r["job_id"] for r in policy_rows}) == 30 * 3


def test_runs_are_reproducible():
    assert simulate(Config(**SMALL))[0] == simulate(Config(**SMALL))[0]


@pytest.mark.parametrize("cores, reserve", [(1, 0), (3, 0), (4, 2)])
def test_schedules_respect_arrivals_deadlines_and_cores(cores, reserve):
    cfg = Config(num_jobs=40, days=3, cores=cores, reserve=reserve, slack="realistic")
    rows, _ = simulate(cfg)
    for policy, policy_rows in by_policy(rows).items():
        used = Counter()
        for r in policy_rows:
            assert r["start_time"] >= r["arrival"]
            assert r["delay"] == r["start_time"] - r["arrival"]
            assert r["deadline_miss"] == (r["completion_time"] > r["deadline"])
            if policy == "Pausable":        # may pause; cores checked in
                assert r["completion_time"] >= r["start_time"] + r["runtime"]
                continue                    # test_scheduler instead
            assert r["completion_time"] == r["start_time"] + r["runtime"]
            for h in range(r["start_time"], r["completion_time"]):
                used[h] += 1
        # Scored jobs alone never need more cores than there are.
        assert not used or max(used.values()) <= cores, policy


def test_with_spare_cores_fifo_never_waits_and_nobody_misses():
    rows, _ = simulate(Config(num_jobs=50, days=2, cores=200, slack="realistic"))
    for r in rows:
        assert not r["deadline_miss"]
        if r["policy"] == "FIFO":
            assert r["delay"] == 0


def test_carbon_min_with_perfect_forecast_picks_each_jobs_cleanest_window():
    cfg = Config(num_jobs=50, days=2, cores=200, slack="realistic", forecast="perfect")
    rows, _ = simulate(cfg)
    s = summarize(rows)
    assert s["Carbon-Min"]["emissions"] <= s["Threshold"]["emissions"] <= s["FIFO"]["emissions"]
    fifo = {r["job_id"]: r for r in rows if r["policy"] == "FIFO"}
    for r in rows:
        if r["policy"] == "Carbon-Min":
            assert r["emissions_gco2"] <= fifo[r["job_id"]]["emissions_gco2"]
            # With no forecast error the decision and the score agree.
            assert r["emissions_gco2"] == r["forecast_emissions_gco2"]


@pytest.mark.parametrize("policy", ["FIFO", "Hourly"])
def test_fifo_and_hourly_ignore_the_reserve(policy):
    base = dict(num_jobs=40, days=2, cores=4, slack="realistic")
    a = [r for r in simulate(Config(**base))[0] if r["policy"] == policy]
    b = [r for r in simulate(Config(**base, reserve=2))[0] if r["policy"] == policy]
    assert a == b


def test_hourly_matches_carbon_min_when_cores_are_plentiful():
    # Without competition for cores and with a forecast that does not change
    # its mind, re-planning every hour cannot find a better window.
    cfg = Config(num_jobs=60, days=3, cores=500, slack="realistic",
                 forecast="perfect", policies=("Carbon-Min", "Hourly"))
    rows, _ = simulate(cfg)
    starts = {}
    for r in rows:
        starts.setdefault(r["job_id"], {})[r["policy"]] = r["start_time"]
    assert all(s["Hourly"] == s["Carbon-Min"] for s in starts.values())


def test_policies_option_limits_the_run_but_keeps_fifo():
    rows, _ = simulate(Config(num_jobs=10, policies=("Hourly",)))
    assert {r["policy"] for r in rows} == {"FIFO", "Hourly"}
    with pytest.raises(ValueError):
        simulate(Config(num_jobs=10, policies=("Fastest",)))


def test_arrivals_follow_local_time():
    cfg = Config(num_jobs=20, days=1, tz="America/Los_Angeles", cores=50)
    rows, _ = simulate(cfg)
    local = sorted(j["arrival"] for j in generate_jobs(20, seed="42:0", clip=False))
    assert sorted(r["arrival"] for r in rows if r["policy"] == "FIFO") == local


def test_arrivals_follow_local_time_across_a_dst_change():
    # 2024-03-31 has 23 hours in Berlin, so day 2's local hour h is h + 23.
    cfg = Config(num_jobs=20, day=date(2024, 3, 31), days=2, tz="Europe/Berlin", cores=50)
    rows, _ = simulate(cfg)
    day2 = sorted(r["arrival"] for r in rows
                  if r["policy"] == "FIFO" and r["date"] == "2024-04-01")
    local = sorted(j["arrival"] + 23 for j in generate_jobs(20, seed="42:1", clip=False))
    assert day2 == local


def test_drop_misses_runs_nothing_late_and_counts_zero_grams():
    cfg = Config(num_jobs=60, days=2, cores=1, slack="tight", misses="drop")
    rows, _ = simulate(cfg)
    missed = [r for r in rows if r["deadline_miss"]]
    assert missed, "expected an overloaded core to miss deadlines"
    for r in missed:
        if r["policy"] == "Pausable" and r["start_time"] is not None:
            continue        # a paused job, once started, is finished late
        assert r["start_time"] is None and r["emissions_gco2"] == 0
    assert all(r["start_time"] is not None for r in rows if not r["deadline_miss"])


def test_late_misses_run_every_job():
    rows, _ = simulate(Config(num_jobs=60, days=2, cores=1, slack="tight"))
    assert any(r["deadline_miss"] for r in rows)
    assert all(r["start_time"] is not None and r["emissions_gco2"] > 0 for r in rows)


def test_midnight_cutoff_ends_slack_at_midnight():
    cfg = Config(num_jobs=100, days=2, cores=50, slack="realistic", midnight_cutoff=True)
    rows, _ = simulate(cfg)
    for r in rows:
        day_end = 24 * (1 + (r["date"] == "2024-01-02"))
        assert r["deadline"] <= max(day_end, r["arrival"] + r["runtime"])
        assert r["slack"] == r["deadline"] - r["arrival"] - r["runtime"] >= 0


def test_summary_savings_are_against_fifo():
    rows, _ = simulate(Config(**SMALL))
    s = summarize(rows)
    assert s["FIFO"]["saving_pct"] == 0
    expected = 100 * (1 - s["Carbon-Min"]["emissions"] / s["FIFO"]["emissions"])
    assert s["Carbon-Min"]["saving_pct"] == pytest.approx(expected)


@needs_de
def test_real_carbon_data_run():
    cfg = Config(num_jobs=50, carbon=DE, day=date(2024, 3, 30), days=3, cores=8,
                 slack="realistic", reserve=2)
    rows, info = simulate(cfg)
    assert info["tz"] == "Europe/Berlin"
    assert len(info["scored_carbon"]) == 24 + 23 + 24   # spans the DST change
    assert len(rows) == 3 * 50 * len(POLICIES)


@needs_de
def test_missing_scored_data_is_an_error():
    with pytest.raises(ValueError, match="missing"):
        simulate(Config(num_jobs=5, carbon=DE, day=date(2025, 6, 1)))


# ------------------------------------------------------------------------ CLI

def test_cli_builds_a_config():
    cfg, out = parse_args(["25", "--slack", "12", "--cores", "4", "--reserve", "1",
                           "--drop-misses", "--midnight-cutoff", "--out", "x.csv"])
    assert (cfg.num_jobs, cfg.slack, cfg.cores, cfg.reserve, out) == (25, 12, 4, 1, "x.csv")
    assert cfg.misses == "drop" and cfg.midnight_cutoff
    assert cfg.policies == ("Threshold", "Carbon-Min", "Hourly", "Pausable")
    cfg, _ = parse_args(["10", "--policies", "Hourly", "--forecast", "profile"])
    assert cfg.policies == ("Hourly",) and cfg.forecast == "profile"


@pytest.mark.parametrize("argv", [
    ["10", "--slack", "loose"],
    ["10", "--cores", "2", "--reserve", "2"],
    ["10", "--carbon", "x.csv"],                 # needs --day
    ["10", "--day", "2024-13-01"],
    ["10", "--tz", "Mars/Olympus"],
    ["10", "--policies", "FIFO"],
    ["10", "--forecast", "crystal-ball"],
])
def test_cli_rejects_bad_arguments(argv):
    with pytest.raises(SystemExit):
        parse_args(argv)


def test_norway_and_poland_files_get_their_time_zones():
    assert zone_timezone("data/em_NO-NO1_2024_hourly.csv") == "Europe/Oslo"
    assert zone_timezone("em_PL_2023_hourly.csv") == "Europe/Warsaw"


# ------------------------------------------------------------ weather forecast

def wind_world(days=8 * 7, seed=0):
    """Carbon driven by wind that changes from day to day, so carbon history
    cannot predict it but a wind forecast can. Returns (actual, wind)."""
    import random
    rng = random.Random(seed)
    wind, level = [], 0.5
    for h in range(24 * days):
        if h % 12 == 0:
            level = rng.random()
        wind.append(level)
    actual = [400.0 - 300 * w + 30 * (h % 24 >= 12) for h, w in enumerate(wind)]
    return actual, wind


def weather_of(wind, ahead=None):
    """Weather in the form learned.py wants. `ahead` gives the day-ahead
    runs (all three); None leaves them missing (NaN)."""
    import numpy as np
    from learned import WEATHER_DAYS
    n = len(wind)
    w = np.full((WEATHER_DAYS, n), np.nan)
    w[0] = wind
    if ahead is not None:
        w[1:] = ahead
    flat = np.full((WEATHER_DAYS, n), np.nan)
    flat[0] = 0.0
    if ahead is not None:
        flat[1:] = 0.0
    temp = np.full((WEATHER_DAYS, n), np.nan)
    temp[0] = 18.0
    if ahead is not None:
        temp[1:] = 18.0
    return {"wind": w, "solar": flat, "temp": temp}


def forecast_error(f, actual, issued, hours=48):
    view = f.at(issued)
    return sum(abs(view[h] - actual[h]) for h in range(issued, issued + hours))


def test_weather_forecast_learns_carbon_from_the_wind():
    actual, wind = wind_world()
    issued = 24 * 7 * 7 + 5
    learned = Forecast(actual, "learned")
    weather = Forecast(actual, "weather", weather=weather_of(wind, wind))
    assert forecast_error(weather, actual, issued) < 0.3 * forecast_error(learned, actual, issued)


def test_weather_forecast_uses_the_run_issued_ahead_not_the_latest():
    # The latest run knows the wind; the day-ahead runs say nothing (0.5).
    # Lead-matched, the forecast cannot use the wind; with the latest run
    # it can, which is why missing day-ahead runs flatter it.
    import numpy as np
    actual, wind = wind_world()
    issued = 24 * 7 * 7 + 5
    w = weather_of(wind, np.full(len(wind), 0.5))
    matched = Forecast(actual, "weather", weather=w)
    latest = Forecast(actual, "weather", weather=w, lead_matched=False)
    assert forecast_error(matched, actual, issued) > 3 * forecast_error(latest, actual, issued)


def test_weather_forecast_falls_back_to_the_latest_run_where_day_ahead_is_missing():
    actual, wind = wind_world()
    issued = 24 * 7 * 7 + 5
    missing = Forecast(actual, "weather", weather=weather_of(wind))
    latest = Forecast(actual, "weather", weather=weather_of(wind), lead_matched=False)
    assert missing.at(issued)[issued:issued + 60] == latest.at(issued)[issued:issued + 60]


def test_weather_forecast_never_uses_future_carbon():
    actual, wind = wind_world()
    issued = 24 * 7 * 7 + 5
    changed = actual[:issued] + [9999.0] * (len(actual) - issued)
    w = weather_of(wind, wind)
    a = Forecast(actual, "weather", weather=w).at(issued)
    b = Forecast(changed, "weather", weather=w).at(issued)
    assert a[issued:issued + 60] == b[issued:issued + 60]


def test_weather_file_is_found_from_the_carbon_file_name():
    from simulator import weather_file
    assert weather_file("data/em_DE_2024_hourly.csv") == os.path.join("data", "weather_DE_2024.csv")
    assert weather_file("data/uk_2023_hourly.csv") == os.path.join("data", "weather_GB_2023.csv")
    assert weather_file("data/em_US-CAL-CISO_2024_hourly.csv") == \
        os.path.join("data", "weather_CA_2024.csv")
    assert weather_file("data/em_DE_hourly.csv") is None


def test_weather_forecast_needs_a_carbon_file_with_weather():
    with pytest.raises(ValueError, match="weather"):
        Config(forecast="weather").check()
    with pytest.raises(ValueError, match="weather"):
        Forecast([1.0] * 48, "weather")


def test_weather_series_fills_the_latest_run_but_not_missing_day_ahead_runs(tmp_path):
    import math
    from simulator import weather_series
    cols = [f"{k}_d{d}" for k in ("wind", "solar", "temp") for d in range(4)]
    path = tmp_path / "weather_DE_2024.csv"
    lines = ["datetime_utc," + ",".join(cols)]
    for h, wind in ((0, "0.2"), (1, ""), (2, "0.6")):
        vals = {c: "1" for c in cols}
        vals["wind_d0"], vals["wind_d1"] = wind, ""
        lines.append(f"2024-03-01T0{h}:00:00Z," + ",".join(vals[c] for c in cols))
    path.write_text("\n".join(lines) + "\n")
    t0 = datetime(2024, 3, 1, tzinfo=timezone.utc)
    got = weather_series(str(path), [t0 + timedelta(hours=h) for h in range(4)])
    assert list(got["wind"][0]) == [0.2, 0.2, 0.6, 0.6]     # gaps filled
    assert all(math.isnan(v) for v in got["wind"][1])        # day-ahead stays missing
    assert list(got["solar"][2][:3]) == [1.0] * 3            # older runs not filled
    assert math.isnan(got["solar"][2][3])
