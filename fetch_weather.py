# fetch_weather.py
"""
Download archived weather forecasts for each carbon zone from Open-Meteo
(https://open-meteo.com, free, no key) for the weather forecast in learned.py.

    python fetch_weather.py                # every zone, 2023 and 2024
    python fetch_weather.py --zones DE --years 2024

For each zone, a few points where its wind and solar plants are (POINTS) are
averaged into three hourly series:
  wind   a wind-power proxy from the 100 m wind speed: 0 below 3 m/s, rising
         with the cube of the speed to 1 at 12 m/s, where turbines reach
         full output, and 1 above
  solar  shortwave radiation, W/m2
  temp   2 m temperature, C (heating and cooling demand)

Each series comes as the forecast issued 0, 1, 2 and 3 days before the hour
(Open-Meteo's Previous Runs API: `_d0` is the latest run, which is close to
the observed weather; `_d1` is from the run a day earlier, and so on). A
forecast issued N hours ahead uses `_d1` up to 24 h, `_d2` up to 48 h and
`_d3` beyond, so it only sees what was forecast at the time. The day-ahead
runs are archived only from about March 2024 for wind (earlier for solar and
temperature); where they are missing the column is empty, and learned.py
falls back to `_d0`, which flatters the forecast (README, section 3.3).

Output: data/weather_<ZONE>_<year>.csv with datetime_utc and wind_d0 ..
temp_d3, from 7 days before the year to 7 days after it.
"""
import argparse
import csv
import json
import time
import urllib.request
from datetime import date, timedelta

API = "https://previous-runs-api.open-meteo.com/v1/forecast"
VARIABLES = {"wind": "wind_speed_100m", "solar": "shortwave_radiation",
             "temp": "temperature_2m"}
DAYS_BACK = (0, 1, 2, 3)

# (latitude, longitude): the main wind and solar areas of each zone.
POINTS = {
    "DE": [(54.3, 9.0), (53.5, 7.5), (52.5, 13.0), (51.0, 10.5), (48.5, 10.5)],
    "FR": [(50.0, 2.5), (48.5, 6.0), (47.5, 0.5), (44.0, 4.5), (43.5, 1.5)],
    "GB": [(57.5, -3.5), (55.5, -3.0), (54.0, 1.5), (53.0, -1.5), (51.5, -1.0)],
    "CA": [(35.1, -118.4), (34.8, -116.8), (36.8, -120.0), (38.1, -121.7), (33.0, -115.5)],
    "NO": [(59.9, 10.8), (60.8, 10.7), (59.3, 10.4), (61.2, 11.4)],
    "PL": [(54.4, 17.0), (53.5, 15.0), (52.2, 21.0), (51.0, 19.0), (50.3, 22.0)],
}


def wind_power(kmh):
    """Share of a turbine's full output at this 100 m wind speed."""
    v = kmh / 3.6
    return min(1.0, max(0.0, (v - 3) / 9)) ** 3 if v < 12 else 1.0


def fetch(zone, year):
    first, last = date(year, 1, 1) - timedelta(days=7), date(year, 12, 31) + timedelta(days=7)
    lats = ",".join(str(p[0]) for p in POINTS[zone])
    lons = ",".join(str(p[1]) for p in POINTS[zone])
    names = [v + ("" if d == 0 else f"_previous_day{d}")
             for v in VARIABLES.values() for d in DAYS_BACK]
    url = (f"{API}?latitude={lats}&longitude={lons}&hourly={','.join(names)}"
           f"&start_date={first}&end_date={last}&timezone=GMT")
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                data = json.load(r)
            break
        except OSError:
            if attempt == 4:
                raise
            time.sleep(10 * (attempt + 1))
    points = data if isinstance(data, list) else [data]
    times = points[0]["hourly"]["time"]

    rows = []
    for i, t in enumerate(times):
        row = {"datetime_utc": t + ":00Z"}
        for key, var in VARIABLES.items():
            for d in DAYS_BACK:
                name = var + ("" if d == 0 else f"_previous_day{d}")
                vals = [p["hourly"][name][i] for p in points]
                if any(v is None for v in vals):
                    row[f"{key}_d{d}"] = ""
                    continue
                if key == "wind":
                    vals = [wind_power(v) for v in vals]
                row[f"{key}_d{d}"] = round(sum(vals) / len(vals), 4)
        rows.append(row)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--zones", nargs="+", choices=list(POINTS), default=list(POINTS))
    p.add_argument("--years", nargs="+", type=int, default=[2023, 2024])
    args = p.parse_args()
    for year in args.years:
        for zone in args.zones:
            rows = fetch(zone, year)
            path = f"data/weather_{zone}_{year}.csv"
            with open(path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
            have = {c: sum(r[c] != "" for r in rows) for c in rows[0] if c != "datetime_utc"}
            print(f"{path}: {len(rows)} hours; hours with data: "
                  + ", ".join(f"{c} {n}" for c, n in have.items() if c.endswith(("d0", "d1"))))
            time.sleep(2)


if __name__ == "__main__":
    main()
