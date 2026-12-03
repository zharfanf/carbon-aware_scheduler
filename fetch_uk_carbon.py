# fetch_uk_carbon.py
"""
Download real carbon-intensity data for Great Britain from the official
NESO (National Energy System Operator) "Historic GB Generation Mix" dataset:
https://www.neso.energy/data-portal/historic-generation-mix

The source CSV (~60 MB, 2009 to today) has 30-minute values in UTC.
This script streams it, keeps the requested year(s), averages each pair of
half-hours to hourly, and writes data/uk_<YEAR>_hourly.csv with columns:
    datetime_utc, carbon_intensity_gco2_kwh

usage: python fetch_uk_carbon.py [YEAR ...]   (default 2024)
"""
import csv
import io
import os
import sys
import urllib.request
from collections import defaultdict
from datetime import datetime

URL = (
    "https://api.neso.energy/dataset/88313ae5-94e4-4ddc-a790-593554d8c6b9/"
    "resource/f93d1835-75bc-43e5-84ad-12472b180a98/download/df_fuel_ckan.csv"
)


def hours_in_year(year):
    return 8784 if year % 4 == 0 and (year % 100 != 0 or year % 400 == 0) else 8760


def main():
    years = [int(y) for y in sys.argv[1:]] or [2024]
    wanted = {str(y) for y in years}

    # year -> hour -> list of half-hour values
    buckets = {y: defaultdict(list) for y in years}

    print(f"Downloading {URL}")
    with urllib.request.urlopen(URL, timeout=300) as resp:
        reader = csv.DictReader(io.TextIOWrapper(resp, encoding="utf-8"))
        for row in reader:
            ts = row["DATETIME"]
            if ts[:4] not in wanted or not row["CARBON_INTENSITY"]:
                continue
            t = datetime.fromisoformat(ts)
            buckets[t.year][t.replace(minute=0, second=0)].append(
                float(row["CARBON_INTENSITY"])
            )

    os.makedirs("data", exist_ok=True)
    for year in years:
        hours = buckets[year]
        out = os.path.join("data", f"uk_{year}_hourly.csv")
        with open(out, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["datetime_utc", "carbon_intensity_gco2_kwh"])
            for hour in sorted(hours):
                vals = hours[hour]
                w.writerow([hour.strftime("%Y-%m-%dT%H:%M:%SZ"),
                            round(sum(vals) / len(vals), 1)])
        print(f"Wrote {len(hours)} hours to {out} "
              f"(full year = {hours_in_year(year)})")


if __name__ == "__main__":
    main()
