# fetch_electricitymaps.py
"""
Download hourly carbon intensity for a zone from the Electricity Maps API.

With years, downloads each full year to data/em_<ZONE>_<YEAR>_hourly.csv.
Without, merges the last 24 hours into data/em_<ZONE>_hourly.csv; recent
values are often estimates, so later runs also refresh existing hours.

Values are lifecycle, flow-traced averages (the API defaults), in UTC.

The API key is read from the ELECTRICITYMAPS_API_KEY environment variable, or
from a line ELECTRICITYMAPS_API_KEY=... in a .env file (ignored by git).

usage: python fetch_electricitymaps.py ZONE [YEAR ...]
       e.g. python fetch_electricitymaps.py DE 2024
"""
import csv
import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone

API = "https://api.electricitymaps.com/v3/carbon-intensity"
CHUNK = timedelta(days=10)  # hourly data requested per past-range call
KEY_NAME = "ELECTRICITYMAPS_API_KEY"
FIELDS = ["datetime_utc", "carbon_intensity_gco2_kwh", "is_estimated"]


def get_api_key():
    key = os.environ.get(KEY_NAME, "").strip()
    if not key and os.path.exists(".env"):
        with open(".env", encoding="utf-8-sig") as f:
            for line in f:
                name, _, value = line.partition("=")
                if name.strip() == KEY_NAME:
                    key = value.strip().strip("\"'")
    if not key:
        sys.exit(f"error: no API key. Set {KEY_NAME} or add it to .env")
    return key


def call_api(endpoint, key, **params):
    url = f"{API}/{endpoint}?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(url, headers={
        "auth-token": key,
        "Accept": "application/json",
    })
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return json.load(resp)
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:300]
        sys.exit(f"error: API returned HTTP {e.code} for {params}: {detail}")
    except urllib.error.URLError as e:
        sys.exit(f"error: could not reach the API: {e.reason}")


def fetch_year(zone, year, key):
    """Return all records for a UTC year, fetched in chunks."""
    start, stop = datetime(year, 1, 1), datetime(year + 1, 1, 1)
    records = []
    while start < stop:
        end = min(start + CHUNK, stop)
        records += call_api("past-range", key, zone=zone,
                            start=f"{start:%Y-%m-%dT%H:%M:%SZ}",
                            end=f"{end:%Y-%m-%dT%H:%M:%SZ}")["data"]
        start = end
    return records


def to_rows(records):
    """Convert API records to CSV rows keyed by UTC hour."""
    rows = {}
    for rec in records:
        if rec.get("carbonIntensity") is None:
            continue
        t = datetime.fromisoformat(rec["datetime"].replace("Z", "+00:00"))
        stamp = t.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:00:00Z")
        rows[stamp] = {
            "datetime_utc": stamp,
            "carbon_intensity_gco2_kwh": rec["carbonIntensity"],
            "is_estimated": rec.get("isEstimated", ""),
        }
    return rows


def merge_csv(path, new_rows):
    rows = {}
    if os.path.exists(path):
        with open(path, newline="") as f:
            rows = {r["datetime_utc"]: r for r in csv.DictReader(f)}
    added = len(new_rows.keys() - rows.keys())
    rows.update(new_rows)

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows[k] for k in sorted(rows))
    return added, len(rows)


def save(path, rows):
    if not rows:
        sys.exit(f"error: the API returned no carbon data for {path}")
    added, total = merge_csv(path, rows)
    print(f"Wrote {path}: {min(rows)} .. {max(rows)} "
          f"({added} new, {total} total hours)")


def main():
    if len(sys.argv) < 2:
        sys.exit("usage: python fetch_electricitymaps.py ZONE [YEAR ...]")
    zone = sys.argv[1].upper()
    if not re.fullmatch(r"[A-Z0-9-]+", zone):
        sys.exit(f"error: invalid zone {zone!r}")
    years = [int(y) for y in sys.argv[2:]]
    key = get_api_key()

    if not years:
        rows = to_rows(call_api("history", key, zone=zone)["history"])
        save(os.path.join("data", f"em_{zone}_hourly.csv"), rows)
    for year in years:
        rows = to_rows(fetch_year(zone, year, key))
        rows = {k: r for k, r in rows.items() if k.startswith(f"{year}-")}
        save(os.path.join("data", f"em_{zone}_{year}_hourly.csv"), rows)


if __name__ == "__main__":
    main()
