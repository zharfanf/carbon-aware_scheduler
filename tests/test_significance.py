"""Tests for the paired significance tests (significance.py)."""
import csv
import math

import pytest

from significance import holm, paired, run_tests


def test_paired_test_matches_a_textbook_case():
    # Differences 1..5: mean 3, sd 1.581, t = 4.243 on 4 df, p = 0.0132.
    m, lo, hi, p = paired([1, 2, 3, 4, 5])
    assert m == 3
    assert p == pytest.approx(0.0132, abs=2e-4)
    half = 2.776445 * math.sqrt(2.5) / math.sqrt(5)
    assert (lo, hi) == pytest.approx((3 - half, 3 + half), abs=1e-3)


def test_no_difference_gives_p_one():
    assert paired([0.0, 0.0, 0.0])[3] == 1.0


def test_holm_adjusts_in_order_and_keeps_nan():
    adj = holm([0.01, 0.04, float("nan"), 0.03])
    assert adj[0] == pytest.approx(0.03)          # 3 x 0.01
    assert adj[3] == pytest.approx(0.06)          # 2 x 0.03
    assert adj[1] == pytest.approx(0.06)          # max(0.04, earlier 0.06)
    assert adj[2] != adj[2]


def test_runs_are_paired_by_zone_and_seed(tmp_path):
    fields = ["experiment", "zone", "setting", "seed", "policy", "saving_pct", "miss_pct"]
    rows = []
    for zone in ("DE", "FR"):
        for seed in range(3):
            rows.append(["improve", zone, "Hourly, profile", seed, "Hourly", 5 + seed, 2])
            rows.append(["improve", zone, "Carbon-Min, profile", seed, "Carbon-Min", 4 + seed, 3])
    with open(tmp_path / "improve_runs.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(fields)
        w.writerows(rows)
    out = run_tests(str(tmp_path))
    got = {(r["metric"], r["scope"]): r for r in out}
    # Every pair differs by exactly +1 saved and -1 missed.
    assert got["saving_pct", "pooled"]["diff"] == 1.0
    assert got["saving_pct", "pooled"]["n"] == 6
    assert got["miss_pct", "DE"]["diff"] == -1.0
    assert {r["comparison"] for r in out} == {"hour by hour vs on arrival (profile forecast)"}
