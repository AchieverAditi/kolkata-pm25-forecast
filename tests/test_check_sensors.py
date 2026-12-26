import io
import json
import urllib.error
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from check_sensors import fetch_sensor, get_json, parse_results, summarize_series, windows
from find_stations import StationError

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)


class Resp:
    def __init__(self, data):
        self.data = json.dumps(data).encode()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self):
        return self.data


def row(hour, value, units="µg/m³", snake=False):
    utc = T0 + timedelta(hours=hour)
    key = "datetime_from" if snake else "datetimeFrom"
    local = (utc + timedelta(hours=5, minutes=30)).strftime("%Y-%m-%dT%H:%M:%S+05:30")      # India: UTC+5:30
    return {"value": value, "parameter": {"units": units},
            "period": {key: {"utc": utc.strftime("%Y-%m-%dT%H:%M:%SZ"), "local": local}}}


def test_windows_cover_range_without_overlap():
    w = windows(T0, T0 + timedelta(days=75), days=30)
    assert [(b - a).days for a, b in w] == [30, 30, 15] and w[0][0] == T0 and w[-1][1] == T0 + timedelta(days=75)
    assert all(w[i][1] == w[i + 1][0] for i in range(len(w) - 1)) and windows(T0, T0) == []


def test_parse_results_reads_both_name_styles_and_skips_unreadable():
    rows = parse_results([row(0, 10.5), row(1, 20, snake=True), {"value": None, "period": {}}, {"value": 5}])
    assert len(rows) == 2 and rows[0][2] == 10.5 and rows[1][0] == pd.Timestamp("2026-01-01 01:00") and rows[0][3] == "µg/m³"
    assert rows[0][1] == pd.Timestamp("2026-01-01 05:30")                      # local wall-clock time, no timezone attached
    no_local = {"value": 1, "period": {"datetimeFrom": {"utc": "2026-01-01T00:00:00Z"}}}
    assert parse_results([no_local])[0][1] == pd.Timestamp("2026-01-01 05:30")  # falls back to converting UTC to India time


def test_summary_counts_gaps_negatives_and_outliers():
    base = pd.Timestamp("2026-01-01 00:00")
    df = pd.DataFrame({"hour_local": [base + pd.Timedelta(hours=h) for h in (0, 1, 2, 7, 8, 9)],
                       "pm25": [10.0, -3.0, 20.0, 1500.0, 30.0, 40.0], "units": ["µg/m³"] * 6})
    info = summarize_series(df, base, base + pd.Timedelta(hours=10))
    assert info["expected_hours"] == 10 and info["hours_with_value"] == 6 and info["coverage_pct"] == 60.0
    assert info["longest_gap_hours"] == 4                                    # hours 3,4,5,6 missing
    assert info["negative_values"] == 1 and info["above_1000"] == 1 and info["units"] == ["µg/m³"]
    assert info["values_outside_window"] == 0 and isinstance(info["coverage_pct"], float)
    assert summarize_series(pd.DataFrame(columns=["hour_local", "pm25", "units"]), base, base + pd.Timedelta(hours=5))["coverage_pct"] == 0.0


def test_india_half_hour_offset_regression():
    """The real pattern from OpenAQ for India: UTC stamps like 07:30Z, local stamps on the hour (13:00+05:30).
    Counting against whole UTC hours matched nothing (0% coverage, seen on the first real run); local time must match."""
    base = datetime(2025, 12, 26, 7, 30, tzinfo=timezone.utc)
    results = []
    for h in range(48):
        utc = base + timedelta(hours=h)
        local = (utc + timedelta(hours=5, minutes=30)).strftime("%Y-%m-%dT%H:%M:%S+05:30")
        results.append({"value": 10.0 + h, "parameter": {"units": "µg/m³"},
                        "period": {"datetimeFrom": {"utc": utc.strftime("%Y-%m-%dT%H:%M:%SZ"), "local": local}}})
    df = pd.DataFrame(parse_results(results), columns=["hour_utc", "hour_local", "pm25", "units"])
    assert (df["hour_utc"].dt.minute == 30).all() and (df["hour_local"].dt.minute == 0).all()
    start_local = pd.Timestamp("2025-12-26 13:00")
    info = summarize_series(df, start_local, start_local + pd.Timedelta(hours=48))
    assert info["hours_with_value"] == 48 and info["coverage_pct"] == 100.0 and info["longest_gap_hours"] == 0
    # the old method (whole UTC hours) would have found nothing:
    utc_full = pd.date_range("2025-12-26 08:00", periods=48, freq="h")
    assert df.set_index("hour_utc")["pm25"].reindex(utc_full).notna().sum() == 0


def test_fetch_paginates_dedupes_and_stays_in_window():
    pages = {1: [row(0, 1), row(1, 2)], 2: [row(1, 2)]}                      # limit=2: page 1 is full, page 2 is short (and repeats hour 1)
    calls = []

    def fake(request, timeout):
        url = request.full_url
        calls.append(url)
        page = int(url.split("page=")[1].split("&")[0].split("%")[0]) if "page=" in url else 1
        return Resp({"results": pages.get(page, [])})

    df, unreadable = fetch_sensor(1, T0, T0 + timedelta(days=1), "k", urlopen=fake, sleep=lambda s: None, limit=2)
    assert len(calls) == 2 and list(df["pm25"]) == [1, 2] and unreadable == 0
    assert "datetime_from=2026-01-01T00%3A00%3A00Z" in calls[0] and "datetime_to=2026-01-02T00%3A00%3A00Z" in calls[0]


def test_get_json_retries_429_and_explains_other_errors():
    n = {"i": 0}

    def flaky(request, timeout):
        n["i"] += 1
        if n["i"] < 3:
            raise urllib.error.HTTPError("u", 429, "x", {}, io.BytesIO(b""))
        return Resp({"results": []})

    assert get_json("http://x", "k", urlopen=flaky, sleep=lambda s: None) == {"results": []} and n["i"] == 3

    def gone(request, timeout):
        raise urllib.error.HTTPError("u", 404, "x", {}, io.BytesIO(b""))

    with pytest.raises(StationError, match="does not exist"):
        get_json("http://x", "k", urlopen=gone, sleep=lambda s: None)
