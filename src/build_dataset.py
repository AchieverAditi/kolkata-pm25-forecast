"""Turn the raw station files into ONE clean hourly table and print a data-quality report.

Rules (all counted and printed, nothing silent):
  1. A value below 0 or at/above 1000 ug/m3 is an error value -> treated as missing.
  2. Readings are assigned to their whole clock hour (India time); several readings in one hour are averaged.
  3. Gaps are NEVER filled. A missing hour stays missing.
Output: data/processed/hourly_pm25.csv  (index = clock hour, one column per sensor). Kept out of Git on purpose
because the licence of the source data is not listed.

Run:  python src/build_dataset.py --sensors 12235887 12235967 12235878 12235680      (no internet, no key)
"""
import argparse
from pathlib import Path

import pandas as pd

from check_sensors import CANDIDATES

BAD_BELOW, BAD_FROM = 0, 1000


def clean_station(df):
    """df has columns hour_local, pm25. Returns (hourly Series indexed by clock hour, stats dict)."""
    df = df.copy()
    df["hour_local"] = pd.to_datetime(df["hour_local"])
    bad = (df["pm25"] < BAD_BELOW) | (df["pm25"] >= BAD_FROM)
    df.loc[bad, "pm25"] = float("nan")
    clock = df["hour_local"].dt.floor("h")
    hourly = df.groupby(clock)["pm25"].mean()                         # mean of the valid readings in that clock hour
    stats = {"raw_rows": len(df), "error_values_removed": int(bad.sum()),
             "clock_hours_with_2plus_readings": int((df.groupby(clock).size() >= 2).sum())}
    return hourly, stats


def build_wide(raw_by_sensor):
    series, stats = {}, {}
    for sid, df in raw_by_sensor.items():
        series[sid], stats[sid] = clean_station(df)
    index = pd.date_range(min(s.index.min() for s in series.values()), max(s.index.max() for s in series.values()), freq="h")
    wide = pd.DataFrame({sid: s.reindex(index) for sid, s in series.items()})
    return wide, stats


def yearly_report(wide):
    """Per year and station: % of hours with a value, and the median."""
    rows = []
    for year, chunk in wide.groupby(wide.index.year):
        for sid in wide.columns:
            col = chunk[sid]
            rows.append({"year": year, "sensor": sid, "coverage_pct": round(100 * col.notna().mean(), 1),
                         "median": round(float(col.median()), 1) if col.notna().any() else None,
                         "p95": round(float(col.quantile(0.95)), 1) if col.notna().any() else None})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/raw")
    ap.add_argument("--sensors", type=int, nargs="+", required=True)
    ap.add_argument("--out", default="data/processed/hourly_pm25.csv")
    args = ap.parse_args()
    raw = {}
    for sid in args.sensors:
        f = Path(args.dir) / f"openaq_{sid}.csv"
        if not f.exists():
            raise SystemExit(f"missing {f}; run check_sensors.py for sensor {sid} first")
        raw[sid] = pd.read_csv(f, parse_dates=["hour_local"])
    wide, stats = build_wide(raw)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    wide.to_csv(args.out, index_label="hour_local")
    print(f"Saved {len(wide)} clock hours x {wide.shape[1]} sensors to {args.out}")
    print(f"Range (India time): {wide.index[0]}  to  {wide.index[-1]}")
    for sid, s in stats.items():
        print(f"[{sid}] {CANDIDATES.get(sid, '')}: {s}")
    report = yearly_report(wide)
    pd.set_option("display.width", 200)
    print("\nCoverage % (hours with a value) by year:")
    print(report.pivot(index="year", columns="sensor", values="coverage_pct").to_string())
    print("\nMedian PM2.5 by year (a big jump between 2022 and 2025 would hint at a change in the feed or sensors):")
    print(report.pivot(index="year", columns="sensor", values="median").to_string())
    print("\n95th percentile PM2.5 by year:")
    print(report.pivot(index="year", columns="sensor", values="p95").to_string())
    both = wide.dropna()
    print(f"\nHours when ALL {wide.shape[1]} sensors have a value: {len(both)} ({100 * len(both) / len(wide):.1f}% of the range)")


if __name__ == "__main__":
    main()
