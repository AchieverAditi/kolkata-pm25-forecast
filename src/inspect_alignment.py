"""Explain the timestamp pattern and the REAL coverage of each saved station file, year by year.

Why: the first yearly table counted hours on a fixed grid, and the 2019-2022 data sits at :30 past the hour while the
2025-2026 data sits at :00 (India time), so some years looked empty. Here every reading is assigned to its whole clock
hour first, so the alignment cannot hide real data.

Run:  python src/inspect_alignment.py --sensors 12235887 12235967 12235878 12235680      (no internet, no key)
"""
import argparse
from pathlib import Path

import pandas as pd

from check_sensors import CANDIDATES

BAD_BELOW, BAD_FROM = 0, 1000          # a value < 0 or >= 1000 is treated as an error value (counted, not yet removed)


def year_table(df):
    """One row per year between the first and last reading."""
    df = df.copy()
    df["hour_local"] = pd.to_datetime(df["hour_local"])
    df = df.sort_values("hour_local")
    clock = df["hour_local"].dt.floor("h")
    ok = (df["pm25"] >= BAD_BELOW) & (df["pm25"] < BAD_FROM)
    first, last = clock.min(), clock.max()
    rows = []
    for year in range(first.year, last.year + 1):
        in_year = df["hour_local"].dt.year == year
        sub = df[in_year]
        start = max(pd.Timestamp(year, 1, 1), first)
        end = min(pd.Timestamp(year + 1, 1, 1), last + pd.Timedelta(hours=1))
        expected = int((end - start) / pd.Timedelta(hours=1))
        valid_hours = clock[in_year & ok].nunique()
        minute = sub["hour_local"].dt.minute
        per_clock_hour = sub.groupby(clock[in_year]).size() if len(sub) else pd.Series(dtype=int)
        rows.append({
            "year": year, "rows": len(sub),
            "pct_at_:00": round(100 * (minute == 0).mean(), 0) if len(sub) else 0,
            "pct_at_:30": round(100 * (minute == 30).mean(), 0) if len(sub) else 0,
            "pct_other": round(100 * (~minute.isin([0, 30])).mean(), 0) if len(sub) else 0,
            "clock_hours_with_2plus_rows": int((per_clock_hour >= 2).sum()),
            "error_values": int((~ok[in_year]).sum()),
            "valid_clock_hours": int(valid_hours), "expected_hours": expected,
            "real_coverage_pct": round(100 * valid_hours / expected, 1) if expected else 0.0,
        })
    return pd.DataFrame(rows)


def spacing(df, top=5):
    """Most common gaps (in minutes) between consecutive stamps."""
    t = pd.to_datetime(df["hour_local"]).sort_values()
    return (t.diff().dropna() / pd.Timedelta(minutes=1)).round().astype(int).value_counts().head(top)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/raw")
    ap.add_argument("--sensors", type=int, nargs="+", required=True)
    args = ap.parse_args()
    pd.set_option("display.width", 200)
    for sid in args.sensors:
        f = Path(args.dir) / f"openaq_{sid}.csv"
        if not f.exists():
            print(f"[{sid}] no file {f}")
            continue
        df = pd.read_csv(f, parse_dates=["hour_local"])
        print(f"\n[{sid}] {CANDIDATES.get(sid, '')}   rows {len(df)}   from {df['hour_local'].min()} to {df['hour_local'].max()}")
        print("most common spacing between consecutive stamps (minutes: count):", dict(spacing(df)))
        print(year_table(df).to_string(index=False))


if __name__ == "__main__":
    main()
