"""Compare the SAME calendar month across years, to see whether the old (2019-2022) and new (2025-2026) data look alike.

Uses the average of the available stations at each hour (needs at least 2 stations). A cell with fewer than --min-hours
hours is left blank, so thin months cannot mislead.

Run:  python src/monthly_medians.py        (reads data/processed/hourly_pm25.csv; no internet, no key)
"""
import argparse

import pandas as pd


def network_series(wide, min_sensors=2):
    """Average across stations, only for hours where at least `min_sensors` stations have a value."""
    ok = wide.notna().sum(axis=1) >= min_sensors
    return wide.mean(axis=1).where(ok)


def month_year_table(series, min_hours=200):
    """(median table, hours table): rows = month 1..12, columns = year; cells with too few hours are NaN in the median table."""
    s = series.dropna()
    g = s.groupby([s.index.month, s.index.year])
    med, n = g.median().unstack(), g.size().unstack()
    med = med.where(n >= min_hours)
    return med.reindex(range(1, 13)).round(1), n.reindex(range(1, 13))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default="data/processed/hourly_pm25.csv")
    ap.add_argument("--min-hours", type=int, default=200)
    args = ap.parse_args()
    wide = pd.read_csv(args.file, index_col="hour_local", parse_dates=True)
    med, n = month_year_table(network_series(wide), args.min_hours)
    pd.set_option("display.width", 200)
    print(f"Median of the station-average PM2.5 (ug/m3) per calendar month. Blank = fewer than {args.min_hours} hours of data.\n")
    print(med.to_string())
    print("\nHours of data behind each cell:")
    print(n.fillna(0).astype(int).to_string())


if __name__ == "__main__":
    main()
