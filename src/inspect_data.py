"""Print what is really inside the downloaded CSV files, before any modelling.

Run:  python src/inspect_data.py
For every CSV under data/raw it reports: rows, columns, missing values per column, time range,
duplicate timestamps, and gaps in the hourly sequence. Paste the output to Claude.
"""
import sys
from pathlib import Path

import pandas as pd


def read_csv(path):
    for encoding in ("utf-8", "latin-1"):
        try:
            return pd.read_csv(path, na_values=["NA"], encoding=encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"cannot decode {path}")


def add_timestamp(df):
    """Build a timestamp from year/month/day/hour columns if all four exist, else return None."""
    cols = {c.lower(): c for c in df.columns}
    if all(k in cols for k in ("year", "month", "day", "hour")):
        parts = df[[cols["year"], cols["month"], cols["day"], cols["hour"]]].copy()
        parts.columns = ["year", "month", "day", "hour"]
        return pd.to_datetime(parts, errors="coerce")
    return None


def describe(df):
    """Return a dict of facts about one table (testable without files)."""
    info = {"rows": len(df), "columns": list(df.columns), "dtypes": {c: str(t) for c, t in df.dtypes.items()},
            "missing": {c: int(n) for c, n in df.isna().sum().items() if n}}
    ts = add_timestamp(df)
    if ts is not None:
        valid = ts.dropna()
        info["bad_timestamps"] = int(ts.isna().sum())
        info["first"], info["last"] = str(valid.min()), str(valid.max())
        info["duplicate_timestamps"] = int(valid.duplicated().sum())
        full = pd.date_range(valid.min(), valid.max(), freq="h")
        info["hours_missing_from_sequence"] = int(len(full.difference(pd.DatetimeIndex(valid.unique()))))
        info["is_sorted"] = bool(valid.is_monotonic_increasing)
    return info


def report(path):
    df = read_csv(path)
    info = describe(df)
    print(f"\n=== {path} ===")
    print(f"rows: {info['rows']}   columns ({len(info['columns'])}): {info['columns']}")
    print("dtypes:", info["dtypes"])
    print("missing values per column:", info["missing"] or "none")
    if "first" in info:
        print(f"time range: {info['first']} to {info['last']}   sorted: {info['is_sorted']}")
        print(f"duplicate timestamps: {info['duplicate_timestamps']}   unparseable: {info['bad_timestamps']}   "
              f"hours missing from the hourly sequence: {info['hours_missing_from_sequence']}")
    else:
        print("no year/month/day/hour columns found, so no time check was possible")
    print("first 3 rows:")
    print(df.head(3).to_string())


def main(root="data/raw"):
    files = sorted(Path(root).rglob("*.csv"))
    if not files:
        sys.exit(f"no CSV files under {root}. Run: python src/get_data.py")
    for f in files:
        report(f)


if __name__ == "__main__":
    main()
