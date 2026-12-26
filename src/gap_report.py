"""Read the hourly files saved by check_sensors.py and report WHEN data is missing and whether big spikes are real.

Run:  python src/gap_report.py            (no internet and no API key needed)
"""
import argparse
from pathlib import Path

import pandas as pd

from check_sensors import CANDIDATES


def load_series(folder, sensor_ids=None):
    """{sensor_id: Series of PM2.5 indexed by local hour}; only the given sensor ids if a list is passed."""
    out = {}
    for f in sorted(Path(folder).glob("openaq_*.csv")):
        if sensor_ids and int(f.stem.split("_")[1]) not in sensor_ids:
            continue
        df = pd.read_csv(f, parse_dates=["hour_local"])
        if len(df):
            out[int(f.stem.split("_")[1])] = df.drop_duplicates("hour_local").set_index("hour_local")["pm25"].sort_index()
    return out


def common_index(series):
    start = min(s.index.min() for s in series.values())
    end = max(s.index.max() for s in series.values())
    return pd.date_range(start, end, freq="h")


def gap_runs(present):
    """Runs of missing hours in a boolean 'is present' series -> list of (start, hours)."""
    missing = ~present
    runs, out = (missing != missing.shift()).cumsum(), []
    for _, chunk in present.groupby(runs):
        if not chunk.iloc[0]:
            out.append((chunk.index[0], len(chunk)))
    return out


def station_summary(present):
    gaps = gap_runs(present)
    total_missing = int((~present).sum())
    in_long = sum(h for _, h in gaps if h >= 24)
    return {"coverage_pct": float(round(100 * present.mean(), 1)), "missing_hours": total_missing,
            "gaps_3h_or_more": sum(1 for _, h in gaps if h >= 3), "gaps_24h_or_more": sum(1 for _, h in gaps if h >= 24),
            "missing_hours_in_gaps_24h_or_more": in_long,
            "missing_hours_in_short_gaps_under_24h": total_missing - in_long,
            "longest": sorted(gaps, key=lambda g: -g[1])[:3]}


def shared_outages(presence, share=0.75, min_hours=12):
    """Periods when at least `share` of the stations have no value at the same time."""
    mostly_missing = (1 - presence.mean(axis=1)) >= share
    return [(s, h) for s, h in gap_runs(~mostly_missing) if h >= min_hours]


def monthly_coverage(presence):
    return presence.groupby(presence.index.to_period("M")).mean().mul(100).round(0).astype(int)


def spike_check(series, top=3):
    """For each station's highest readings, show what the other stations read at that hour (median of the others)."""
    rows = []
    for sid, s in series.items():
        others = pd.DataFrame({o: x for o, x in series.items() if o != sid})
        for ts, v in s.nlargest(top).items():
            around = others.loc[ts].dropna() if ts in others.index else pd.Series(dtype=float)
            rows.append({"sensor": sid, "hour_local": ts, "value": float(v),
                         "others_median": round(float(around.median()), 1) if len(around) else None, "others_reporting": int(len(around))})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/raw")
    ap.add_argument("--sensors", type=int, nargs="+", default=None, help="only these sensor ids (default: every openaq_*.csv)")
    args = ap.parse_args()
    series = load_series(args.dir, args.sensors)
    if not series:
        raise SystemExit(f"no matching openaq_*.csv files in {args.dir}; run check_sensors.py first")
    idx = common_index(series)
    presence = pd.DataFrame({sid: s.reindex(idx).notna() for sid, s in series.items()})
    print(f"Window (India time): {idx[0]} to {idx[-1]}  ({len(idx)} hours), {len(series)} stations\n")
    for sid in presence:
        info = station_summary(presence[sid])
        print(f"[{sid}] {CANDIDATES.get(sid, '')}\n   " + str({k: v for k, v in info.items() if k != 'longest'}))
        print("   longest gaps:", [(str(s), h) for s, h in info["longest"]])
    print("\nPeriods when 75% or more of the stations were missing at once (hours >= 12):")
    outages = shared_outages(presence)
    for start, hours in outages:
        print(f"   starts {start}  lasts {hours} hours")
    if not outages:
        print("   none")
    print("\nCoverage % by month (rows = month, columns = sensor id):")
    print(monthly_coverage(presence).to_string())
    print("\nHighest readings and what the other stations read at the same hour:")
    for r in spike_check(series):
        print(f"   [{r['sensor']}] {r['hour_local']}  value {r['value']}  | other stations' median {r['others_median']} ({r['others_reporting']} reporting)")


if __name__ == "__main__":
    main()
