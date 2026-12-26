"""How old is the newest PM2.5 reading OpenAQ gives us? Run it now and again at other times of day; each run adds lines to
data/raw/latency_log.csv, so after a few runs we can see whether the delay is routine or was a one-off outage.

Run:  python src/latency.py
"""
import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from check_sensors import fetch_sensor
from find_stations import load_key

SENSORS = {12235887: "Jadavpur", 12235967: "Rabindra Sarobar", 12235878: "Fort William", 12235680: "Victoria"}
IST = timezone(timedelta(hours=5, minutes=30))


def lag_hours(now_utc, newest_utc):
    return round((now_utc - newest_utc).total_seconds() / 3600, 1)


def newest_hour_utc(df):
    """Newest reading that holds a usable value (not an error code)."""
    ok = df[(df["pm25"] >= 0) & (df["pm25"] < 1000)]
    return None if ok.empty else pd.to_datetime(ok["hour_utc"], utc=True).max().to_pydatetime()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default="data/raw/latency_log.csv")
    args = ap.parse_args()
    key = load_key()
    now = datetime.now(timezone.utc)
    rows = []
    for sid, name in SENSORS.items():
        df, _ = fetch_sensor(sid, now - timedelta(days=4), now + timedelta(hours=1), key)
        newest = newest_hour_utc(df)
        rows.append({"checked_at_ist": now.astimezone(IST).strftime("%Y-%m-%d %H:%M"), "sensor": sid, "name": name,
                     "newest_reading_ist": None if newest is None else newest.astimezone(IST).strftime("%Y-%m-%d %H:%M"),
                     "lag_hours": None if newest is None else lag_hours(now, newest)})
    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    path = Path(args.log)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, mode="a", header=not path.exists(), index=False)
    print(f"\nAppended to {path}")


if __name__ == "__main__":
    main()
