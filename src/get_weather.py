"""Download Open-Meteo day-ahead weather FORECASTS (archived) for Kolkata: for each hour, the value forecast 24 h and 48 h earlier.
Saves data/raw/weather_kolkata.csv. Weather data: Open-Meteo.com (CC BY 4.0, non-commercial free tier) - credit it in the README.

Run:  python src/get_weather.py            (no key; a handful of requests)
"""
import argparse
import time
from pathlib import Path

import pandas as pd
import requests

URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
LAT, LON = 22.57, 88.36
VARS = ["wind_speed_10m", "wind_direction_10m", "precipitation", "temperature_2m",
        "relative_humidity_2m", "surface_pressure", "cloud_cover"]
HOURLY = ",".join(f"{v}_previous_day{k}" for v in VARS for k in (1, 2))


def to_frame(payload):
    h = payload["hourly"]
    df = pd.DataFrame(h)
    df["time"] = pd.to_datetime(df["time"])
    return df.set_index("time")


def fetch_chunk(start, end, tries=4):
    params = {"latitude": LAT, "longitude": LON, "hourly": HOURLY, "timezone": "Asia/Kolkata",
              "start_date": str(start), "end_date": str(end)}
    for i in range(tries):
        try:
            r = requests.get(URL, params=params, timeout=90)
            if r.status_code == 200 and not r.json().get("error"):
                return to_frame(r.json())
            reason = r.json().get("reason", r.text[:200]) if r.headers.get("content-type", "").startswith("application/json") else r.text[:200]
            if r.status_code not in (429, 500, 502, 503, 504):
                raise RuntimeError(f"Open-Meteo refused the request ({r.status_code}): {reason}")
        except requests.RequestException:
            pass
        time.sleep(2 * (i + 1))
    raise RuntimeError("Open-Meteo did not answer after several tries; run again in a few minutes.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2025-01-01")
    ap.add_argument("--end", default=None, help="default: yesterday, India time")
    ap.add_argument("--out", default="data/raw/weather_kolkata.csv")
    args = ap.parse_args()
    end = pd.Timestamp(args.end) if args.end else (pd.Timestamp.now(tz="Asia/Kolkata").normalize().tz_localize(None) - pd.Timedelta(days=1))
    starts = pd.date_range(args.start, end, freq="180D")
    frames = []
    for s in starts:
        e = min(s + pd.Timedelta(days=179), end)
        frames.append(fetch_chunk(s.date(), e.date()))
        print(f"  got {s.date()} .. {e.date()}")
        time.sleep(1)
    df = pd.concat(frames).sort_index()
    df = df[~df.index.duplicated()]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out)
    print(f"Saved {len(df)} hours ({df.index.min()} to {df.index.max()}) to {args.out}")
    print("Missing values per column:"); print(df.isna().sum().to_string())


if __name__ == "__main__":
    main()
