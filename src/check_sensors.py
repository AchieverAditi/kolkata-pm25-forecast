"""Download the last year of HOURLY PM2.5 for candidate stations and measure how complete and sane it is.

Run:  python src/check_sensors.py                      (the default Kolkata/Howrah/Haldia candidates)
      python src/check_sensors.py --sensors 12235680 12235887 --days 365
Needs OPENAQ_API_KEY in your .env (never paste it in chat). It stays under OpenAQ's free limit (60 requests a minute).
Saves one CSV per sensor in data/raw/ (hourly values exactly as OpenAQ gave them; nothing is cleaned yet).
"""
import argparse
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from find_stations import StationError, load_key

API = "https://api.openaq.org/v3/sensors/{sensor}/hours"
# (sensor id, station name) taken from the station list OpenAQ returned for the Kharagpur region.
CANDIDATES = {
    12235680: "Victoria, Kolkata", 12235878: "Fort William, Kolkata", 12235967: "Rabindra Sarobar, Kolkata",
    12235887: "Jadavpur, Kolkata", 12236012: "Ballygunge, Kolkata", 12235994: "Bidhannagar, Kolkata",
    12234975: "Padmapukur, Howrah", 12235601: "Haldia (nearest in West Bengal)",
}
LOCAL_TZ = "Asia/Kolkata"       # all candidate stations are in India
SUSPICIOUS_ABOVE = 1000        # ug/m3: not physically believable for PM2.5 at a city monitor; flagged, not deleted


def get_json(url, key, urlopen=urllib.request.urlopen, attempts=4, sleep=time.sleep):
    request = urllib.request.Request(url, headers={"X-API-Key": key, "User-Agent": "air-quality-forecast-student-project/0.1"})
    for attempt in range(1, attempts + 1):
        try:
            with urlopen(request, timeout=60) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            if err.code in (401, 403):
                raise StationError(f"OpenAQ refused the key (HTTP {err.code}).") from err
            if err.code == 404:
                raise StationError("OpenAQ says this sensor does not exist (HTTP 404).") from err
            if err.code in (429, 500, 502, 503, 504) and attempt < attempts:
                sleep(10 * attempt)
                continue
            raise StationError(f"OpenAQ answered HTTP {err.code}.") from err
        except OSError as err:
            if attempt == attempts:
                raise StationError(f"could not reach OpenAQ ({type(err).__name__}).") from err
            sleep(5 * attempt)
    raise StationError("unreachable")  # pragma: no cover


def windows(start, end, days=30):
    """Split [start, end) into consecutive windows of at most `days` days (30 days = at most 720 hourly rows)."""
    out, cur = [], start
    while cur < end:
        nxt = min(cur + timedelta(days=days), end)
        out.append((cur, nxt))
        cur = nxt
    return out


def _iso(dt):
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_results(results):
    """OpenAQ rows -> list of (hour_utc, hour_local, value, units).

    hour_local is the wall-clock time at the station (India is UTC+5:30, so its hours start at :30 past the hour in UTC).
    We count and later model in local time, where readings fall on the hour."""
    rows = []
    for r in results:
        period = r.get("period") or {}
        start = period.get("datetimeFrom") or period.get("datetime_from") or {}
        utc = start.get("utc") if isinstance(start, dict) else start
        local = start.get("local") if isinstance(start, dict) else None
        value = r.get("value")
        if not utc or value is None:
            continue
        t_utc = pd.Timestamp(utc).tz_convert("UTC")
        t_local = pd.Timestamp(local).tz_localize(None) if local else t_utc.tz_convert(LOCAL_TZ).tz_localize(None)
        rows.append((t_utc.tz_localize(None), t_local, float(value), (r.get("parameter") or {}).get("units")))
    return rows


def fetch_sensor(sensor, start, end, key, urlopen=urllib.request.urlopen, sleep=time.sleep, pause=1.2, limit=1000):
    rows, unreadable = [], 0
    for a, b in windows(start, end):
        page = 1
        while True:
            query = urllib.parse.urlencode({"datetime_from": _iso(a), "datetime_to": _iso(b), "limit": limit, "page": page})
            payload = get_json(API.format(sensor=sensor) + "?" + query, key, urlopen=urlopen, sleep=sleep)
            results = payload.get("results", [])
            parsed = parse_results(results)
            unreadable += len(results) - len(parsed)
            rows.extend(parsed)
            sleep(pause)                                   # stay well under 60 requests a minute
            if len(results) < limit:
                break
            page += 1
    df = pd.DataFrame(rows, columns=["hour_utc", "hour_local", "pm25", "units"]).drop_duplicates("hour_utc").sort_values("hour_utc")
    return df.reset_index(drop=True), unreadable


def summarize_series(df, start_local, end_local):
    """Facts about one station's hourly series over [start_local, end_local), both naive local wall-clock times on the hour."""
    expected = int((end_local - start_local).total_seconds() // 3600)
    if df.empty:
        return {"expected_hours": expected, "hours_with_value": 0, "coverage_pct": 0.0}
    s = df.set_index("hour_local")["pm25"]
    full = pd.date_range(start_local, periods=expected, freq="h")
    present = s.reindex(full)
    missing = present.isna()
    runs = (missing != missing.shift()).cumsum()                   # longest run of consecutive missing hours
    longest = int(missing.groupby(runs).sum().max()) if missing.any() else 0
    have = int(present.notna().sum())
    return {
        "expected_hours": expected, "hours_with_value": have, "coverage_pct": round(100 * have / expected, 1),
        "longest_gap_hours": longest, "negative_values": int((s < 0).sum()), f"above_{SUSPICIOUS_ABOVE}": int((s > SUSPICIOUS_ABOVE).sum()),
        "values_outside_window": int(len(s) - s.index.isin(full).sum()),
        "median": round(float(s.median()), 1), "p95": round(float(s.quantile(0.95)), 1), "max": round(float(s.max()), 1),
        "units": sorted(set(df["units"].dropna())), "first_local": str(s.index.min()), "last_local": str(s.index.max()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sensors", type=int, nargs="+", default=list(CANDIDATES))
    ap.add_argument("--days", type=int, default=365)
    ap.add_argument("--out-dir", default="data/raw")
    args = ap.parse_args()
    try:
        key = load_key()
        end_local = pd.Timestamp.now(tz=LOCAL_TZ).floor("h")                # whole local hours, so readings line up
        start_local = end_local - pd.Timedelta(days=args.days)
        end, start = end_local.tz_convert("UTC").to_pydatetime(), start_local.tz_convert("UTC").to_pydatetime()
        print(f"Window: {start_local:%Y-%m-%d %H:%M} to {end_local:%Y-%m-%d %H:%M} India time ({args.days} days). "
              "About 1.2 s per request; please wait.")
        Path(args.out_dir).mkdir(parents=True, exist_ok=True)
        for sensor in args.sensors:
            name = CANDIDATES.get(sensor, "")
            df, unreadable = fetch_sensor(sensor, start, end, key)
            df.to_csv(Path(args.out_dir) / f"openaq_{sensor}.csv", index=False)
            info = summarize_series(df, start_local.tz_localize(None), end_local.tz_localize(None))
            print(f"\n[{sensor}] {name}")
            print("   ", {k: v for k, v in info.items()}, f"| unreadable rows: {unreadable}")
    except StationError as err:
        raise SystemExit(f"ERROR: {err}")


if __name__ == "__main__":
    main()
