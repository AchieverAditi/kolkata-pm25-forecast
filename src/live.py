"""Daily job: make tomorrow's PM2.5 forecast for each station and LOG it before the outcome exists.

Run once a day around 16:00 India time. It cuts the data off at the 10:00 reading of today, exactly like the tested backtest,
so what the model sees live matches what it saw in testing. Nothing is ever written for a past day (no back-filling).
Appends to logs/forecasts.csv (our own forecasts only - never the raw readings) and logs/latency.csv (how old the newest reading was).

Run:  python src/live.py            (needs OPENAQ_API_KEY in .env or the environment)
      python src/live.py --dry-run  (prints, writes nothing)
"""
import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path

import joblib
import pandas as pd
import requests

from build_dataset import clean_station
from check_sensors import fetch_sensor
from find_stations import load_key
from freeze_model import predict
from intervals import make_range
from latency import SENSORS
from train_eval import pooled_samples

IST = timezone(timedelta(hours=5, minutes=30))
CAMS_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
LAT, LON = 22.57, 88.36
NAMES = {str(k): v for k, v in SENSORS.items()}
COLUMNS = ["issue_date", "run_at_ist", "model_version", "station", "station_name", "status", "reason", "newest_reading_used",
           "forecast", "low", "high", "same_as_now", "mean_last_24h", "cams_tomorrow"]


def fetch_recent(key, now_utc, sensors, days=12, fetch=fetch_sensor):
    cols = {}
    for sid in sensors:
        df, _ = fetch(int(sid), now_utc - timedelta(days=days), now_utc + timedelta(hours=1), key)
        hourly, _ = clean_station(df) if len(df) else (pd.Series(dtype=float), None)
        cols[str(sid)] = hourly
    return pd.DataFrame(cols).sort_index()


def fetch_cams(issue_date, get=requests.get):
    """CAMS model's own forecast of tomorrow's average PM2.5 near Kolkata, via Open-Meteo. Returns (value or None, reason)."""
    try:
        r = get(CAMS_URL, params={"latitude": LAT, "longitude": LON, "hourly": "pm2_5", "timezone": "Asia/Kolkata", "forecast_days": 4}, timeout=60)
        data = r.json()
        if r.status_code != 200 or data.get("error"):
            return None, f"cams error {r.status_code}: {data.get('reason', '')[:80]}"
        s = pd.Series(data["hourly"]["pm2_5"], index=pd.to_datetime(data["hourly"]["time"]))
        tomorrow = s[s.index.normalize() == (pd.Timestamp(issue_date) + pd.Timedelta(days=1))].dropna()
        return (float(tomorrow.mean()), "") if len(tomorrow) >= 18 else (None, "cams: fewer than 18 hours for tomorrow")
    except Exception as e:                                                      # a missing rival forecast must never stop our own
        return None, f"cams failed: {type(e).__name__}"


def make_forecasts(wide, issue_date, bundle, run_at_ist, cams=(None, "")):
    issue_date = pd.Timestamp(issue_date).normalize()
    cut = wide[wide.index <= issue_date + pd.Timedelta(hours=10)]
    sensors = bundle["sensors"]
    cut = cut.reindex(columns=sensors)
    pool = pooled_samples(cut, sensors, require_target=False)
    today = pool[pool.index == issue_date]
    rows = []
    for sid in sensors:
        base = {"issue_date": issue_date.date().isoformat(), "run_at_ist": run_at_ist, "model_version": bundle["version"], "station": sid,
                "station_name": NAMES.get(str(sid), str(sid)), "cams_tomorrow": cams[0]}
        valid = cut[sid].dropna()
        base["newest_reading_used"] = None if valid.empty else valid.index.max().strftime("%Y-%m-%d %H:%M")
        r = today[today["station"] == sid]
        if r.empty:
            rows.append({**base, "status": "skipped", "reason": "latest reading too old or too little history before 10:00"})
            continue
        p = predict(bundle, r)
        lo, hi = make_range(p, bundle["q_lo"], bundle["q_hi"])
        rows.append({**base, "status": "ok", "reason": "", "forecast": round(float(p[0]), 1), "low": round(float(lo[0]), 1),
                     "high": round(float(hi[0]), 1), "same_as_now": round(float(r["base_last"].iloc[0]), 1),
                     "mean_last_24h": round(float(r["base_mean24"].iloc[0]), 1)})
    return pd.DataFrame(rows, columns=COLUMNS)


def append_new(path, new, key=("issue_date", "station", "model_version")):
    """Append rows, never duplicating a (day, station, model) already logged and never altering earlier lines."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        old = pd.read_csv(path, dtype={"station": str})
        seen = set(map(tuple, old[list(key)].astype(str).to_numpy()))
        new = new[[tuple(map(str, r)) not in seen for r in new[list(key)].to_numpy()]]
    if len(new):
        new.to_csv(path, mode="a", header=not path.exists(), index=False)
    return len(new)


def latency_rows(wide, now_utc):
    out = []
    for sid in wide.columns:
        v = wide[sid].dropna()
        newest = None if v.empty else v.index.max()
        out.append({"checked_at_ist": now_utc.astimezone(IST).strftime("%Y-%m-%d %H:%M"), "station": sid,
                    "newest_reading_ist": None if newest is None else newest.strftime("%Y-%m-%d %H:%M"),
                    "hours_old": None if newest is None else round((now_utc.astimezone(IST).replace(tzinfo=None) - newest.to_pydatetime()).total_seconds() / 3600, 1)})
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="model/aq_model_v1.joblib")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    bundle = joblib.load(args.model)
    now = datetime.now(timezone.utc)
    now_ist = now.astimezone(IST)
    key = load_key()
    wide = fetch_recent(key, now, bundle["sensors"])
    cams = fetch_cams(now_ist.date())
    out = make_forecasts(wide, now_ist.date(), bundle, now_ist.strftime("%Y-%m-%d %H:%M"), cams)
    lat = latency_rows(wide, now)
    pd.set_option("display.width", 220)
    print(out.drop(columns=["run_at_ist", "model_version", "station"]).to_string(index=False))
    print("\nCAMS:", cams)
    print(lat.to_string(index=False))
    if not args.dry_run:
        print(f"\nlogged {append_new('logs/forecasts.csv', out)} new forecast rows, {append_new('logs/latency.csv', lat, key=('checked_at_ist', 'station'))} latency rows")


if __name__ == "__main__":
    main()
