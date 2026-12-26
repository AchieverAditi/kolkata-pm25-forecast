"""Check what day-ahead weather forecasts Open-Meteo's Previous Runs API really returns for Kolkata.
'_previous_day1' = the value that was forecast 24 hours before the hour it is about. That is what a real forecast would have known.

Run:  python src/probe_weather.py          (no key needed; makes 3 small requests)
"""
import requests

URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
LAT, LON = 22.57, 88.36          # Kolkata
VARS = ["wind_speed_10m", "wind_direction_10m", "precipitation", "temperature_2m",
        "relative_humidity_2m", "surface_pressure", "cloud_cover"]
HOURLY = ",".join(f"{v}_previous_day1" for v in VARS)


def summarize_hourly(payload):
    """For each variable: hours returned, hours with a real value, first and last time with a value."""
    h = payload.get("hourly", {})
    times = h.get("time", [])
    out = {}
    for name, vals in h.items():
        if name == "time":
            continue
        ok = [t for t, v in zip(times, vals) if v is not None]
        out[name] = {"hours": len(vals), "with_value": len(ok), "first": ok[0] if ok else None, "last": ok[-1] if ok else None}
    return out


def ask(label, params):
    p = {"latitude": LAT, "longitude": LON, "hourly": HOURLY, "timezone": "Asia/Kolkata", **params}
    print(f"\n--- {label}: {params}")
    try:
        r = requests.get(URL, params=p, timeout=60)
    except requests.RequestException as e:
        print("   request failed:", e)
        return
    print("   HTTP", r.status_code)
    try:
        data = r.json()
    except ValueError:
        print("   not JSON:", r.text[:200])
        return
    if r.status_code != 200 or data.get("error"):
        print("   reason:", data.get("reason", data))
        return
    for k, v in summarize_hourly(data).items():
        print(f"   {k}: hours={v['hours']} with_value={v['with_value']} first={v['first']} last={v['last']}")


if __name__ == "__main__":
    ask("A: date range, 3 days in 2025", {"start_date": "2025-03-01", "end_date": "2025-03-03"})
    ask("B: past_days form", {"past_days": 3, "forecast_days": 1})
    ask("C: all of 2025", {"start_date": "2025-01-01", "end_date": "2025-12-31"})
