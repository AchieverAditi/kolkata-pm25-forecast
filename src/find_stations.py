"""List air-quality stations with PM2.5 near a place, using the OpenAQ v3 API, and say how fresh their data is.

Run:  python src/find_stations.py                       (Kharagpur town centre, 25 km)
      python src/find_stations.py --lat 22.3149 --lon 87.3105 --radius 15000
Needs a free OpenAQ API key in your .env file as  OPENAQ_API_KEY=...   (never paste it in chat or commit it).
Saves the raw answer to data/raw/stations.json so later steps can reuse it.
"""
import argparse
import json
import math
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

API = "https://api.openaq.org/v3/locations"
PM25_PARAMETER_ID = 2                      # from the OpenAQ docs example: "parameters_id 2 is the ID for PM2.5"
KHARAGPUR = (22.346, 87.232)               # approximate town centre; the script prints each station's distance


class StationError(RuntimeError):
    """A problem the user can act on (bad key, rate limit, no network)."""


def load_key():
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass
    key = os.environ.get("OPENAQ_API_KEY", "").strip()
    if not key:
        raise StationError("OPENAQ_API_KEY is not set. Put it in your .env file (see .env.example). Never paste it in chat.")
    return key


def haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 6371.0088 * 2 * math.asin(math.sqrt(a))


def fetch_locations(lat, lon, radius_m, key, parameters_id=PM25_PARAMETER_ID, urlopen=urllib.request.urlopen,
                    attempts=3, sleep=time.sleep, bbox=None):
    if bbox:                                   # a rectangle: min_lon,min_lat,max_lon,max_lat (the API's bbox format)
        query = {"bbox": bbox, "limit": 1000}
    else:
        query = {"coordinates": f"{lat:.4f},{lon:.4f}", "radius": radius_m, "limit": 1000}
    if parameters_id is not None:
        query["parameters_id"] = parameters_id
    request = urllib.request.Request(API + "?" + urllib.parse.urlencode(query),
                                     headers={"X-API-Key": key, "User-Agent": "air-quality-forecast-student-project/0.1"})
    for attempt in range(1, attempts + 1):
        try:
            with urlopen(request, timeout=60) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            if err.code in (401, 403):
                raise StationError(f"OpenAQ refused the key (HTTP {err.code}). Check OPENAQ_API_KEY in .env.") from err
            if err.code == 422:
                raise StationError("OpenAQ rejected the request (HTTP 422): check latitude, longitude and radius (max 25000).") from err
            if err.code in (429, 500, 502, 503, 504) and attempt < attempts:
                sleep(5 * attempt)
                continue
            raise StationError(f"OpenAQ answered HTTP {err.code}.") from err
        except OSError as err:
            if attempt == attempts:
                raise StationError(f"could not reach OpenAQ ({type(err).__name__}). Check your internet connection.") from err
            sleep(5 * attempt)
    raise StationError("unreachable")  # pragma: no cover


def _utc(value):
    """OpenAQ gives datetimes either as {'utc': ..., 'local': ...} or as a plain string. Return an aware datetime or None."""
    if isinstance(value, dict):
        value = value.get("utc")
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None


def summarize(payload, centre, now=None):
    """One row per station that has at least one PM2.5 sensor, nearest first."""
    now = now or datetime.now(timezone.utc)
    rows = []
    for loc in payload.get("results", []):
        pm = [s for s in loc.get("sensors", []) if (s.get("parameter") or {}).get("name", "").lower() in ("pm25", "pm2.5")]
        if not pm:
            continue
        coords = loc.get("coordinates") or {}
        lat, lon = coords.get("latitude"), coords.get("longitude")
        first, last = _utc(loc.get("datetimeFirst")), _utc(loc.get("datetimeLast"))
        provider = (loc.get("provider") or {}).get("name") or (loc.get("owner") or {}).get("name") or "?"
        rows.append({
            "id": loc.get("id"), "name": loc.get("name"), "provider": provider,
            "distance_km": round(haversine_km(centre[0], centre[1], lat, lon), 1) if lat is not None and lon is not None else None,
            "first": first.date().isoformat() if first else None,
            "last": last.isoformat(timespec="minutes") if last else None,
            "days_since_last": round((now - last).total_seconds() / 86400, 1) if last else None,
            "history_days": round((last - first).total_seconds() / 86400) if first and last else None,
            "pm25_sensor_ids": [s.get("id") for s in pm],
            "licenses": [str(l.get("name") or l.get("id")) for l in (loc.get("licenses") or []) if isinstance(l, dict)],
        })
    rows.sort(key=lambda r: (r["distance_km"] is None, r["distance_km"] or 0))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lat", type=float, default=KHARAGPUR[0])
    ap.add_argument("--lon", type=float, default=KHARAGPUR[1])
    ap.add_argument("--radius", type=int, default=25000, help="metres, 1 to 25000")
    ap.add_argument("--bbox", default=None, help="search a rectangle instead: min_lon,min_lat,max_lon,max_lat (no 25 km limit)")
    ap.add_argument("--any-parameter", action="store_true", help="do not filter by PM2.5 in the request")
    ap.add_argument("--out", default="data/raw/stations.json")
    args = ap.parse_args()
    try:
        payload = fetch_locations(args.lat, args.lon, args.radius, load_key(),
                                  parameters_id=None if args.any_parameter else PM25_PARAMETER_ID, bbox=args.bbox)
    except StationError as err:
        raise SystemExit(f"ERROR: {err}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
    results = payload.get("results", [])
    rows = summarize(payload, (args.lat, args.lon))
    where = f"the box {args.bbox}" if args.bbox else f"{args.radius / 1000:.0f} km of ({args.lat}, {args.lon})"
    print(f"OpenAQ returned {len(results)} locations within {where}; {len(rows)} have a PM2.5 sensor. "
          f"Raw answer saved to {args.out}")
    print("meta from OpenAQ:", payload.get("meta"))
    if results and not rows:
        print("Locations exist but none lists a PM2.5 sensor under the names I expect. Keys of the first one:", sorted(results[0]))
    for r in rows:
        print(f"\n[{r['id']}] {r['name']}  (provider: {r['provider']})")
        print(f"    distance {r['distance_km']} km | data from {r['first']} to {r['last']} UTC "
              f"({r['history_days']} days of history, last reading {r['days_since_last']} days ago)")
        print(f"    PM2.5 sensor ids: {r['pm25_sensor_ids']} | licences: {r['licenses'] or 'not listed'}")
    if not rows:
        print("No station found. Try a larger --radius (max 25000) or --any-parameter, and paste what it prints.")


if __name__ == "__main__":
    main()
