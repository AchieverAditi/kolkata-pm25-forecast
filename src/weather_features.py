"""Turn archived forecasts into one row of 'tomorrow's weather' per issue day, using only what was known before 10:00 on that day.

For each hour of tomorrow (day D+1) we pick the forecast that existed early enough:
  hours 00-05 -> the forecast made 24 h before that hour  (made on day D, before 05:00, so well before our 10:00 issue time)
  hours 06-23 -> the forecast made 48 h before that hour  (made on day D-1)
This is slightly pessimistic (a live system would have fresher forecasts) but cannot look into the future.
"""
import numpy as np
import pandas as pd

CUTOFF_HOUR = 5
WEATHER_FEATURES = ["w_wind", "w_wind_u", "w_wind_v", "w_rain", "w_temp", "w_rh", "w_press", "w_cloud"]


def strict_hourly(raw):
    """raw has columns <var>_previous_day1 / _previous_day2. Returns one column per variable, indexed by VALID hour."""
    use1 = raw.index.hour <= CUTOFF_HOUR
    out = pd.DataFrame(index=raw.index)
    for var in ["wind_speed_10m", "wind_direction_10m", "precipitation", "temperature_2m",
                "relative_humidity_2m", "surface_pressure", "cloud_cover"]:
        out[var] = np.where(use1, raw[f"{var}_previous_day1"], raw[f"{var}_previous_day2"])
    return out


def daily_features(raw, min_hours=24):
    """One row per ISSUE date D describing day D+1. Needs all 24 hours of tomorrow, otherwise the row is left out."""
    h = strict_hourly(raw)
    rad = np.deg2rad(h["wind_direction_10m"])
    h["u"] = -h["wind_speed_10m"] * np.sin(rad)             # wind blowing TOWARD east (+) / west (-)
    h["v"] = -h["wind_speed_10m"] * np.cos(rad)             # wind blowing TOWARD north (+) / south (-)
    g = h.groupby(h.index.normalize())
    day = pd.DataFrame({"w_wind": g["wind_speed_10m"].mean(), "w_wind_u": g["u"].mean(), "w_wind_v": g["v"].mean(),
                        "w_rain": g["precipitation"].sum(min_count=1), "w_temp": g["temperature_2m"].mean(),
                        "w_rh": g["relative_humidity_2m"].mean(), "w_press": g["surface_pressure"].mean(),
                        "w_cloud": g["cloud_cover"].mean()})
    ok = g["wind_speed_10m"].count() >= min_hours
    day = day[ok & day.notna().all(axis=1)]
    day.index = day.index - pd.Timedelta(days=1)            # describe tomorrow, keyed by the day the forecast is issued
    day.index.name = "issue_date"
    return day


def add_weather(pool, daily):
    """Attach tomorrow's weather to every sample; rows without weather get NaN."""
    out = pool.copy()
    for c in WEATHER_FEATURES:
        out[c] = daily[c].reindex(out.index).to_numpy()
    return out
