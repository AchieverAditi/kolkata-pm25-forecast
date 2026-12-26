import numpy as np
import pandas as pd

from get_weather import to_frame
from make_samples import split_by_time
from train_weather import run
from weather_features import CUTOFF_HOUR, WEATHER_FEATURES, add_weather, daily_features, strict_hourly

VARS = ["wind_speed_10m", "wind_direction_10m", "precipitation", "temperature_2m", "relative_humidity_2m", "surface_pressure", "cloud_cover"]


def raw_weather(start="2025-01-01", end="2026-06-30", d1=1.0, d2=2.0):
    idx = pd.date_range(start, end + " 23:00" if len(end) == 10 else end, freq="h")
    cols = {}
    for v in VARS:
        cols[f"{v}_previous_day1"] = np.full(len(idx), d1)
        cols[f"{v}_previous_day2"] = np.full(len(idx), d2)
    return pd.DataFrame(cols, index=idx)


def test_strict_choice_uses_day1_early_and_day2_late():
    h = strict_hourly(raw_weather("2025-03-01", "2025-03-02"))
    assert (h.loc[h.index.hour <= CUTOFF_HOUR, "wind_speed_10m"] == 1.0).all()
    assert (h.loc[h.index.hour > CUTOFF_HOUR, "wind_speed_10m"] == 2.0).all()


def test_daily_row_is_keyed_by_issue_day_and_needs_full_day():
    raw = raw_weather("2025-03-01", "2025-03-03")
    raw = raw.drop(raw.index[(raw.index >= "2025-03-03 12:00")])           # March 3 incomplete
    d = daily_features(raw)
    assert pd.Timestamp("2025-03-01") in d.index                            # describes March 2
    assert pd.Timestamp("2025-03-02") not in d.index                        # would describe incomplete March 3
    assert list(d.columns) == WEATHER_FEATURES


def test_wind_direction_becomes_components():
    raw = raw_weather("2025-03-01", "2025-03-02", d1=10.0, d2=10.0)
    raw[[f"wind_direction_10m_previous_day{k}" for k in (1, 2)]] = 270.0     # wind FROM the west blows toward the east
    d = daily_features(raw).iloc[0]
    assert d["w_wind_u"] > 9.9 and abs(d["w_wind_v"]) < 1e-6


def test_to_frame_indexes_by_time():
    df = to_frame({"hourly": {"time": ["2025-01-01T00:00", "2025-01-01T01:00"], "a": [1, 2]}})
    assert list(df.index) == list(pd.to_datetime(["2025-01-01 00:00", "2025-01-01 01:00"]))


def test_full_weather_experiment_runs_end_to_end():
    rng = np.random.default_rng(0)
    idx = pd.date_range("2025-01-01", "2026-06-30 23:00", freq="h")
    wide = pd.DataFrame({s: np.clip(60 + rng.normal(0, 8, len(idx)), 1, None) for s in ["a", "b", "c", "d"]}, index=idx)
    train, table, used, preds = run(wide, raw_weather("2025-01-01", "2026-06-30"), ["a", "b", "c", "d"])
    assert {"LightGBM past-only", "LightGBM +weather", "Ridge past-only", "Ridge +weather"} <= set(table["forecast"])
    assert train.index.min() >= pd.Timestamp("2025-01-01") and used.index.min() >= pd.Timestamp("2026-01-01")
