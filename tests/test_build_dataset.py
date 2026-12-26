import numpy as np
import pandas as pd

from build_dataset import build_wide, clean_station, yearly_report


def raw(stamps, values):
    return pd.DataFrame({"hour_local": pd.to_datetime(stamps), "pm25": values})


def test_clean_station_averages_within_clock_hour_and_drops_error_values():
    df = raw(["2020-01-01 10:00", "2020-01-01 10:30", "2020-01-01 11:00", "2020-01-01 11:30", "2020-01-01 12:30", "2020-01-01 13:00"],
             [10.0, 20.0, 5.0, 10000.0, -3.0, 40.0])
    hourly, stats = clean_station(df)
    assert hourly[pd.Timestamp("2020-01-01 10:00")] == 15.0                # mean of the two readings in the hour
    assert hourly[pd.Timestamp("2020-01-01 11:00")] == 5.0                 # the 10000 error value is ignored, the 5 stays
    assert np.isnan(hourly[pd.Timestamp("2020-01-01 12:00")])              # only a negative reading: the hour is missing
    assert hourly[pd.Timestamp("2020-01-01 13:00")] == 40.0
    assert stats["error_values_removed"] == 2 and stats["raw_rows"] == 6 and stats["clock_hours_with_2plus_readings"] == 2


def test_gaps_are_kept_missing_and_never_filled():
    a = raw(["2020-01-01 00:00", "2020-01-01 03:00"], [1.0, 4.0])
    wide, _ = build_wide({1: a})
    assert list(wide.index) == list(pd.date_range("2020-01-01 00:00", "2020-01-01 03:00", freq="h"))
    assert wide[1].isna().tolist() == [False, True, True, False]


def test_two_sensors_share_one_index_and_yearly_report_counts():
    a = raw(["2020-01-01 00:00", "2020-01-01 01:00"], [10.0, 20.0])
    b = raw(["2021-01-01 00:30"], [30.0])                                  # half-hour stamp lands in clock hour 00:00
    wide, _ = build_wide({1: a, 2: b})
    assert wide.index.min() == pd.Timestamp("2020-01-01 00:00") and wide.index.max() == pd.Timestamp("2021-01-01 00:00")
    assert wide.loc[pd.Timestamp("2021-01-01 00:00"), 2] == 30.0
    rep = yearly_report(wide)
    r2020 = rep[(rep.year == 2020) & (rep.sensor == 1)].iloc[0]
    assert r2020["median"] == 15.0 and r2020["coverage_pct"] == round(100 * 2 / (366 * 24), 1)
