import pandas as pd

from inspect_alignment import spacing, year_table


def make():
    old = pd.date_range("2020-03-01 00:30", periods=48, freq="h")                 # old era: stamps at :30
    new = pd.date_range("2022-01-01 00:00", periods=24, freq="h")                 # new era: stamps at :00, a gap year in between
    stamps = list(old) + [pd.Timestamp("2020-03-01 05:00")] + list(new)           # one extra :00 row in an hour that already has :30
    vals = [10.0] * 48 + [12.0] + [20.0] * 24
    vals[3] = 10000.0                                                              # error value inside the old era
    vals[4] = -2.0                                                                 # negative value
    return pd.DataFrame({"hour_local": stamps, "pm25": vals})


def test_year_table_counts_by_clock_hour_not_by_grid_and_flags_errors():
    t = year_table(make()).set_index("year")
    assert list(t.index) == [2020, 2021, 2022]
    assert t.loc[2020, "rows"] == 49 and t.loc[2020, "error_values"] == 2
    assert t.loc[2020, "pct_at_:30"] > 95 and t.loc[2020, "pct_at_:00"] < 5
    assert t.loc[2020, "clock_hours_with_2plus_rows"] == 1                         # the 05:00 row shares an hour with 05:30
    assert t.loc[2020, "valid_clock_hours"] == 46                                  # 48 clock hours minus the two error-value hours
    assert t.loc[2021, "rows"] == 0 and t.loc[2021, "real_coverage_pct"] == 0.0 and t.loc[2021, "expected_hours"] == 8760
    assert t.loc[2022, "pct_at_:00"] == 100 and t.loc[2022, "valid_clock_hours"] == 24
    assert t.loc[2022, "expected_hours"] == 24                                     # the last year only counts up to the last reading


def test_spacing_reports_the_common_gaps():
    s = spacing(make())
    assert s.index[0] == 60 and s.iloc[0] >= 46
