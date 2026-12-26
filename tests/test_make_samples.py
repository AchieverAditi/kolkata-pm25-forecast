import numpy as np
import pandas as pd

from make_samples import build_samples, split_by_time, scores
from baselines import report


def series(days=20, value=lambda i: 10.0 + i):
    idx = pd.date_range("2025-03-01", periods=24 * days, freq="h")
    return pd.Series([value(i // 24) for i in range(len(idx))], index=idx)       # constant within a day


def test_target_is_next_day_average_and_features_use_only_the_past():
    s = series()
    smp = build_samples(s)
    d = pd.Timestamp("2025-03-10")
    assert smp.loc[d, "target"] == 10.0 + 10          # day 10 (0-based 9) -> tomorrow is index 10
    assert smp.loc[d, "last"] == 10.0 + 9


def test_changing_the_future_does_not_change_features():
    s = series()
    base = build_samples(s)
    s2 = s.copy()
    s2[s2.index > pd.Timestamp("2025-03-10 10:00")] = 999.0                          # rewrite everything after the issue time
    changed = build_samples(s2)
    cols = ["last", "mean24", "max24", "min24", "mean7d", "yday_mean"]
    d = pd.Timestamp("2025-03-10")
    assert (base.loc[d, cols] == changed.loc[d, cols]).all()


def test_target_day_with_too_many_gaps_is_dropped_and_not_filled():
    s = series()
    s[(s.index >= "2025-03-11 00:00") & (s.index < "2025-03-11 12:00")] = np.nan     # tomorrow has only 12 valid hours
    smp = build_samples(s)
    assert pd.Timestamp("2025-03-10") not in smp.index


def test_stale_last_value_is_not_used():
    s = series()
    s[(s.index > "2025-03-10 02:00") & (s.index <= "2025-03-10 10:00")] = np.nan     # last reading is 8 h old
    smp = build_samples(s)
    assert pd.Timestamp("2025-03-10") not in smp.index


def test_split_keeps_train_targets_before_test_and_scores_work():
    idx = pd.to_datetime(["2025-12-29", "2025-12-30", "2025-12-31", "2026-01-01"])
    smp = pd.DataFrame({"target": [1.0, 2, 3, 4]}, index=idx)
    train, test = split_by_time(smp)
    assert list(train.index) == [pd.Timestamp("2025-12-29"), pd.Timestamp("2025-12-30")]   # 12-31's target day is 2026-01-01
    assert list(test.index) == [pd.Timestamp("2026-01-01")]
    assert scores([10, 20], [12, 16]) == {"n": 2, "MAE": 3.0, "RMSE": float(np.sqrt(10))}


def test_report_has_a_row_per_baseline():
    idx = pd.date_range("2025-11-01", "2026-03-01", freq="h")
    s = pd.Series(np.random.default_rng(0).uniform(20, 120, len(idx)), index=idx)
    out = report({"x": build_samples(s)})
    assert set(out["forecast"]) == {"same as now", "average of last 24 h", "average of last 7 days"}
    assert set(out["part"]) == {"all 2026", "Nov-Feb only"}
