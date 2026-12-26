import numpy as np
import pandas as pd

from intervals import calibrate, coverage, make_range, run, summarize
from train_eval import pooled_samples


def test_calibrated_range_has_about_the_target_coverage_on_new_data():
    rng = np.random.default_rng(0)
    pred = rng.uniform(20, 150, 5000)
    y = pred + rng.normal(0, 0.2, 5000) * np.maximum(pred, 10)
    q_lo, q_hi = calibrate(pred[:2500], y[:2500])
    lo, hi = make_range(pred[2500:], q_lo, q_hi)
    assert 0.77 < coverage(y[2500:], lo, hi) < 0.83


def test_higher_forecast_gets_wider_range_and_never_below_zero():
    lo, hi = make_range([5.0, 100.0], -0.9, 0.5)
    assert lo[0] == 0.0 and (hi[1] - lo[1]) > (hi[0] - lo[0])


def test_end_to_end_runs_and_reports_three_parts():
    rng = np.random.default_rng(1)
    idx = pd.date_range("2025-01-01", "2026-06-30 23:00", freq="h")
    wide = pd.DataFrame({s: np.clip(60 + 30 * np.sin(idx.dayofyear / 58) + rng.normal(0, 8, len(idx)), 1, None)
                         for s in ["a", "b", "c", "d"]}, index=idx)
    out, info = run(pooled_samples(wide, ["a", "b", "c", "d"]))
    s = summarize(out)
    assert list(s["part"]) == ["all 2026", "Nov-Feb only", "Mar-Oct only"]
    assert info["cal_rows"] > 0 and (out["lo"] <= out["hi"]).all()
