import numpy as np
import pandas as pd

from freeze_model import freeze
from live import append_new, fetch_cams, latency_rows, make_forecasts
from score import actual_daily_means, score_new, scoreboard
from train_eval import pooled_samples

SENS = ["s1", "s2", "s3", "s4"]


def fake_wide(end="2026-03-20 18:00", seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2025-01-01", end, freq="h")
    base = 60 + 30 * np.sin(idx.dayofyear / 58)
    return pd.DataFrame({s: np.clip(base + rng.normal(0, 6, len(idx)), 1, None) for s in SENS}, index=idx)


def bundle_for(wide):
    b = freeze(pooled_samples(wide, SENS), SENS)
    return b


def test_forecast_rows_for_today_and_logged_values_are_sane():
    wide = fake_wide()
    b = bundle_for(wide[wide.index < "2026-03-01"])
    out = make_forecasts(wide, "2026-03-20", b, "2026-03-20 16:00", cams=(55.0, ""))
    assert list(out["status"]) == ["ok"] * 4
    assert (out["low"] <= out["forecast"]).all() and (out["forecast"] <= out["high"]).all()
    assert (out["cams_tomorrow"] == 55.0).all()


def test_live_forecast_ignores_everything_after_10am_today():
    wide = fake_wide()
    b = bundle_for(wide[wide.index < "2026-03-01"])
    a = make_forecasts(wide, "2026-03-20", b, "t")
    w2 = wide.copy()
    w2[w2.index > "2026-03-20 10:00"] = 999.0
    c = make_forecasts(w2, "2026-03-20", b, "t")
    assert (a["forecast"] == c["forecast"]).all()


def test_stale_station_is_skipped_with_a_reason_not_guessed():
    wide = fake_wide()
    b = bundle_for(wide[wide.index < "2026-03-01"])
    wide.loc[wide.index > "2026-03-19 20:00", "s2"] = np.nan
    out = make_forecasts(wide, "2026-03-20", b, "t").set_index("station")
    assert out.loc["s2", "status"] == "skipped" and out.loc["s1", "status"] == "ok"


def test_log_never_duplicates_a_day(tmp_path):
    wide = fake_wide()
    b = bundle_for(wide[wide.index < "2026-03-01"])
    out = make_forecasts(wide, "2026-03-20", b, "t")
    p = tmp_path / "f.csv"
    assert append_new(p, out) == 4 and append_new(p, out) == 0
    assert len(pd.read_csv(p)) == 4


def test_cams_failure_is_swallowed():
    def boom(*a, **k):
        raise TimeoutError()
    value, reason = fetch_cams("2026-03-20", get=boom)
    assert value is None and "failed" in reason


def test_scoring_counts_only_in_time_forecasts_and_hides_actuals():
    wide = fake_wide(end="2026-03-22 23:00")
    b = bundle_for(wide[wide.index < "2026-03-01"])
    good = make_forecasts(wide, "2026-03-20", b, "2026-03-20 16:00")             # logged the day before the target day
    late = make_forecasts(wide, "2026-03-19", b, "2026-03-21 09:00")             # 'forecast' logged after its target day began
    late["model_version"] = "v1"
    scores = score_new(pd.concat([good, late]), wide, None)
    assert set(scores["logged_in_time"]) == {True, False}
    assert not any(c in scores.columns for c in ["actual", "target", "y"])
    sb = scoreboard(scores)
    assert sb["forecasts_scored"] == 4                                           # only the in-time ones
    again = score_new(pd.concat([good, late]), wide, scores)
    assert len(again) == 0                                                       # already scored rows are not re-scored


def test_latency_rows_report_age():
    wide = fake_wide(end="2026-03-20 15:00")
    from datetime import datetime, timezone
    now = datetime(2026, 3, 20, 13, 40, tzinfo=timezone.utc)                     # 19:10 India time
    lat = latency_rows(wide, now)
    assert (lat["hours_old"] == 4.2).all()
