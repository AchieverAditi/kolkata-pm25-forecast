import pandas as pd

from build_page import build


def test_empty_page_builds_and_says_nothing_scored():
    html = build(pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), None)
    assert "No forecasts logged yet" in html and "No forecast has been scored yet" in html


def test_page_escapes_text_and_shows_backtest_interval_warning():
    f = pd.DataFrame([{"issue_date": "2026-12-27", "run_at_ist": "2026-12-27 16:00", "model_version": "v1", "station": "1", "station_name": "<b>X</b>",
                       "status": "ok", "forecast": 50.0, "low": 30.0, "high": 63.0, "same_as_now": 48.0, "mean_last_24h": 49.0, "cams_tomorrow": 120.34}])
    bt = {"version": "v1", "trained_through": "2025-12-31", "test_period": "2026", "days": 10, "model_MAE": 7.77, "same_as_now_MAE": 8.14,
          "diff": -0.36, "diff_low": -0.88, "diff_high": 0.16, "range_coverage_pct": 84.4}
    html = build(f, pd.DataFrame(), pd.DataFrame(), bt)
    assert "&lt;b&gt;X&lt;/b&gt;" in html and "<b>X</b>" not in html
    assert "not</b> a proven improvement" in html and "Forecast for 2026-12-28" in html


def test_scoreboard_section_appears_with_scores():
    s = pd.DataFrame([{"issue_date": "2026-12-27", "station": "1", "model_version": "v1", "logged_in_time": True, "abs_err_model": 5.0,
                       "abs_err_same_as_now": 6.0, "abs_err_mean_24h": 7.0, "abs_err_cams": 20.0, "inside_range": True, "range_width": 30.0}])
    html = build(pd.DataFrame(), s, pd.DataFrame(), None)
    assert "1 forecasts scored" in html and "CAMS 20.0" in html
