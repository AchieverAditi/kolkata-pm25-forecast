from probe_weather import summarize_hourly


def test_summary_counts_real_values_only():
    payload = {"hourly": {"time": ["t1", "t2", "t3"], "wind_speed_10m_previous_day1": [None, 3.0, 4.0]}}
    s = summarize_hourly(payload)["wind_speed_10m_previous_day1"]
    assert s == {"hours": 3, "with_value": 2, "first": "t2", "last": "t3"}


def test_summary_handles_all_missing():
    s = summarize_hourly({"hourly": {"time": ["t1"], "x": [None]}})["x"]
    assert s["with_value"] == 0 and s["first"] is None
