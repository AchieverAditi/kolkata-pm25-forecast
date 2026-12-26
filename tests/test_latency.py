from datetime import datetime, timezone

import pandas as pd

from latency import lag_hours, newest_hour_utc


def test_lag_in_hours():
    a = datetime(2026, 12, 26, 12, 0, tzinfo=timezone.utc)
    b = datetime(2026, 12, 25, 6, 0, tzinfo=timezone.utc)
    assert lag_hours(a, b) == 30.0


def test_newest_ignores_error_codes():
    df = pd.DataFrame({"hour_utc": ["2026-12-25T04:00:00Z", "2026-12-25T05:00:00Z"], "pm25": [40.0, 10000.0]})
    assert newest_hour_utc(df).hour == 4
    assert newest_hour_utc(pd.DataFrame({"hour_utc": [], "pm25": []})) is None
