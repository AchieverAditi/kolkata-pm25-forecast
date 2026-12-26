import io
import json
import urllib.error
from datetime import datetime, timezone

import pytest

from find_stations import KHARAGPUR, StationError, fetch_locations, haversine_km, load_key, summarize

NOW = datetime(2026, 12, 26, 12, 0, tzinfo=timezone.utc)


class Resp:
    def __init__(self, data):
        self.data = json.dumps(data).encode()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self):
        return self.data


def http_error(code):
    return urllib.error.HTTPError("u", code, "x", {}, io.BytesIO(b""))


def loc(i, lat, lon, last, first="2020-01-01T00:00:00Z", params=("pm25",)):
    return {"id": i, "name": f"S{i}", "coordinates": {"latitude": lat, "longitude": lon},
            "datetimeFirst": {"utc": first}, "datetimeLast": {"utc": last}, "provider": {"name": "P"},
            "sensors": [{"id": 100 + i, "parameter": {"name": p}} for p in params]}


def test_haversine_known_distance():
    assert haversine_km(0, 0, 0, 0) == 0
    assert haversine_km(22.0, 87.0, 23.0, 87.0) == pytest.approx(111.2, abs=0.3)      # one degree of latitude


def test_summarize_keeps_pm25_only_sorts_by_distance_and_reports_freshness():
    payload = {"results": [
        loc(1, 22.9, 87.3, "2026-12-26T10:00:00Z"),                          # far
        loc(2, 22.35, 87.23, "2026-12-20T12:00:00Z"),                        # near, stale (6 days)
        loc(3, 22.35, 87.24, "2026-12-26T11:00:00Z", params=("no2", "o3")),  # no PM2.5: dropped
        {"id": 4, "name": "odd", "coordinates": {}, "sensors": [{"id": 9, "parameter": {"name": "PM2.5"}}]},   # missing fields
    ]}
    rows = summarize(payload, KHARAGPUR, now=NOW)
    assert [r["id"] for r in rows] == [2, 1, 4]                              # unknown distance goes last
    assert rows[0]["days_since_last"] == 6.0 and rows[1]["days_since_last"] == 0.1
    assert rows[0]["pm25_sensor_ids"] == [102] and rows[2]["first"] is None and rows[2]["distance_km"] is None
    assert rows[0]["history_days"] > 2000


def test_summarize_handles_plain_string_dates_and_empty_answer():
    payload = {"results": [{"id": 1, "name": "x", "coordinates": {"latitude": 22.3, "longitude": 87.2},
                            "datetimeLast": "2026-12-26T11:00:00Z", "datetimeFirst": "2026-12-01T00:00:00Z",
                            "sensors": [{"id": 5, "parameter": {"name": "pm25"}}]}]}
    assert summarize(payload, KHARAGPUR, now=NOW)[0]["history_days"] == 25
    assert summarize({}, KHARAGPUR, now=NOW) == [] and summarize({"results": []}, KHARAGPUR, now=NOW) == []


def test_fetch_sends_key_in_header_and_expected_query():
    seen = {}

    def fake(request, timeout):
        seen["url"], seen["key"] = request.full_url, request.get_header("X-api-key")
        return Resp({"results": []})

    fetch_locations(22.346, 87.232, 25000, "SECRET", urlopen=fake)
    assert seen["key"] == "SECRET" and "SECRET" not in seen["url"]           # the key is never put in the URL
    assert "coordinates=22.3460%2C87.2320" in seen["url"] and "radius=25000" in seen["url"] and "parameters_id=2" in seen["url"]


@pytest.mark.parametrize("code,word", [(401, "refused the key"), (403, "refused the key"), (422, "rejected the request")])
def test_fetch_gives_friendly_errors(code, word):
    def fake(request, timeout):
        raise http_error(code)

    with pytest.raises(StationError, match=word):
        fetch_locations(1, 1, 1000, "k", urlopen=fake, sleep=lambda s: None)


def test_fetch_retries_rate_limit_then_succeeds_and_gives_up_on_network_loss():
    calls = {"n": 0}

    def flaky(request, timeout):
        calls["n"] += 1
        if calls["n"] < 3:
            raise http_error(429)
        return Resp({"results": [1]})

    assert fetch_locations(1, 1, 1000, "k", urlopen=flaky, sleep=lambda s: None)["results"] == [1] and calls["n"] == 3

    def down(request, timeout):
        raise OSError("no network")

    with pytest.raises(StationError, match="could not reach"):
        fetch_locations(1, 1, 1000, "k", urlopen=down, sleep=lambda s: None)


def test_missing_key_is_explained(monkeypatch):
    import dotenv

    monkeypatch.delenv("OPENAQ_API_KEY", raising=False)
    monkeypatch.setattr(dotenv, "load_dotenv", lambda *a, **k: False)         # ignore any real .env on this machine
    with pytest.raises(StationError, match="Never paste"):
        load_key()
    monkeypatch.setenv("OPENAQ_API_KEY", " abc ")
    assert load_key() == "abc"


def test_bbox_query_replaces_point_and_radius():
    seen = {}

    def fake(request, timeout):
        seen["url"] = request.full_url
        return Resp({"results": []})

    fetch_locations(22.346, 87.232, 25000, "k", urlopen=fake, bbox="85.7,20.8,88.7,23.8")
    assert "bbox=85.7%2C20.8%2C88.7%2C23.8" in seen["url"] and "coordinates" not in seen["url"] and "radius" not in seen["url"]
