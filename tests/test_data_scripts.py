import io
import zipfile

import pandas as pd
import pytest

from get_data import download, unpack
from inspect_data import add_timestamp, describe


def hourly_frame(hours, drop=()):
    ts = pd.date_range("2014-01-01 00:00", periods=hours, freq="h")
    df = pd.DataFrame({"year": ts.year, "month": ts.month, "day": ts.day, "hour": ts.hour, "pm2.5": range(hours)})
    df = df.drop(index=list(drop)).reset_index(drop=True)
    return df


def test_describe_finds_gaps_duplicates_and_missing_values():
    df = hourly_frame(10, drop=[3, 4])                      # two hours missing from the sequence
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)    # one duplicated timestamp, out of order
    df.loc[2, "pm2.5"] = None
    info = describe(df)
    assert info["rows"] == 9 and info["missing"] == {"pm2.5": 1}
    assert info["hours_missing_from_sequence"] == 2 and info["duplicate_timestamps"] == 1
    assert info["is_sorted"] is False and info["first"].startswith("2014-01-01 00:00")


def test_describe_without_time_columns_and_bad_timestamp():
    assert "first" not in describe(pd.DataFrame({"a": [1, 2]}))
    bad = hourly_frame(3)
    bad.loc[1, "month"] = 13
    assert describe(bad)["bad_timestamps"] == 1
    assert add_timestamp(pd.DataFrame({"x": [1]})) is None


def test_unpack_zip_and_non_zip(tmp_path):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("a/data.csv", "x\n1\n")
    z = tmp_path / "ok.zip"
    z.write_bytes(buf.getvalue())
    assert unpack(z, tmp_path / "out") == [("a/data.csv", 4)]
    assert (tmp_path / "out" / "a" / "data.csv").exists()
    rar = tmp_path / "bad.zip"
    rar.write_bytes(b"Rar!\x1a\x07\x00 not a zip")
    assert unpack(rar, tmp_path / "out2") is None


def test_download_retries_then_raises_and_saves(tmp_path):
    class Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return b"payload"

    calls = []

    def flaky(request, timeout):
        calls.append(1)
        if len(calls) < 3:
            raise ConnectionError("reset")
        return Resp()

    assert download("http://x", tmp_path / "f.zip", urlopen=flaky, sleep=lambda s: None) == 7
    assert (tmp_path / "f.zip").read_bytes() == b"payload"

    def always(request, timeout):
        raise ConnectionError("down")

    with pytest.raises(ConnectionError):
        download("http://x", tmp_path / "g.zip", urlopen=always, attempts=2, sleep=lambda s: None)
