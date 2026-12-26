import pandas as pd

from gap_report import gap_runs, load_series, monthly_coverage, shared_outages, spike_check, station_summary

IDX = pd.date_range("2026-01-01", periods=48, freq="h")


def present(missing_ranges):
    s = pd.Series(True, index=IDX)
    for a, b in missing_ranges:
        s.iloc[a:b] = False
    return s


def test_gap_runs_finds_start_and_length():
    runs = gap_runs(present([(2, 5), (40, 48)]))
    assert runs == [(IDX[2], 3), (IDX[40], 8)] and gap_runs(present([])) == []
    assert gap_runs(present([(0, 48)])) == [(IDX[0], 48)]


def test_station_summary_splits_short_and_long_gaps():
    info = station_summary(present([(1, 3), (10, 40)]))                      # 2 h gap and 30 h gap
    assert info["missing_hours"] == 32 and info["gaps_24h_or_more"] == 1 and info["gaps_3h_or_more"] == 1
    assert info["missing_hours_in_gaps_24h_or_more"] == 30 and info["missing_hours_in_short_gaps_under_24h"] == 2
    assert info["coverage_pct"] == round(100 * 16 / 48, 1) and info["longest"][0] == (IDX[10], 30)


def test_shared_outage_needs_most_stations_missing_at_once():
    pres = pd.DataFrame({1: present([(10, 30)]), 2: present([(10, 30)]), 3: present([(10, 30)]), 4: present([(20, 22)])})
    out = shared_outages(pres, share=0.75, min_hours=12)
    assert out == [(IDX[10], 20)]                                            # 3 of 4 stations missing hours 10-29
    assert shared_outages(pd.DataFrame({1: present([(10, 30)]), 2: present([])}), share=0.75, min_hours=12) == []


def test_monthly_coverage_is_a_percentage_per_month():
    idx = pd.date_range("2026-01-31 00:00", periods=48, freq="h")           # 24 h in January, 24 h in February
    s = pd.Series([True] * 24 + [False] * 12 + [True] * 12, index=idx)
    out = monthly_coverage(pd.DataFrame({1: s}))
    assert list(out[1]) == [100, 50]


def test_spike_check_compares_with_other_stations_at_the_same_hour():
    base = pd.Series(30.0, index=IDX)
    a, b, c = base.copy(), base.copy(), base.copy()
    a.iloc[5] = 800.0                                                         # only station a spikes
    rows = spike_check({1: a, 2: b, 3: c}, top=1)
    row = next(r for r in rows if r["sensor"] == 1)
    assert row["value"] == 800.0 and row["others_median"] == 30.0 and row["others_reporting"] == 2


def test_load_series_can_be_limited_to_chosen_sensors(tmp_path):
    for sid in (1, 2, 3):
        pd.DataFrame({"hour_utc": IDX, "hour_local": IDX, "pm25": 1.0, "units": "x"}).to_csv(tmp_path / f"openaq_{sid}.csv", index=False)
    assert sorted(load_series(tmp_path)) == [1, 2, 3]
    assert sorted(load_series(tmp_path, [2, 3])) == [2, 3] and load_series(tmp_path, [9]) == {}
