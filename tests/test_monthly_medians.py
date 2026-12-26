import pandas as pd

from monthly_medians import month_year_table, network_series


def test_network_needs_two_stations_and_averages():
    idx = pd.date_range("2025-01-01", periods=3, freq="h")
    wide = pd.DataFrame({1: [10.0, 10.0, None], 2: [30.0, None, None], 3: [None, None, 50.0]}, index=idx)
    out = network_series(wide)
    assert out.iloc[0] == 20.0 and pd.isna(out.iloc[1]) and pd.isna(out.iloc[2])        # hours with a single station are dropped


def test_month_year_table_blanks_thin_cells_and_keeps_all_twelve_months():
    s = pd.concat([pd.Series(10.0, index=pd.date_range("2022-04-01", periods=300, freq="h")),
                   pd.Series(30.0, index=pd.date_range("2025-04-01", periods=300, freq="h")),
                   pd.Series(99.0, index=pd.date_range("2025-05-01", periods=50, freq="h"))])
    med, n = month_year_table(s, min_hours=200)
    assert list(med.index) == list(range(1, 13))
    assert med.loc[4, 2022] == 10.0 and med.loc[4, 2025] == 30.0
    assert pd.isna(med.loc[5, 2025]) and n.loc[5, 2025] == 50                            # 50 hours: blanked, but still counted
