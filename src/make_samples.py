"""Turn an hourly PM2.5 series into forecasting samples.

TASK: every day D at 10:00 India time, using only data up to 10:00, predict TOMORROW's (calendar day D+1) average PM2.5.
(India's air-quality index also uses 24-hour averages, so this is the number people actually care about.)

Rules that protect against cheating and bad data:
 * features only use hours <= the issue time (tested by changing the future and checking nothing moves)
 * a sample is dropped if the history or the target day has too many missing hours (gaps are never filled)
 * 'last value' may be at most MAX_STALE hours old
"""
import numpy as np
import pandas as pd

ISSUE_HOUR = 10
MIN_TARGET_HOURS = 18      # at least 18 of 24 hours in tomorrow must have a reading
MIN_HIST_24 = 18           # at least 18 of the last 24 hours
MIN_HIST_7D = 120          # at least 120 of the last 168 hours (else the 7-day feature is blank)
MAX_STALE = 6

BASELINES = ["base_last", "base_mean24", "base_mean7d"]
FEATURES = ["last", "mean24", "max24", "min24", "mean7d", "yday_mean", "month_sin", "month_cos", "dow"]


def build_samples(series, issue_hour=ISSUE_HOUR, require_target=True):
    """series: hourly pandas Series (index = India-time hours, NaN = missing). Returns one row per issue day."""
    s = series.sort_index()
    full = s.reindex(pd.date_range(s.index.min().floor("D"), s.index.max().ceil("D"), freq="h"))
    last = full.ffill(limit=MAX_STALE)
    m24 = full.rolling(24, min_periods=MIN_HIST_24).mean()
    mx24 = full.rolling(24, min_periods=MIN_HIST_24).max()
    mn24 = full.rolling(24, min_periods=MIN_HIST_24).min()
    m7 = full.rolling(168, min_periods=MIN_HIST_7D).mean()
    daily = full.resample("D").agg(["mean", "count"])
    day_mean = daily["mean"].where(daily["count"] >= MIN_TARGET_HOURS)

    issue = full.index[full.index.hour == issue_hour]
    out = pd.DataFrame({"last": last.loc[issue], "mean24": m24.loc[issue], "max24": mx24.loc[issue],
                        "min24": mn24.loc[issue], "mean7d": m7.loc[issue]}, index=issue)
    day = issue.normalize()
    out["yday_mean"] = day_mean.reindex(day - pd.Timedelta(days=1)).to_numpy()
    out["target"] = day_mean.reindex(day + pd.Timedelta(days=1)).to_numpy()
    out["month_sin"] = np.sin(2 * np.pi * (issue.month - 1) / 12)
    out["month_cos"] = np.cos(2 * np.pi * (issue.month - 1) / 12)
    out["dow"] = issue.dayofweek
    out["base_last"], out["base_mean24"], out["base_mean7d"] = out["last"], out["mean24"], out["mean7d"]
    out.index = day
    out.index.name = "issue_date"
    need = ["target", "last", "mean24"] if require_target else ["last", "mean24"]       # live: tomorrow's target does not exist yet
    return out.dropna(subset=need)


def split_by_time(samples, train_end="2025-12-31", test_start="2026-01-01"):
    """Time-ordered split. The target day of a train row can reach one day past the issue date, so test starts a day later
    than train ends only if you want zero overlap; here train rows are those whose TARGET day is <= train_end."""
    target_day = samples.index + pd.Timedelta(days=1)
    train = samples[target_day <= pd.Timestamp(train_end)]
    test = samples[samples.index >= pd.Timestamp(test_start)]
    return train, test


def scores(y, pred):
    err = np.asarray(pred, float) - np.asarray(y, float)
    return {"n": int(len(err)), "MAE": float(np.mean(np.abs(err))), "RMSE": float(np.sqrt(np.mean(err ** 2)))}
