import numpy as np
import pandas as pd

from train_eval import evaluate, fit_models, paired_bootstrap_diff, pooled_samples
from make_samples import split_by_time


def fake_wide(seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2025-01-01", "2026-06-30", freq="h")
    base = 60 + 40 * np.sin(2 * np.pi * (idx.dayofyear / 365.0))
    cols = {s: np.clip(base + rng.normal(0, 8, len(idx)), 1, None) for s in ["a", "b", "c", "d"]}
    return pd.DataFrame(cols, index=idx)


def test_pool_has_all_stations_and_net_last():
    pool = pooled_samples(fake_wide(), ["a", "b", "c", "d"])
    assert set(pool["station"]) == {"a", "b", "c", "d"}
    assert pool["net_last"].notna().all()


def test_model_runs_end_to_end_and_uses_same_rows_for_all_forecasts():
    pool = pooled_samples(fake_wide(), ["a", "b", "c", "d"])
    train, test = split_by_time(pool)
    table, used, preds = evaluate(train, test, fit_models(train))
    assert set(table["forecast"]) >= {"same as now", "LightGBM", "Ridge"}
    assert len({v.shape[0] for v in preds.values()}) == 1 and len(used) == len(preds["LightGBM"])
    assert table["MAE"].notna().all()


def test_bootstrap_interval_orders_and_sign():
    rng = np.random.default_rng(1)
    base = rng.normal(0, 10, 400)
    model = base * 0.5                                    # clearly better
    est, lo, hi = paired_bootstrap_diff(model, base, np.repeat(np.arange(40), 10))
    assert lo <= est <= hi and hi < 0
