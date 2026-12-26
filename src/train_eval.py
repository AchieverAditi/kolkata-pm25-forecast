"""Pooled model (all stations together) vs the simple baselines, scored on the time-ordered 2026 test set.

Settings are FIXED here, before anyone looks at 2026 results. Nothing is tuned on the test year.
The model predicts the CHANGE from the latest reading (target - last), then adds it back.

Run:  python src/train_eval.py --sensors 12235887 12235967 12235878 12235680
"""
import argparse

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from make_samples import BASELINES, FEATURES, build_samples, scores, split_by_time

POOL_FEATURES = FEATURES + ["net_last", "station_code"]
LGB_PARAMS = dict(n_estimators=300, learning_rate=0.03, num_leaves=8, min_child_samples=25, subsample=0.8, subsample_freq=1,
                  colsample_bytree=0.8, reg_lambda=5.0, random_state=0, verbose=-1, n_jobs=2)


def pooled_samples(wide, sensors, require_target=True):
    """Stack every station's samples; add station_code and net_last (mean of all stations' latest reading that day)."""
    parts = []
    for code, sid in enumerate(sensors):
        smp = build_samples(wide[sid], require_target=require_target).copy()
        smp["station"], smp["station_code"] = str(sid), code
        parts.append(smp)
    pool = pd.concat(parts)
    pool["net_last"] = pool.groupby(level=0)["last"].transform("mean")
    return pool.sort_index()


def fit_lgbm(train, features=None):
    """The LightGBM part alone (so it can be saved): learns target - last."""
    features = list(features or POOL_FEATURES)
    return lgb.LGBMRegressor(**LGB_PARAMS).fit(train[features], (train["target"] - train["last"]).to_numpy())


def fit_models(train, features=None, tag=""):
    """Returns {name: predict_fn(df) -> array}. Targets are (target - last). `features` defaults to POOL_FEATURES."""
    features = list(features or POOL_FEATURES)
    y = (train["target"] - train["last"]).to_numpy()
    X = train[features]
    gbm = lgb.LGBMRegressor(**LGB_PARAMS).fit(X, y)
    med = X.median()
    ridge = Ridge(alpha=10.0).fit(_ridge_x(X, med), y)
    return {f"LightGBM{tag}": lambda d: d["last"].to_numpy() + gbm.predict(d[features]),
            f"Ridge{tag}": lambda d: d["last"].to_numpy() + ridge.predict(_ridge_x(d[features], med))}


def _ridge_x(X, med):
    X = X.fillna(med).copy()
    X = pd.concat([X.drop(columns="station_code"), pd.get_dummies(X["station_code"], prefix="st").reindex(
        columns=[f"st_{i}" for i in range(4)], fill_value=0).astype(float)], axis=1)
    return X.to_numpy(dtype=float)


def paired_bootstrap_diff(err_model, err_base, groups, n=2000, seed=0):
    """95% interval for mean(|err_model|) - mean(|err_base|), resampling whole weeks (days next to each other are not independent).
    Negative = the model is better."""
    d = pd.Series(np.abs(err_model) - np.abs(err_base)).groupby(np.asarray(groups)).agg(["sum", "count"])
    rng = np.random.default_rng(seed)
    k = len(d)
    idx = rng.integers(0, k, size=(n, k))
    sums, cnts = d["sum"].to_numpy()[idx].sum(1), d["count"].to_numpy()[idx].sum(1)
    est = sums / cnts
    return float((d["sum"].sum() / d["count"].sum())), float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))


def evaluate(train, test, models):
    test = test.dropna(subset=BASELINES + ["last"])
    preds = {"same as now": test["base_last"].to_numpy(), "average of last 24 h": test["base_mean24"].to_numpy(),
             "average of last 7 days": test["base_mean7d"].to_numpy()}
    preds.update({name: fn(test) for name, fn in models.items()})
    week = test.index.to_period("W").astype(str)
    rows = []
    masks = {"all 2026": np.ones(len(test), bool), "Nov-Feb only": test.index.month.isin([11, 12, 1, 2])}
    for part, m in masks.items():
        base_err = preds["same as now"][m] - test["target"].to_numpy()[m]
        for name, p in preds.items():
            err = p[m] - test["target"].to_numpy()[m]
            row = {"part": part, "forecast": name, **scores(test["target"].to_numpy()[m], p[m])}
            if name != "same as now":
                est, lo, hi = paired_bootstrap_diff(err, base_err, np.asarray(week)[m])
                row.update({"MAE vs same-as-now": round(est, 2), "95% low": round(lo, 2), "95% high": round(hi, 2)})
            rows.append(row)
    return pd.DataFrame(rows), test, preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default="data/processed/hourly_pm25.csv")
    ap.add_argument("--sensors", nargs="+", required=True)
    args = ap.parse_args()
    wide = pd.read_csv(args.file, index_col="hour_local", parse_dates=True)
    wide.columns = [str(c) for c in wide.columns]
    pool = pooled_samples(wide, args.sensors)
    train, test = split_by_time(pool)
    print(f"Pooled rows: train {len(train)}, test(2026) {len(test)}")
    pd.set_option("display.width", 220)
    table, test_used, preds = evaluate(train, test, fit_models(train))
    print("\nALL STATIONS POOLED, 2026 (ug/m3). 'MAE vs same-as-now' = MAE difference with a 95% interval; negative = better than baseline.")
    print(table.round(2).to_string(index=False))
    print("\nPer station, MAE on 2026:")
    per = pd.DataFrame({k: pd.Series(np.abs(v - test_used["target"].to_numpy()), index=test_used.index).groupby(test_used["station"]).mean()
                        for k, v in preds.items()})
    print(per.round(2).to_string())
    print("\nAblation (reported, NOT used to choose anything): same model trained on 2025 rows only")
    only25 = train[train.index >= "2025-01-01"]
    t2, _, _ = evaluate(only25, test, fit_models(only25))
    print(t2[t2["forecast"].isin(["LightGBM", "Ridge"])].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
