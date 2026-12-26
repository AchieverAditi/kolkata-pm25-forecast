"""Does adding tomorrow's weather forecast help? Same test as train_eval.py (2026, pooled stations, same settings),
but both models are trained on 2025 rows only, because the weather archive covers 2025 onwards. Fair comparison:
  past-only  vs  past+weather  -- both trained on the SAME rows, scored on the SAME 2026 days.

Run:  python src/train_weather.py --sensors 12235887 12235967 12235878 12235680
Needs data/processed/hourly_pm25.csv and data/raw/weather_kolkata.csv.
"""
import argparse

import numpy as np
import pandas as pd

from make_samples import BASELINES, split_by_time
from train_eval import POOL_FEATURES, evaluate, fit_models, paired_bootstrap_diff, pooled_samples
from weather_features import WEATHER_FEATURES, add_weather, daily_features


def run(wide, raw_weather, sensors):
    pool = add_weather(pooled_samples(wide, sensors), daily_features(raw_weather))
    train, test = split_by_time(pool)
    train = train[train.index >= "2025-01-01"].dropna(subset=WEATHER_FEATURES)
    test = test.dropna(subset=WEATHER_FEATURES + BASELINES + ["last"])
    models = {}
    models.update(fit_models(train, POOL_FEATURES, " past-only"))
    models.update(fit_models(train, POOL_FEATURES + WEATHER_FEATURES, " +weather"))
    table, used, preds = evaluate(train, test, models)
    return train, table, used, preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default="data/processed/hourly_pm25.csv")
    ap.add_argument("--weather", default="data/raw/weather_kolkata.csv")
    ap.add_argument("--sensors", nargs="+", required=True)
    args = ap.parse_args()
    wide = pd.read_csv(args.file, index_col="hour_local", parse_dates=True)
    wide.columns = [str(c) for c in wide.columns]
    raw = pd.read_csv(args.weather, index_col="time", parse_dates=True)
    train, table, used, preds = run(wide, raw, args.sensors)
    pd.set_option("display.width", 220)
    print(f"Train rows (2025, with weather): {len(train)};  test rows (2026): {len(used)}")
    print("\nEach model vs 'same as now' (negative = better):")
    print(table.round(2).to_string(index=False))
    y = used["target"].to_numpy()
    week = np.asarray(used.index.to_period("W").astype(str))
    print("\nDoes weather help? (+weather MAE minus past-only MAE, same days; negative = weather helps)")
    for model in ["LightGBM", "Ridge"]:
        for part, m in [("all 2026", np.ones(len(used), bool)), ("Nov-Feb only", used.index.month.isin([11, 12, 1, 2]))]:
            e_w = (preds[f"{model} +weather"] - y)[m]
            e_p = (preds[f"{model} past-only"] - y)[m]
            est, lo, hi = paired_bootstrap_diff(e_w, e_p, week[m])
            print(f"  {model:9s} {part:13s} {est:+.2f}  (95% interval {lo:+.2f} to {hi:+.2f})")
    print("\nPer station MAE on 2026:")
    per = pd.DataFrame({k: pd.Series(np.abs(v - y), index=used.index).groupby(used["station"].to_numpy()).mean() for k, v in preds.items()})
    print(per.round(2).to_string())


if __name__ == "__main__":
    main()
