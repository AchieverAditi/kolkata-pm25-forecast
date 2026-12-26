"""Train and FREEZE model v1 for the live system, and print the numbers that may be claimed about it.

v1 = LightGBM (pooled stations, past PM2.5 only) trained on all rows whose target day is up to 31 Dec 2025. The likely range uses
constants measured on held-out 1 Jul - 31 Dec 2025 data (see freeze()). Its 2026 results printed here are the honest backtest.
Saved to model/aq_model_v1.joblib (trained on all rows through 2025) (small; this file is committed to Git so the daily job can use it).

Run:  python src/freeze_model.py --sensors 12235887 12235967 12235878 12235680
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from intervals import calibrate, coverage, make_range
from make_samples import BASELINES, split_by_time
from train_eval import POOL_FEATURES, fit_lgbm, paired_bootstrap_diff, pooled_samples

VERSION = "v1"


def predict(bundle, df):
    return df["last"].to_numpy() + bundle["gbm"].predict(df[bundle["features"]])


def freeze(pool, sensors):
    """Final model: trained on ALL rows whose target day is up to 31 Dec 2025 (as decided before any 2026 result was seen).
    Range constants: taken from a helper model fitted up to 30 Jun 2025 and measured on 1 Jul - 31 Dec 2025 (data the helper never saw);
    they are then checked on 2026 for the final model, which is an honest out-of-sample test of this shortcut."""
    after = pool.index + pd.Timedelta(days=1)
    fit = pool[after <= pd.Timestamp("2025-12-31")]
    helper_fit = pool[after <= pd.Timestamp("2025-06-30")]
    cal = pool[(pool.index >= pd.Timestamp("2025-07-01")) & (after <= pd.Timestamp("2025-12-31"))]
    helper = {"gbm": fit_lgbm(helper_fit), "features": list(POOL_FEATURES)}
    bundle = {"version": VERSION, "gbm": fit_lgbm(fit), "features": list(POOL_FEATURES), "sensors": [str(s) for s in sensors],
              "trained_through": "2025-12-31", "range_from": "helper fit to 2025-06-30, measured 2025-07-01..2025-12-31",
              "fit_rows": len(fit), "cal_rows": len(cal), "helper": helper}
    bundle["q_lo"], bundle["q_hi"] = calibrate(predict(helper, cal), cal["target"])
    return bundle


def backtest_2026(bundle, pool):
    _, test = split_by_time(pool)
    test = test.dropna(subset=BASELINES + ["last"])
    p = predict(bundle, test)
    lo, hi = make_range(p, bundle["q_lo"], bundle["q_hi"])
    y = test["target"].to_numpy()
    est, l, h = paired_bootstrap_diff(p - y, test["base_last"].to_numpy() - y, np.asarray(test.index.to_period("W").astype(str)))
    ph = predict(bundle["helper"], test)
    return {"half_year_model_MAE": float(np.mean(np.abs(ph - y))), "days": len(test), "model_MAE": float(np.mean(np.abs(p - y))), "same_as_now_MAE": float(np.mean(np.abs(test["base_last"] - y))),
            "diff": est, "diff_low": l, "diff_high": h, "range_coverage_pct": 100 * coverage(y, lo, hi)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default="data/processed/hourly_pm25.csv")
    ap.add_argument("--sensors", nargs="+", required=True)
    ap.add_argument("--out", default="model/aq_model_v1.joblib")
    args = ap.parse_args()
    wide = pd.read_csv(args.file, index_col="hour_local", parse_dates=True)
    wide.columns = [str(c) for c in wide.columns]
    pool = pooled_samples(wide, args.sensors)
    bundle = freeze(pool, args.sensors)
    r = backtest_2026(bundle, pool)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, args.out)
    Path(args.out).with_name("backtest_v1.json").write_text(json.dumps({**r, "version": bundle["version"], "trained_through": bundle["trained_through"],
                                                                      "test_period": "2026-01-01 to 2026-12-25"}, indent=2))
    print(f"Saved {args.out}: trained on {bundle['fit_rows']} rows through {bundle['trained_through']}; range constants measured on {bundle['cal_rows']} held-out rows")
    print(f"Range constants (scaled error 10th/90th percentile): {bundle['q_lo']:+.3f} / {bundle['q_hi']:+.3f}")
    print(f"\nBacktest on 2026 ({r['days']} station-days):")
    print(f"  model MAE {r['model_MAE']:.2f}   same-as-now MAE {r['same_as_now_MAE']:.2f}   "
          f"difference {r['diff']:+.2f} (95% interval {r['diff_low']:+.2f} to {r['diff_high']:+.2f})")
    print(f"  80% range contained the truth {r['range_coverage_pct']:.1f}% of the time")
    print(f"  for the record: the helper model trained only through 30 Jun 2025 had MAE {r['half_year_model_MAE']:.2f} on the same days")


if __name__ == "__main__":
    main()
