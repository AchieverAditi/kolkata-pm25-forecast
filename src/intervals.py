"""'Likely range' around a forecast, and a check of how often the truth really falls inside it.

Method (simple on purpose): train on rows whose target day is up to 30 Jun 2025; measure the model's errors on 1 Jul - 31 Dec 2025
(the CALIBRATION period, which includes a winter); scale each error by max(forecast, 10) so a 120 forecast gets a wider range than a
25 forecast; take the 10th and 90th percentile of the scaled errors. The range for a new forecast is forecast + scale * [q10, q90].
Then check it on 2026, which the method has never seen: an honest 80% range should contain the truth about 80% of the time.

Run:  python src/intervals.py --sensors 12235887 12235967 12235878 12235680
"""
import argparse

import numpy as np
import pandas as pd

from make_samples import split_by_time
from train_eval import fit_models, pooled_samples

FLOOR = 10.0


def calibrate(pred, y, lo=0.10, hi=0.90, floor=FLOOR):
    z = (np.asarray(y, float) - np.asarray(pred, float)) / np.maximum(pred, floor)
    return float(np.quantile(z, lo)), float(np.quantile(z, hi))


def make_range(pred, q_lo, q_hi, floor=FLOOR):
    pred = np.asarray(pred, float)
    s = np.maximum(pred, floor)
    return np.maximum(pred + s * q_lo, 0.0), pred + s * q_hi


def coverage(y, lo, hi):
    y = np.asarray(y, float)
    return float(np.mean((y >= lo) & (y <= hi)))


def run(pool):
    day_after = pool.index + pd.Timedelta(days=1)
    fit = pool[day_after <= pd.Timestamp("2025-06-30")]
    cal = pool[(pool.index >= pd.Timestamp("2025-07-01")) & (day_after <= pd.Timestamp("2025-12-31"))]
    _, test = split_by_time(pool)
    predict = fit_models(fit)["LightGBM"]
    q_lo, q_hi = calibrate(predict(cal), cal["target"])
    p = predict(test)
    lo, hi = make_range(p, q_lo, q_hi)
    out = test.assign(pred=p, lo=lo, hi=hi, inside=(test["target"].to_numpy() >= lo) & (test["target"].to_numpy() <= hi))
    return out, {"fit_rows": len(fit), "cal_rows": len(cal), "q_lo": q_lo, "q_hi": q_hi}


def summarize(out):
    rows = []
    for label, m in [("all 2026", np.ones(len(out), bool)), ("Nov-Feb only", out.index.month.isin([11, 12, 1, 2])),
                     ("Mar-Oct only", ~out.index.month.isin([11, 12, 1, 2]))]:
        part = out[m]
        rows.append({"part": label, "days": len(part), "inside %": round(100 * part["inside"].mean(), 1),
                     "mean width": round(float((part["hi"] - part["lo"]).mean()), 1)})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default="data/processed/hourly_pm25.csv")
    ap.add_argument("--sensors", nargs="+", required=True)
    args = ap.parse_args()
    wide = pd.read_csv(args.file, index_col="hour_local", parse_dates=True)
    wide.columns = [str(c) for c in wide.columns]
    out, info = run(pooled_samples(wide, args.sensors))
    print(f"fit rows {info['fit_rows']}, calibration rows {info['cal_rows']}; scaled-error 10th/90th percentiles: {info['q_lo']:+.2f} / {info['q_hi']:+.2f}")
    print("\nHow often the truth fell inside the 80% range on 2026 (target is about 80):")
    print(summarize(out).to_string(index=False))
    print("\nPer station:")
    print(out.groupby("station").agg(days=("inside", "size"), inside_pct=("inside", lambda s: round(100 * s.mean(), 1))).to_string())


if __name__ == "__main__":
    main()
