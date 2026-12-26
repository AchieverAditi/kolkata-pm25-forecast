"""Score the simple 'no-learning' forecasts on the time-ordered test set (2026). Every model we build later must beat these.

Run:  python src/baselines.py --sensors 12235887 12235967 12235878 12235680
Reads data/processed/hourly_pm25.csv (made by build_dataset.py). No internet, no key.
"""
import argparse

import pandas as pd

from make_samples import BASELINES, build_samples, scores, split_by_time

NAMES = {"base_last": "same as now", "base_mean24": "average of last 24 h", "base_mean7d": "average of last 7 days"}


def season_mask(idx):
    return idx.month.isin([11, 12, 1, 2])          # Nov-Feb: the high-pollution season


def report(samples_by_station):
    rows = []
    for st, smp in samples_by_station.items():
        train, test = split_by_time(smp)
        test = test.dropna(subset=BASELINES)         # same rows for every baseline, so the comparison is fair
        for label, part in [("all 2026", test), ("Nov-Feb only", test[season_mask(test.index)])]:
            for b in BASELINES:
                if len(part):
                    rows.append({"station": st, "part": label, "forecast": NAMES[b], **scores(part["target"], part[b])})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default="data/processed/hourly_pm25.csv")
    ap.add_argument("--sensors", nargs="+")
    args = ap.parse_args()
    wide = pd.read_csv(args.file, index_col="hour_local", parse_dates=True)
    cols = [c for c in wide.columns if args.sensors is None or c in args.sensors]
    by = {c: build_samples(wide[c]) for c in cols}
    print("Samples (one per day, target day has >=18 valid hours):")
    for c, smp in by.items():
        tr, te = split_by_time(smp)
        print(f"  {c}: total {len(smp)}, train {len(tr)}, test(2026) {len(te)}; per year:", smp.groupby(smp.index.year).size().to_dict())
    pd.set_option("display.width", 200)
    print("\nBaseline errors on 2026 (ug/m3; lower is better):")
    print(report(by).round(1).to_string(index=False))


if __name__ == "__main__":
    main()
