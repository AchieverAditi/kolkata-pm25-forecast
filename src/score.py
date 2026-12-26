"""Score logged forecasts once their target day is complete, and print the running scoreboard.

Only forecasts logged BEFORE the target day began count as 'in time'. The scores file stores errors and in/out flags only -
it does not republish the readings themselves.

Run:  python src/score.py          (needs OPENAQ_API_KEY; reads logs/forecasts.csv, writes logs/scores.csv)
"""
import argparse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from find_stations import load_key
from live import append_new, fetch_recent

KEY = ("issue_date", "station", "model_version")
MIN_HOURS = 18


def actual_daily_means(wide):
    g = wide.groupby(wide.index.normalize())
    return g.mean().where(g.count() >= MIN_HOURS)


def score_new(forecasts, wide, already):
    """Scores for forecasts whose target day has complete data and which are not scored yet."""
    daily = actual_daily_means(wide)
    seen = set() if already is None or already.empty else set(map(tuple, already[list(KEY)].astype(str).to_numpy()))
    rows = []
    for _, f in forecasts[forecasts["status"] == "ok"].iterrows():
        if (str(f["issue_date"]), str(f["station"]), str(f["model_version"])) in seen:
            continue
        day = pd.Timestamp(f["issue_date"]) + pd.Timedelta(days=1)
        if day not in daily.index or str(f["station"]) not in daily.columns or pd.isna(daily.loc[day, str(f["station"])]):
            continue
        y = float(daily.loc[day, str(f["station"])])
        in_time = pd.Timestamp(f["run_at_ist"]) < day
        cams = f.get("cams_tomorrow")
        rows.append({"issue_date": f["issue_date"], "station": str(f["station"]), "model_version": f["model_version"], "logged_in_time": bool(in_time),
                     "abs_err_model": abs(f["forecast"] - y), "abs_err_same_as_now": abs(f["same_as_now"] - y),
                     "abs_err_mean_24h": abs(f["mean_last_24h"] - y),
                     "abs_err_cams": abs(cams - y) if pd.notna(cams) else np.nan,
                     "inside_range": bool(f["low"] <= y <= f["high"]), "range_width": round(f["high"] - f["low"], 1)})
    return pd.DataFrame(rows)


def scoreboard(scores):
    s = scores[scores["logged_in_time"]]
    if s.empty:
        return {"forecasts_scored": 0}
    c = s.dropna(subset=["abs_err_cams"])
    return {"forecasts_scored": len(s), "days": s["issue_date"].nunique(),
            "MAE_model": round(s["abs_err_model"].mean(), 2), "MAE_same_as_now": round(s["abs_err_same_as_now"].mean(), 2),
            "MAE_mean_24h": round(s["abs_err_mean_24h"].mean(), 2),
            "range_inside_pct": round(100 * s["inside_range"].mean(), 1),
            "with_cams": len(c), "MAE_model_on_cams_rows": round(c["abs_err_model"].mean(), 2) if len(c) else None,
            "MAE_cams": round(c["abs_err_cams"].mean(), 2) if len(c) else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--forecasts", default="logs/forecasts.csv")
    ap.add_argument("--scores", default="logs/scores.csv")
    args = ap.parse_args()
    f = pd.read_csv(args.forecasts, dtype={"station": str})
    path = Path(args.scores)
    old = pd.read_csv(path, dtype={"station": str}) if path.exists() else None
    wide = fetch_recent(load_key(), datetime.now(timezone.utc), sorted(f["station"].unique()))
    new = score_new(f, wide, old)
    if len(new):
        append_new(path, new, key=KEY)
    allscores = pd.read_csv(path, dtype={"station": str}) if path.exists() else pd.DataFrame()
    print(f"{len(new)} newly scored; scoreboard (only forecasts logged before their target day):")
    print(scoreboard(allscores) if len(allscores) else {"forecasts_scored": 0})


if __name__ == "__main__":
    main()
