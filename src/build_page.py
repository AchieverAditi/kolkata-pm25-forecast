"""Build docs/index.html (a static page) from the logs. Every number on the page comes from logs/*.csv or model/backtest_v1.json."""
import argparse
import html
import json
from pathlib import Path

import pandas as pd

from score import scoreboard

CSS = """body{font:16px/1.5 system-ui,sans-serif;max-width:860px;margin:2rem auto;padding:0 1rem;color:#1c1c1c;background:#fff}
h1{font-size:1.5rem}h2{font-size:1.15rem;margin-top:2rem}table{border-collapse:collapse;width:100%;font-size:.92rem}
th,td{border-bottom:1px solid #ddd;padding:.35rem .5rem;text-align:right}th:first-child,td:first-child{text-align:left}
.note{background:#f4f4f2;padding:.6rem .8rem;border-radius:6px}small{color:#555}
@media (prefers-color-scheme:dark){body{background:#161616;color:#e8e8e8}th,td{border-color:#333}.note{background:#222}small{color:#aaa}}"""


def table(df):
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    rows = "".join("<tr>" + "".join(f"<td>{html.escape('' if pd.isna(v) else str(v))}</td>" for v in r) + "</tr>" for r in df.to_numpy())
    return f"<table><tr>{head}</tr>{rows}</table>"


def read(path, **kw):
    p = Path(path)
    return pd.read_csv(p, **kw) if p.exists() and p.stat().st_size else pd.DataFrame()


def build(forecasts, scores, latency, backtest):
    parts = []
    if backtest:
        b = backtest
        parts.append(f"""<h2>Backtest (before going live)</h2><p class="note">Model {html.escape(b['version'])}, trained on data up to {html.escape(b['trained_through'])},
tested on {html.escape(b['test_period'])} ({b['days']} station-days): error (MAE) {b['model_MAE']:.2f} &micro;g/m&sup3; versus {b['same_as_now_MAE']:.2f} for
"same as now". Difference {b['diff']:+.2f} (95% interval {b['diff_low']:+.2f} to {b['diff_high']:+.2f}). The interval includes zero, so this is
<b>not</b> a proven improvement. The 80% range contained the truth {b['range_coverage_pct']:.1f}% of the time.</p>""")
    if forecasts.empty:
        parts.append("<h2>Latest forecasts</h2><p>No forecasts logged yet.</p>")
    else:
        last = forecasts["issue_date"].max()
        today = forecasts[forecasts["issue_date"] == last]
        shown = today[["station_name", "status", "forecast", "low", "high", "same_as_now", "cams_tomorrow"]].copy()
        shown["cams_tomorrow"] = shown["cams_tomorrow"].round(1)
        shown.columns = ["station", "status", "forecast", "low", "high", "same as now", "CAMS model"]
        day = (pd.Timestamp(last) + pd.Timedelta(days=1)).date()
        parts.append(f"<h2>Forecast for {day} (made on {html.escape(str(last))})</h2>{table(shown)}"
                     "<small>Daily average PM2.5, &micro;g/m&sup3;. 'low'/'high' = likely range (80%). A station is 'skipped' when its newest reading is too old.</small>")
        n_all, n_ok = forecasts["issue_date"].nunique(), forecasts[forecasts["status"] == "ok"]["issue_date"].nunique()
        parts.append(f"<p><small>Days with a run: {n_all}. Days with at least one station forecast: {n_ok}. "
                     f"Station-forecasts skipped: {int((forecasts['status'] != 'ok').sum())} of {len(forecasts)}.</small></p>")
    sb = scoreboard(scores) if not scores.empty else {"forecasts_scored": 0}
    if sb["forecasts_scored"]:
        rows = pd.DataFrame([
            ["Our model", sb["MAE_model"]], ["Same as now", sb["MAE_same_as_now"]], ["Average of last 24 h", sb["MAE_mean_24h"]]],
            columns=["forecast", "average error (MAE)"])
        parts.append(f"<h2>Live scoreboard</h2><p>{sb['forecasts_scored']} forecasts scored over {sb['days']} days "
                     f"(only forecasts logged before their target day). Our 80% range contained the truth {sb['range_inside_pct']}% of the time.</p>{table(rows)}")
        if sb["with_cams"]:
            parts.append(f"<p><small>On the {sb['with_cams']} forecasts that also have a CAMS forecast: our model {sb['MAE_model_on_cams_rows']}, CAMS {sb['MAE_cams']}.</small></p>")
    else:
        parts.append("<h2>Live scoreboard</h2><p>No forecast has been scored yet; scores appear once a forecast day is complete.</p>")
    last_run = forecasts["run_at_ist"].max() if not forecasts.empty else "never"
    lat = ""
    if not latency.empty:
        lat = f" Newest reading was {latency['hours_old'].dropna().median():.1f} hours old at the last check (median of stations)."
    parts.append(f"<p><small>Last run: {html.escape(str(last_run))} India time.{lat}</small></p>")
    parts.append("""<h2>About</h2><p>Forecasts tomorrow's average PM2.5 for four air-quality stations in Kolkata, once a day, and scores itself against what is later measured.
Readings: OpenAQ, from CPCB stations (this page does not republish readings, only forecasts and scores). CAMS forecast via Open-Meteo.com (CC BY 4.0).
Not for health decisions. Code and method: see the repository README.</p>""")
    return f"<!doctype html><html lang='en'><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>Kolkata PM2.5 forecast scoreboard</title><style>{CSS}</style><h1>Kolkata PM2.5: tomorrow's forecast, scored in public</h1>{''.join(parts)}</html>"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/index.html")
    args = ap.parse_args()
    bt = Path("model/backtest_v1.json")
    page = build(read("logs/forecasts.csv", dtype={"station": str}), read("logs/scores.csv", dtype={"station": str}), read("logs/latency.csv"),
                 json.loads(bt.read_text()) if bt.exists() else None)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(page, encoding="utf-8")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
