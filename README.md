# Kolkata PM2.5: tomorrow's forecast, scored in public

A small forecasting system that predicts **tomorrow's average PM2.5** for four air-quality stations in Kolkata, logs each forecast *before* the day happens, and scores itself against what is measured afterwards. The scoreboard page is rebuilt daily by GitHub Actions.

**Live scoreboard:** https://achieveraditi.github.io/kolkata-pm25-forecast/

## The honest headline

On a time-ordered test (all of 2026, data never used for training), the model's average error was **7.77 µg/m³** against **8.14** for the simple forecast "tomorrow will be the same as now". The difference is -0.36 with a 95% interval of -0.88 to +0.16. **The interval includes zero, so this is not a proven improvement.** Predicting tomorrow's PM2.5 from past PM2.5 alone barely beats persistence here. That is the main finding, and the live scoreboard exists to keep testing it on days that have not happened yet.

What *does* work: the **likely range** around each forecast. An 80% range contained the true value on **84.4%** of 2026 station-days.

## What it does

1. Every day at 16:00 India time, the job downloads the latest hourly PM2.5 readings (OpenAQ, from CPCB stations).
2. It cuts the data off at the 10:00 reading, exactly like the backtest, so live forecasts see what the tested model saw.
3. It forecasts tomorrow's 24-hour average for each station, with a likely range, and logs it together with three rivals: "same as now", the average of the last 24 hours, and the CAMS atmospheric model's own forecast (via Open-Meteo).
4. When the target day is complete, it scores the forecast. **Only forecasts logged before their target day began count.** A station with a stale or thin history is logged as "skipped", not guessed.

## Data

| Item | What we found |
|---|---|
| Stations | Jadavpur, Rabindra Sarobar, Fort William, Victoria (Kolkata). No OpenAQ PM2.5 station exists within 25 km of Kharagpur, where this project started; the long-history stations are about 116-124 km away. |
| Era 2019-2022 | Half-hourly stamps. I do not know whether these are 30-minute readings or overlapping hourly averages; they are averaged within each clock hour. |
| 2023-2024 | **No data at all** in the feed. |
| 2025-2026 | Hourly. Coverage in 2026: 86-90% of hours per station. |
| Cleaning | Values below 0 or at 1,000 and above are treated as sensor errors and removed (Jadavpur 9, Rabindra Sarobar 36, Victoria 26, Fort William 214 readings). Gaps are never filled. Spikes that several stations share (for example 8-9 Nov 2026) are kept as real events. |
| Delay | The newest reading was 4.2 hours old when checked on 26 Dec 2026, but a shared outage ran from 25 Dec 10:00 to 26 Dec 15:00 (about 29 hours). Outages like this appear several times a year in the history. |

Station readings are **not republished** here: the data licence shown by OpenAQ for these CPCB stations is "not listed". The repository holds only my forecasts and error scores.

## Method

- **Task:** at 10:00 on day D, forecast the mean PM2.5 of day D+1 (needs at least 18 valid hours; features need at least 18 of the last 24 hours).
- **Features:** latest reading, mean/max/min of the last 24 h, mean of the last 7 days, yesterday's mean, month (as a cycle), day of week, the latest reading averaged over all stations, and a station code. Features only use hours up to the issue time; a test rewrites everything after that moment and checks nothing changes.
- **Model:** one LightGBM model shared by the four stations, predicting the *change* from the latest reading. Settings were fixed before looking at 2026. Trained on all rows whose target day is up to 31 Dec 2025 (2,320 rows).
- **Split:** by time. Train up to 2025, test on 2026. No shuffling.
- **Likely range:** errors are scaled by max(forecast, 10); the 10th and 90th percentiles (-0.416 and +0.263) were measured on held-out July-December 2025 data, using a helper model trained only up to June 2025. The range was then checked on 2026.
- **Uncertainty on the comparisons:** a paired bootstrap that resamples whole weeks (neighbouring days are not independent).

## Results (2026 test, 4 stations pooled)

| Forecast | Average error (MAE) | vs "same as now" (95% interval) |
|---|---|---|
| Same as now | 8.14 | - |
| Average of last 24 h | 8.60 | +0.47 (-0.15 to +1.11) |
| Average of last 7 days | 9.69 | +1.56 (+0.32 to +2.92) |
| Ridge (linear) | 8.11 | -0.02 (-0.65 to +0.61) |
| **LightGBM (the live model)** | **7.77** | **-0.36 (-0.88 to +0.16)** |

November-February only (253 station-days): same as now 13.82, LightGBM 12.74 (-1.07, interval -2.49 to +0.19). Per station, LightGBM was lower at three stations and higher at Rabindra Sarobar (6.22 against 5.97).

### Things I tried that did not clearly help

- **The old 2019-2022 data:** training on 2025 rows only gave 7.75 against 7.77. It makes no difference. It is kept because it was decided before seeing results.
- **Tomorrow's weather forecast** (Open-Meteo archived forecasts, using only forecasts available before 10:00): trained on 2025 only, adding weather changed LightGBM's error by +0.67 (-0.09 to +1.52) and Ridge's by -0.03 (-0.59 to +0.57). No clear effect either way. About 1,000 training rows is probably too few to tell.
- A model trained only through June 2025 scored 8.15, level with "same as now".

## Limits you should know

- 2026 has been looked at several times (baselines, two models, old data, weather, ranges). I stopped changing the model after that. The live scoreboard is the only clean test left.
- The range constants were measured on a helper model, not the final one. The 2026 check (84.4% against an 80% target) is what justifies using them.
- One weather point (Kolkata) was used for all stations. Four stations in one city, so it is a single-city result.
- I have not verified whether an hourly stamp marks the start or the end of its hour. The live job runs hours after the 10:00 reading to stay safe either way.
- Skipped days happen when a station has no fresh reading before the cutoff. The page shows how many.
- GitHub pauses scheduled workflows in a public repository after 60 days without repository activity. The page shows the last run time, so a stopped schedule would be visible.
- Not for health decisions.

## Credits

Readings: OpenAQ, from CPCB stations. CAMS forecast and weather: Open-Meteo.com (CC BY 4.0).

## Run it yourself

```
pip install -r requirements.txt
copy .env.example .env        # then put your OpenAQ key in .env (never commit it)
pytest                         # 64 tests
python src/find_stations.py --help          # how stations were searched for (radius or bounding box)
python src/check_sensors.py --sensors 12235887 12235967 12235878 12235680 --days 2600
python src/build_dataset.py --sensors 12235887 12235967 12235878 12235680
python src/baselines.py --sensors 12235887 12235967 12235878 12235680
python src/train_eval.py --sensors 12235887 12235967 12235878 12235680
python src/intervals.py --sensors 12235887 12235967 12235878 12235680
python src/freeze_model.py --sensors 12235887 12235967 12235878 12235680
python src/live.py --dry-run
```
