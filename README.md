# India AQI Forecast

Forecasts the **Air Quality Index 1 to 7 days ahead** for 17 Indian cities from today's AQI, the last week of AQI and today's pollutant readings, and
explains each forecast with SHAP. A small Flask app serves it.

This is a rebuild of an earlier seminar project that reported R² 0.95 for "predicting AQI". That number mostly measured
how well a model can rebuild a formula from its own ingredients (see "What changed" below). This version asks a question a model can
actually fail at, forecasting the days ahead, and compares it with the obvious baselines.

## Results

<!-- RESULTS:START -->
_Generated from `reports/metrics.json` on 2026-11-27 by `python -m src.aqi.build`. Do not edit by hand._

**Test:** 2019-01-01 to 2020-06-30, 8,790 city-days across 17 cities. The settings (target type, tree depth, number of trees, prediction range) were chosen on 2018 only; the test years were scored once.

| Forecast of tomorrow's AQI (1 day ahead) | MAE (AQI points) | R² | Error vs 'tomorrow = today' (95% range) | Category right or one off | Very Poor+ days caught / alerts correct |
|---|---|---|---|---|---|
| **XGBoost, all features** | **18.5** | 0.885 | -13.8% (-15.6% to -11.8%) | 99.7% | 75% / 84% |
| XGBoost, AQI history only | 21.2 | 0.849 | -1.5% (-3.1% to +0.1%) | 99.5% | 71% / 80% |
| Linear autoregression on AQI history | 21.5 | 0.847 | -0.1% (-1.8% to +1.8%) | 99.5% | 68% / 82% |
| 7-day average AQI | 28.5 | 0.729 | +32.7% | 98.2% | 57% / 70% |
| Persistence: same as today | 21.5 | 0.830 | reference | 99.3% | 77% / 76% |

Using today's pollutant readings as well as the AQI history cuts the average error from 21.5 to 18.5 AQI points (-14%). The AQI history alone does about as well as 'tomorrow = today' (-1.5%, range -3.1% to +0.1%), so the gain comes from the pollutant readings, mainly PM2.5.

The 80% prediction range (forecast × 0.76 to × 1.19, estimated on 2018) contained the true value on 80% of test days.

**How far ahead.** One model per horizon, each tuned on 2018 only and scored on the test years. 'Same as today' is the baseline; a negative change means the model's average error is lower.

| Days ahead | XGBoost MAE | 'Same as today' MAE | Error vs 'same as today' (95% range) | AQI history only | MAE if the week's history is left blank | 80% range held | Test days |
|---|---|---|---|---|---|---|---|
| 1 | 18.5 | 21.5 | -13.8% (-15.6% to -11.8%) | -1.5% | 20.0 | 80% | 8,790 |
| 2 | 28.0 | 30.7 | -8.7% (-10.8% to -6.6%) | -5.5% | 29.7 | 79% | 8,733 |
| 3 | 31.5 | 35.2 | -10.7% (-13.1% to -8.5%) | -8.0% | 34.5 | 79% | 8,686 |
| 4 | 33.0 | 37.8 | -12.6% (-15.0% to -10.2%) | -9.8% | 36.9 | 79% | 8,647 |
| 5 | 33.6 | 38.6 | -12.9% (-15.5% to -10.4%) | -9.9% | 37.2 | 80% | 8,622 |
| 6 | 34.0 | 39.1 | -13.0% (-15.8% to -9.9%) | -10.0% | 37.2 | 80% | 8,600 |
| 7 | 34.1 | 39.1 | -12.6% (-15.7% to -9.3%) | -9.5% | 37.3 | 80% | 8,573 |

| Where | XGBoost MAE | 'Tomorrow = today' MAE | Days |
|---|---|---|---|
| 2019 | 19.7 | 23.0 | 5,855 |
| 2020 (Jan-Jun, includes the COVID lockdown) | 16.2 | 18.5 | 2,935 |
| today AQI above 200 | 36.7 | 44.9 | 1,447 |
| today AQI 200 or below | 14.9 | 16.9 | 7,343 |

**Independent check, 2022 to 2024** (official CPCB daily AQI, 5 cities, 5,429 days; AQI history only, because those files hold no pollutant readings): the model trained on 2015-2020 had MAE 17.4 against 17.7 for 'tomorrow = today' (-1.7%, 95% range -2.9% to -0.4%). Average AQI in these cities fell by Delhi -20%, Mumbai +5%, Chennai -35%, Kolkata -25%, Bengaluru -21% between the two periods.

Looking further ahead, the same model's gain over 'same as today' on that 2022-2024 data was -1.7% at 1 day, -5.7% at 3 days, -7.9% at 5 days, -8.5% at 7 days.

**What the first version measured.** Rebuilding *today's* AQI from *today's* readings is a calculation, not a forecast: on the same test days the official formula applied to the readings gives R² 0.898 (MAE 18.8), and XGBoost on the readings alone gives R² 0.926. That is where the old 0.95 came from.

Features that move the forecast most (mean absolute SHAP value, test sample): `PM2.5`, `aqi_today`, `pm25_lag1`, `aqi_vs_mean7`, `PM10`, `aqi_max3`.

Data used: 17 cities. Dropped as faulty: Ahmedabad (31% of days above 500). Left out for too little history before 2019: Aizawl, Bhopal, Chandigarh, Coimbatore, Ernakulam, Guwahati, Kochi, Shillong.
<!-- RESULTS:END -->

## What changed from the first version, and why

| Problem in the first version | What this version does |
|---|---|
| Predicted *today's* AQI from *today's* pollutant readings. The AQI is a formula of those readings, so a model can nearly rebuild it (R² 0.92 from the readings alone) | Forecasts **tomorrow's** AQI, and each of the following six days |
| No formula baseline; a weak persistence baseline built from shifted, filled rows | The official CPCB formula, "tomorrow = today", a 7-day average and a linear autoregression are all scored on the same days |
| City mean AQI and imputation medians were computed on all years, including the test years | Nothing is imputed, there is no city encoding; the model sees missing values as missing. Settings are chosen on 2018 only |
| Lags were shifted by *record*, so a gap in the data silently pulled in an older day | Every lag is a calendar day on a complete daily calendar |
| The app filled all lag features with today's value (inputs the model was never trained on) | The app asks for the last 7 days of AQI and uses them; a missing day stays missing |
| "5/5 seasonal alignment" (winter is worse than monsoon in any year) and "5/5 SHAP agreement" | An out-of-time test that can fail: does the model still beat "tomorrow = today" on 2022-2024 data? |
| README counts (29,531 rows, 13,232 train) that did not match the data actually used | Every number is generated from `reports/metrics.json` |

## How it works

* **Data.** Kaggle "Air Quality Data in India" city-day file (CPCB readings, 2015 to mid-2020) in `data/raw/city_day.csv`.
  AQI above 500 is clipped to 500; a city with more than 10% of days above 500 is dropped (Ahmedabad); cities without 200 AQI days
  before 2019 are left out. Xylene (61% missing) is not used.
* **Features** (`src/aqi/features.py`): today's AQI, AQI 1, 2, 3 and 7 days ago, 7-day mean, 3-day peak, today's 11 pollutant readings,
  yesterday's and the weekly PM2.5, and the time of year. Row *t* contains only information from the end of day *t*; the label is the AQI on day *t+1*.
* **Model** (`src/aqi/model.py`): XGBoost, one model per horizon (1 to 7 days ahead, the "direct" method). For each horizon, whether it learns the
  change from today or the future level, the depth and the number of trees are chosen on 2018 after training on 2015-2017. The final models are refit on
  all of 2015-2018 and scored on 2019 onward.
* **Prediction range**: an 80% range per horizon from the 2018 errors, checked on the test years (it widens with the horizon).
* **Explanations**: SHAP values of the forecast, turned into a sentence in `app/explain.py`.

## Run it

```
pip install -r requirements.txt
python -m src.aqi.build          # re-runs the evaluation, saves the model, refreshes this README's results
python -m pytest                 # tests
python -m app                    # http://127.0.0.1:5000   (set AQI_DEBUG=1 for Flask debug mode)
```

`run_app.bat` starts the app using whichever Python is on your PATH. The app needs the seven `models/aqi_forecaster_h*.json` files, which `src.aqi.build` creates.
The app has no date limit and uses only the day of the year, so any date works; you type in the readings, it does not fetch live data.

The raw data folder is kept in the repository because the project is only reproducible with it. The five official 2022-2024 files used for the
independent check are in `data/external/`.

Optional: set `AQI_LOG_DB=predictions.sqlite` to log requests to a local SQLite file (off by default).

## Tests

| File | What it guards |
|---|---|
| `tests/test_features.py` | Row *t*'s inputs do not change when anything after day *t* is rewritten; lags follow calendar days across gaps |
| `tests/test_cpcb.py` | The AQI formula against hand-worked values and category borders |
| `tests/test_pipeline.py` | Changing the test years changes nothing that was chosen; reruns give identical results; splits do not overlap |
| `tests/test_app.py` | Input validation, error handling, response shape, debug off by default |
| `tests/test_readme_sync.py` | The README's results block matches `reports/metrics.json` |

## Limitations

* Forecasts get less certain further ahead (error rises from 18.5 AQI points at 1 day to 34 at 7 days); the range shown with each day widens to match. The model is trained on 2015-2020. AQI has fallen in several cities since, so the level can drift; the independent check measures
  exactly that and the improvement over "tomorrow = today" there is small.
* One 18-month test window that includes the 2020 lockdown. Weather (wind, temperature, rain), the main driver of day-to-day change, is not an input.
* Daily values in the dataset are not the 24 h / 8 h averages the official method uses, so the formula is approximate here.
* Only the 17 listed cities are modelled; eight others in the dataset have no usable history before 2019.
* This is a student project: not for health or regulatory decisions.
