# Rainfall Prediction

A complete machine learning project that predicts daily rainfall amount and the chance of a rain day from everyday weather readings. It compares Random Forest and Gradient Boosting models on both tasks, reports honest test period metrics, explains which inputs matter most, and ships a small command line tool for single day predictions.

## Honest data note

The data is synthetic. It is generated inside this project by a seeded statistical process, so anyone can reproduce the exact same table and the exact same results. It does not come from a weather station, it does not describe a real city, and the models must not be used to forecast real weather. The point of the project is a clean, working and verifiable machine learning workflow: data generation, exploration, leakage free evaluation, model comparison, charts, tests and a prediction tool.

## What the project does

- Generates 2,191 days of synthetic daily weather from 2 January 2019 to 31 December 2024 with a fixed seed.
- Explores the data: rain day share, monthly seasonality and correlations with rainfall.
- Trains two regressors to predict rainfall amount in millimetres.
- Trains two classifiers to predict a rain day, defined as at least 1 mm of rain.
- Scores every model once on a later test period that the models never saw during training.
- Saves the trained models, a results file and five charts.
- Provides a command line tool that takes plain weather readings and returns a predicted amount plus a rain probability.

## Data

Each day has temperature, humidity, pressure, wind speed, cloud cover, dew point and sunshine hours, plus the rainfall amount to predict. The generation process is transparent and lives in `src/data.py`:

- A seasonal cycle drives temperature and humidity, with a wet season that peaks after the temperature peak.
- A slow moving weather regime makes wet and dry spells cluster over several days, as they do in real weather.
- Humidity, cloud cover, low pressure and season raise the chance of rain through a logistic rule.
- On rainy days the amount follows a gamma distribution, with occasional heavy events, so the task keeps real uncertainty instead of being trivially predictable.

Model inputs also include rainfall yesterday, mean rainfall over the past 3 days, mean rainfall over the past 7 days, and calendar terms that capture the time of year. Every lagged input is shifted by at least one day, so a row can never see its own rainfall value.

### Exploratory findings

- Rain days, meaning at least 1 mm, make up 19.03 percent of all days. The median day is completely dry, while the wettest single day reaches 62.89 mm. Rainfall is a classic skewed target.
- Mean rainfall is 1.456 mm per day.
- June is the wettest month by mean daily rainfall and December is the driest, which matches the wet season built into the generator.
- Humidity has the strongest positive correlation with rainfall at 0.447, followed by cloud cover at 0.422. Pressure correlates at minus 0.431 and sunshine hours at minus 0.383, so low pressure and dull days are the wet ones.
- Recent rainfall also matters: mean rainfall over the past 7 days correlates at 0.359, which reflects the wet spell clustering.

## Method

The split is chronological, not shuffled. The earliest 1,753 days, from 2 January 2019 to 20 October 2023, form the training set. The latest 438 days, from 21 October 2023 to 31 December 2024, form the test set. Shuffling daily weather before splitting would let the model train on days sitting between test days and leak seasonal information, so the time ordered split is the honest check. There is no target leakage either: the rainfall amount and the rain day label are never used as inputs, and lagged rainfall only looks backwards.

Four models are compared, all from scikit-learn:

- Random Forest regressor with 200 trees for rainfall amount.
- Gradient Boosting regressor, using histogram based gradient boosting, for rainfall amount.
- Random Forest classifier with 200 trees and balanced class weights for the rain day question.
- Gradient Boosting classifier for the rain day question.

A simple baseline is reported too: always predicting the training mean rainfall. Any useful model has to beat it clearly.

## Results

All scores below come from the held out test period of 438 days. The full machine readable version is saved in `results.json` every time training runs.

### Rainfall amount

| Model | MAE (mm) | RMSE (mm) | R2 |
| --- | ---: | ---: | ---: |
| Random Forest | 1.1302 | 3.0550 | 0.3503 |
| Gradient Boosting | 1.1400 | 3.1722 | 0.2995 |
| Baseline, training mean | 2.1385 | 3.8258 | minus 0.0189 |

Random Forest wins on amount. Its mean absolute error of about 1.13 mm is close to half the baseline error, and it explains about 35 percent of the variance in daily rainfall. That is a realistic level for daily rainfall, which is noisy and heavy tailed: a few very wet days dominate the squared error, which is why RMSE stays much larger than MAE.

![Actual vs predicted rainfall](actual-vs-predicted.png)

### Rain day classification

| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Random Forest | 0.9018 | 0.6939 | 0.5484 | 0.6126 | 0.8719 |
| Gradient Boosting | 0.8813 | 0.6042 | 0.4677 | 0.5273 | 0.8673 |

Random Forest also wins the rain day task. Out of 438 test days it correctly identifies 361 dry days and 34 rain days, misses 28 rain days and raises 15 false alarms. Accuracy alone would flatter any model here because most days are dry, so precision, recall and F1 give the fuller picture: when the model says rain, it is right about 69 percent of the time, and it catches about 55 percent of real rain days at the default threshold.

### Feature importance

Humidity is by far the most important input for the Random Forest regressor at 41.08 percent of total importance. Pressure follows at 12.03 percent and cloud cover at 11.30 percent. Sunshine hours, dew point, recent rainfall and temperature each contribute a smaller share, and the month number adds almost nothing once the seasonal calendar terms are present. This ranking matches the exploratory correlations, which is a good sanity check.

## How to run

You need Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python train.py
```

Training regenerates the seeded data, prints the exploratory summary and all metrics, saves the models to `models/rainfall-models.joblib`, writes `results.json`, saves the data table to `data/synthetic-weather.csv` and redraws every chart in the assets folder.

### Predict one day

```bash
python predict.py --date 2025-08-15 --temperature 29 --humidity 88 --pressure 1004 --wind-speed 18 --cloud-cover 90 --dew-point 26.5 --sunshine-hours 1.5 --rain-yesterday 6.2 --rain-past-3-days 4.1 --rain-past-7-days 2.3
```

Example output from that humid, cloudy, low pressure day:

```text
Date: 2025-08-15
Predicted rainfall: 14.17 mm
Rain probability: 83.5% (rain expected)
```

A dry day gives the opposite answer. With 25 percent humidity, 5 percent cloud cover and pressure of 1022 hPa on 15 January 2025, the tool predicts 0.01 mm with a rain probability of about 1.9 percent. Add the `--json` flag for machine readable output.

### Run the tests

```bash
python -m pytest -q
```

The tests cover reproducibility of the seeded generator, sane value ranges, the no leakage property of the lag features, the chronological split, model comparison against the baseline, confusion matrix totals, feature importance, metric helpers, single day prediction behaviour and the command line tool end to end.

## Project layout

```text
rainfall-prediction/
  train.py            Trains and evaluates everything, writes results and charts
  predict.py          Command line tool for one day predictions
  requirements.txt    Python dependencies
  results.json        Metrics from the latest training run
  src/
    data.py           Synthetic data generation, features, split and exploration
    model.py          Model definitions, metrics and prediction helpers
    visualize.py      Chart generation
  data/
    synthetic-weather.csv   The generated daily weather table
  models/
    rainfall-models.joblib  Trained model bundle used by predict.py
  assets/             Charts used in this README
  tests/              Pytest test suite
```

## Limitations and next steps

- The data is synthetic, so the metrics describe how well the models learn this generator, not how well anyone can forecast real rain. Swapping in a real station dataset is the natural next step, and the pipeline already separates data loading from modelling to make that easy.
- Same day humidity, cloud cover and pressure are used as inputs, so the tool answers a nowcasting style question. A true forecast would need those inputs from a weather forecast or from previous days only.
- Heavy rain days are rare and hard to pin down, which caps the regression score. A two stage approach, first rain or no rain and then amount on rainy days, or quantile regression for uncertainty ranges, would be sensible improvements.
- The classification threshold is the default 0.5. Lowering it would catch more rain days at the cost of more false alarms, which may suit flood aware use cases.

## License

MIT. See the LICENSE file.

## Portfolio

Project page: [Rainfall Prediction by Abdalmahmoud Adil Alnoor Suliman](https://abdalmahmoud-adil.pages.dev/en/projects/rainfall-prediction/) · [Arabic project page](https://abdalmahmoud-adil.pages.dev/ar/projects/rainfall-prediction/) · [Portfolio](https://abdalmahmoud-adil.pages.dev/en/)
