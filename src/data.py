"""Seeded synthetic daily weather data generation and loading.

The data in this project is synthetic. It is generated from a transparent,
seeded statistical process so the full machine learning workflow can be run
and checked anywhere. It does not describe a real place and must not be used
to forecast real weather.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
RAIN_THRESHOLD_MM = 1.0

# Model inputs. Same day weather drivers plus lagged rainfall and calendar
# terms. The target itself is never included as a feature.
FEATURE_COLUMNS = [
    "temperature_c",
    "humidity_pct",
    "pressure_hpa",
    "wind_speed_kmh",
    "cloud_cover_pct",
    "dew_point_c",
    "sunshine_hours",
    "rainfall_lag_1d",
    "rainfall_lag_3d_mean",
    "rainfall_lag_7d_mean",
    "day_of_year_sin",
    "day_of_year_cos",
    "month",
]

TARGET_COLUMN = "rainfall_mm"
CLASS_COLUMN = "rain_day"


def generate_synthetic_weather(
    start: str = "2019-01-01",
    end: str = "2024-12-31",
    seed: int = SEED,
) -> pd.DataFrame:
    """Generate a reproducible synthetic daily weather table.

    A seasonal cycle drives temperature and humidity. Cloud cover, pressure
    and humidity then drive the chance of rain and, on rainy days, a gamma
    distributed rainfall amount. A short lived wet spell effect makes rainy
    days cluster, which is why lagged rainfall carries some signal.
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start=start, end=end, freq="D")
    n = len(dates)
    day_of_year = dates.dayofyear.to_numpy(dtype=float)
    angle = 2 * np.pi * (day_of_year - 15) / 365.25

    # Slow moving weather regime, shared by several variables.
    regime = np.zeros(n)
    for i in range(1, n):
        regime[i] = 0.92 * regime[i - 1] + rng.normal(0, 0.39)

    temperature = 25.0 + 6.5 * np.sin(angle) - 1.6 * regime + rng.normal(0, 1.8, n)
    # Wet season peaks a little after the temperature peak.
    wet_season = np.sin(angle - 0.7)
    humidity = (
        62.0
        + 13.0 * wet_season
        + 9.0 * regime
        - 0.55 * (temperature - 25.0)
        + rng.normal(0, 7.0, n)
    )
    humidity = np.clip(humidity, 18.0, 99.0)

    pressure = 1013.0 - 5.5 * regime - 3.0 * wet_season + rng.normal(0, 3.2, n)
    cloud_cover = np.clip(
        38.0 + 0.55 * (humidity - 62.0) + 12.0 * regime + rng.normal(0, 13.0, n),
        0.0,
        100.0,
    )
    wind_speed = np.clip(13.0 + 2.5 * np.abs(regime) + rng.normal(0, 4.0, n), 1.0, 55.0)
    dew_point = temperature - (100.0 - humidity) / 5.0 + rng.normal(0, 0.8, n)
    sunshine = np.clip(11.5 * (1.0 - cloud_cover / 130.0) + rng.normal(0, 0.9, n), 0.0, 13.0)

    # Rain occurrence: logistic in humidity, cloud, low pressure and season.
    logit = (
        -1.55
        + 0.045 * (humidity - 62.0)
        + 0.028 * (cloud_cover - 45.0)
        - 0.11 * (pressure - 1013.0)
        + 0.55 * wet_season
        + 0.35 * regime
    )
    rain_probability = 1.0 / (1.0 + np.exp(-logit))
    is_rainy = rng.random(n) < rain_probability

    # Rain amount on rainy days: gamma with a mean that grows with the same
    # drivers, plus heavy noise so the task stays genuinely uncertain.
    mean_amount = np.exp(
        1.15
        + 0.018 * (humidity - 62.0)
        + 0.012 * (cloud_cover - 45.0)
        - 0.045 * (pressure - 1013.0)
        + 0.25 * wet_season
    )
    shape = 1.6
    amount = rng.gamma(shape=shape, scale=mean_amount / shape)
    # Occasional heavy events.
    heavy = rng.random(n) < 0.04
    amount = np.where(heavy, amount * rng.uniform(2.0, 3.5, n), amount)
    rainfall = np.where(is_rainy, np.round(amount, 2), 0.0)
    # A trace below 0.1 mm is recorded as dry.
    rainfall = np.where(rainfall < 0.1, 0.0, rainfall)

    frame = pd.DataFrame(
        {
            "date": dates,
            "temperature_c": np.round(temperature, 2),
            "humidity_pct": np.round(humidity, 2),
            "pressure_hpa": np.round(pressure, 2),
            "wind_speed_kmh": np.round(wind_speed, 2),
            "cloud_cover_pct": np.round(cloud_cover, 2),
            "dew_point_c": np.round(dew_point, 2),
            "sunshine_hours": np.round(sunshine, 2),
            TARGET_COLUMN: rainfall,
        }
    )
    return add_features(frame)


def add_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add lagged rainfall and calendar features without leakage.

    Every lag is shifted by at least one day, so a row never sees its own
    rainfall value or any future value through these features.
    """
    out = frame.copy()
    out["date"] = pd.to_datetime(out["date"])
    out = out.sort_values("date").reset_index(drop=True)
    shifted = out[TARGET_COLUMN].shift(1)
    out["rainfall_lag_1d"] = shifted
    out["rainfall_lag_3d_mean"] = shifted.rolling(3, min_periods=1).mean()
    out["rainfall_lag_7d_mean"] = shifted.rolling(7, min_periods=1).mean()
    day_of_year = out["date"].dt.dayofyear.astype(float)
    out["day_of_year_sin"] = np.sin(2 * np.pi * day_of_year / 365.25)
    out["day_of_year_cos"] = np.cos(2 * np.pi * day_of_year / 365.25)
    out["month"] = out["date"].dt.month.astype(float)
    out[CLASS_COLUMN] = (out[TARGET_COLUMN] >= RAIN_THRESHOLD_MM).astype(int)
    # The first row has no yesterday, so it cannot be used for training.
    out = out.dropna(subset=["rainfall_lag_1d"]).reset_index(drop=True)
    return out


def load_or_generate(path: str | Path, seed: int = SEED) -> pd.DataFrame:
    """Load the saved synthetic table, generating and saving it if absent."""
    path = Path(path)
    if path.exists():
        frame = pd.read_csv(path, parse_dates=["date"])
        return frame
    frame = generate_synthetic_weather(seed=seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return frame


def chronological_split(
    frame: pd.DataFrame, test_fraction: float = 0.2
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split by time: the earliest rows train, the latest rows test.

    Shuffling daily weather before splitting would let the model train on
    days that sit between test days, which leaks seasonal and regime
    information. A time ordered split is the honest check here.
    """
    if not 0.0 < test_fraction < 1.0:
        raise ValueError("test_fraction must be between 0 and 1")
    ordered = frame.sort_values("date").reset_index(drop=True)
    cut = int(round(len(ordered) * (1.0 - test_fraction)))
    if cut <= 0 or cut >= len(ordered):
        raise ValueError("split would leave an empty train or test set")
    return ordered.iloc[:cut].copy(), ordered.iloc[cut:].copy()


def eda_summary(frame: pd.DataFrame) -> dict:
    """Return a small exploratory summary as plain Python values."""
    numeric = frame.select_dtypes(include="number")
    correlations = numeric.corr(numeric_only=True)[TARGET_COLUMN].drop(
        labels=[TARGET_COLUMN, CLASS_COLUMN], errors="ignore"
    )
    monthly = frame.groupby(frame["date"].dt.month)[TARGET_COLUMN].mean()
    return {
        "rows": int(len(frame)),
        "start": str(frame["date"].min().date()),
        "end": str(frame["date"].max().date()),
        "missing_values": int(frame.isna().sum().sum()),
        "rain_day_share_pct": round(float(frame[CLASS_COLUMN].mean() * 100), 2),
        "mean_rainfall_mm": round(float(frame[TARGET_COLUMN].mean()), 3),
        "median_rainfall_mm": round(float(frame[TARGET_COLUMN].median()), 3),
        "max_rainfall_mm": round(float(frame[TARGET_COLUMN].max()), 2),
        "wettest_month_by_mean_mm": int(monthly.idxmax()),
        "driest_month_by_mean_mm": int(monthly.idxmin()),
        "correlation_with_rainfall": {
            str(name): round(float(value), 3)
            for name, value in correlations.sort_values(key=abs, ascending=False).items()
        },
    }
