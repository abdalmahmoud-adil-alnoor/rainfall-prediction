"""Chart generation. Every chart is saved as a PNG under assets."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BLUE = "#2563eb"
TEAL = "#0f766e"
AMBER = "#d97706"
GREY = "#64748b"

DISPLAY_NAMES = {
    "temperature_c": "Temperature",
    "humidity_pct": "Humidity",
    "pressure_hpa": "Pressure",
    "wind_speed_kmh": "Wind speed",
    "cloud_cover_pct": "Cloud cover",
    "dew_point_c": "Dew point",
    "sunshine_hours": "Sunshine hours",
    "rainfall_lag_1d": "Rainfall yesterday",
    "rainfall_lag_3d_mean": "Rainfall past 3 days",
    "rainfall_lag_7d_mean": "Rainfall past 7 days",
    "day_of_year_sin": "Season (sine)",
    "day_of_year_cos": "Season (cosine)",
    "month": "Month",
}


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def plot_rainfall_time_series(frame: pd.DataFrame, path: str | Path) -> Path:
    monthly = frame.set_index("date")["rainfall_mm"].resample("ME").sum()
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.bar(monthly.index, monthly.values, width=24, color=BLUE, alpha=0.85)
    ax.plot(
        monthly.index,
        monthly.rolling(6, center=True).mean(),
        color=AMBER,
        linewidth=2,
        label="6 month rolling mean",
    )
    ax.set_title("Synthetic monthly rainfall total")
    ax.set_xlabel("Date")
    ax.set_ylabel("Rainfall per month (mm)")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25)
    return _save(fig, Path(path))


def plot_actual_vs_predicted(y_true, y_pred, model_name: str, path: str | Path) -> Path:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    limit = max(y_true.max(), y_pred.max()) * 1.05
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    ax.scatter(y_true, y_pred, s=18, color=BLUE, alpha=0.55, edgecolors="none")
    ax.plot([0, limit], [0, limit], color=AMBER, linewidth=2, label="Perfect prediction")
    ax.set_xlim(0, limit)
    ax.set_ylim(0, limit)
    ax.set_title(f"Actual vs predicted rainfall ({model_name}, test period)")
    ax.set_xlabel("Actual rainfall (mm)")
    ax.set_ylabel("Predicted rainfall (mm)")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    return _save(fig, Path(path))


def plot_feature_importance(importance: pd.Series, path: str | Path) -> Path:
    labels = [DISPLAY_NAMES.get(name, name) for name in importance.index]
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    ax.barh(labels[::-1], importance.values[::-1], color=TEAL, alpha=0.9)
    ax.set_title("Feature importance (Random Forest regressor)")
    ax.set_xlabel("Importance share")
    ax.grid(axis="x", alpha=0.25)
    return _save(fig, Path(path))


def plot_confusion_matrix(matrix, model_name: str, path: str | Path) -> Path:
    matrix = np.asarray(matrix)
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    image = ax.imshow(matrix, cmap="Blues")
    labels = ["No rain", "Rain"]
    ax.set_xticks([0, 1], labels=[f"Predicted\n{label}" for label in labels])
    ax.set_yticks([0, 1], labels=[f"Actual\n{label}" for label in labels])
    threshold = matrix.max() / 2 if matrix.max() else 0
    for i in range(2):
        for j in range(2):
            ax.text(
                j,
                i,
                str(matrix[i, j]),
                ha="center",
                va="center",
                fontsize=15,
                color="white" if matrix[i, j] > threshold else "#0f172a",
            )
    ax.set_title(f"Rain day confusion matrix ({model_name}, test period)")
    fig.colorbar(image, ax=ax, shrink=0.85)
    return _save(fig, Path(path))


def plot_monthly_seasonality(frame: pd.DataFrame, path: str | Path) -> Path:
    monthly = frame.groupby(frame["date"].dt.month)["rainfall_mm"].mean()
    rain_share = frame.groupby(frame["date"].dt.month)["rain_day"].mean() * 100
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.bar(monthly.index, monthly.values, color=BLUE, alpha=0.8, label="Mean daily rainfall")
    ax.set_xlabel("Month")
    ax.set_ylabel("Mean rainfall (mm per day)", color=BLUE)
    ax.set_xticks(range(1, 13))
    twin = ax.twinx()
    twin.plot(rain_share.index, rain_share.values, color=AMBER, marker="o", linewidth=2)
    twin.set_ylabel("Rain days (% of days)", color=AMBER)
    ax.set_title("Seasonality in the synthetic data")
    ax.grid(axis="y", alpha=0.25)
    return _save(fig, Path(path))
