"""Model training, evaluation and prediction helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)

from src.data import CLASS_COLUMN, FEATURE_COLUMNS, RAIN_THRESHOLD_MM, TARGET_COLUMN

SEED = 42


def build_regressors() -> dict:
    """Two regression models for rainfall amount in millimetres."""
    return {
        "Random Forest": RandomForestRegressor(
            n_estimators=200, min_samples_leaf=2, n_jobs=-1, random_state=SEED
        ),
        "Gradient Boosting": HistGradientBoostingRegressor(
            learning_rate=0.06, max_iter=300, max_leaf_nodes=31, random_state=SEED
        ),
    }


def build_classifiers() -> dict:
    """Two classification models for the rain or no rain question."""
    return {
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=SEED,
        ),
        "Gradient Boosting": HistGradientBoostingClassifier(
            learning_rate=0.06, max_iter=300, max_leaf_nodes=31, random_state=SEED
        ),
    }


def regression_metrics(y_true, y_pred) -> dict:
    y_pred = np.clip(np.asarray(y_pred, dtype=float), 0.0, None)
    return {
        "mae_mm": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "rmse_mm": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 4),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
    }


def classification_metrics(y_true, y_pred, y_proba) -> dict:
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_proba)), 4),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def train_and_evaluate(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Fit every model on train only and score it once on the test period."""
    x_train = train[FEATURE_COLUMNS]
    x_test = test[FEATURE_COLUMNS]

    regressors = {}
    regression_results = {}
    predictions = {}
    for name, model in build_regressors().items():
        model.fit(x_train, train[TARGET_COLUMN])
        pred = np.clip(model.predict(x_test), 0.0, None)
        regressors[name] = model
        predictions[name] = pred
        regression_results[name] = regression_metrics(test[TARGET_COLUMN], pred)

    classifiers = {}
    classification_results = {}
    probabilities = {}
    for name, model in build_classifiers().items():
        model.fit(x_train, train[CLASS_COLUMN])
        proba = model.predict_proba(x_test)[:, 1]
        pred = (proba >= 0.5).astype(int)
        classifiers[name] = model
        probabilities[name] = proba
        classification_results[name] = classification_metrics(
            test[CLASS_COLUMN], pred, proba
        )

    # A simple baseline: always predict the training mean rainfall.
    baseline_pred = np.full(len(test), train[TARGET_COLUMN].mean())
    baseline = regression_metrics(test[TARGET_COLUMN], baseline_pred)

    best_regressor = min(
        regression_results, key=lambda name: regression_results[name]["rmse_mm"]
    )
    best_classifier = max(
        classification_results, key=lambda name: classification_results[name]["f1"]
    )

    return {
        "regressors": regressors,
        "classifiers": classifiers,
        "regression_results": regression_results,
        "classification_results": classification_results,
        "baseline_mean": baseline,
        "best_regressor": best_regressor,
        "best_classifier": best_classifier,
        "test_predictions": predictions[best_regressor],
        "test_probabilities": probabilities[best_classifier],
    }


def feature_importance(model, feature_names=FEATURE_COLUMNS) -> pd.Series:
    """Impurity based importance for the random forest models."""
    if not hasattr(model, "feature_importances_"):
        raise TypeError("this model does not expose feature importances")
    return pd.Series(model.feature_importances_, index=list(feature_names)).sort_values(
        ascending=False
    )


def make_feature_row(
    date: str,
    temperature_c: float,
    humidity_pct: float,
    pressure_hpa: float,
    wind_speed_kmh: float,
    cloud_cover_pct: float,
    dew_point_c: float,
    sunshine_hours: float,
    rainfall_lag_1d: float = 0.0,
    rainfall_lag_3d_mean: float = 0.0,
    rainfall_lag_7d_mean: float = 0.0,
) -> pd.DataFrame:
    """Build one model ready row from plain weather readings."""
    stamp = pd.Timestamp(date)
    day_of_year = float(stamp.dayofyear)
    row = {
        "temperature_c": temperature_c,
        "humidity_pct": humidity_pct,
        "pressure_hpa": pressure_hpa,
        "wind_speed_kmh": wind_speed_kmh,
        "cloud_cover_pct": cloud_cover_pct,
        "dew_point_c": dew_point_c,
        "sunshine_hours": sunshine_hours,
        "rainfall_lag_1d": rainfall_lag_1d,
        "rainfall_lag_3d_mean": rainfall_lag_3d_mean,
        "rainfall_lag_7d_mean": rainfall_lag_7d_mean,
        "day_of_year_sin": float(np.sin(2 * np.pi * day_of_year / 365.25)),
        "day_of_year_cos": float(np.cos(2 * np.pi * day_of_year / 365.25)),
        "month": float(stamp.month),
    }
    return pd.DataFrame([row], columns=FEATURE_COLUMNS)


def predict_one(bundle: dict, features: pd.DataFrame) -> dict:
    """Predict rainfall amount and rain chance for one feature row."""
    regressor = bundle["regressors"][bundle["best_regressor"]]
    classifier = bundle["classifiers"][bundle["best_classifier"]]
    amount = float(np.clip(regressor.predict(features)[0], 0.0, None))
    probability = float(classifier.predict_proba(features)[0, 1])
    return {
        "predicted_rainfall_mm": round(amount, 2),
        "rain_probability": round(probability, 4),
        "rain_day_predicted": bool(probability >= 0.5),
        "rain_threshold_mm": RAIN_THRESHOLD_MM,
        "regressor": bundle["best_regressor"],
        "classifier": bundle["best_classifier"],
    }
