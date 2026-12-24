import numpy as np
import pytest

from src.data import FEATURE_COLUMNS, chronological_split, generate_synthetic_weather
from src.model import (
    classification_metrics,
    feature_importance,
    make_feature_row,
    predict_one,
    regression_metrics,
    train_and_evaluate,
)


@pytest.fixture(scope="module")
def outcome():
    frame = generate_synthetic_weather()
    train, test = chronological_split(frame)
    return train, test, train_and_evaluate(train, test)


def test_two_regressors_and_two_classifiers_compared(outcome):
    _, _, result = outcome
    assert set(result["regression_results"]) == {"Random Forest", "Gradient Boosting"}
    assert set(result["classification_results"]) == {"Random Forest", "Gradient Boosting"}


def test_models_beat_the_mean_baseline(outcome):
    _, _, result = outcome
    baseline_rmse = result["baseline_mean"]["rmse_mm"]
    for scores in result["regression_results"].values():
        assert scores["rmse_mm"] < baseline_rmse
        assert scores["r2"] > 0.2
    for scores in result["classification_results"].values():
        assert 0.5 < scores["accuracy"] <= 1.0
        assert 0.5 < scores["f1"] <= 1.0
        assert scores["roc_auc"] > 0.7


def test_confusion_matrix_covers_every_test_day(outcome):
    _, test, result = outcome
    for scores in result["classification_results"].values():
        assert sum(sum(row) for row in scores["confusion_matrix"]) == len(test)


def test_feature_importance_sums_to_one(outcome):
    _, _, result = outcome
    importance = feature_importance(result["regressors"]["Random Forest"])
    assert list(importance.index) == sorted(
        FEATURE_COLUMNS, key=lambda name: -importance[name]
    ) or set(importance.index) == set(FEATURE_COLUMNS)
    assert importance.sum() == pytest.approx(1.0, abs=1e-6)
    assert (importance >= 0).all()


def test_metric_helpers_on_perfect_predictions():
    y = np.array([0.0, 2.0, 5.0, 10.0])
    scores = regression_metrics(y, y)
    assert scores == {"mae_mm": 0.0, "rmse_mm": 0.0, "r2": 1.0}
    labels = np.array([0, 0, 1, 1])
    clf = classification_metrics(labels, labels, np.array([0.1, 0.2, 0.8, 0.9]))
    assert clf["accuracy"] == 1.0
    assert clf["f1"] == 1.0


def test_predict_one_returns_sane_values(outcome):
    _, _, result = outcome
    bundle = {
        "regressors": result["regressors"],
        "classifiers": result["classifiers"],
        "best_regressor": result["best_regressor"],
        "best_classifier": result["best_classifier"],
    }
    wet = make_feature_row(
        date="2025-08-15", temperature_c=29, humidity_pct=92, pressure_hpa=1002,
        wind_speed_kmh=18, cloud_cover_pct=95, dew_point_c=27,
        sunshine_hours=1.0, rainfall_lag_1d=8.0,
        rainfall_lag_3d_mean=5.0, rainfall_lag_7d_mean=3.0,
    )
    dry = make_feature_row(
        date="2025-01-15", temperature_c=31, humidity_pct=25, pressure_hpa=1022,
        wind_speed_kmh=10, cloud_cover_pct=5, dew_point_c=9,
        sunshine_hours=11.0,
    )
    wet_result = predict_one(bundle, wet)
    dry_result = predict_one(bundle, dry)
    assert wet_result["predicted_rainfall_mm"] >= 0
    assert 0.0 <= wet_result["rain_probability"] <= 1.0
    # A humid, cloudy, low pressure day should look wetter than a dry one.
    assert wet_result["rain_probability"] > dry_result["rain_probability"]
    assert wet_result["predicted_rainfall_mm"] > dry_result["predicted_rainfall_mm"]
