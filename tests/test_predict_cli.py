import json

import joblib
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from predict import main as predict_main
from src.data import FEATURE_COLUMNS, chronological_split, generate_synthetic_weather


def test_cli_predicts_from_saved_bundle(tmp_path, capsys):
    # Small forests keep this plumbing test fast. Model quality is covered
    # by the full training tests in the model test module.
    frame = generate_synthetic_weather()
    train, _ = chronological_split(frame)
    regressor = RandomForestRegressor(n_estimators=10, random_state=42)
    regressor.fit(train[FEATURE_COLUMNS], train["rainfall_mm"])
    classifier = RandomForestClassifier(n_estimators=10, random_state=42)
    classifier.fit(train[FEATURE_COLUMNS], train["rain_day"])
    bundle = {
        "regressors": {"Random Forest": regressor},
        "classifiers": {"Random Forest": classifier},
        "best_regressor": "Random Forest",
        "best_classifier": "Random Forest",
        "feature_columns": FEATURE_COLUMNS,
    }
    model_path = tmp_path / "models.joblib"
    joblib.dump(bundle, model_path)

    result = predict_main(
        [
            "--date", "2025-08-15",
            "--temperature", "29",
            "--humidity", "88",
            "--pressure", "1004",
            "--wind-speed", "18",
            "--cloud-cover", "90",
            "--dew-point", "26.5",
            "--sunshine-hours", "1.5",
            "--rain-yesterday", "6.2",
            "--model", str(model_path),
            "--json",
        ]
    )
    printed = json.loads(capsys.readouterr().out)
    assert printed["date"] == "2025-08-15"
    assert printed["predicted_rainfall_mm"] == result["predicted_rainfall_mm"]
    assert 0.0 <= printed["rain_probability"] <= 1.0
