import pandas as pd

from src.data import (
    FEATURE_COLUMNS,
    chronological_split,
    eda_summary,
    generate_synthetic_weather,
)


def test_generation_is_reproducible_with_same_seed():
    first = generate_synthetic_weather(seed=42)
    second = generate_synthetic_weather(seed=42)
    pd.testing.assert_frame_equal(first, second)


def test_generation_changes_with_different_seed():
    first = generate_synthetic_weather(seed=42)
    other = generate_synthetic_weather(seed=7)
    assert not first["rainfall_mm"].equals(other["rainfall_mm"])


def test_no_missing_values_and_sane_ranges():
    frame = generate_synthetic_weather()
    assert frame.isna().sum().sum() == 0
    assert (frame["rainfall_mm"] >= 0).all()
    assert frame["humidity_pct"].between(0, 100).all()
    assert frame["cloud_cover_pct"].between(0, 100).all()
    assert set(frame["rain_day"].unique()) <= {0, 1}


def test_lag_features_do_not_leak_current_day():
    frame = generate_synthetic_weather()
    # Yesterday's rainfall in row i must equal the actual rainfall of row i-1.
    assert (frame["rainfall_lag_1d"].iloc[1:].to_numpy()
            == frame["rainfall_mm"].iloc[:-1].to_numpy()).all()
    assert "rainfall_mm" not in FEATURE_COLUMNS
    assert "rain_day" not in FEATURE_COLUMNS


def test_chronological_split_has_no_time_overlap():
    frame = generate_synthetic_weather()
    train, test = chronological_split(frame, test_fraction=0.2)
    assert train["date"].max() < test["date"].min()
    assert len(train) + len(test) == len(frame)
    assert abs(len(test) / len(frame) - 0.2) < 0.01


def test_eda_summary_shape():
    frame = generate_synthetic_weather()
    summary = eda_summary(frame)
    assert summary["rows"] == len(frame)
    assert summary["missing_values"] == 0
    assert 0 < summary["rain_day_share_pct"] < 100
    assert summary["max_rainfall_mm"] > summary["mean_rainfall_mm"]
    assert "humidity_pct" in summary["correlation_with_rainfall"]
