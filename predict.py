"""Predict rainfall for one day from plain weather readings.

Example:

    python predict.py --date 2025-08-15 --temperature 29 --humidity 88 \
        --pressure 1004 --wind-speed 18 --cloud-cover 90 --dew-point 26.5 \
        --sunshine-hours 1.5 --rain-yesterday 6.2

Add --json for machine readable output. The saved models come from
train.py, so run that first if models/rainfall-models.joblib is missing.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib

from src.model import make_feature_row, predict_one

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = ROOT / "models" / "rainfall-models.joblib"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Predict rainfall for one day")
    parser.add_argument("--date", required=True, help="Day to predict, YYYY-MM-DD")
    parser.add_argument("--temperature", type=float, required=True, help="Temperature in C")
    parser.add_argument("--humidity", type=float, required=True, help="Humidity in percent")
    parser.add_argument("--pressure", type=float, required=True, help="Pressure in hPa")
    parser.add_argument("--wind-speed", type=float, required=True, help="Wind speed in km/h")
    parser.add_argument("--cloud-cover", type=float, required=True, help="Cloud cover in percent")
    parser.add_argument("--dew-point", type=float, required=True, help="Dew point in C")
    parser.add_argument("--sunshine-hours", type=float, required=True, help="Sunshine hours")
    parser.add_argument("--rain-yesterday", type=float, default=0.0, help="Rainfall yesterday in mm")
    parser.add_argument("--rain-past-3-days", type=float, default=0.0, help="Mean rainfall over the past 3 days in mm")
    parser.add_argument("--rain-past-7-days", type=float, default=0.0, help="Mean rainfall over the past 7 days in mm")
    parser.add_argument("--model", default=str(DEFAULT_MODEL), help="Saved model bundle path")
    parser.add_argument("--json", action="store_true", help="Print JSON only")
    return parser.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)
    model_path = Path(args.model)
    if not model_path.exists():
        raise SystemExit(f"Model file not found: {model_path}. Run python train.py first.")
    bundle = joblib.load(model_path)
    features = make_feature_row(
        date=args.date,
        temperature_c=args.temperature,
        humidity_pct=args.humidity,
        pressure_hpa=args.pressure,
        wind_speed_kmh=args.wind_speed,
        cloud_cover_pct=args.cloud_cover,
        dew_point_c=args.dew_point,
        sunshine_hours=args.sunshine_hours,
        rainfall_lag_1d=args.rain_yesterday,
        rainfall_lag_3d_mean=args.rain_past_3_days,
        rainfall_lag_7d_mean=args.rain_past_7_days,
    )
    result = {"date": args.date, **predict_one(bundle, features)}
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        label = "rain expected" if result["rain_day_predicted"] else "no rain expected"
        print(f"Date: {result['date']}")
        print(f"Predicted rainfall: {result['predicted_rainfall_mm']} mm")
        print(f"Rain probability: {result['rain_probability']:.1%} ({label})")
        print(f"Models: {result['regressor']} for amount, {result['classifier']} for rain day")
        print("Note: trained on synthetic data, so this is a workflow demo, not a real forecast.")
    return result


if __name__ == "__main__":
    main()
