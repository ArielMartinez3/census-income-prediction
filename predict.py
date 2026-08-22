#!/usr/bin/env python3
"""Run inference on demographic data to predict income (>50K vs <=50K).

Usage::

    python predict.py --age 45 --education-num 13 --hours-per-week 50 --capital-gain 7298
"""

import argparse
import logging
import sys

import pandas as pd

from src.config import LOG_DATE_FORMAT, LOG_FORMAT, TARGET_MAP_INV
from src.models.trainer import load_saved_model

logger = logging.getLogger("census_income")


def _setup_logging() -> None:
    """Configure root logger."""
    logging.basicConfig(
        level=logging.INFO,
        format=LOG_FORMAT,
        datefmt=LOG_DATE_FORMAT,
        handlers=[logging.StreamHandler(sys.stdout)],
    )


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Predict income level from demographic features.")
    parser.add_argument("--age", type=int, default=38)
    parser.add_argument("--workclass", type=str, default="Private")
    parser.add_argument("--education", type=str, default="Bachelors")
    parser.add_argument("--education-num", type=int, default=13)
    parser.add_argument("--marital-status", type=str, default="Married-civ-spouse")
    parser.add_argument("--occupation", type=str, default="Exec-managerial")
    parser.add_argument("--relationship", type=str, default="Husband")
    parser.add_argument("--race", type=str, default="White")
    parser.add_argument("--sex", type=str, default="Male")
    parser.add_argument("--capital-gain", type=int, default=0)
    parser.add_argument("--capital-loss", type=int, default=0)
    parser.add_argument("--hours-per-week", type=int, default=45)
    parser.add_argument("--native-country", type=str, default="United-States")
    return parser.parse_args()


def predict(input_dict: dict) -> dict:
    """Run inference using saved model pipeline.

    Args:
        input_dict: Dictionary of feature key-value pairs.

    Returns:
        Dictionary with prediction label, numeric code, and probabilities.
    """
    pipeline = load_saved_model()

    input_df = pd.DataFrame([input_dict])
    pred_code = int(pipeline.predict(input_df)[0])
    pred_label = TARGET_MAP_INV[pred_code]

    proba = None
    if hasattr(pipeline, "predict_proba"):
        probs = pipeline.predict_proba(input_df)[0]
        proba = float(probs[pred_code])

    return {
        "prediction_label": pred_label,
        "prediction_code": pred_code,
        "confidence": proba,
    }


def main() -> None:
    """CLI entry point."""
    _setup_logging()
    args = parse_args()

    input_dict = {
        "age": args.age,
        "workclass": args.workclass,
        "education": args.education,
        "education_num": args.education_num,
        "marital_status": args.marital_status,
        "occupation": args.occupation,
        "relationship": args.relationship,
        "race": args.race,
        "sex": args.sex,
        "capital_gain": args.capital_gain,
        "capital_loss": args.capital_loss,
        "hours_per_week": args.hours_per_week,
        "native_country": args.native_country,
    }

    res = predict(input_dict)

    tag = "[>50K HIGH INCOME]" if res["prediction_label"] == ">50K" else "[<=50K REGULAR]"
    print("\n" + "=" * 50)
    print(f"Demographic Profile:")
    print(f"  Age: {args.age} | Education: {args.education} (num={args.education_num})")
    print(f"  Occupation: {args.occupation} | Hours/Week: {args.hours_per_week}")
    print("-" * 50)
    print(f"{tag} Prediction: {res['prediction_label']}")
    if res["confidence"] is not None:
        print(f"   Probability Confidence: {res['confidence'] * 100:.2f}%")
    print("=" * 50 + "\n")


if __name__ == "__main__":
    main()
