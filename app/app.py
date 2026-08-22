#!/usr/bin/env python3
"""Gradio interactive web demo for Census Income ML Prediction.

Usage::

    python app/app.py
"""

import logging
import sys
from pathlib import Path

# Ensure project root is on sys.path
_project_root = Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

import gradio as gr
import pandas as pd

from src.config import LOG_DATE_FORMAT, LOG_FORMAT, TARGET_MAP_INV
from src.models.trainer import load_saved_model

logger = logging.getLogger("census_income.app")


def classify_demographic(
    age: int,
    workclass: str,
    education: str,
    education_num: int,
    marital_status: str,
    occupation: str,
    relationship: str,
    race: str,
    sex: str,
    capital_gain: int,
    capital_loss: int,
    hours_per_week: int,
    native_country: str,
) -> tuple[dict[str, float], str]:
    """Predict income level and probability distribution for web user input."""
    try:
        pipeline = load_saved_model()

        input_data = {
            "age": age,
            "workclass": workclass,
            "education": education,
            "education_num": education_num,
            "marital_status": marital_status,
            "occupation": occupation,
            "relationship": relationship,
            "race": race,
            "sex": sex,
            "capital_gain": capital_gain,
            "capital_loss": capital_loss,
            "hours_per_week": hours_per_week,
            "native_country": native_country,
        }

        df_input = pd.DataFrame([input_data])
        pred_code = int(pipeline.predict(df_input)[0])
        pred_label = TARGET_MAP_INV[pred_code]

        probs_dict: dict[str, float] = {}
        if hasattr(pipeline, "predict_proba"):
            probs = pipeline.predict_proba(df_input)[0]
            for idx, prob in enumerate(probs):
                probs_dict[TARGET_MAP_INV[idx]] = float(prob)
        else:
            probs_dict[pred_label] = 1.0

        status = f"### 💰 Predicted Income Level: **{pred_label}**\n"
        if pred_label == ">50K":
            status += "🎉 High Income Individual (> $50,000 / year)"
        else:
            status += "💼 Regular Income Individual (<= $50,000 / year)"

        return probs_dict, status

    except Exception as e:
        logger.error("Prediction error: %s", e)
        return {}, f"❌ Error: {str(e)}"


def build_app() -> gr.Blocks:
    """Construct Gradio UI Blocks."""
    with gr.Blocks(title="💰 Census Income ML Predictor", theme=gr.themes.Soft()) as app:
        gr.Markdown(
            """
            # 💰 Census Income ML Classification Predictor
            **Predict whether an individual earns more than $50,000 / year**
            using LightGBM, XGBoost, and Scikit-Learn pipelines trained on UCI Census data.
            """
        )

        with gr.Row():
            with gr.Column(scale=2):
                with gr.Row():
                    age_input = gr.Slider(17, 90, value=38, step=1, label="Age")
                    hours_input = gr.Slider(1, 99, value=40, step=1, label="Hours / Week")
                    edu_num_input = gr.Slider(1, 16, value=13, step=1, label="Education Years")

                with gr.Row():
                    workclass_input = gr.Dropdown(
                        ["Private", "Self-emp-not-inc", "Self-emp-inc", "Federal-gov", "Local-gov", "State-gov", "Without-pay", "Unspecified"],
                        value="Private",
                        label="Workclass",
                    )
                    education_input = gr.Dropdown(
                        ["Bachelors", "Some-college", "11th", "HS-grad", "Prof-school", "Assoc-acdm", "Assoc-voc", "9th", "7th-8th", "12th", "Masters", "1st-4th", "10th", "Doctorate", "5th-6th", "Preschool"],
                        value="Bachelors",
                        label="Education Degree",
                    )
                    marital_input = gr.Dropdown(
                        ["Married-civ-spouse", "Divorced", "Never-married", "Separated", "Widowed", "Married-spouse-absent", "Married-AF-spouse"],
                        value="Married-civ-spouse",
                        label="Marital Status",
                    )

                with gr.Row():
                    occupation_input = gr.Dropdown(
                        ["Tech-support", "Craft-repair", "Other-service", "Sales", "Exec-managerial", "Prof-specialty", "Handlers-cleaners", "Machine-op-inspct", "Adm-clerical", "Farming-fishing", "Transport-moving", "Priv-house-serv", "Protective-serv", "Armed-Forces", "Unspecified"],
                        value="Exec-managerial",
                        label="Occupation",
                    )
                    relationship_input = gr.Dropdown(
                        ["Wife", "Own-child", "Husband", "Not-in-family", "Other-relative", "Unmarried"],
                        value="Husband",
                        label="Relationship",
                    )

                with gr.Row():
                    sex_input = gr.Radio(["Male", "Female"], value="Male", label="Sex")
                    race_input = gr.Dropdown(
                        ["White", "Asian-Pac-Islander", "Amer-Indian-Eskimo", "Other", "Black"],
                        value="White",
                        label="Race",
                    )

                with gr.Row():
                    cap_gain_input = gr.Number(value=0, label="Capital Gains ($)")
                    cap_loss_input = gr.Number(value=0, label="Capital Loss ($)")
                    country_input = gr.Dropdown(
                        ["United-States", "Mexico", "Philippines", "Germany", "Canada", "Puerto-Rico", "El-Salvador", "India", "Cuba", "England", "Jamaica", "South", "China", "Italy", "Dominican-Republic", "Vietnam", "Guatemala", "Japan", "Poland", "Columbia", "Taiwan", "Haiti", "Iran", "Portugal", "Nicaragua", "Peru", "Greece", "Ecuador", "France", "Unspecified"],
                        value="United-States",
                        label="Native Country",
                    )

                predict_btn = gr.Button("🚀 Predict Income Level", variant="primary", size="lg")

            with gr.Column(scale=1):
                label_output = gr.Label(label="Prediction Probabilities", num_top_classes=2)
                status_output = gr.Markdown()

        predict_btn.click(
            fn=classify_demographic,
            inputs=[
                age_input,
                workclass_input,
                education_input,
                edu_num_input,
                marital_input,
                occupation_input,
                relationship_input,
                race_input,
                sex_input,
                cap_gain_input,
                cap_loss_input,
                hours_input,
                country_input,
            ],
            outputs=[label_output, status_output],
        )

        gr.Markdown(
            """
            ---
            *Built with LightGBM, XGBoost, Scikit-Learn, and Gradio.*
            *Dataset: UCI Adult Census Income (32,561 records).*
            """
        )

    return app


def main() -> None:
    """Launch Gradio App."""
    logging.basicConfig(
        level=logging.INFO,
        format=LOG_FORMAT,
        datefmt=LOG_DATE_FORMAT,
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    logger.info("Starting Gradio app...")
    app = build_app()
    app.launch(share=False)


if __name__ == "__main__":
    main()
