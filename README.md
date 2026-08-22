# 💰 Census Income Machine Learning Classification

> **Developer:** Ariel Martinez (AI & Data Science Student @ UADE)  
> **Stack:** Python 3.11, LightGBM, XGBoost, Scikit-learn, Gradio, Docker

---

## 📌 Problem Formulation & Technical Approach

Predicting individual income level (`<=50K` vs `>50K`) from demographic and census data (32,561 records from the UCI Adult Dataset) is a classic tabular Machine Learning benchmark with direct applications in financial credit scoring, market segmentation, and public risk modeling.

### Key Technical Challenges Solved
1. **Class Imbalance (3:1)**: High-income individuals (`>50K`) represent only ~24% of the training dataset. Standard models heavily bias towards predicting `<=50K`.
2. **Data Leakage Protection**: Rather than applying SMOTE on the raw dataset prior to split (a common flaw in early iterations), **SMOTE was integrated inside `imblearn` Pipelines**, ensuring oversampling occurs strictly within training folds.
3. **Encoding & Imputation**: Missing values (`?`) were cleaned and missing categories imputed cleanly. Categorical variables are One-Hot Encoded with `handle_unknown='ignore'` for safe inference.

---

## 📊 Exploratory Data Analysis

### Target Class Distribution
![Target Distribution](outputs/figures/target_distribution.png)

---

## 📈 Benchmark Metrics & Feature Importances

Models were evaluated on a 20% stratified test set using Accuracy, Recall, Precision, F1-Score for the minority class (`>50K`), F1-Macro, and ROC-AUC.

| Model | Accuracy | F1 (>50K) | Recall (>50K) | Precision (>50K) | F1 (macro) | ROC-AUC |
|-------|----------|-----------|---------------|------------------|------------|---------|
| **LightGBM** | **0.8606** | **0.7322** | **0.7915** | **0.6811** | **0.8190** | **0.9261** |
| **XGBoost** | **0.8446** | **0.7184** | **0.8233** | **0.6372** | **0.8056** | **0.9234** |
| **Random Forest** | **0.8188** | **0.6943** | **0.8546** | **0.5846** | **0.7828** | **0.9143** |

### Overlay ROC-AUC Curves
![ROC AUC Curves](outputs/figures/roc_auc_curves.png)

### Confusion Matrices
![Confusion Matrices](outputs/figures/confusion_matrices.png)

### Top Feature Importances (LightGBM)
The most influential demographic features driving high-income classification:
![Feature Importance](outputs/figures/feature_importance.png)

---

## 🛠 Project Structure

```
census-income-prediction/
├── src/
│   ├── config.py               # Centralized hyperparameters & paths
│   ├── data/
│   │   └── loader.py           # Dataset caching & clean data splitting
│   ├── features/
│   │   └── preprocessor.py     # ColumnTransformer (StandardScaler + OneHot)
│   ├── models/
│   │   └── trainer.py          # imblearn pipelines + SMOTE + LightGBM benchmark
│   └── visualization/
│       └── plots.py            # ROC curves, confusion matrices & importances
├── app/
│   └── app.py                  # Gradio interactive Web UI
├── outputs/
│   ├── figures/                # Visual plots displayed in README
│   └── models/                 # Saved best pipeline (.joblib)
├── train.py                    # Training CLI script
├── predict.py                  # Single-profile prediction CLI tool
├── requirements.txt            # Pinned dependencies
├── Dockerfile                  # Container environment
└── README.md
```

---

## 🚀 How to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train models and generate plots
python train.py

# 3. Run single profile prediction
python predict.py --age 45 --education-num 13 --hours-per-week 50 --capital-gain 7298

# 4. Launch interactive Gradio Web UI
python app/app.py
```

---

## 👤 Author

**Ariel Martinez**  
Data Science & AI Student @ UADE  
[LinkedIn](https://www.linkedin.com/) · [GitHub](https://github.com/ArielMartinez3)
