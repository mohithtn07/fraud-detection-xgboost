# Fraud Detection — XGBoost + SMOTE + SHAP + MLflow

A fraud-detection prototype using XGBoost trained on a synthetic 1,000-row dataset,
deployed with a Flask web app. Includes SHAP explainability and MLflow experiment tracking.

---

## Project structure

```
.
├── app.py                        Flask web application
├── experiment.py                 Model training, SHAP, MLflow tracking, comparison
├── eval_metrics.py               Quick standalone metrics script
├── train_model.py                Original training script (saves fraud_model.pkl)
├── fraud_transactions_1000_rows.csv  Dataset
├── fraud_model.pkl               Trained XGBoost model (used by Flask app)
├── artifacts/                    SHAP plots + confusion matrix images
│   ├── shap_summary.png
│   ├── shap_bar.png
│   ├── shap_waterfall_fraud.png
│   ├── shap_waterfall_not_fraud.png
│   ├── confusion_matrix_XGBoost.png
│   ├── confusion_matrix_RandomForest.png
│   └── confusion_matrix_GradientBoosting.png
├── mlruns/                       MLflow tracking data (auto-created)
├── RESULTS.md                    Model comparison table + notes
└── requirements.txt
```

---

## Setup

```bash
# Create and activate virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux

# Install dependencies
pip install -r requirements.txt
pip install shap mlflow imbalanced-learn
```

---

## Run the experiment (SHAP + MLflow + model comparison)

```bash
python experiment.py
```

This will:
1. Load `fraud_transactions_1000_rows.csv`
2. Split 75/25 (stratified), then apply SMOTE to the training half only
3. Train XGBoost, Random Forest, and Gradient Boosting
4. Save 7 artifact images to `artifacts/`
5. Log all parameters, metrics, confusion matrix counts, and artifacts to MLflow
6. Write `RESULTS.md` with the comparison table
7. Overwrite `fraud_model.pkl` with the latest XGBoost model

---

## Open the MLflow UI

```bash
# From the project root (with venv active)
mlflow ui
```

Then open **http://127.0.0.1:5000** in your browser.

You will see the `fraud_detection` experiment with one run per model. Each run shows:
- Parameters: model name, SMOTE flag, split ratio, hyperparameters
- Metrics: Recall, Precision, F1, ROC-AUC, TP, FP, FN, TN
- Artifacts: confusion matrix PNG, SHAP plots (XGBoost run only), logged model

---

## Run the Flask app

```bash
python app.py
```

Open **http://127.0.0.1:5000** — sign up, log in, then submit a transaction or upload a CSV.
The app loads `fraud_model.pkl` (the XGBoost model) for predictions.

---

## Run the quick metrics script

```bash
python eval_metrics.py
```

Prints recall, precision, F1, ROC-AUC, and confusion matrix for the XGBoost model only.

---

## Results summary

See [RESULTS.md](RESULTS.md) for the full comparison table and notes on the perfect scores.

> **Short version:** all three models hit 1.0 on every metric because the synthetic
> dataset has a deterministic label boundary. The pipeline is correct; the data is trivial.

---

## SHAP feature importance (XGBoost, mean |SHAP|)

| Feature | Mean \|SHAP\| |
|---|---|
| amount | 3.78 |
| txn_frequency | 3.74 |
| location_code | 0.07 |

`amount` and `txn_frequency` drive almost all predictions; `location` contributes very little.
