# Experiment Results

**Dataset:** `fraud_transactions_1000_rows.csv` — 1,000 rows, 3 features (`amount`, `location`, `txn_frequency`), binary label.

**Setup:** 75/25 stratified train/test split → SMOTE on training data only (balanced 198 → 552 fraud samples) → model trained → evaluated on untouched test set.

## Model Comparison

| Model | Recall | Precision | F1 | ROC-AUC | TP | FP | FN | TN |
|---|---|---|---|---|---|---|---|---|
| XGBoost | 1.0 | 1.0 | 1.0 | 1.0 | 66 | 0 | 0 | 184 |
| RandomForest | 1.0 | 1.0 | 1.0 | 1.0 | 66 | 0 | 0 | 184 |
| GradientBoosting | 1.0 | 1.0 | 1.0 | 1.0 | 66 | 0 | 0 | 184 |

## ⚠️ Note on Perfect Scores

All three models score 1.0 across every metric. This is **not an error in the pipeline** — the split is clean, SMOTE is applied only to training data, and no test information leaks into training.

The scores reflect the dataset, not the models. `fraud_transactions_1000_rows.csv` is **synthetic and deterministically labelled**: the `label` column is derived directly from a threshold on `amount` (and/or `txn_frequency`), creating a linearly separable boundary that any tree-based model memorises perfectly on 250 test samples.

These numbers are suitable for a **course demo or prototype** but should not be cited as real-world performance. For meaningful evaluation, replace the dataset with real transaction data that has genuine noise and label uncertainty.

## SHAP Explainability (XGBoost)

SHAP artifacts are saved to `artifacts/`:

| File | Description |
|---|---|
| `shap_summary.png` | Beeswarm plot — feature impact distribution across all test samples |
| `shap_bar.png` | Bar plot of mean \|SHAP\| values — global feature importance |
| `shap_waterfall_fraud.png` | Waterfall plot for one fraud prediction |
| `shap_waterfall_not_fraud.png` | Waterfall plot for one non-fraud prediction |

## MLflow

Each model run is tracked under the `fraud_detection` experiment in `mlruns/`.
Parameters, all five metrics, confusion matrix counts, and all SHAP/CM plots are logged per run.

Open the MLflow UI:
```
mlflow ui
# then open http://127.0.0.1:5000 in your browser
```
