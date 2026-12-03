import pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    recall_score, precision_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
from imblearn.over_sampling import SMOTE
import warnings
warnings.filterwarnings("ignore")

# Load data
data = pd.read_csv("fraud_transactions_1000_rows.csv")

if "location" in data.columns and "location_code" not in data.columns:
    data["location_code"] = data["location"].astype("category").cat.codes

X = data[["amount", "location_code", "txn_frequency"]]
y = data["label"]

# Split FIRST, then SMOTE only on train
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

print(f"Train size : {len(X_train)}  |  Test size : {len(X_test)}")
print(f"Train class distribution before SMOTE:\n{y_train.value_counts().to_string()}\n")

try:
    smote = SMOTE(random_state=42, k_neighbors=3)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
    print(f"Train class distribution after SMOTE:\n{pd.Series(y_train_res).value_counts().to_string()}\n")
except Exception as e:
    print(f"SMOTE skipped ({e}); using original training data.")
    X_train_res, y_train_res = X_train, y_train

# Train
model = XGBClassifier(
    n_estimators=200,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0.5,
    reg_lambda=1.0,
    eval_metric="logloss",
    random_state=42,
    use_label_encoder=False
)
model.fit(X_train_res, y_train_res)

# Evaluate
y_pred  = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

recall    = recall_score(y_test, y_pred, zero_division=0)
precision = precision_score(y_test, y_pred, zero_division=0)
f1        = f1_score(y_test, y_pred, zero_division=0)

try:
    roc_auc = roc_auc_score(y_test, y_proba)
except ValueError:
    roc_auc = float("nan")

cm = confusion_matrix(y_test, y_pred)
TN, FP, FN, TP = cm.ravel()

print("=" * 45)
print("           EVALUATION RESULTS")
print("=" * 45)
print(f"  Recall    : {recall:.4f}")
print(f"  Precision : {precision:.4f}")
print(f"  F1-score  : {f1:.4f}")
print(f"  ROC-AUC   : {roc_auc:.4f}")
print("-" * 45)
print("  Confusion Matrix")
print(f"    TP (True Positives)  : {TP}")
print(f"    FP (False Positives) : {FP}")
print(f"    FN (False Negatives) : {FN}")
print(f"    TN (True Negatives)  : {TN}")
print("=" * 45)
print("\nFull Classification Report:")
print(classification_report(y_test, y_pred, zero_division=0))
