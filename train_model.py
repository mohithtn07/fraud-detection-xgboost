import pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, classification_report
from imblearn.over_sampling import SMOTE
import joblib

print("Loading dataset...")

# ---------------- LOAD DATASET ----------------
data = pd.read_csv("data.csv")

print("Columns found:", data.columns)

# ---------------- FIX LOCATION COLUMN ----------------
# If your CSV has 'location' instead of 'location_code'
if "location" in data.columns and "location_code" not in data.columns:
    print("Encoding location column...")
    data["location_code"] = data["location"].astype("category").cat.codes

# ---------------- CHECK REQUIRED COLUMNS ----------------
required_cols = ["amount", "location_code", "txn_frequency", "label"]

for col in required_cols:
    if col not in data.columns:
        raise ValueError(f"Missing column in CSV: {col}")

# ---------------- FEATURES ----------------
X = data[["amount", "location_code", "txn_frequency"]]
y = data["label"]

print("Splitting data...")

# ---------------- TRAIN-TEST SPLIT ----------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

print("Applying SMOTE...")

# ---------------- HANDLE IMBALANCE SAFELY ----------------
try:
    smote = SMOTE(random_state=42, k_neighbors=3)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
except:
    print("SMOTE failed, using original training data.")
    X_train_res, y_train_res = X_train, y_train

print("Training model...")

# ---------------- MODEL ----------------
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

print("Evaluating model...")

# ---------------- EVALUATION ----------------
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print("Model Accuracy:", accuracy)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("Running Cross Validation...")

cv_scores = cross_val_score(model, X, y, cv=5)
print("CV Accuracy:", cv_scores)
print("Average CV Accuracy:", cv_scores.mean())

# ---------------- SAVE MODEL ----------------
joblib.dump(model, "fraud_model.pkl")
print("Model saved successfully as fraud_model.pkl")
