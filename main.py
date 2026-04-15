import pandas as pd
import joblib
import numpy as np

# Load trained ML model
model = joblib.load("fraud_model.pkl")

# Load dataset
data = pd.read_csv("data.csv")

# Select required features (MUST match training)
X = data[["amount", "location_code", "tnx_frequency"]]

# Predict fraud probability
probs = model.predict_proba(X)[:, 1]

# Add results
data["fraud_probability"] = (probs * 100).round(2)
data["predicted_fraud"] = data["fraud_probability"].apply(
    lambda x: 1 if x > 50 else 0
)

print("Fraud Detection Result:")
print(data)
