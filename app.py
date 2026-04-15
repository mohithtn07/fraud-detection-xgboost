from flask import Flask, render_template, request, redirect, url_for, session, send_file
import pandas as pd
import os
import joblib
from datetime import datetime

app = Flask(__name__)
app.secret_key = "fraud_secret"

# Load your trained model
try:
    model = joblib.load("fraud_model.pkl")
except Exception as e:
    print(f"Error loading model: {e}")
    model = None

# ---------------- Simple user storage ----------------
# In production, replace with a database
users_file = "users.csv"
if not os.path.exists(users_file):
    pd.DataFrame(columns=["username", "password"]).to_csv(users_file, index=False)

# ---------------- LOGIN ----------------
@app.route("/", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]

        df_users = pd.read_csv(users_file)
        user = df_users[(df_users["username"] == username) & (df_users["password"] == password)]

        if not user.empty:
            session["username"] = username
            return redirect(url_for("dashboard"))
        else:
            return render_template("login.html", error="Invalid credentials")

    return render_template("login.html")

# ---------------- SIGNUP ----------------
@app.route("/signup", methods=["GET", "POST"])
def signup():
    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]

        df_users = pd.read_csv(users_file)
        if username in df_users["username"].values:
            return render_template("signup.html", error="Username already exists")
        
        df_users = pd.concat([df_users, pd.DataFrame([{"username": username, "password": password}])])
        df_users.to_csv(users_file, index=False)

        session["username"] = username
        return redirect(url_for("dashboard"))

    return render_template("signup.html")

# ---------------- DASHBOARD ----------------
@app.route("/dashboard")
def dashboard():
    if "username" not in session:
        return redirect(url_for("login"))

    total = fraud = safe = 0
    alert = None
    latest_fraud = None
    trend_labels = []
    trend_values = []

    if os.path.exists("transactions.csv"):
        df = pd.read_csv("transactions.csv", on_bad_lines="skip")

        total = len(df)
        fraud = len(df[df["status"].str.upper() == "FRAUD"])
        safe = len(df[df["status"].str.upper() == "SAFE"])

        if fraud > 0:
            last = df[df["status"].str.upper() == "FRAUD"].iloc[-1]
            latest_fraud = {
                "amount": last["amount"],
                "location": last["location"],
                "probability": last["probability"]
            }
            alert = "Fraudulent transaction detected!"

        if "time" in df.columns:
            df["time"] = pd.to_datetime(df["time"], errors="coerce")
            df["date"] = df["time"].dt.date
            fraud_trend = df[df["status"].str.upper() == "FRAUD"].groupby("date").size()
            trend_labels = [str(i) for i in fraud_trend.index]
            trend_values = fraud_trend.values.tolist()

    return render_template(
        "dashboard.html",
        total=total, fraud=fraud, safe=safe,
        alert=alert, latest_fraud=latest_fraud,
        trend_labels=trend_labels, trend_values=trend_values
    )

# ---------------- PREDICT ----------------
@app.route("/predict", methods=["POST"])
def predict():
    if "username" not in session:
        return redirect(url_for("login"))

    if model is None:
        return "Model not loaded. Please check your model file."

    try:
        amount = float(request.form["amount"])
        location = int(request.form["location"])
        txn_frequency = int(request.form["txn_frequency"])
        data = [[amount, location, txn_frequency]]

        probability = model.predict_proba(data)[0][1] * 100

        if probability > 50:
            status = "FRAUD"
            risk = "HIGH"
        else:
            status = "SAFE"
            risk = "LOW"

        # Save transaction
        new_txn = pd.DataFrame([{
            "amount": amount,
            "location": location,
            "frequency": txn_frequency,
            "probability": round(probability, 2),
            "status": status,
            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }])

        if os.path.exists("transactions.csv"):
            new_txn.to_csv("transactions.csv", mode="a", header=False, index=False)
        else:
            new_txn.to_csv("transactions.csv", index=False)

        return render_template(
            "result.html",
            status=status,
            probability=round(probability, 2),
            risk=risk,
            amount=amount,
            location=location,
            frequency=txn_frequency
        )

    except Exception as e:
        return f"Prediction Error: {e}"

# ---------------- TRANSACTION HISTORY ----------------
@app.route("/transaction_history")
def transaction_history():
    if "username" not in session:
        return redirect(url_for("login"))

    if os.path.exists("transactions.csv"):
        df = pd.read_csv("transactions.csv", on_bad_lines="skip")
        table = df.to_html(classes="table table-striped table-bordered", index=False)
    else:
        table = "<h4>No transactions yet</h4>"

    return render_template("transactions.html", table=table)

# ---------------- CSV UPLOAD ----------------
@app.route("/upload", methods=["POST"])
def upload():
    if "username" not in session:
        return redirect(url_for("login"))

    file = request.files.get("file")
    if file:
        df = pd.read_csv(file)
        required_columns = ["amount", "location", "txn_frequency"]
        if all(col in df.columns for col in required_columns):
            predictions = model.predict(df[required_columns])
            df["Prediction"] = predictions
            table = df.to_html(classes="table table-bordered")
            return render_template("dashboard.html", table=table)
        else:
            return "CSV missing required columns: amount, location, txn_frequency"

    return redirect(url_for("dashboard"))

# ---------------- DOWNLOAD REPORT ----------------
@app.route("/download_report")
def download_report():
    if "username" not in session:
        return redirect(url_for("login"))

    if os.path.exists("transactions.csv"):
        return send_file("transactions.csv", as_attachment=True)
    return "No report available"

# ---------------- LOGOUT ----------------
@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))

# ---------------- RUN ----------------
if __name__ == "__main__":
    app.run(debug=True)