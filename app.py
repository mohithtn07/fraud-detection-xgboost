from flask import Flask, render_template, request, redirect, url_for, session, send_file, jsonify
import pandas as pd
import os
import sqlite3
import joblib
from datetime import datetime

app = Flask(__name__)
app.secret_key = "fraud_secret"

# ── SQLite prediction log ──────────────────────────────────────────────────────
DB_PATH = "predictions.db"

def _init_db():
    con = sqlite3.connect(DB_PATH)
    con.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            ts           TEXT    NOT NULL,
            amount       REAL    NOT NULL,
            location     INTEGER NOT NULL,
            txn_frequency INTEGER NOT NULL,
            predicted_label INTEGER NOT NULL,
            probability  REAL    NOT NULL
        )
    """)
    con.commit()
    con.close()

_init_db()

def _log_prediction(amount, location, txn_frequency, label, probability):
    con = sqlite3.connect(DB_PATH)
    con.execute(
        "INSERT INTO predictions (ts, amount, location, txn_frequency, predicted_label, probability) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        (datetime.utcnow().isoformat(), amount, location, txn_frequency, label, probability)
    )
    con.commit()
    con.close()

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

        # Log to SQLite prediction store
        _log_prediction(amount, location, txn_frequency,
                        1 if status == "FRAUD" else 0,
                        round(probability, 4))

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

# ---------------- HEALTH ----------------
@app.route("/health")
def health():
    """Return prediction count and latest PSI values from the drift monitor."""
    con = sqlite3.connect(DB_PATH)
    row = con.execute("SELECT COUNT(*) FROM predictions").fetchone()
    n_predictions = row[0] if row else 0

    # Try to read latest PSI from drift log
    psi_amount = psi_txn = drift_flagged = None
    if os.path.exists("drift_log.db"):
        try:
            dcon = sqlite3.connect("drift_log.db")
            drow = dcon.execute(
                "SELECT psi_amount, psi_txn_frequency, drift_flagged "
                "FROM drift_log ORDER BY id DESC LIMIT 1"
            ).fetchone()
            dcon.close()
            if drow:
                psi_amount, psi_txn, drift_flagged = drow
        except Exception:
            pass
    con.close()

    return jsonify({
        "status": "ok",
        "predictions_logged": n_predictions,
        "latest_psi": {
            "amount":        round(psi_amount, 4) if psi_amount is not None else None,
            "txn_frequency": round(psi_txn,    4) if psi_txn    is not None else None,
        },
        "drift_flagged": bool(drift_flagged) if drift_flagged is not None else None,
    })

# ---------------- LOGOUT ----------------
@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))

# ---------------- RUN ----------------
if __name__ == "__main__":
    app.run(debug=True)