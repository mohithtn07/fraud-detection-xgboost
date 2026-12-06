"""
drift_monitor.py
────────────────
Compares live prediction feature distributions (amount, txn_frequency)
against the training baseline using the Population Stability Index (PSI).

PSI interpretation:
  < 0.10  — no meaningful drift
  0.10–0.20 — moderate drift, worth watching
  > 0.20  — significant drift, flag for retraining

Usage:
  python drift_monitor.py                  # reads all rows from predictions.db
  python drift_monitor.py --batch normal   # inject a normal batch first
  python drift_monitor.py --batch shifted  # inject a shifted batch first

The script writes each check to drift_log.db so the /health endpoint can serve it.
"""

import argparse
import sqlite3
import numpy as np
import pandas as pd
import warnings
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")

DB_PATH       = "predictions.db"
DRIFT_LOG_DB  = "drift_log.db"
DATA_FILE     = "fraud_transactions_1000_rows.csv"
PSI_THRESHOLD = 0.20
N_BINS        = 10

# ── Init drift log DB ──────────────────────────────────────────────────────────
def _init_drift_db():
    con = sqlite3.connect(DRIFT_LOG_DB)
    con.execute("""
        CREATE TABLE IF NOT EXISTS drift_log (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            ts              TEXT,
            batch_label     TEXT,
            psi_amount      REAL,
            psi_txn_frequency REAL,
            drift_flagged   INTEGER
        )
    """)
    con.commit()
    con.close()

_init_drift_db()

def _init_pred_db():
    con = sqlite3.connect(DB_PATH)
    con.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            ts            TEXT    NOT NULL,
            amount        REAL    NOT NULL,
            location      INTEGER NOT NULL,
            txn_frequency INTEGER NOT NULL,
            predicted_label INTEGER NOT NULL,
            probability   REAL    NOT NULL
        )
    """)
    con.commit()
    con.close()

_init_pred_db()

# ── PSI calculation ────────────────────────────────────────────────────────
def compute_psi(reference: np.ndarray, current: np.ndarray, n_bins: int = N_BINS) -> float:
    """
    Compute Population Stability Index between reference and current distributions.
    Uses quantile-based bins derived from the reference distribution.
    """
    breakpoints = np.quantile(reference, np.linspace(0, 1, n_bins + 1))
    breakpoints[0]  = -np.inf
    breakpoints[-1] =  np.inf

    ref_counts = np.histogram(reference, bins=breakpoints)[0]
    cur_counts = np.histogram(current,   bins=breakpoints)[0]

    ref_pct = ref_counts / len(reference)
    cur_pct = cur_counts / len(current)

    # Clip to avoid log(0)
    ref_pct = np.clip(ref_pct, 1e-6, None)
    cur_pct = np.clip(cur_pct, 1e-6, None)

    psi = np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct))
    return float(psi)

# ── Load training baseline ─────────────────────────────────────────────────────
def load_training_baseline():
    data = pd.read_csv(DATA_FILE)
    if "location" in data.columns and "location_code" not in data.columns:
        data["location_code"] = data["location"].astype("category").cat.codes
    X = data[["amount", "location_code", "txn_frequency"]]
    y = data["label"]
    X_train, _, _, _ = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    return X_train

# ── Inject demo batches ────────────────────────────────────────────────────────
def inject_batch(batch_type: str):
    """
    Insert synthetic rows into predictions.db to demonstrate the PSI monitor.
    'normal'  — drawn from the same distribution as training data.
    'shifted' — amount and txn_frequency shifted significantly upward.
    """
    rng = np.random.default_rng(seed=0)
    n   = 300

    if batch_type == "normal":
        # Mimic actual training data: amount ~[10,10000], txn_frequency ~[1,30]
        amounts  = rng.uniform(10, 10000, n)
        txn_freq = rng.integers(1, 30, n)
        labels   = (amounts > 5000).astype(int)
        probs    = np.where(labels, rng.uniform(0.7, 1.0, n), rng.uniform(0.0, 0.3, n))
        label_str = "normal_batch"
    else:
        # Shifted: amount far above training max, txn_frequency far above max
        amounts  = rng.uniform(15000, 50000, n)
        txn_freq = rng.integers(50, 100, n)
        labels   = np.ones(n, dtype=int)
        probs    = rng.uniform(0.8, 1.0, n)
        label_str = "shifted_batch"

    locations = rng.integers(1, 10, n)
    from datetime import datetime, timedelta
    base_ts = datetime.utcnow()

    con = sqlite3.connect(DB_PATH)
    rows = [
        (
            (base_ts + timedelta(seconds=i)).isoformat(),
            float(amounts[i]),
            int(locations[i]),
            int(txn_freq[i]),
            int(labels[i]),
            float(round(probs[i], 4)),
        )
        for i in range(n)
    ]
    con.executemany(
        "INSERT INTO predictions (ts, amount, location, txn_frequency, predicted_label, probability) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        rows,
    )
    con.commit()
    con.close()
    print(f"Injected {n} rows ({label_str}) into predictions.db")
    return label_str

# ── Main monitor ───────────────────────────────────────────────────────────────
def run_monitor(batch_label: str = "live"):
    train_df = load_training_baseline()
    ref_amount = train_df["amount"].values
    ref_txn    = train_df["txn_frequency"].values

    con = sqlite3.connect(DB_PATH)
    live_df = pd.read_sql("SELECT amount, txn_frequency FROM predictions", con)
    con.close()

    if len(live_df) == 0:
        print("No predictions logged yet. Run the Flask app or inject a batch first.")
        return

    cur_amount = live_df["amount"].values
    cur_txn    = live_df["txn_frequency"].values

    psi_amount = compute_psi(ref_amount, cur_amount)
    psi_txn    = compute_psi(ref_txn,    cur_txn)
    flagged    = (psi_amount > PSI_THRESHOLD) or (psi_txn > PSI_THRESHOLD)

    # Write to drift log
    from datetime import datetime
    dcon = sqlite3.connect(DRIFT_LOG_DB)
    dcon.execute(
        "INSERT INTO drift_log (ts, batch_label, psi_amount, psi_txn_frequency, drift_flagged) "
        "VALUES (?, ?, ?, ?, ?)",
        (datetime.utcnow().isoformat(), batch_label, psi_amount, psi_txn, int(flagged))
    )
    dcon.commit()
    dcon.close()

    # Report
    print("\n" + "=" * 55)
    print("  DRIFT MONITOR REPORT")
    print("=" * 55)
    print(f"  Batch              : {batch_label}")
    print(f"  Live rows checked  : {len(live_df)}")
    print(f"  Training baseline  : {len(train_df)} rows")
    print(f"  PSI threshold      : {PSI_THRESHOLD}")
    print("-" * 55)
    flag_amount = " << DRIFT" if psi_amount > PSI_THRESHOLD else ""
    flag_txn    = " << DRIFT" if psi_txn    > PSI_THRESHOLD else ""
    print(f"  PSI  amount        : {psi_amount:.4f}{flag_amount}")
    print(f"  PSI  txn_frequency : {psi_txn:.4f}{flag_txn}")
    print("-" * 55)
    if flagged:
        print("  ** DRIFT DETECTED -- consider retraining.")
    else:
        print("  OK  No significant drift detected.")
    print("=" * 55)

    return {"psi_amount": psi_amount, "psi_txn": psi_txn, "flagged": flagged,
            "n_live": len(live_df)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", choices=["normal", "shifted"],
                        help="Inject a demo batch before checking drift")
    args = parser.parse_args()

    batch_label = "live"
    if args.batch:
        batch_label = inject_batch(args.batch)

    run_monitor(batch_label)
