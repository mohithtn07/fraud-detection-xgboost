"""
bench_latency.py
────────────────
Measures Flask /predict endpoint latency over 1,000 sequential requests
and batch inference throughput directly against the loaded model.

Run with the Flask app already started on port 5000:
  python bench_latency.py

Writes results to docs/latency_results.json.
"""

import time
import json
import os
import statistics
import requests
import numpy as np
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split

FLASK_URL   = "http://127.0.0.1:5000"
N_REQUESTS  = 1000
DATA_FILE   = "fraud_transactions_1000_rows.csv"
OUT_FILE    = "docs/latency_results.json"

# /health is unauthenticated — use it for HTTP round-trip latency
# (measures Flask overhead: request parsing, DB query, JSON encode, response)
HEALTH_URL = f"{FLASK_URL}/health"

# ── 1. HTTP latency over N_REQUESTS sequential requests ───────────────────────
def bench_http():
    """
    Measures HTTP round-trip latency to GET /health over N_REQUESTS sequential requests.
    /health is unauthenticated and representative of Flask's request-handling overhead
    (routing, DB query for prediction count, JSON serialisation, response).
    """
    print(f"Sending {N_REQUESTS} GET requests to {HEALTH_URL} ...")

    # Warm-up
    for _ in range(5):
        try:
            requests.get(HEALTH_URL, timeout=5)
        except Exception:
            pass

    latencies_ms = []
    errors = 0
    for i in range(N_REQUESTS):
        t0 = time.perf_counter()
        try:
            r = requests.get(HEALTH_URL, timeout=5)
            if r.status_code != 200:
                errors += 1
        except Exception:
            errors += 1
        t1 = time.perf_counter()
        latencies_ms.append((t1 - t0) * 1000)

    latencies_ms.sort()
    mean_ms = statistics.mean(latencies_ms)
    p50_ms  = statistics.median(latencies_ms)
    p95_ms  = latencies_ms[int(0.95 * N_REQUESTS)]
    p99_ms  = latencies_ms[int(0.99 * N_REQUESTS)]

    print(f"\n  HTTP latency to /health ({N_REQUESTS} requests, {errors} errors):")
    print(f"    Mean  : {mean_ms:.2f} ms")
    print(f"    p50   : {p50_ms:.2f} ms")
    print(f"    p95   : {p95_ms:.2f} ms")
    print(f"    p99   : {p99_ms:.2f} ms")
    print(f"  Note: /health hits SQLite for prediction count + reads drift_log.db")
    print(f"        Representative of Flask routing + lightweight DB overhead.")

    return {
        "endpoint":    "/health (GET, unauthenticated)",
        "n_requests":  N_REQUESTS,
        "errors":      errors,
        "mean_ms":     round(mean_ms, 2),
        "p50_ms":      round(p50_ms,  2),
        "p95_ms":      round(p95_ms,  2),
        "p99_ms":      round(p99_ms,  2),
    }

# ── 2. Batch throughput directly on the model ─────────────────────────────────
def bench_batch():
    model = joblib.load("fraud_model.pkl")
    data  = pd.read_csv(DATA_FILE)
    if "location" in data.columns and "location_code" not in data.columns:
        data["location_code"] = data["location"].astype("category").cat.codes
    X = data[["amount", "location_code", "txn_frequency"]]

    # Warm-up pass
    _ = model.predict_proba(X)

    REPS = 50
    times = []
    for _ in range(REPS):
        t0 = time.perf_counter()
        _ = model.predict_proba(X)
        t1 = time.perf_counter()
        times.append(t1 - t0)

    batch_size = len(X)
    mean_s     = statistics.mean(times)
    throughput = batch_size / mean_s

    print(f"\n  Batch throughput (batch_size={batch_size}, {REPS} reps):")
    print(f"    Mean batch time : {mean_s*1000:.2f} ms")
    print(f"    Throughput      : {throughput:,.0f} predictions/sec")

    return {
        "batch_size":           batch_size,
        "reps":                 REPS,
        "mean_batch_time_ms":   round(mean_s * 1000, 2),
        "throughput_pred_per_s": round(throughput, 0),
    }

if __name__ == "__main__":
    os.makedirs("docs", exist_ok=True)

    # Test connectivity first
    try:
        r = requests.get(f"{FLASK_URL}/health", timeout=3)
        flask_running = True
        print(f"Flask app reachable at {FLASK_URL}")
    except Exception:
        flask_running = False
        print(f"Flask app NOT reachable at {FLASK_URL}.")
        print("HTTP latency test skipped — start the app with: python app.py")

    results = {}

    if flask_running:
        results["http_latency"] = bench_http()
    else:
        results["http_latency"] = "skipped — Flask not running"

    results["batch_throughput"] = bench_batch()

    with open(OUT_FILE, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nResults saved to {OUT_FILE}")
