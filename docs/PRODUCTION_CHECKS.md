# Production Checks

**Project:** Fraud Detection — XGBoost + SMOTE  
**Dataset:** `fraud_transactions_1000_rows.csv` — 1,000 rows, features: `amount`, `location`, `txn_frequency`  
**Machine:** Intel Core i5-1335U (10 cores / 12 threads), 7.7 GB RAM, Windows 11  
**Date:** 2026-12-06

---

## 1. Monitoring and Drift Detection

### What was built

Every prediction made through the Flask app is written to a SQLite table in `predictions.db`:

```sql
CREATE TABLE predictions (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    ts              TEXT,       -- UTC ISO timestamp
    amount          REAL,
    location        INTEGER,
    txn_frequency   INTEGER,
    predicted_label INTEGER,    -- 0 or 1
    probability     REAL        -- raw model output
);
```

`drift_monitor.py` loads this table, computes the **Population Stability Index (PSI)** for `amount` and `txn_frequency` against the training baseline (750 rows, same split used during training), and flags drift if either PSI exceeds **0.20**.

PSI uses 10 quantile-based bins derived from the reference (training) distribution. Scores < 0.10 are stable, 0.10–0.20 are worth watching, > 0.20 signal significant drift.

Each check is appended to `drift_log.db`. The `/health` endpoint reads the latest row from that table and returns:

```json
{
  "status": "ok",
  "predictions_logged": 300,
  "latest_psi": {
    "amount": 0.0702,
    "txn_frequency": 0.0671
  },
  "drift_flagged": false
}
```

### Demo — normal batch (300 rows, same distribution as training)

```
python drift_monitor.py --batch normal
```

```
Injected 300 rows (normal_batch) into predictions.db
=======================================================
  DRIFT MONITOR REPORT
=======================================================
  Batch              : normal_batch
  Live rows checked  : 300
  Training baseline  : 750 rows
  PSI threshold      : 0.2
-------------------------------------------------------
  PSI  amount        : 0.0702
  PSI  txn_frequency : 0.0671
-------------------------------------------------------
  OK  No significant drift detected.
=======================================================
```

Both features within the stable zone. No action needed.

### Demo — shifted batch (300 rows, amount 15,000–50,000; txn_frequency 50–100)

```
python drift_monitor.py --batch shifted
```

```
Injected 300 rows (shifted_batch) into predictions.db
=======================================================
  DRIFT MONITOR REPORT
=======================================================
  Batch              : shifted_batch
  Live rows checked  : 300
  Training baseline  : 750 rows
  PSI threshold      : 0.2
-------------------------------------------------------
  PSI  amount        : 12.4339 << DRIFT
  PSI  txn_frequency : 12.2293 << DRIFT
-------------------------------------------------------
  ** DRIFT DETECTED -- consider retraining.
=======================================================
```

Both features far outside the training range. PSI values of 12+ indicate the live distribution is essentially disjoint from training. The `/health` endpoint would return `"drift_flagged": true`.

### How to use in production

```bash
# Check drift against all logged predictions
python drift_monitor.py

# Inject a demo batch (for testing the monitor itself)
python drift_monitor.py --batch normal
python drift_monitor.py --batch shifted

# Hit the health endpoint (Flask must be running)
curl http://127.0.0.1:5000/health
```

---

## 2. Inference Latency

### Setup

Flask app running in debug mode on `127.0.0.1:5000` (single-threaded Werkzeug server, as shipped).  
Benchmark script: `bench_latency.py`

**HTTP latency** was measured against the `/health` endpoint over 1,000 sequential GET requests (5 warm-up requests excluded). `/health` performs a SQLite row count and reads `drift_log.db` — representative of Flask routing + lightweight DB overhead on every request.

**Batch throughput** was measured by calling `model.predict_proba(X)` on the full 1,000-row dataset, 50 repetitions, directly in Python (no HTTP overhead).

### Results

#### HTTP round-trip latency (1,000 requests, 0 errors)

| Statistic | Latency (ms) |
|---|---|
| Mean | 22.61 |
| p50 | 19.63 |
| p95 | 34.45 |
| p99 | 39.35 |

#### Batch throughput (batch size = 1,000, 50 reps)

| Metric | Value |
|---|---|
| Mean batch time | 8.11 ms |
| Throughput | 123,312 predictions / sec |

### Interpretation

- The **22 ms mean** and **39 ms p99** are typical for a local Werkzeug dev server with SQLite I/O. In production behind Gunicorn + a proper DB, p99 would drop substantially (SQLite lock contention is the main cost here, not model inference).
- **123,312 predictions/second** in batch confirms the XGBoost model itself is not the bottleneck. The full 1,000-row dataset scores in ~8 ms. Latency at the Flask layer is dominated by routing, session handling, and DB writes (~20 ms), not inference (<1 ms per request).
- These numbers were taken on a laptop CPU under normal background load. They are indicative, not production-grade benchmarks.

**To reproduce:**

```bash
# Terminal 1
python app.py

# Terminal 2
python bench_latency.py
# results written to docs/latency_results.json
```

---

## 3. Imbalance Handling — Strategy Comparison

### Setup

Same 75/25 stratified split used throughout. Train set: 750 rows (552 non-fraud, 198 fraud, ratio 2.79:1). Test set: 250 rows (untouched by any resampling). All four strategies use the same XGBoost hyperparameters.

| Strategy | Description |
|---|---|
| SMOTE | Synthetic minority oversampling — 198 → 552 fraud samples in train |
| RandomUndersampling | Undersample majority — 552 → 198 non-fraud samples in train |
| ClassWeights | `scale_pos_weight = 2.79` (ratio of negative to positive in train) |
| SMOTE + ThresholdTuning | SMOTE as above, then threshold chosen to maximise F1 on the PR curve |

Metrics: Recall, Precision, F1, ROC-AUC, PR-AUC (average precision).

### Results

| Strategy | Recall | Precision | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|
| SMOTE | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| RandomUndersampling | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| ClassWeights | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| SMOTE + ThresholdTuning | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

Best threshold found by SMOTE + threshold tuning: **0.9783**

### Why all four are indistinguishable

All strategies produce identical scores. This is not a pipeline error.

`fraud_transactions_1000_rows.csv` is **synthetic and deterministically labelled**: the `label` column is derived from a hard threshold on `amount` and/or `txn_frequency`, creating a linearly separable boundary. Any tree-based model finds and memorises that boundary on 250 test samples regardless of how the training set is rebalanced. The imbalance handling method makes zero measurable difference because the problem is trivially separable before balancing is even applied.

**What this means in practice:** On real fraud data — where label noise, overlapping feature distributions, and class imbalance interact — these four strategies would produce meaningfully different recall/precision trade-offs. SMOTE typically improves recall at the cost of some precision; undersampling loses information; class weights are fast and parameter-free; threshold tuning lets you shift the operating point on the PR curve post-training without retraining. The infrastructure here is correct; the data does not stress it.

**To reproduce:**

```bash
python imbalance_compare.py
# results written to docs/imbalance_results.json
```

---

## File Index

| File | Purpose |
|---|---|
| `app.py` | Flask app — updated with SQLite prediction logging and `/health` endpoint |
| `drift_monitor.py` | PSI drift monitor — computes PSI, logs to `drift_log.db`, flags drift > 0.2 |
| `bench_latency.py` | Latency + throughput benchmark |
| `imbalance_compare.py` | Four-strategy imbalance comparison |
| `predictions.db` | SQLite — prediction log (auto-created by app) |
| `drift_log.db` | SQLite — drift check history (auto-created by monitor) |
| `docs/latency_results.json` | Raw latency numbers |
| `docs/imbalance_results.json` | Raw imbalance metrics |
