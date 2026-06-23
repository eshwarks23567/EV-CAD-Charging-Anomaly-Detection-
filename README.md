# EV Charging Station — Anomaly Detection

An unsupervised / semi-supervised machine-learning system that flags anomalous
events in EV charging-station telemetry, built for NOC (Network Operations
Center) automation. It combines an **Isolation Forest** (multivariate
statistical outliers) with an **interpretable physics/protocol rule layer**
(hard faults), so every flag is both accurate and explainable.

```
event log CSV ──▶ clean ──▶ feature engineering ──▶ ┌─ rule layer ─┐
                                                     │  Isolation   ├──▶ is_anomaly (0/1)
                                                     └─   Forest    ┘     + score + reason
```

## Results at a glance (held-out test set, session-grouped split)

| Metric | Value |
|---|---|
| ML anomaly score — ROC-AUC vs operational anomalies | **0.89** |
| Hybrid detector — recall on hard faults & system errors | **1.00** |
| Hybrid detector — precision / F1 vs operational anomaly target | 0.68 / 0.81 |
| ML score — ROC-AUC vs *protocol* faults (error codes) | 0.46 → *sensor-invisible, handled by rules* |

Isolation Forest was selected over One-Class SVM, LOF, PCA and Elliptic
Envelope after a head-to-head comparison (see [REPORT.md](REPORT.md)): it gives
near-best accuracy **and** is the only option that scales to NOC data volumes.

## Project layout

```
.
├── predict.py            # ← inference CLI (the required deliverable)
├── train.py              # train + evaluate + save model artifact
├── eda.py                # exploratory analysis + figures
├── src/
│   ├── config.py         # column names, physical limits, paths (single source of truth)
│   ├── data.py           # robust loading / validation / cleaning
│   ├── features.py       # physics residuals + station-relative z-scores + time features
│   ├── rules.py          # interpretable rule-based detector
│   ├── model.py          # AnomalyDetector: Isolation Forest + rule hybrid (fit/predict/save/load)
│   └── evaluate.py       # metrics, model comparison, plots
├── artifacts/model.joblib   # trained detector (predict.py loads this)
├── reports/
│   ├── figures/          # EDA + evaluation plots
│   ├── metrics.json      # full evaluation metrics
│   └── model_comparison.csv
├── notebooks/exploration.ipynb   # optional walkthrough
├── REPORT.md             # methodology, EDA insights, results, future work
├── AI_USAGE.md           # how AI tooling was used
└── requirements.txt
```

## Setup

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
```

Tested with Python 3.11–3.13.

## Usage

### 1. Inference (primary deliverable)

Score a new log file. A trained model ships in `artifacts/`, so this works out
of the box:

```bash
python predict.py --input new_logs.csv --output predictions.csv
```

The output CSV is the input with three appended columns:

| column | meaning |
|---|---|
| `is_anomaly` | `0` = normal, `1` = anomaly |
| `anomaly_score` | continuous score, higher = more anomalous (for triage/ranking) |
| `anomaly_reason` | why it was flagged (e.g. `negative_power;metering_inconsistency`, or `statistical_outlier`) |

Optional: `--model path/to/model.joblib` to use a different artifact.

### 2. Reproduce training & evaluation

Place the dataset at `charging_logs.csv` in the project root, then:

```bash
python eda.py        # writes EDA figures to reports/figures/
python train.py      # trains, evaluates, prints metrics, saves artifacts/model.joblib
```

`python train.py --no-compare` skips the (slower) multi-model comparison.

## Design highlights

- **Feature engineering does the heavy lifting.** Physics residuals
  (`power_kw − V·I/1000`, `energy − power·time`) and per-station robust z-scores
  expose faults that raw channels hide.
- **Hybrid = accuracy + interpretability.** Rules guarantee recall on
  impossible readings and system error codes; the Isolation Forest catches
  subtle multivariate outliers the rules miss.
- **Robust to messy input.** Missing/unparseable values are coerced and imputed,
  missing columns are tolerated, and dropouts become an explicit `n_missing`
  feature — so the same pipeline runs on imperfect production feeds.
- **Reproducible.** Fixed random seeds, session-grouped train/test split (no
  leakage), pinned dependencies, and a saved artifact.

See [REPORT.md](REPORT.md) for the full methodology and [AI_USAGE.md](AI_USAGE.md)
for how AI tooling was used.
