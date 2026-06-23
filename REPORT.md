# Anomaly Detection for EV Charging-Station Telemetry — Technical Report

## 1. Problem understanding

A charging network's NOC must triage a continuous stream of per-event telemetry
from thousands of stations and surface the small fraction of events that signal
trouble — hardware faults, sensor failures, metering errors, or subtle
degradation — **before** they become outages or billing disputes. Manually
defined alert thresholds are brittle: they miss novel failure modes and drown
operators in false positives.

The goal here is an **unsupervised / semi-supervised** detector that learns
"normal" charging behaviour from historical logs and flags events that deviate,
with three production constraints front of mind:

- **Practicality / scale** — the feed is high-volume; scoring must be cheap.
- **Robustness** — real telemetry has noise, missing values, and schema drift.
- **Interpretability** — an operator needs to know *why* an event was flagged.

The dataset is **199,566 events** across **20 stations** and **4,000 sessions**,
spanning all of 2024 (~50 events per session). Each row carries
`voltage, current, power_kw, temperature_c, duration_sec, energy_kwh`, a system
`error_code`/`message`, and station/session/timestamp identifiers.

## 2. Key EDA insights

Running `python eda.py` produces the figures in `reports/figures/`. Four
findings shaped every downstream decision:

**(a) The data hides two completely different anomaly types.**

| Type | Where it lives | Share | Sensor signature |
|---|---|---|---|
| **Protocol / system faults** | `error_code ∈ {101,202,303,404}` + 5 fault messages | 1,109 (0.56%) | *Normal-looking* — tighter spread than healthy rows |
| **Sensor / physical anomalies** | hidden among `error_code == 0` rows | ~4,900 (2.5%) | Out-of-range, impossible, or inconsistent |

The protocol faults have **near-normal sensor readings** (their voltage/current
std is *smaller* than healthy rows). This single observation is decisive: a
sensor-based ML model fundamentally cannot detect them, so a rule layer keyed on
`error_code` is non-negotiable.

**(b) Faults hide in channel *relationships*, not single channels.**
Reported `power_kw` should equal `V·I/1000`; energy should equal `power·time`.
The reported-vs-computed power scatter (`03_power_consistency.png`) shows a tight
diagonal with a cloud of off-diagonal points — **4,563 events** where the meter
disagrees with the raw channels by >0.5 kW. These metering inconsistencies are
invisible to any single-column threshold but obvious as a residual feature.

**(c) Injected physical impossibilities.** Among `error_code == 0` rows:
1,103 have **negative power**, 1,158 have **zero current** while reporting power,
2,302 sit **outside a safe voltage band** (e.g. 88 V or 391 V vs a 230 V
nominal), and temperatures range from −8 °C to 94 °C. These are textbook sensor
faults.

**(d) Weak temporal / cross-channel correlation otherwise.** `energy_kwh`
tracks `duration_sec` (r = 0.86) and `power_kw` tracks `current` (r = 0.41);
voltage is largely independent. Hour-of-day volume is mildly cyclical. So time
features add minor context but the physics residuals carry the signal.

![distributions](reports/figures/01_distributions.png)
![power consistency](reports/figures/03_power_consistency.png)

## 3. Modelling approach & rationale

The two-anomaly-type finding leads directly to a **hybrid detector**:

```
is_anomaly = rule_flag  OR  (isolation_forest_score ≥ threshold)
```

### 3.1 Feature engineering (the core of the solution)
Raw channels alone separate anomalies poorly, so `src/features.py` derives:

- **Physics residuals** — `power_kw − V·I/1000` and `energy − power·time`
  (signed and absolute). The strongest signals in the data.
- **Station-relative robust z-scores** — each reading scored against *its own
  station's* median/MAD. A value that is globally normal but abnormal for a
  given station is still caught, and per-station calibration offsets do not
  create false positives. (Learned at fit time, reused at inference.)
- **Derived ratios** — apparent power, energy-per-second.
- **Temporal context** — hour, day-of-week.
- **Data-quality signal** — per-row `n_missing` count, so sensor dropouts
  become a *learnable feature* instead of silent NaNs.

### 3.2 The rule layer (`src/rules.py`)
Deterministic, training-free checks encode hard physical/protocol facts:
negative power, zero current with non-zero power, out-of-range voltage
(180–280 V) / temperature (0–75 °C), metering inconsistency (>0.5 kW), and any
non-zero `error_code`. Each fired rule contributes a human-readable reason
string. Thresholds are grounded in EV charging physics, **not** tuned to the
data.

### 3.3 The ML layer — why Isolation Forest
Trained **semi-supervised**: the forest sees only rows that pass every rule (the
"presumed-normal" manifold), so it learns clean operation and scores departures
from it. We benchmarked five unsupervised detectors on identical features
(`reports/model_comparison.csv`):

| Model | ROC-AUC | PR-AUC | Notes |
|---|---|---|---|
| One-Class SVM | 0.908 | **0.744** | Best PR-AUC but **O(n²)** — impractical at NOC scale |
| **Isolation Forest** | **0.900** | 0.680 | Near-best accuracy, linear scaling, fast inference ✅ |
| PCA reconstruction error | 0.899 | 0.669 | Strong, simple linear baseline |
| Elliptic Envelope | 0.902 | 0.500 | Good ROC, weak precision; assumes Gaussian |
| Local Outlier Factor | 0.448 | 0.058 | Fails — local density ill-suited to this data |

![model comparison](reports/figures/08_model_comparison.png)

One-Class SVM edges PR-AUC on a 20k subsample, but its training and inference
cost scale quadratically with data size — disqualifying for a high-volume
streaming feed. Isolation Forest delivers within ~1 ROC point at **linear cost
and near-constant-time inference**, plus a smooth score for threshold tuning. It
is the right engineering trade-off. (The detector is model-agnostic: swapping in
another scorer is a one-line change in `src/model.py`.)

## 4. Evaluation methodology

Because the task is unsupervised, the model never sees a label during training.
For *evaluation only* we build two proxy ground truths from domain knowledge:

- **`y_fault`** = `error_code != 0`. Fully **independent of the sensor
  features**, so it is an honest test of recall on protocol faults.
- **`y_composite`** = system faults **OR** hard physical violations. The
  operational target: "everything a NOC would want surfaced."

We use a **session-grouped 70/30 train/test split** (`GroupShuffleSplit`) so no
session leaks across the boundary, fix all random seeds, and tune the ML
threshold by maximising F1 on the *training* labels only. Reported metrics are
on the held-out test set: threshold-free ranking (ROC-AUC, PR-AUC), operating-
point precision/recall/F1, and a **per-subtype recall breakdown of the ML layer
alone** — the most informative, non-circular view of what the unsupervised model
discovers without the rules.

*Honesty note on circularity:* `y_composite` is partly defined by the same
physical thresholds the rule layer uses, so the **hybrid's** recall on it is
~1.0 by construction. We therefore lean on (i) the ML score's AUC against
`y_composite`, and (ii) ML-only subtype recall — both of which measure genuine,
unsupervised separation rather than the tautology.

## 5. Results & interpretation

**The ML layer alone** (Isolation Forest, no rules) ranks operational anomalies
strongly: **ROC-AUC 0.89, PR-AUC 0.46** against `y_composite`. Its score cleanly
separates the two classes (`05_score_distribution.png`).

**ML-only recall by subtype** reveals exactly what it learns unaided:

| Subtype | n (test) | ML-only recall |
|---|---|---|
| negative_power | 340 | **1.00** |
| voltage_out_of_range | 690 | 0.93 |
| metering_inconsistency | 1,408 | 0.88 |
| zero_current | 378 | 0.68 |
| temperature_out_of_range | 201 | 0.10 |
| **system_fault (protocol)** | 353 | **0.006** |

The unsupervised model independently catches strong physical outliers, is weaker
on temperature excursions (a single channel that barely shifts the multivariate
score), and is **effectively blind to protocol faults** — confirming the EDA
prediction and the ML-vs-`y_fault` ROC-AUC of **0.46 (≈ random)**.

![score distribution](reports/figures/05_score_distribution.png)
![ml subtype recall](reports/figures/07_ml_subtype_recall.png)

**The hybrid detector** closes every gap. On the held-out test set it achieves
**recall 1.00** on hard faults and on the independent system-fault label, with
**precision 0.68 / F1 0.81** against `y_composite`. The ~32% of flags outside the
composite set are the Isolation Forest's *additional* subtle multivariate
outliers — early-warning candidates a NOC can review, and the lever for trading
precision against recall via the threshold.

**Interpretability.** Every flagged event ships with an `anomaly_reason`, e.g.:

```
voltage=98.49  current=32.33  power_kw=7.09   → voltage_out_of_range;metering_inconsistency
voltage=222.59 current=32.56  power_kw=-7.35  → negative_power;metering_inconsistency
voltage=235.53 current=30.65  power_kw=7.25   → statistical_outlier   (subtle, ML-only)
```

## 6. Limitations & future improvements

- **Richer evaluation labels.** `y_composite` is a domain-rule proxy. With a
  small expert-labelled set (even a few hundred events), we could calibrate the
  threshold against true operator judgements and report unbiased precision.
- **Temporal / session modelling.** We score events independently. Sequence
  models (rolling windows, per-session trajectories, LSTM/temporal autoencoders)
  would catch *drift* — a station slowly degrading within a session — which
  point-wise scoring misses (and explains the weak temperature recall).
- **NLP on `message`.** The free-text field is currently used only via
  `error_code`. Embedding or classifying messages would catch faults described
  in text but not coded numerically.
- **Adaptive / online learning.** Periodic refit or streaming (e.g. River) to
  track concept drift as firmware and hardware evolve, with per-station models
  for large fleets.
- **Severity scoring & feedback loop.** Combine anomaly score, rule severity,
  and station criticality into a triage priority, and feed operator
  accept/dismiss decisions back as weak labels to move toward a supervised
  refinement over time.

## 7. Reproducibility

Fixed seeds, session-grouped split, pinned dependencies, a single config module
for all constants, and a saved artifact. `python eda.py` regenerates all EDA
figures; `python train.py` regenerates every metric and figure in this report
and re-saves `artifacts/model.joblib`; `python predict.py` scores new logs.
Full metrics are in `reports/metrics.json`.
