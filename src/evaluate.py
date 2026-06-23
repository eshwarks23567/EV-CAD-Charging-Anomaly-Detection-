"""Evaluation: ground-truth construction, metrics, model comparison, plots.

Anomaly detection here is unsupervised -- the model never sees a label during
training. For *evaluation only* we build two proxy ground truths from domain
knowledge:

  * ``y_fault``     -- ``error_code != 0``. A system-reported fault that is
                       completely independent of the sensor features, so it is
                       an honest test of recall on protocol faults.
  * ``y_composite`` -- system faults OR hard physical violations (negative
                       power, zero current, out-of-range voltage/temperature,
                       metering inconsistency). This is the operational target:
                       "everything a NOC would want surfaced".

We report the continuous-score AUCs (threshold-free) plus precision/recall/F1
at the deployed threshold, and a per-subtype recall breakdown so we can see
*which* anomaly kinds the model catches versus which need the rule layer.
"""
from __future__ import annotations

import logging
from typing import Dict

import matplotlib

matplotlib.use("Agg")  # headless backend for reproducible figure files
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

from . import config, rules

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Ground-truth construction
# --------------------------------------------------------------------------- #
def make_eval_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Build proxy evaluation labels and per-subtype masks from domain rules."""
    rule_df = rules.apply_rules(df)
    out = pd.DataFrame(index=df.index)
    out["y_fault"] = (rule_df["system_fault"]).astype(int)
    out["y_composite"] = rule_df["rule_flag"].astype(int)
    # Individual subtypes (for the recall breakdown).
    for col in [
        "system_fault",
        "negative_power",
        "zero_current",
        "voltage_out_of_range",
        "temperature_out_of_range",
        "metering_inconsistency",
    ]:
        out[col] = rule_df[col].astype(int)
    return out


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def score_aucs(y_true: np.ndarray, scores: np.ndarray) -> Dict[str, float]:
    """Threshold-free ranking metrics."""
    y_true = np.asarray(y_true)
    if y_true.sum() == 0 or y_true.sum() == len(y_true):
        return {"roc_auc": float("nan"), "pr_auc": float("nan")}
    return {
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "pr_auc": float(average_precision_score(y_true, scores)),
    }


def threshold_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Precision / recall / F1 at a fixed operating point."""
    return {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "n_flagged": int(np.sum(y_pred)),
    }


def tune_threshold(y_true: np.ndarray, scores: np.ndarray) -> Dict[str, float]:
    """Pick the score threshold that maximises F1 against ``y_true``.

    Used to calibrate the *ML* operating point against held-out labels. The
    deployed detector still ORs in the rule flags on top of this.
    """
    prec, rec, thr = precision_recall_curve(y_true, scores)
    # precision_recall_curve returns one extra point with no threshold; align.
    f1 = np.divide(
        2 * prec * rec, prec + rec, out=np.zeros_like(prec), where=(prec + rec) > 0
    )
    best = int(np.argmax(f1[:-1])) if len(thr) else 0
    return {
        "threshold": float(thr[best]) if len(thr) else float(np.max(scores)),
        "precision": float(prec[best]),
        "recall": float(rec[best]),
        "f1": float(f1[best]),
    }


def subtype_recall(
    pred_flag: np.ndarray, labels: pd.DataFrame
) -> pd.DataFrame:
    """Recall of the final detector on each anomaly subtype."""
    rows = []
    for col in [
        "system_fault",
        "negative_power",
        "zero_current",
        "voltage_out_of_range",
        "temperature_out_of_range",
        "metering_inconsistency",
    ]:
        mask = labels[col].to_numpy().astype(bool)
        n = int(mask.sum())
        caught = int(pred_flag[mask].sum()) if n else 0
        rows.append(
            {"subtype": col, "n": n, "caught": caught,
             "recall": (caught / n) if n else float("nan")}
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Unsupervised model comparison (justifies the Isolation Forest choice)
# --------------------------------------------------------------------------- #
def compare_models(
    X_train: np.ndarray,
    X_all: np.ndarray,
    y_true: np.ndarray,
    random_state: int = config.RANDOM_STATE,
    max_fit: int = 20000,
) -> pd.DataFrame:
    """Score several unsupervised detectors on the same feature matrix.

    Expensive models (One-Class SVM, LOF, robust covariance) are fit on a
    capped random subsample for tractability, then score every row. Each model
    is wrapped in try/except so one failure never aborts the comparison.
    """
    from sklearn.covariance import EllipticEnvelope
    from sklearn.decomposition import PCA
    from sklearn.ensemble import IsolationForest
    from sklearn.neighbors import LocalOutlierFactor
    from sklearn.svm import OneClassSVM

    rng = np.random.RandomState(random_state)
    if len(X_train) > max_fit:
        idx = rng.choice(len(X_train), max_fit, replace=False)
        X_fit = X_train[idx]
    else:
        X_fit = X_train

    results = []

    def record(name: str, scores: np.ndarray) -> None:
        m = score_aucs(y_true, scores)
        results.append({"model": name, **m})
        logger.info("  %-22s ROC-AUC=%.3f  PR-AUC=%.3f", name, m["roc_auc"], m["pr_auc"])

    # Isolation Forest (primary).
    try:
        clf = IsolationForest(
            n_estimators=config.N_ESTIMATORS,
            contamination=config.CONTAMINATION,
            random_state=random_state,
            n_jobs=-1,
        ).fit(X_fit)
        record("IsolationForest", -clf.score_samples(X_all))
    except Exception as e:  # pragma: no cover
        logger.warning("IsolationForest failed: %s", e)

    # PCA reconstruction error (linear autoencoder proxy).
    try:
        pca = PCA(n_components=0.95, random_state=random_state).fit(X_fit)
        recon = pca.inverse_transform(pca.transform(X_all))
        record("PCA_recon_error", np.sum((X_all - recon) ** 2, axis=1))
    except Exception as e:  # pragma: no cover
        logger.warning("PCA failed: %s", e)

    # Robust Mahalanobis distance (Elliptic Envelope).
    try:
        ee = EllipticEnvelope(
            contamination=config.CONTAMINATION, random_state=random_state
        ).fit(X_fit)
        record("EllipticEnvelope", ee.mahalanobis(X_all))
    except Exception as e:  # pragma: no cover
        logger.warning("EllipticEnvelope failed: %s", e)

    # One-Class SVM (fit on subsample; classic but O(n^2)).
    try:
        oc = OneClassSVM(kernel="rbf", gamma="scale", nu=config.CONTAMINATION).fit(X_fit)
        record("OneClassSVM", -oc.decision_function(X_all))
    except Exception as e:  # pragma: no cover
        logger.warning("OneClassSVM failed: %s", e)

    # Local Outlier Factor (novelty mode, fit on subsample).
    try:
        lof = LocalOutlierFactor(novelty=True, contamination=config.CONTAMINATION)
        lof.fit(X_fit)
        record("LocalOutlierFactor", -lof.score_samples(X_all))
    except Exception as e:  # pragma: no cover
        logger.warning("LocalOutlierFactor failed: %s", e)

    return pd.DataFrame(results).sort_values("pr_auc", ascending=False).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #
def plot_score_distribution(scores: np.ndarray, y_true: np.ndarray, path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    y_true = np.asarray(y_true).astype(bool)
    ax.hist(scores[~y_true], bins=80, alpha=0.6, label="normal", density=True)
    ax.hist(scores[y_true], bins=80, alpha=0.6, label="anomaly", density=True)
    ax.set_xlabel("anomaly score (higher = more anomalous)")
    ax.set_ylabel("density")
    ax.set_title("Anomaly-score distribution by class")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_pr_curve(y_true: np.ndarray, scores: np.ndarray, path) -> None:
    prec, rec, _ = precision_recall_curve(y_true, scores)
    ap = average_precision_score(y_true, scores)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(rec, prec, lw=2, label=f"AP = {ap:.3f}")
    ax.set_xlabel("recall")
    ax.set_ylabel("precision")
    ax.set_title("Precision-Recall (Isolation Forest vs composite label)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_model_comparison(results: pd.DataFrame, path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(results))
    ax.bar(x - 0.2, results["roc_auc"], width=0.4, label="ROC-AUC")
    ax.bar(x + 0.2, results["pr_auc"], width=0.4, label="PR-AUC")
    ax.set_xticks(x)
    ax.set_xticklabels(results["model"], rotation=30, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_title("Unsupervised model comparison (vs composite anomaly label)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_subtype_recall(recall_df: pd.DataFrame, path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(recall_df["subtype"], recall_df["recall"], color="#3b7dd8")
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("recall")
    ax.set_title("ML-layer-only recall by anomaly subtype (rules raise all to 1.0)")
    for y, (r, n) in enumerate(zip(recall_df["recall"], recall_df["n"])):
        ax.text(min(r + 0.02, 0.98), y, f"n={n}", va="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
