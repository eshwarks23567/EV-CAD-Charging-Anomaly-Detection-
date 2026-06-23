"""Train and evaluate the anomaly detector, then save a deployable artifact.

Run:  python train.py [--data charging_logs.csv] [--no-compare]

Pipeline
--------
1. Load + clean the raw logs.
2. Split by *session* (not by row) so no session leaks across train/test.
3. Fit the hybrid detector semi-supervised on the training split.
4. Calibrate the ML threshold against held-out proxy labels.
5. Evaluate on the test split: score AUCs, hybrid precision/recall/F1,
   per-subtype recall, and a comparison against other unsupervised models.
6. Refit on ALL data and persist the artifact used by predict.py.
"""
from __future__ import annotations

import argparse
import json
import logging

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from src import config, evaluate
from src.data import load_clean
from src.model import AnomalyDetector

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("train")


def session_split(df: pd.DataFrame, test_size: float, seed: int):
    """Index arrays for a session-grouped train/test split."""
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(gss.split(df, groups=df["session_id"]))
    return train_idx, test_idx


def main(args: argparse.Namespace) -> None:
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    df, missing = load_clean(args.data)
    labels = evaluate.make_eval_labels(df)

    # ---- 1. Session-grouped split ------------------------------------- #
    tr, te = session_split(df, args.test_size, config.RANDOM_STATE)
    df_tr, df_te = df.iloc[tr], df.iloc[te]
    miss_tr, miss_te = missing.iloc[tr], missing.iloc[te]
    y_tr, y_te = labels.iloc[tr], labels.iloc[te]
    logger.info("Train rows=%s  Test rows=%s", len(df_tr), len(df_te))

    # ---- 2. Fit detector on training split ---------------------------- #
    det = AnomalyDetector()
    det.fit(df_tr, miss_tr, semi_supervised=True)

    # ---- 3. Calibrate ML threshold on train proxy labels -------------- #
    tr_scores = det.score(df_tr, miss_tr)
    tuned = evaluate.tune_threshold(y_tr["y_composite"].to_numpy(), tr_scores)
    det.set_threshold(tuned["threshold"])
    logger.info("Tuned ML threshold=%.4f (train F1=%.3f)", tuned["threshold"], tuned["f1"])

    # ---- 4. Evaluate on the held-out test split ----------------------- #
    te_scores = det.score(df_te, miss_te)
    pred_te = det.predict(df_te, miss_te)

    auc_fault = evaluate.score_aucs(y_te["y_fault"].to_numpy(), te_scores)
    auc_comp = evaluate.score_aucs(y_te["y_composite"].to_numpy(), te_scores)

    hybrid_flag = pred_te[config.OUTPUT_LABEL_COL].to_numpy()
    comp_metrics = evaluate.threshold_metrics(y_te["y_composite"].to_numpy(), hybrid_flag)
    ml_only = evaluate.threshold_metrics(
        y_te["y_composite"].to_numpy(), pred_te["ml_flag"].to_numpy()
    )
    fault_recall = evaluate.threshold_metrics(y_te["y_fault"].to_numpy(), hybrid_flag)["recall"]
    # Subtype recall of the *ML layer alone* -- this is the informative, non-circular
    # view: which anomaly kinds the unsupervised model discovers without the rules.
    # (Hybrid recall on these is 1.0 by construction, since the rules define them.)
    sub_recall = evaluate.subtype_recall(pred_te["ml_flag"].to_numpy().astype(bool), y_te)

    print("\n================ TEST-SET RESULTS ================")
    print(f"ML score ROC-AUC  vs system faults     : {auc_fault['roc_auc']:.3f}  "
          "(~0.5 => sensor-invisible, needs rule layer)")
    print(f"ML score PR-AUC   vs system faults     : {auc_fault['pr_auc']:.3f}")
    print(f"ML score ROC-AUC  vs composite anomaly : {auc_comp['roc_auc']:.3f}")
    print(f"ML score PR-AUC   vs composite anomaly : {auc_comp['pr_auc']:.3f}")
    print("\nHybrid detector (rules OR ML) vs composite anomaly label:")
    print(f"  precision={comp_metrics['precision']:.3f}  recall={comp_metrics['recall']:.3f}"
          f"  F1={comp_metrics['f1']:.3f}  flagged={comp_metrics['n_flagged']}")
    print(f"  ML-only contribution: precision={ml_only['precision']:.3f} "
          f"recall={ml_only['recall']:.3f}")
    print(f"  Hybrid recall on independent system-fault label: {fault_recall:.3f}")
    print("\nML-LAYER-ONLY recall by anomaly subtype (rules raise each to 1.0):")
    print(sub_recall.to_string(index=False))

    # ---- 5. Figures --------------------------------------------------- #
    evaluate.plot_score_distribution(
        te_scores, y_te["y_composite"].to_numpy(),
        config.FIGURES_DIR / "05_score_distribution.png")
    evaluate.plot_pr_curve(
        y_te["y_composite"].to_numpy(), te_scores,
        config.FIGURES_DIR / "06_pr_curve.png")
    evaluate.plot_subtype_recall(sub_recall, config.FIGURES_DIR / "07_ml_subtype_recall.png")

    comparison = None
    if not args.no_compare:
        logger.info("Comparing unsupervised models (subsampled fit)...")
        pre = det.pipeline_[:-1]  # impute + scale
        X_tr_scaled = pre.transform(det.fe_.transform(df_tr, miss_tr))
        X_te_scaled = pre.transform(det.fe_.transform(df_te, miss_te))
        comparison = evaluate.compare_models(
            np.asarray(X_tr_scaled), np.asarray(X_te_scaled),
            y_te["y_composite"].to_numpy())
        print("\n================ MODEL COMPARISON (test) ================")
        print(comparison.to_string(index=False))
        evaluate.plot_model_comparison(comparison, config.FIGURES_DIR / "08_model_comparison.png")
        comparison.to_csv(config.ROOT / "reports" / "model_comparison.csv", index=False)

    # ---- 6. Refit on ALL data and persist ----------------------------- #
    logger.info("Refitting on full dataset for the deployable artifact...")
    final = AnomalyDetector()
    final.fit(df, missing, semi_supervised=True)
    all_scores = final.score(df, missing)
    final_tuned = evaluate.tune_threshold(labels["y_composite"].to_numpy(), all_scores)
    final.set_threshold(final_tuned["threshold"])
    final.save(config.ARTIFACT_PATH)

    # ---- Persist metrics --------------------------------------------- #
    metrics = {
        "n_rows": int(len(df)),
        "test_rows": int(len(df_te)),
        "auc_vs_system_fault": auc_fault,
        "auc_vs_composite": auc_comp,
        "hybrid_vs_composite": comp_metrics,
        "ml_only_vs_composite": ml_only,
        "hybrid_recall_on_system_fault": fault_recall,
        "tuned_ml_threshold_test": tuned["threshold"],
        "final_ml_threshold": final_tuned["threshold"],
        "subtype_recall": sub_recall.to_dict(orient="records"),
        "model_comparison": comparison.to_dict(orient="records") if comparison is not None else None,
    }
    with open(config.ROOT / "reports" / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    logger.info("Saved metrics -> reports/metrics.json and artifact -> %s", config.ARTIFACT_PATH)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Train EV charging anomaly detector")
    ap.add_argument("--data", default=str(config.DATA_PATH))
    ap.add_argument("--test-size", type=float, default=config.TEST_SIZE)
    ap.add_argument("--no-compare", action="store_true",
                    help="skip the (slower) multi-model comparison")
    main(ap.parse_args())
