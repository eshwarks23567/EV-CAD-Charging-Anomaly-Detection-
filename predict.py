"""Lightweight inference CLI.

Usage:
    python predict.py --input new_logs.csv --output predictions.csv

Loads a charging-log CSV, applies the exact same cleaning + feature engineering
used in training, runs the saved hybrid detector, and writes the input rows back
out with three appended columns:

    is_anomaly      -- 0 / 1   (the required flag)
    anomaly_score   -- continuous score, higher = more anomalous (for triage)
    anomaly_reason  -- why it was flagged (rule names and/or statistical_outlier)

The model artifact is produced by train.py and loaded from artifacts/model.joblib
by default. The script is dependency-light and side-effect free apart from
writing the output CSV.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

from src import config
from src.data import clean, load_raw
from src.model import AnomalyDetector

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("predict")


def run(input_path: str, output_path: str, model_path: str) -> pd.DataFrame:
    """Score one CSV file and write predictions. Returns the output frame."""
    detector = AnomalyDetector.load(model_path)

    raw = load_raw(input_path)
    clean_df, missing_mask = clean(raw)

    preds = detector.predict(clean_df, missing_mask)

    # Append predictions to the *original* rows so nothing is lost.
    out = raw.copy()
    out[config.OUTPUT_LABEL_COL] = preds[config.OUTPUT_LABEL_COL].to_numpy()
    out[config.OUTPUT_SCORE_COL] = preds[config.OUTPUT_SCORE_COL].round(5).to_numpy()
    out[config.OUTPUT_REASON_COL] = preds[config.OUTPUT_REASON_COL].to_numpy()

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_path, index=False)

    n_anom = int(out[config.OUTPUT_LABEL_COL].sum())
    logger.info(
        "Scored %s rows -> %s anomalies (%.2f%%). Written to %s",
        len(out), n_anom, 100 * n_anom / max(len(out), 1), output_path,
    )
    return out


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Flag anomalous EV charging events in a CSV log."
    )
    ap.add_argument("--input", required=True, help="path to input charging-log CSV")
    ap.add_argument("--output", required=True, help="path for the output predictions CSV")
    ap.add_argument(
        "--model", default=str(config.ARTIFACT_PATH),
        help="path to the trained model artifact (default: artifacts/model.joblib)",
    )
    args = ap.parse_args()

    try:
        run(args.input, args.output, args.model)
    except FileNotFoundError as e:
        logger.error("%s", e)
        return 1
    except Exception as e:  # pragma: no cover
        logger.exception("Inference failed: %s", e)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
