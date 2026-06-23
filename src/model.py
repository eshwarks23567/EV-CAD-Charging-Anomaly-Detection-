"""Hybrid anomaly detector: Isolation Forest + interpretable rules.

Design rationale
----------------
The data contains two very different kinds of anomaly:

1. **Hard faults** -- impossible sensor readings (negative power, zero current),
   out-of-range voltage/temperature, metering inconsistencies, and rows carrying
   a non-zero ``error_code``. These are caught with certainty by the rule layer.
2. **Subtle statistical outliers** -- readings that are individually plausible
   but jointly unusual (e.g. a voltage/current/temperature combination that no
   healthy station produces). These need a multivariate, unsupervised model.

We combine both. The Isolation Forest is trained **semi-supervised**: it only
sees rows that pass every rule (the "presumed-normal" manifold), so it learns
what healthy operation looks like and flags departures from it. The final
``is_anomaly`` decision is ``rule_flag OR ml_flag``.

Isolation Forest is chosen over One-Class SVM / LOF because it scales linearly
to hundreds of thousands of rows, has O(1)-ish inference, needs no distance
matrix, and exposes a smooth anomaly score for threshold tuning -- all of which
matter for a real NOC ingesting high-volume telemetry. (``evaluate.py`` reports
the empirical comparison that backs this choice.)
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import config, rules
from .features import FEATURE_COLUMNS, FeatureEngineer

logger = logging.getLogger(__name__)


@dataclass
class AnomalyDetector:
    """End-to-end detector: features -> impute -> scale -> Isolation Forest (+ rules)."""

    contamination: float = config.CONTAMINATION
    n_estimators: int = config.N_ESTIMATORS
    random_state: int = config.RANDOM_STATE

    # Learned state (populated by ``fit``).
    fe_: FeatureEngineer = field(default=None, repr=False)
    pipeline_: Pipeline = field(default=None, repr=False)
    threshold_: float = field(default=None, repr=False)
    feature_columns_: list = field(default_factory=lambda: list(FEATURE_COLUMNS))

    # ------------------------------------------------------------------ #
    # Training
    # ------------------------------------------------------------------ #
    def fit(
        self,
        df: pd.DataFrame,
        missing_mask: Optional[pd.DataFrame] = None,
        semi_supervised: bool = True,
    ) -> "AnomalyDetector":
        """Fit the feature baselines and the Isolation Forest.

        Parameters
        ----------
        df : cleaned event DataFrame (output of ``data.clean``).
        missing_mask : optional per-cell missingness from ``data.clean``.
        semi_supervised : if True, train the forest only on rows that pass every
            rule (the clean manifold). This sharpens the score on subtle outliers.
        """
        self.fe_ = FeatureEngineer().fit(df)
        X = self.fe_.transform(df, missing_mask)

        if semi_supervised:
            rule_flag = rules.apply_rules(df)["rule_flag"].to_numpy()
            train_mask = ~rule_flag
            # Guard against pathological inputs where everything tripped a rule.
            if train_mask.sum() < max(100, int(0.5 * len(df))):
                logger.warning(
                    "Only %s/%s rows are rule-clean; training on all rows instead.",
                    int(train_mask.sum()), len(df),
                )
                train_mask = np.ones(len(df), dtype=bool)
        else:
            train_mask = np.ones(len(df), dtype=bool)

        self.pipeline_ = Pipeline(
            steps=[
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
                (
                    "iforest",
                    IsolationForest(
                        n_estimators=self.n_estimators,
                        contamination=self.contamination,
                        random_state=self.random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
        self.pipeline_.fit(X[train_mask])

        # Default threshold: the (1 - contamination) quantile of the *full*
        # training score distribution. train.py may override it with a value
        # tuned against held-out labels via ``set_threshold``.
        scores = self._raw_scores(X)
        self.threshold_ = float(np.quantile(scores, 1.0 - self.contamination))
        logger.info(
            "Fitted Isolation Forest on %s rows; default threshold=%.4f",
            int(train_mask.sum()), self.threshold_,
        )
        return self

    # ------------------------------------------------------------------ #
    # Scoring
    # ------------------------------------------------------------------ #
    def _raw_scores(self, X: pd.DataFrame) -> np.ndarray:
        """Continuous anomaly score; higher = more anomalous."""
        # score_samples: higher = more normal -> negate so higher = more anomalous.
        return -self.pipeline_.score_samples(X)

    def score(
        self, df: pd.DataFrame, missing_mask: Optional[pd.DataFrame] = None
    ) -> np.ndarray:
        """Return the ML anomaly score for each row of ``df``."""
        self._check_fitted()
        X = self.fe_.transform(df, missing_mask)
        return self._raw_scores(X)

    def set_threshold(self, threshold: float) -> None:
        self.threshold_ = float(threshold)

    def predict(
        self, df: pd.DataFrame, missing_mask: Optional[pd.DataFrame] = None
    ) -> pd.DataFrame:
        """Run the full hybrid detector.

        Returns a DataFrame (aligned to ``df.index``) with:
            anomaly_score  -- continuous ML score (higher = more anomalous)
            ml_flag        -- score >= tuned threshold
            rule_flag      -- any physical/protocol rule fired
            is_anomaly     -- ml_flag OR rule_flag (0/1)
            anomaly_reason -- rule names and/or 'statistical_outlier'
        """
        self._check_fitted()
        score = self.score(df, missing_mask)
        rule_df = rules.apply_rules(df)

        ml_flag = score >= self.threshold_
        rule_flag = rule_df["rule_flag"].to_numpy()
        is_anom = ml_flag | rule_flag

        reason = rule_df["rule_reason"].copy()
        ml_only = ml_flag & ~rule_flag
        reason = reason.mask(
            ml_only,
            np.where(reason == "", "statistical_outlier", reason + ";statistical_outlier"),
        )

        return pd.DataFrame(
            {
                config.OUTPUT_SCORE_COL: score,
                "ml_flag": ml_flag.astype(int),
                "rule_flag": rule_flag.astype(int),
                config.OUTPUT_LABEL_COL: is_anom.astype(int),
                config.OUTPUT_REASON_COL: reason.to_numpy(),
            },
            index=df.index,
        )

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #
    def save(self, path: str | Path = config.ARTIFACT_PATH) -> Path:
        self._check_fitted()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        logger.info("Saved detector -> %s", path)
        return path

    @staticmethod
    def load(path: str | Path = config.ARTIFACT_PATH) -> "AnomalyDetector":
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(
                f"Model artifact not found at {path}. Run train.py first."
            )
        return joblib.load(path)

    def _check_fitted(self) -> None:
        if self.pipeline_ is None or self.fe_ is None:
            raise RuntimeError("Detector is not fitted. Call fit() or load().")
