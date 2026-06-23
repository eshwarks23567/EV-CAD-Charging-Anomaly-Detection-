"""Robust data loading, validation and cleaning.

Real NOC telemetry is messy: columns can be missing, numbers can arrive as
strings, and sensors drop out. This module turns a raw CSV into a clean,
type-correct DataFrame while *recording* what it had to repair so that those
repairs can themselves become anomaly signals downstream.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

from . import config

logger = logging.getLogger(__name__)


def load_raw(path: str | Path) -> pd.DataFrame:
    """Read a charging-log CSV into a DataFrame without any cleaning."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")
    df = pd.read_csv(path)
    logger.info("Loaded %s rows x %s cols from %s", *df.shape, path.name)
    return df


def validate_schema(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure all expected columns exist, creating empty ones if not.

    Missing optional columns (e.g. ``message``) are added as NaN rather than
    raising, so the inference pipeline keeps working on partial feeds. Missing
    *required* numeric columns are also tolerated (filled with NaN) and handled
    later by imputation -- this is what makes the pipeline robust to schema
    drift in production.
    """
    df = df.copy()
    for col in config.EXPECTED_COLS:
        if col not in df.columns:
            logger.warning("Column '%s' missing from input -- filling with NaN", col)
            df[col] = np.nan
    return df


def clean(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Coerce types, parse timestamps and record per-row missingness.

    Returns
    -------
    clean_df : pd.DataFrame
        Type-correct frame. Numeric columns are floats (NaN where unparseable);
        ``timestamp`` is datetime; ids/message are strings.
    missing_mask : pd.DataFrame
        Boolean frame (same index) flagging which numeric cells were missing /
        unparseable *before* imputation. The feature layer turns the row-wise
        count into a ``n_missing`` feature, so dropouts become a learnable
        signal instead of silent NaNs.
    """
    df = validate_schema(df)
    df = df.copy()

    # Timestamp -> datetime (invalid -> NaT, tolerated downstream).
    df[config.TIME_COL] = pd.to_datetime(df[config.TIME_COL], errors="coerce")

    # Numeric channels -> float, tracking what was missing/unparseable.
    missing_mask = pd.DataFrame(index=df.index)
    for col in config.NUMERIC_COLS:
        coerced = pd.to_numeric(df[col], errors="coerce")
        missing_mask[col] = coerced.isna()
        df[col] = coerced

    # error_code: numeric, default 0 ("no error") when absent/unparseable.
    df[config.ERROR_COL] = (
        pd.to_numeric(df[config.ERROR_COL], errors="coerce").fillna(0).astype(int)
    )

    # Identifier / text columns -> string with safe fallbacks.
    for col in config.ID_COLS:
        df[col] = df[col].astype("string").fillna("UNKNOWN")
    df[config.MESSAGE_COL] = df[config.MESSAGE_COL].astype("string").fillna("")

    n_repaired = int(missing_mask.to_numpy().sum())
    if n_repaired:
        logger.info("Coerced/NaN-flagged %s numeric cells", n_repaired)

    return df, missing_mask


def load_clean(path: str | Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Convenience wrapper: ``load_raw`` -> ``clean``."""
    return clean(load_raw(path))
