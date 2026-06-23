"""Interpretable rule layer.

These checks encode hard physical / protocol facts about a charging event. They
are deterministic, need no training, and give a NOC operator a human-readable
reason for every flag. In the hybrid detector they guarantee 100 % recall on
unambiguous faults (impossible readings, system error codes), leaving the
Isolation Forest to find the *subtle* multivariate outliers the rules miss.

Each rule returns a boolean mask; ``apply_rules`` combines them into an overall
flag plus a ``;``-joined reason string.
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

from . import config


def _rule_masks(df: pd.DataFrame) -> Dict[str, pd.Series]:
    """Return a named boolean mask for each physical/protocol violation."""
    v = pd.to_numeric(df["voltage"], errors="coerce")
    i = pd.to_numeric(df["current"], errors="coerce")
    p = pd.to_numeric(df["power_kw"], errors="coerce")
    t = pd.to_numeric(df["temperature_c"], errors="coerce")
    ec = pd.to_numeric(df.get(config.ERROR_COL, 0), errors="coerce").fillna(0)

    apparent = v * i / 1000.0
    power_resid = (p - apparent).abs()

    return {
        "system_fault": ec != 0,
        "negative_power": p < 0,
        "zero_current": (i <= 0) & (p.abs() > 0.05),
        "voltage_out_of_range": (v < config.VOLTAGE_MIN) | (v > config.VOLTAGE_MAX),
        "temperature_out_of_range": (t < config.TEMP_MIN) | (t > config.TEMP_MAX),
        "metering_inconsistency": power_resid > config.POWER_RESIDUAL_TOL,
    }


def apply_rules(df: pd.DataFrame) -> pd.DataFrame:
    """Evaluate every rule and summarise.

    Returns a DataFrame (aligned to ``df.index``) with one boolean column per
    rule plus:
        * ``rule_flag``   -- True if any rule fired
        * ``rule_reason`` -- ``;``-joined names of the rules that fired
    """
    masks = _rule_masks(df)
    result = pd.DataFrame(masks).fillna(False)
    result["rule_flag"] = result.any(axis=1)

    # Concatenate the names of whichever rules fired into a readable reason.
    # Done with vectorised string ops (no per-row Python loop) so it scales.
    reason = pd.Series("", index=df.index, dtype=object)
    for name in masks:
        addition = np.where(result[name], name + ";", "")
        reason = reason + addition
    result["rule_reason"] = reason.str.rstrip(";")
    return result
