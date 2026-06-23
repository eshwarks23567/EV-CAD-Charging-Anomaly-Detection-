"""Feature engineering.

The most important modelling decision in this project lives here. Raw sensor
columns alone do not separate anomalies well, because faults hide in the
*relationships* between channels (power should equal V x I; energy should equal
power x time) and relative to each station's own baseline. We therefore derive:

  * Physics residuals -- how far reported power/energy drift from what the other
    channels imply. These are the single strongest anomaly signals in the data.
  * Station-relative robust z-scores -- each reading scored against its own
    station's median/MAD, so a value that is normal globally but abnormal for a
    given station is still caught (and so per-station calibration differences do
    not create false positives).
  * Time-of-day / day-of-week -- cheap context for load-pattern anomalies.
  * Missingness count -- sensor dropouts become an explicit signal.

``FeatureEngineer`` is a small stateful transformer (fit/transform) so the exact
same station baselines learned at training time are reused at inference.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd

from . import config

# Final ordered list of columns fed to the ML model.
FEATURE_COLUMNS = [
    # raw channels
    "voltage",
    "current",
    "power_kw",
    "temperature_c",
    "duration_sec",
    "energy_kwh",
    # physics-derived
    "apparent_power",
    "power_residual",
    "abs_power_residual",
    "energy_residual",
    "abs_energy_residual",
    "energy_per_sec",
    # station-relative robustness
    "voltage_z",
    "power_z",
    "temp_z",
    # temporal context
    "hour",
    "dayofweek",
    # data-quality signal
    "n_missing",
]

_MAD_SCALE = 1.4826  # makes MAD a consistent estimator of std for normal data
_EPS = 1e-9


class FeatureEngineer:
    """Stateful feature builder.

    State learned in :meth:`fit`:
        * ``station_stats_`` -- per-station median & MAD for voltage / power /
          temperature, used to compute station-relative z-scores.
        * ``global_stats_`` -- fallback median & MAD for unseen stations.
    """

    def __init__(self) -> None:
        self.station_stats_: Dict[str, Dict[str, float]] = {}
        self.global_stats_: Dict[str, float] = {}
        self._fitted = False

    # ------------------------------------------------------------------ #
    # Stateless derived columns (used by both fit and transform)
    # ------------------------------------------------------------------ #
    @staticmethod
    def _basic_derived(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        # Apparent power from raw channels; the meter's power_kw should match it.
        out["apparent_power"] = out["voltage"] * out["current"] / 1000.0
        out["power_residual"] = out["power_kw"] - out["apparent_power"]
        out["abs_power_residual"] = out["power_residual"].abs()

        # Energy implied by integrating power over the event duration.
        out["energy_expected"] = out["power_kw"] * out["duration_sec"] / 3600.0
        out["energy_residual"] = out["energy_kwh"] - out["energy_expected"]
        out["abs_energy_residual"] = out["energy_residual"].abs()

        # Average delivery rate; guards against divide-by-zero on bad durations.
        out["energy_per_sec"] = out["energy_kwh"] / out["duration_sec"].clip(lower=1)

        # Temporal context (NaT-safe: fillna keeps inference robust).
        ts = out[config.TIME_COL]
        out["hour"] = ts.dt.hour.fillna(-1).astype(float)
        out["dayofweek"] = ts.dt.dayofweek.fillna(-1).astype(float)
        return out

    @staticmethod
    def _robust_stats(series: pd.Series) -> Dict[str, float]:
        med = float(series.median())
        mad = float((series - med).abs().median()) * _MAD_SCALE
        return {"median": med, "mad": mad if mad > _EPS else 1.0}

    # ------------------------------------------------------------------ #
    # Fit / transform
    # ------------------------------------------------------------------ #
    def fit(self, df: pd.DataFrame) -> "FeatureEngineer":
        """Learn station-relative baselines from (assumed mostly-normal) data."""
        derived = self._basic_derived(df)
        for ch in ("voltage", "power_kw", "temperature_c"):
            self.global_stats_[ch] = self._robust_stats(derived[ch].dropna())

        for station, grp in derived.groupby(config.ID_COLS[0]):  # station_id
            self.station_stats_[str(station)] = {
                ch: self._robust_stats(grp[ch].dropna())
                for ch in ("voltage", "power_kw", "temperature_c")
            }
        self._fitted = True
        return self

    def _station_z(self, df: pd.DataFrame, channel: str) -> pd.Series:
        """Robust z-score of ``channel`` against each row's station baseline."""
        g = self.global_stats_[channel]

        def stat_for(station: str, key: str) -> float:
            return self.station_stats_.get(str(station), {}).get(channel, g)[key]

        stations = df[config.ID_COLS[0]].astype(str)
        med = stations.map(lambda s: stat_for(s, "median"))
        mad = stations.map(lambda s: stat_for(s, "mad"))
        return (df[channel] - med.to_numpy()) / mad.to_numpy()

    def transform(
        self, df: pd.DataFrame, missing_mask: Optional[pd.DataFrame] = None
    ) -> pd.DataFrame:
        """Return a DataFrame containing exactly ``FEATURE_COLUMNS``."""
        if not self._fitted:
            raise RuntimeError("FeatureEngineer.transform called before fit().")

        out = self._basic_derived(df)
        out["voltage_z"] = self._station_z(out, "voltage")
        out["power_z"] = self._station_z(out, "power_kw")
        out["temp_z"] = self._station_z(out, "temperature_c")

        if missing_mask is not None:
            out["n_missing"] = missing_mask.sum(axis=1).astype(float)
        else:
            out["n_missing"] = out[config.NUMERIC_COLS].isna().sum(axis=1).astype(float)

        return out[FEATURE_COLUMNS]

    def fit_transform(
        self, df: pd.DataFrame, missing_mask: Optional[pd.DataFrame] = None
    ) -> pd.DataFrame:
        return self.fit(df).transform(df, missing_mask)
