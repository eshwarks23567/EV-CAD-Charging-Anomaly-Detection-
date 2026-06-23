"""Exploratory data analysis.

Run:  python eda.py [--data charging_logs.csv]

Prints the key statistics that drive the modelling decisions and writes figures
to reports/figures/. Kept deliberately lightweight so it doubles as a sanity
check on any new data drop.
"""
from __future__ import annotations

import argparse
import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config
from src.data import load_clean
from src.features import FeatureEngineer

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")


def main(data_path: str) -> None:
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    df, missing = load_clean(data_path)

    print("\n=== SHAPE ===", df.shape)
    print("stations:", df[config.ID_COLS[0]].nunique(),
          "| sessions:", df["session_id"].nunique())
    print("time span:", df[config.TIME_COL].min(), "->", df[config.TIME_COL].max())

    print("\n=== NUMERIC SUMMARY ===")
    print(df[config.NUMERIC_COLS].describe().T.round(3))

    print("\n=== ERROR CODE COUNTS ===")
    print(df[config.ERROR_COL].value_counts().head(10))
    n_fault = int((df[config.ERROR_COL] != 0).sum())
    print(f"system faults: {n_fault} ({100*n_fault/len(df):.2f}%)")

    # Physics residuals via the shared feature engineer.
    fe = FeatureEngineer().fit(df)
    feats = fe.transform(df, missing)
    print("\n=== PHYSICS RESIDUALS ===")
    print("|power - V*I/1000| > 0.5 :", int((feats["abs_power_residual"] > 0.5).sum()))
    print("|energy residual| > 0.05 :", int((feats["abs_energy_residual"] > 0.05).sum()))

    # ---- Figures -------------------------------------------------------- #
    # 1. Sensor distributions
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, col in zip(axes.ravel(), config.NUMERIC_COLS):
        ax.hist(df[col].dropna(), bins=80, color="#3b7dd8")
        ax.set_title(col)
        ax.set_yscale("log")
    fig.suptitle("Sensor channel distributions (log-count; note heavy tails)")
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "01_distributions.png", dpi=120)
    plt.close(fig)

    # 2. Correlation heatmap
    corr = df[config.NUMERIC_COLS].corr()
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(config.NUMERIC_COLS)))
    ax.set_xticklabels(config.NUMERIC_COLS, rotation=45, ha="right")
    ax.set_yticks(range(len(config.NUMERIC_COLS)))
    ax.set_yticklabels(config.NUMERIC_COLS)
    for i in range(len(config.NUMERIC_COLS)):
        for j in range(len(config.NUMERIC_COLS)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, fraction=0.046)
    ax.set_title("Correlation of raw sensor channels")
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "02_correlation.png", dpi=120)
    plt.close(fig)

    # 3. Reported vs computed power (the metering-consistency view)
    sample = df.sample(min(8000, len(df)), random_state=config.RANDOM_STATE)
    calc = sample["voltage"] * sample["current"] / 1000.0
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(calc, sample["power_kw"], s=4, alpha=0.3)
    lim = [min(calc.min(), sample["power_kw"].min()), max(calc.max(), sample["power_kw"].max())]
    ax.plot(lim, lim, "r--", lw=1, label="power = V*I/1000")
    ax.set_xlabel("computed power  V*I/1000  (kW)")
    ax.set_ylabel("reported power_kw (kW)")
    ax.set_title("Reported vs computed power (off-diagonal = metering anomaly)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "03_power_consistency.png", dpi=120)
    plt.close(fig)

    # 4. Hourly event volume
    by_hour = df.groupby(df[config.TIME_COL].dt.hour).size()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(by_hour.index, by_hour.values, color="#3b7dd8")
    ax.set_xlabel("hour of day")
    ax.set_ylabel("event count")
    ax.set_title("Event volume by hour")
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "04_hourly_volume.png", dpi=120)
    plt.close(fig)

    print(f"\nFigures written to {config.FIGURES_DIR}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="EDA for charging-log anomaly detection")
    ap.add_argument("--data", default=str(config.DATA_PATH), help="path to charging logs CSV")
    main(ap.parse_args().data)
