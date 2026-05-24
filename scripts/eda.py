"""
eda.py
------
Exploratory data analysis for the synthetic manufacturing process dataset.
Produces publication-ready plots saved to outputs/.

Usage:
    python scripts/eda.py --data data/manufacturing_process_data.csv
"""

import argparse
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path

warnings.filterwarnings("ignore")

PALETTE   = {"pass": "#2E86AB", "fail": "#E84855"}
NAVY      = "#1F3864"
LIGHT_BG  = "#F7F9FC"
FEATURES  = [
    "peak_temp_c", "ramp_rate_c_per_hr", "soak_time_hrs",
    "pitch_viscosity_cp", "green_density", "cycle_number",
    "ambient_humidity_pct", "electrode_diameter",
]
LABELS = {
    "peak_temp_c":          "Peak Temp (°C)",
    "ramp_rate_c_per_hr":   "Ramp Rate (°C/hr)",
    "soak_time_hrs":        "Soak Time (hrs)",
    "pitch_viscosity_cp":   "Pitch Viscosity (cP)",
    "green_density":        "Green Density (g/cm³)",
    "cycle_number":         "Cycle Number",
    "ambient_humidity_pct": "Ambient Humidity (%)",
    "electrode_diameter":   "Electrode Diameter (mm)",
}


def set_style():
    plt.rcParams.update({
        "figure.facecolor": LIGHT_BG,
        "axes.facecolor":   LIGHT_BG,
        "axes.spines.top":  False,
        "axes.spines.right":False,
        "axes.labelcolor":  "#333333",
        "xtick.color":      "#555555",
        "ytick.color":      "#555555",
        "font.family":      "sans-serif",
        "axes.titlesize":   11,
        "axes.labelsize":   10,
    })


def plot_class_balance(df: pd.DataFrame, out_dir: Path):
    counts = df["quality_pass"].value_counts().sort_index()
    labels = ["Defect (0)", "Pass (1)"]
    colors = [PALETTE["fail"], PALETTE["pass"]]

    fig, ax = plt.subplots(figsize=(5, 4))
    bars = ax.bar(labels, counts.values, color=colors, width=0.5, edgecolor="white")
    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 20,
                f"{val:,}\n({val/len(df)*100:.1f}%)",
                ha="center", va="bottom", fontsize=10, color="#333333")
    ax.set_title("Class Balance: Pass vs. Defect", fontweight="bold", color=NAVY)
    ax.set_ylabel("Count")
    ax.set_ylim(0, counts.max() * 1.2)
    fig.tight_layout()
    fig.savefig(out_dir / "01_class_balance.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved 01_class_balance.png")


def plot_feature_distributions(df: pd.DataFrame, out_dir: Path):
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    axes = axes.flatten()

    pass_df = df[df["quality_pass"] == 1]
    fail_df = df[df["quality_pass"] == 0]

    for ax, feat in zip(axes, FEATURES):
        bins = 30
        ax.hist(fail_df[feat], bins=bins, alpha=0.6, color=PALETTE["fail"],
                label="Defect", density=True)
        ax.hist(pass_df[feat], bins=bins, alpha=0.6, color=PALETTE["pass"],
                label="Pass",   density=True)
        ax.set_title(LABELS[feat], fontweight="bold", color=NAVY)
        ax.set_xlabel("")
        ax.set_ylabel("Density" if ax == axes[0] else "")

    axes[0].legend(frameon=False)
    fig.suptitle("Feature Distributions by Quality Outcome",
                 fontsize=13, fontweight="bold", color=NAVY, y=1.01)
    fig.tight_layout()
    fig.savefig(out_dir / "02_feature_distributions.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved 02_feature_distributions.png")


def plot_defect_rate_by_feature(df: pd.DataFrame, out_dir: Path):
    """Bin continuous features and plot defect rate per bin."""
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    axes = axes.flatten()

    continuous = [f for f in FEATURES if f != "electrode_diameter"]
    categorical = ["electrode_diameter"]

    for ax, feat in zip(axes, continuous):
        df["_bin"] = pd.cut(df[feat], bins=10)
        rates = df.groupby("_bin", observed=True)["quality_pass"].apply(
            lambda x: (1 - x.mean()) * 100
        )
        bin_centers = [iv.mid for iv in rates.index]
        ax.plot(bin_centers, rates.values, color=PALETTE["fail"],
                linewidth=2, marker="o", markersize=4)
        ax.axhline(y=(1 - df["quality_pass"].mean()) * 100,
                   color=NAVY, linestyle="--", linewidth=1, alpha=0.5, label="Overall")
        ax.set_title(LABELS[feat], fontweight="bold", color=NAVY)
        ax.set_ylabel("Defect Rate (%)")
        ax.set_ylim(0, 60)

    # Categorical: electrode diameter
    ax = axes[len(continuous)]
    rates = df.groupby("electrode_diameter")["quality_pass"].apply(
        lambda x: (1 - x.mean()) * 100
    )
    ax.bar(rates.index.astype(str), rates.values,
           color=PALETTE["fail"], alpha=0.8, width=0.5)
    ax.set_title(LABELS["electrode_diameter"], fontweight="bold", color=NAVY)
    ax.set_ylabel("Defect Rate (%)")
    ax.set_xlabel("Diameter (mm)")

    for ax in axes[len(continuous)+1:]:
        ax.set_visible(False)

    df.drop(columns=["_bin"], inplace=True)
    fig.suptitle("Defect Rate by Process Variable",
                 fontsize=13, fontweight="bold", color=NAVY, y=1.01)
    fig.tight_layout()
    fig.savefig(out_dir / "03_defect_rate_by_feature.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved 03_defect_rate_by_feature.png")


def plot_correlation_heatmap(df: pd.DataFrame, out_dir: Path):
    corr = df[FEATURES + ["quality_pass"]].corr()

    fig, ax = plt.subplots(figsize=(9, 7))
    cols = corr.columns.tolist()
    n = len(cols)
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    nice = [LABELS.get(c, c) for c in cols]
    ax.set_xticklabels(nice, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(nice, fontsize=9)

    for i in range(n):
        for j in range(n):
            val = corr.values[i, j]
            color = "white" if abs(val) > 0.5 else "#333333"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    fontsize=7, color=color)

    plt.colorbar(im, ax=ax, fraction=0.03)
    ax.set_title("Correlation Matrix — Process Variables & Quality Outcome",
                 fontweight="bold", color=NAVY, pad=12)
    fig.tight_layout()
    fig.savefig(out_dir / "04_correlation_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved 04_correlation_heatmap.png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str,
                        default="data/manufacturing_process_data.csv")
    parser.add_argument("--out",  type=str, default="outputs")
    args = parser.parse_args()

    df      = pd.read_csv(args.data)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    set_style()
    print("Running EDA...")
    plot_class_balance(df, out_dir)
    plot_feature_distributions(df, out_dir)
    plot_defect_rate_by_feature(df, out_dir)
    plot_correlation_heatmap(df, out_dir)
    print("EDA complete.")


if __name__ == "__main__":
    main()
