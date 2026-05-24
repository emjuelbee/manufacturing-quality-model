"""
train.py
--------
Trains and evaluates multiple scikit-learn classifiers to predict product
quality (pass/fail) from manufacturing process variables.

Models compared:
  - Logistic Regression (baseline)
  - Random Forest
  - Gradient Boosting

Outputs:
  - outputs/model_comparison.png    — ROC curves + metric bar chart
  - outputs/feature_importance.png  — Random Forest & GB importances
  - outputs/confusion_matrices.png  — Confusion matrices for all models
  - outputs/best_model_report.txt   — Classification report for best model

Usage:
    python scripts/train.py --data data/manufacturing_process_data.csv
"""

import argparse
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path

from sklearn.model_selection   import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing     import StandardScaler
from sklearn.pipeline          import Pipeline
from sklearn.linear_model      import LogisticRegression
from sklearn.ensemble          import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics           import (
    roc_auc_score, roc_curve, classification_report,
    confusion_matrix, ConfusionMatrixDisplay,
    f1_score, precision_score, recall_score, accuracy_score,
)

warnings.filterwarnings("ignore")

NAVY     = "#1F3864"
LIGHT_BG = "#F7F9FC"
COLORS   = ["#2E86AB", "#E84855", "#F4A261"]
FEATURES = [
    "peak_temp_c", "ramp_rate_c_per_hr", "soak_time_hrs",
    "pitch_viscosity_cp", "green_density", "cycle_number",
    "ambient_humidity_pct", "electrode_diameter",
]
FEATURE_LABELS = {
    "peak_temp_c":          "Peak Temp (°C)",
    "ramp_rate_c_per_hr":   "Ramp Rate (°C/hr)",
    "soak_time_hrs":        "Soak Time (hrs)",
    "pitch_viscosity_cp":   "Pitch Viscosity (cP)",
    "green_density":        "Green Density (g/cm³)",
    "cycle_number":         "Cycle Number",
    "ambient_humidity_pct": "Ambient Humidity (%)",
    "electrode_diameter":   "Electrode Diam. (mm)",
}


def set_style():
    plt.rcParams.update({
        "figure.facecolor": LIGHT_BG,
        "axes.facecolor":   LIGHT_BG,
        "axes.spines.top":  False,
        "axes.spines.right":False,
        "font.family":      "sans-serif",
        "axes.titlesize":   11,
        "axes.labelsize":   10,
    })


def build_models():
    return {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf",    LogisticRegression(
                max_iter=500, random_state=42, class_weight="balanced",
            )),
        ]),
        "Random Forest": Pipeline([
            ("scaler", StandardScaler()),
            ("clf",    RandomForestClassifier(
                n_estimators=200, max_depth=8, min_samples_leaf=5,
                class_weight="balanced", random_state=42, n_jobs=-1,
            )),
        ]),
        "Gradient Boosting": Pipeline([
            ("scaler", StandardScaler()),
            ("clf",    GradientBoostingClassifier(
                n_estimators=200, max_depth=4, learning_rate=0.05,
                subsample=0.8, random_state=42,
            )),
        ]),
    }


def evaluate_models(models, X_train, X_test, y_train, y_test):
    results = {}
    for name, pipeline in models.items():
        pipeline.fit(X_train, y_train)
        y_pred  = pipeline.predict(X_test)
        y_proba = pipeline.predict_proba(X_test)[:, 1]

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv_auc = cross_val_score(pipeline, X_train, y_train,
                                 cv=cv, scoring="roc_auc")

        results[name] = {
            "pipeline":  pipeline,
            "y_pred":    y_pred,
            "y_proba":   y_proba,
            "accuracy":  accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred),
            "recall":    recall_score(y_test, y_pred),
            "f1":        f1_score(y_test, y_pred),
            "roc_auc":   roc_auc_score(y_test, y_proba),
            "cv_auc_mean": cv_auc.mean(),
            "cv_auc_std":  cv_auc.std(),
        }
        print(f"  {name:22s}  AUC={results[name]['roc_auc']:.3f}  "
              f"F1={results[name]['f1']:.3f}  "
              f"CV-AUC={cv_auc.mean():.3f}±{cv_auc.std():.3f}")
    return results


def plot_model_comparison(results, y_test, out_dir):
    fig = plt.figure(figsize=(14, 5))
    gs  = gridspec.GridSpec(1, 2, figure=fig, wspace=0.35)

    # ── ROC curves ──
    ax1 = fig.add_subplot(gs[0])
    for (name, res), color in zip(results.items(), COLORS):
        fpr, tpr, _ = roc_curve(y_test, res["y_proba"])
        ax1.plot(fpr, tpr, color=color, linewidth=2,
                 label=f"{name} (AUC={res['roc_auc']:.3f})")
    ax1.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.4)
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate")
    ax1.set_title("ROC Curves — Model Comparison", fontweight="bold", color=NAVY)
    ax1.legend(frameon=False, fontsize=9)

    # ── Metric bars ──
    ax2   = fig.add_subplot(gs[1])
    metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    x     = np.arange(len(metrics))
    width = 0.25
    for i, (name, res) in enumerate(results.items()):
        vals = [res[m] for m in metrics]
        bars = ax2.bar(x + i * width, vals, width, label=name,
                       color=COLORS[i], alpha=0.85)
    ax2.set_xticks(x + width)
    ax2.set_xticklabels(["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"],
                        fontsize=9)
    ax2.set_ylim(0, 1.1)
    ax2.set_title("Evaluation Metrics by Model", fontweight="bold", color=NAVY)
    ax2.legend(frameon=False, fontsize=9)
    ax2.axhline(0.8, color=NAVY, linestyle=":", linewidth=1, alpha=0.4)

    fig.suptitle("Model Comparison — Defect Prediction",
                 fontsize=13, fontweight="bold", color=NAVY)
    fig.savefig(out_dir / "model_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved model_comparison.png")


def plot_feature_importances(results, out_dir):
    tree_models = {k: v for k, v in results.items()
                   if k in ("Random Forest", "Gradient Boosting")}

    fig, axes = plt.subplots(1, len(tree_models), figsize=(14, 5))
    if len(tree_models) == 1:
        axes = [axes]

    for ax, (name, res) in zip(axes, tree_models.items()):
        clf         = res["pipeline"].named_steps["clf"]
        importances = clf.feature_importances_
        order       = np.argsort(importances)
        labels      = [FEATURE_LABELS[FEATURES[i]] for i in order]
        color       = COLORS[list(results.keys()).index(name)]

        ax.barh(labels, importances[order], color=color, alpha=0.85)
        ax.set_title(f"{name}\nFeature Importances", fontweight="bold", color=NAVY)
        ax.set_xlabel("Importance")

    fig.suptitle("What Drives Defects? Feature Importances",
                 fontsize=13, fontweight="bold", color=NAVY)
    fig.tight_layout()
    fig.savefig(out_dir / "feature_importance.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved feature_importance.png")


def plot_confusion_matrices(results, y_test, out_dir):
    n    = len(results)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4))

    for ax, (name, res), color in zip(axes, results.items(), COLORS):
        cm   = confusion_matrix(y_test, res["y_pred"])
        disp = ConfusionMatrixDisplay(cm, display_labels=["Defect", "Pass"])
        disp.plot(ax=ax, colorbar=False, cmap="Blues")
        ax.set_title(name, fontweight="bold", color=NAVY)

    fig.suptitle("Confusion Matrices", fontsize=13, fontweight="bold", color=NAVY)
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrices.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved confusion_matrices.png")


def save_best_report(results, y_test, out_dir):
    best_name = max(results, key=lambda k: results[k]["roc_auc"])
    best      = results[best_name]
    report    = classification_report(y_test, best["y_pred"],
                                      target_names=["Defect", "Pass"])
    text = (
        f"Best Model: {best_name}\n"
        f"{'='*50}\n"
        f"ROC-AUC : {best['roc_auc']:.4f}\n"
        f"F1 Score: {best['f1']:.4f}\n"
        f"CV-AUC  : {best['cv_auc_mean']:.4f} ± {best['cv_auc_std']:.4f}\n\n"
        f"Classification Report:\n{report}"
    )
    path = out_dir / "best_model_report.txt"
    path.write_text(text)
    print(f"  Saved best_model_report.txt  [{best_name}]")
    return best_name


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",      type=str,
                        default="data/manufacturing_process_data.csv")
    parser.add_argument("--test_size", type=float, default=0.2)
    parser.add_argument("--out",       type=str,   default="outputs")
    args = parser.parse_args()

    df      = pd.read_csv(args.data)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    X = df[FEATURES]
    y = df["quality_pass"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, stratify=y, random_state=42
    )
    print(f"Train: {len(X_train):,}  |  Test: {len(X_test):,}")

    set_style()
    models  = build_models()
    print("Training models...")
    results = evaluate_models(models, X_train, X_test, y_train, y_test)

    print("Saving plots...")
    plot_model_comparison(results, y_test, out_dir)
    plot_feature_importances(results, out_dir)
    plot_confusion_matrices(results, y_test, out_dir)
    best = save_best_report(results, y_test, out_dir)
    print(f"\nDone. Best model: {best}")


if __name__ == "__main__":
    main()
