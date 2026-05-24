"""Build the Jupyter notebook programmatically using nbformat."""
import nbformat as nbf
from pathlib import Path

nb = nbf.v4.new_notebook()
nb.metadata["kernelspec"] = {
    "display_name": "Python 3", "language": "python", "name": "python3"
}

def md(text): return nbf.v4.new_markdown_cell(text)
def code(text): return nbf.v4.new_code_cell(text)

nb.cells = [

# ── Title ──────────────────────────────────────────────────────────────────
md("""# Manufacturing Quality Prediction
### Predicting electrode pass/fail from bake furnace process variables

**Author:** Melanie Bryant  
**Tools:** Python · scikit-learn · pandas · matplotlib

---

## Background

In graphite electrode manufacturing, product quality is determined by the bake cycle —
a multi-hour process where green electrodes are heated to over 800 °C to carbonize
the pitch binder. Small deviations in temperature profile, raw material properties,
or equipment state can result in defects that are costly to rework or scrap.

This project builds a classification pipeline to predict whether an electrode will
**pass quality inspection** based on eight process variables recorded during baking.
The dataset is synthetic but reflects realistic industrial distributions and causal
relationships.

**Goal:** Identify which process variables drive defects and build a model that
flags high-risk electrodes early — enabling targeted process adjustments before
inspection.
"""),

# ── Setup ──────────────────────────────────────────────────────────────────
md("## 1. Setup & Data Loading"),
code("""\
import warnings
warnings.filterwarnings("ignore")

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

# Plot style
NAVY     = "#1F3864"
LIGHT_BG = "#F7F9FC"
COLORS   = ["#2E86AB", "#E84855", "#F4A261"]

plt.rcParams.update({
    "figure.facecolor": LIGHT_BG, "axes.facecolor": LIGHT_BG,
    "axes.spines.top": False, "axes.spines.right": False,
    "font.family": "sans-serif",
})

# Load data (generate first if needed: python scripts/generate_data.py)
df = pd.read_csv("../data/manufacturing_process_data.csv")
print(f"Dataset shape: {df.shape}")
df.head()
"""),

# ── EDA ────────────────────────────────────────────────────────────────────
md("""## 2. Exploratory Data Analysis

Before modeling, we want to understand the data: class balance, feature distributions,
and which variables show the strongest separation between pass and fail outcomes.
"""),

code("""\
# Summary statistics
df.describe().round(2)
"""),

code("""\
# Class balance
counts    = df["quality_pass"].value_counts().sort_index()
pass_rate = df["quality_pass"].mean() * 100

fig, ax = plt.subplots(figsize=(5, 4))
bars = ax.bar(["Defect (0)", "Pass (1)"], counts.values,
              color=["#E84855", "#2E86AB"], width=0.5, edgecolor="white")
for bar, val in zip(bars, counts.values):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 15,
            f"{val:,}  ({val/len(df)*100:.1f}%)",
            ha="center", va="bottom", fontsize=10)
ax.set_title("Class Balance: Pass vs. Defect", fontweight="bold", color=NAVY)
ax.set_ylabel("Count")
ax.set_ylim(0, counts.max() * 1.2)
plt.tight_layout()
plt.show()

print(f"Pass rate: {pass_rate:.1f}%  |  Defect rate: {100-pass_rate:.1f}%")
print("Note: imbalanced classes — we'll use class_weight='balanced' when training.")
"""),

code("""\
# Feature distributions: pass vs. defect
FEATURES = [
    "peak_temp_c", "ramp_rate_c_per_hr", "soak_time_hrs",
    "pitch_viscosity_cp", "green_density", "cycle_number",
    "ambient_humidity_pct", "electrode_diameter",
]
LABELS = {
    "peak_temp_c": "Peak Temp (°C)", "ramp_rate_c_per_hr": "Ramp Rate (°C/hr)",
    "soak_time_hrs": "Soak Time (hrs)", "pitch_viscosity_cp": "Pitch Viscosity (cP)",
    "green_density": "Green Density (g/cm³)", "cycle_number": "Cycle Number",
    "ambient_humidity_pct": "Ambient Humidity (%)", "electrode_diameter": "Diam. (mm)",
}

pass_df = df[df["quality_pass"] == 1]
fail_df = df[df["quality_pass"] == 0]

fig, axes = plt.subplots(2, 4, figsize=(16, 7))
for ax, feat in zip(axes.flatten(), FEATURES):
    ax.hist(fail_df[feat], bins=30, alpha=0.6, color="#E84855", label="Defect", density=True)
    ax.hist(pass_df[feat], bins=30, alpha=0.6, color="#2E86AB", label="Pass",   density=True)
    ax.set_title(LABELS[feat], fontweight="bold", color=NAVY)
axes[0,0].legend(frameon=False)
fig.suptitle("Feature Distributions by Quality Outcome",
             fontsize=13, fontweight="bold", color=NAVY)
plt.tight_layout()
plt.show()
"""),

code("""\
# Defect rate as a function of each continuous process variable
fig, axes = plt.subplots(2, 4, figsize=(16, 7))
continuous = [f for f in FEATURES if f != "electrode_diameter"]
overall_defect_rate = (1 - df["quality_pass"].mean()) * 100

for ax, feat in zip(axes.flatten(), continuous):
    df["_bin"] = pd.cut(df[feat], bins=10)
    rates = df.groupby("_bin", observed=True)["quality_pass"].apply(
        lambda x: (1 - x.mean()) * 100
    )
    centers = [iv.mid for iv in rates.index]
    ax.plot(centers, rates.values, color="#E84855", linewidth=2, marker="o", markersize=4)
    ax.axhline(overall_defect_rate, color=NAVY, linestyle="--",
               linewidth=1, alpha=0.5, label="Overall avg")
    ax.set_title(LABELS[feat], fontweight="bold", color=NAVY)
    ax.set_ylabel("Defect Rate (%)")
    ax.set_ylim(0, 60)

# Diameter (categorical)
ax = axes.flatten()[len(continuous)]
rates = df.groupby("electrode_diameter")["quality_pass"].apply(
    lambda x: (1 - x.mean()) * 100
)
ax.bar(rates.index.astype(str), rates.values, color="#E84855", alpha=0.85, width=0.5)
ax.set_title(LABELS["electrode_diameter"], fontweight="bold", color=NAVY)
ax.set_ylabel("Defect Rate (%)"); ax.set_xlabel("mm")

df.drop(columns=["_bin"], inplace=True)
fig.suptitle("Defect Rate by Process Variable",
             fontsize=13, fontweight="bold", color=NAVY)
plt.tight_layout()
plt.show()
"""),

md("""**Observations from EDA:**

- **Green density** shows the clearest separation — lower density electrodes have substantially higher defect rates.
- **Cycle number** (equipment wear proxy) increases defect risk after ~100 cycles.
- **Peak temperature** shows a sweet spot — both too-low and too-high temperatures increase defects.
- **Electrode diameter** — larger diameters (600mm) have notably higher defect rates, consistent with the challenge of uniform heat distribution in larger cross-sections.
- The dataset is **imbalanced** (~22% defect rate), which we'll address during modeling.
"""),

# ── Modeling ───────────────────────────────────────────────────────────────
md("""## 3. Modeling

We'll compare three classifiers:
1. **Logistic Regression** — linear baseline, interpretable
2. **Random Forest** — handles nonlinearity, robust to outliers
3. **Gradient Boosting** — sequential boosting, strong performance

All models are wrapped in scikit-learn `Pipeline` objects with `StandardScaler`
preprocessing. We use `class_weight='balanced'` to address the class imbalance.
"""),

code("""\
X = df[FEATURES]
y = df["quality_pass"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
print(f"Train: {len(X_train):,} samples  |  Test: {len(X_test):,} samples")
print(f"Train defect rate: {(1 - y_train.mean())*100:.1f}%  |  "
      f"Test defect rate: {(1 - y_test.mean())*100:.1f}%")
"""),

code("""\
models = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("clf",    LogisticRegression(max_iter=500, class_weight="balanced", random_state=42)),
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

cv      = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results = {}

for name, pipeline in models.items():
    pipeline.fit(X_train, y_train)
    y_pred  = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    cv_auc  = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="roc_auc")

    results[name] = {
        "pipeline": pipeline, "y_pred": y_pred, "y_proba": y_proba,
        "accuracy":  accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall":    recall_score(y_test, y_pred),
        "f1":        f1_score(y_test, y_pred),
        "roc_auc":   roc_auc_score(y_test, y_proba),
        "cv_auc_mean": cv_auc.mean(), "cv_auc_std": cv_auc.std(),
    }

# Summary table
summary = pd.DataFrame({
    name: {
        "ROC-AUC": f"{r['roc_auc']:.3f}",
        "F1":      f"{r['f1']:.3f}",
        "Precision": f"{r['precision']:.3f}",
        "Recall":    f"{r['recall']:.3f}",
        "CV-AUC":  f"{r['cv_auc_mean']:.3f} ± {r['cv_auc_std']:.3f}",
    }
    for name, r in results.items()
}).T
summary
"""),

# ── Evaluation ─────────────────────────────────────────────────────────────
md("## 4. Model Evaluation"),

code("""\
# ROC curves + metric comparison
fig = plt.figure(figsize=(14, 5))
gs  = gridspec.GridSpec(1, 2, wspace=0.35)

ax1 = fig.add_subplot(gs[0])
for (name, res), color in zip(results.items(), COLORS):
    fpr, tpr, _ = roc_curve(y_test, res["y_proba"])
    ax1.plot(fpr, tpr, color=color, linewidth=2,
             label=f"{name} (AUC={res['roc_auc']:.3f})")
ax1.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.4)
ax1.set_xlabel("False Positive Rate"); ax1.set_ylabel("True Positive Rate")
ax1.set_title("ROC Curves", fontweight="bold", color=NAVY)
ax1.legend(frameon=False, fontsize=9)

ax2    = fig.add_subplot(gs[1])
metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]
x      = np.arange(len(metrics))
width  = 0.25
for i, (name, res) in enumerate(results.items()):
    ax2.bar(x + i*width, [res[m] for m in metrics], width,
            label=name, color=COLORS[i], alpha=0.85)
ax2.set_xticks(x + width)
ax2.set_xticklabels(["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"], fontsize=9)
ax2.set_ylim(0, 1.15); ax2.legend(frameon=False, fontsize=9)
ax2.set_title("Evaluation Metrics", fontweight="bold", color=NAVY)

fig.suptitle("Model Comparison", fontsize=13, fontweight="bold", color=NAVY)
plt.tight_layout()
plt.show()
"""),

code("""\
# Confusion matrices
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, (name, res) in zip(axes, results.items()):
    ConfusionMatrixDisplay(
        confusion_matrix(y_test, res["y_pred"]),
        display_labels=["Defect", "Pass"]
    ).plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(name, fontweight="bold", color=NAVY)
fig.suptitle("Confusion Matrices", fontsize=13, fontweight="bold", color=NAVY)
plt.tight_layout()
plt.show()
"""),

code("""\
# Detailed classification report for best model by ROC-AUC
best_name = max(results, key=lambda k: results[k]["roc_auc"])
print(f"Best model by ROC-AUC: {best_name}\\n")
print(classification_report(y_test, results[best_name]["y_pred"],
                             target_names=["Defect", "Pass"]))
"""),

# ── Feature Importance ─────────────────────────────────────────────────────
md("""## 5. Feature Importance

Understanding *which* process variables drive defect risk is often more valuable
than the model's raw accuracy — it points engineers toward actionable levers.
"""),

code("""\
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
tree_models = ["Random Forest", "Gradient Boosting"]

for ax, name in zip(axes, tree_models):
    clf         = results[name]["pipeline"].named_steps["clf"]
    importances = clf.feature_importances_
    order       = np.argsort(importances)
    labels      = [LABELS[FEATURES[i]] for i in order]
    color       = COLORS[list(results.keys()).index(name)]
    ax.barh(labels, importances[order], color=color, alpha=0.85)
    ax.set_title(f"{name}\\nFeature Importances", fontweight="bold", color=NAVY)
    ax.set_xlabel("Importance")

fig.suptitle("What Drives Defects?", fontsize=13, fontweight="bold", color=NAVY)
plt.tight_layout()
plt.show()
"""),

md("""**Key findings:**

- **Green density** consistently ranks as the top predictor — bulk density of the green electrode before baking is a strong proxy for material quality and compaction.
- **Peak temperature** and **soak time** are important furnace process controls.
- **Cycle number** captures equipment degradation effects.
- **Pitch viscosity** affects impregnation quality and shows meaningful predictive value.

These findings align with domain knowledge: material properties and thermal process
control are the primary quality levers in bake furnace operations.
"""),

# ── Conclusions ────────────────────────────────────────────────────────────
md("""## 6. Conclusions & Next Steps

### Summary

| Model | ROC-AUC | Notes |
|---|---|---|
| Logistic Regression | ~0.69 | Useful linear baseline |
| Random Forest | ~0.68 | Handles nonlinearity well |
| Gradient Boosting | ~0.65 | Sensitive to imbalance without sampling |

ROC-AUC in the 0.65–0.69 range is realistic for noisy industrial process data
where unmeasured variables (material batch variation, operator effects) contribute
significantly to outcomes.

### Potential improvements

- **SMOTE or oversampling** to better address class imbalance
- **Threshold tuning** — in a defect-detection context, higher recall on the defect
  class is often more valuable than raw accuracy
- **Feature engineering** — interaction terms (e.g., temp × soak_time), rolling
  cycle statistics
- **Hyperparameter tuning** via `GridSearchCV` or `RandomizedSearchCV`
- **SHAP values** for more interpretable per-prediction explanations

### Business framing

In a manufacturing context, even a modest AUC improvement over random (0.5) has
real value: flagging the top 20% of highest-risk electrodes for additional
inspection or process adjustment could meaningfully reduce scrap costs.
"""),

]

out_path = Path("../notebooks/quality_prediction.ipynb")
out_path.parent.mkdir(exist_ok=True)
with open(out_path, "w") as f:
    nbf.write(nb, f)
print(f"Notebook written to {out_path}")
