# Manufacturing Quality Prediction

Predicting which electrodes will fail quality inspection from bake furnace process variables, so likely rejects can be flagged before they leave the furnace.

---

## Why it matters

In high-temperature manufacturing, product quality depends on dozens of interacting process variables: temperature profiles, material properties, equipment wear, and environmental conditions. A defect found at final inspection has already consumed the full cost of the bake cycle. A model that flags likely rejects earlier gives quality and process engineers two things:

1. **Where to look first** — a ranked view of which process variables drive defects, to focus root cause analysis.
2. **An early warning** — a risk score for each piece, so high-risk product can be held for inspection or the process adjusted.

The dataset is synthetic but reflects realistic distributions and causal relationships from an industrial graphite electrode manufacturing context.

---

## Key Results

Trained on 1,600 samples and evaluated on 400 held-out samples (87 defects, 313 passes). Results produced with scikit-learn 1.9; tree-based results may vary slightly across versions.

![Model comparison](outputs/model_comparison.png)

| Model | ROC-AUC | Accuracy | Defects caught (of 87) |
|---|---|---|---|
| **Logistic Regression** | **0.685** | 0.64 | **55 (63%)** |
| Random Forest | 0.673 | 0.69 | 46 (53%) |
| Gradient Boosting | 0.638 | 0.78 | 11 (13%) |

### The takeaway: accuracy is the wrong measure for defects

Gradient Boosting has the highest accuracy, but it achieves it by predicting "pass" almost every time — it catches only 11 of 87 defects. Logistic Regression has the lowest accuracy but catches 55, five times as many, and Random Forest catches 46. The difference is class weighting: both of those models use `class_weight='balanced'`, and Gradient Boosting does not. In quality work, a missed defect that ships to a customer usually costs far more than a false alarm that triggers an extra inspection, so **defect recall is the metric that matters**, and the simplest model wins.

![Confusion matrices](outputs/confusion_matrices.png)

The modest AUC (0.64–0.69) is also realistic: with noisy process data, no single model separates good and bad product cleanly. The value is in prioritizing inspection and investigation, not in replacing them.

### What drives defects

![Feature importance](outputs/feature_importance.png)

Both tree-based models rank **green density** as the strongest driver, followed by **ramp rate** and **cycle number** (an equipment-wear proxy). Electrode diameter has little effect. These are the first variables to tighten control limits on or investigate when defect rates rise.

### Next steps

- Add sample weighting to Gradient Boosting and tune decision thresholds to raise defect recall
- Add SHAP explanations so each flagged piece shows *why* it was flagged
- Track model performance over time to confirm improvements are sustained

---

## Process Variables (Features)

| Variable | Description | Units |
|---|---|---|
| `peak_temp_c` | Peak furnace temperature | °C |
| `ramp_rate_c_per_hr` | Heating ramp rate | °C/hr |
| `soak_time_hrs` | Time held at peak temperature | hrs |
| `pitch_viscosity_cp` | Impregnation pitch viscosity | cP |
| `green_density` | Bulk density of green electrode | g/cm³ |
| `cycle_number` | Furnace cycle count (equipment wear proxy) | — |
| `ambient_humidity_pct` | Ambient humidity at loading | % |
| `electrode_diameter` | Electrode diameter class | mm |

**Target:** `quality_pass` — binary (1 = pass inspection, 0 = defect/reject)

---

## Models

| Model | Description |
|---|---|
| Logistic Regression | Linear baseline; interpretable coefficients |
| Random Forest | Ensemble of decision trees; robust to nonlinearity |
| Gradient Boosting | Sequential boosting |

All models are wrapped in scikit-learn `Pipeline` objects with `StandardScaler` preprocessing and evaluated with 5-fold cross-validation.

---

## Project Structure

```
manufacturing-quality-model/
├── data/
│   └── manufacturing_process_data.csv   # Generated synthetic dataset
├── notebooks/
│   └── quality_prediction.ipynb         # Full walkthrough with narrative
├── scripts/
│   ├── generate_data.py                 # Synthetic data generator
│   ├── eda.py                           # Exploratory data analysis + plots
│   ├── train.py                         # Model training & evaluation
│   └── build_notebook.py                # Builds the walkthrough notebook
├── outputs/                             # Generated plots and reports
├── requirements.txt
└── README.md
```

---

## Quickstart

```bash
pip install -r requirements.txt
python scripts/generate_data.py --n_samples 2000 --seed 42
python scripts/eda.py
python scripts/train.py
```

Or open `notebooks/quality_prediction.ipynb` in Jupyter for the complete end-to-end walkthrough.

---

## Skills Demonstrated

- Framing a quality problem as a predictive model and choosing the right success metric
- Synthetic data generation with realistic causal structure
- Exploratory data analysis with matplotlib
- scikit-learn Pipelines, multi-model comparison, and cross-validation
- ROC/AUC, confusion matrix, and class-imbalance evaluation
- Feature importance analysis to guide root cause investigation

---

## Author

Melanie Bryant
[linkedin.com/in/melanie-bryant-b59740190](https://www.linkedin.com/in/melanie-bryant-b59740190)
