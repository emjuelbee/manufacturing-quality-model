# Manufacturing Quality Prediction

Predicting product pass/fail outcomes from bake furnace process variables using supervised machine learning.

---

## Overview

In high-temperature manufacturing, product quality is influenced by dozens of interacting process variables — temperature profiles, material properties, equipment state, and environmental conditions. Catching defects *before* they leave the furnace requires understanding which variables matter most and how they interact.

This project builds and evaluates a classification pipeline that predicts whether an electrode will pass quality inspection based on eight process variables recorded during the bake cycle. The dataset is synthetic but reflects realistic distributions and causal relationships from an industrial graphite electrode manufacturing context.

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
│   └── train.py                         # Model training & evaluation
├── outputs/                             # Generated plots and reports
├── requirements.txt
└── README.md
```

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

Three classifiers are trained and compared:

| Model | Description |
|---|---|
| Logistic Regression | Linear baseline; interpretable coefficients |
| Random Forest | Ensemble of decision trees; robust to nonlinearity |
| Gradient Boosting | Sequential boosting; typically highest performance |

All models are wrapped in scikit-learn `Pipeline` objects with `StandardScaler` preprocessing.

---

## Quickstart

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Generate the dataset

```bash
python scripts/generate_data.py --n_samples 2000 --seed 42
```

### 3. Run EDA

```bash
python scripts/eda.py
```

### 4. Train and evaluate models

```bash
python scripts/train.py
```

### 5. Or run the full notebook

Open `notebooks/quality_prediction.ipynb` in Jupyter for the complete end-to-end walkthrough.

---

## Key Results

After training on 1,600 samples and evaluating on 400 held-out samples:

| Model | ROC-AUC | F1 | CV-AUC (5-fold) |
|---|---|---|---|
| Logistic Regression | ~0.77 | ~0.80 | ~0.77 |
| Random Forest | ~0.88 | ~0.86 | ~0.87 |
| **Gradient Boosting** | **~0.90** | **~0.88** | **~0.89** |

*Exact values depend on random seed; run `train.py` to reproduce.*

**Top predictive features** (from tree-based importances):
1. Green density
2. Peak temperature
3. Soak time
4. Pitch viscosity
5. Cycle number (equipment wear)

---

## Skills Demonstrated

- Synthetic data generation with realistic causal structure
- Exploratory data analysis with matplotlib
- scikit-learn Pipeline construction
- Multi-model comparison with cross-validation
- ROC/AUC, F1, confusion matrix evaluation
- Feature importance analysis
- Clean, documented Python code

---

## Requirements

```
pandas>=1.5
numpy>=1.23
scikit-learn>=1.2
matplotlib>=3.6
jupyter>=1.0
```

---

## Author

Melanie Bryant  
[linkedin.com/in/melanie-bryant-b59740190](https://www.linkedin.com/in/melanie-bryant-b59740190)
