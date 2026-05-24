"""
generate_data.py
----------------
Generates synthetic manufacturing process data simulating a graphite electrode
baking furnace environment. Process variables are drawn from realistic
distributions, and a quality outcome (pass/fail) is derived from a
nonlinear combination of key drivers with added noise.

Usage:
    python scripts/generate_data.py --n_samples 2000 --seed 42
"""

import argparse
import numpy as np
import pandas as pd
from pathlib import Path


def generate_manufacturing_data(n_samples: int = 2000, seed: int = 42) -> pd.DataFrame:
    """
    Simulate bake furnace process data with a realistic quality outcome.

    Process variables
    -----------------
    peak_temp_c         : Peak furnace temperature (°C)
    ramp_rate_c_per_hr  : Heating ramp rate (°C/hr)
    soak_time_hrs       : Time at peak temperature (hrs)
    pitch_viscosity_cp  : Impregnation pitch viscosity (cP)
    green_density       : Green electrode bulk density (g/cm³)
    cycle_number        : Furnace cycle number (proxy for equipment wear)
    ambient_humidity_pct: Ambient humidity at time of loading (%)
    electrode_diameter  : Electrode diameter class (mm)

    Target
    ------
    quality_pass        : 1 = passes quality inspection, 0 = defect / reject
    """
    rng = np.random.default_rng(seed)

    peak_temp       = rng.normal(loc=820, scale=18, size=n_samples).clip(760, 900)
    ramp_rate       = rng.normal(loc=12.5, scale=2.0, size=n_samples).clip(7, 20)
    soak_time       = rng.normal(loc=14.0, scale=2.5, size=n_samples).clip(8, 22)
    pitch_viscosity = rng.normal(loc=280, scale=35, size=n_samples).clip(180, 420)
    green_density   = rng.normal(loc=1.72, scale=0.05, size=n_samples).clip(1.55, 1.90)
    cycle_number    = rng.integers(1, 201, size=n_samples).astype(float)
    humidity        = rng.uniform(20, 80, size=n_samples)
    diameter        = rng.choice([300, 400, 500, 600], size=n_samples,
                                 p=[0.25, 0.35, 0.25, 0.15]).astype(float)

    # ── Quality score (log-odds of passing) ──────────────────────────────────
    # Higher temp within sweet spot is good; extremes hurt quality
    temp_effect     = -0.012 * (peak_temp - 820) ** 2 / 100

    # Slow ramp is generally better; penalise high ramp rates
    ramp_effect     = -0.15 * (ramp_rate - 10).clip(0)

    # Longer soak helps up to ~16 hrs, then diminishing returns
    soak_effect     = 0.12 * soak_time - 0.004 * soak_time ** 2

    # Lower pitch viscosity → better impregnation
    visc_effect     = -0.006 * (pitch_viscosity - 250).clip(0)

    # Higher green density → better outcome
    density_effect  = 8.0 * (green_density - 1.72)

    # Wear degrades quality after ~100 cycles
    wear_effect     = -0.008 * (cycle_number - 100).clip(0)

    # High humidity slightly hurts quality
    humidity_effect = -0.015 * (humidity - 50).clip(0)

    # Larger diameters are harder to bake uniformly
    diameter_effect = -0.002 * (diameter - 300)

    log_odds = (1.8 + temp_effect + ramp_effect + soak_effect +
                visc_effect + density_effect + wear_effect +
                humidity_effect + diameter_effect +
                rng.normal(0, 0.45, size=n_samples))

    prob_pass    = 1 / (1 + np.exp(-log_odds))
    quality_pass = (rng.uniform(size=n_samples) < prob_pass).astype(int)

    df = pd.DataFrame({
        "peak_temp_c":          np.round(peak_temp, 1),
        "ramp_rate_c_per_hr":   np.round(ramp_rate, 2),
        "soak_time_hrs":        np.round(soak_time, 2),
        "pitch_viscosity_cp":   np.round(pitch_viscosity, 1),
        "green_density":        np.round(green_density, 4),
        "cycle_number":         cycle_number.astype(int),
        "ambient_humidity_pct": np.round(humidity, 1),
        "electrode_diameter":   diameter.astype(int),
        "quality_pass":         quality_pass,
    })

    return df


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic manufacturing data.")
    parser.add_argument("--n_samples", type=int, default=2000)
    parser.add_argument("--seed",      type=int, default=42)
    parser.add_argument("--out",       type=str,
                        default="data/manufacturing_process_data.csv")
    args = parser.parse_args()

    df = generate_manufacturing_data(n_samples=args.n_samples, seed=args.seed)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)

    pass_rate = df["quality_pass"].mean() * 100
    print(f"Generated {len(df):,} records → {out_path}")
    print(f"  Pass rate: {pass_rate:.1f}%  |  Defect rate: {100 - pass_rate:.1f}%")


if __name__ == "__main__":
    main()
