
from pathlib import Path
import json

import numpy as np
import pandas as pd

RUN_DIR = Path(
    r"G:\RASC_MRI_TMI\05_DEGRADATION_BENCHMARKS"
    r"\EXP02_20261227_133919"
)

AUDIT_DIR = (
    RUN_DIR / "RESULTS" / "QUALITY_SEVERITY_AUDIT"
)

INPUT_CSV = AUDIT_DIR / "PARTICIPANT_LEVEL_AUDIT.csv"

OUTPUT_DIR = AUDIT_DIR / "SEVERITY_VALIDATION"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT_CSV)

required = [
    "subject_id",
    "condition",
    "degradation_type",
    "severity",
    "psnr_db",
    "nrmse",
    "mae",
    "ssim_brain_mask_mean",
    "high_frequency_energy_ratio",
]

missing = [c for c in required if c not in df.columns]
if missing:
    raise ValueError(f"Missing columns: {missing}")

if df.duplicated(["subject_id", "condition"]).any():
    raise ValueError("Duplicate participant-condition rows found.")

# --------------------------------------------------
# 1. CONDITION-LEVEL SUMMARY
# --------------------------------------------------

metrics = [
    "psnr_db",
    "nrmse",
    "mae",
    "ssim_brain_mask_mean",
    "high_frequency_energy_ratio",
]

summary = (
    df.groupby(["condition", "degradation_type", "severity"])[metrics]
    .agg(["mean", "std", "median", "min", "max"])
)

summary.columns = [
    f"{metric}_{stat}" for metric, stat in summary.columns
]
summary = summary.reset_index()

summary.to_csv(
    OUTPUT_DIR / "CONDITION_METRIC_SUMMARY.csv",
    index=False,
)

# --------------------------------------------------
# 2. SEVERITY ORDERING
# --------------------------------------------------

pairs = [
    ("gaussian_sigma_003", "gaussian_sigma_006", "Gaussian noise"),
    ("gaussian_sigma_006", "gaussian_sigma_010", "Gaussian noise"),
    ("rician_sigma_003", "rician_sigma_006", "Rician noise"),
    ("gaussian_blur_sigma_06", "gaussian_blur_sigma_10", "Gaussian blur"),
    ("resolution_downsample_2x", "resolution_downsample_3x", "Resolution"),
    ("bias_field_15pct", "bias_field_30pct", "Bias field"),
]

severity_results = []

for mild, strong, label in pairs:
    a = df[df["condition"] == mild].set_index("subject_id")
    b = df[df["condition"] == strong].set_index("subject_id")

    common = a.index.intersection(b.index)

    if len(common) == 0:
        severity_results.append({
            "degradation": label,
            "mild_condition": mild,
            "strong_condition": strong,
            "paired_n": 0,
            "status": "MISSING_DATA",
        })
        continue

    a = a.loc[common]
    b = b.loc[common]

    # Stronger degradation should increase NRMSE/MAE
    # and decrease PSNR/SSIM.
    nrmse_increased = b["nrmse"] > a["nrmse"]
    mae_increased = b["mae"] > a["mae"]
    psnr_decreased = b["psnr_db"] < a["psnr_db"]
    ssim_decreased = (
        b["ssim_brain_mask_mean"] <
        a["ssim_brain_mask_mean"]
    )

    severity_results.append({
        "degradation": label,
        "mild_condition": mild,
        "strong_condition": strong,
        "paired_n": len(common),
        "nrmse_ordering_fraction": float(nrmse_increased.mean()),
        "mae_ordering_fraction": float(mae_increased.mean()),
        "psnr_ordering_fraction": float(psnr_decreased.mean()),
        "ssim_ordering_fraction": float(ssim_decreased.mean()),
        "mean_nrmse_change": float(
            (b["nrmse"] - a["nrmse"]).mean()
        ),
        "mean_psnr_change_db": float(
            (b["psnr_db"] - a["psnr_db"]).mean()
        ),
        "status": "PAIRED_COMPARISON_COMPLETED",
    })

severity_df = pd.DataFrame(severity_results)

severity_df.to_csv(
    OUTPUT_DIR / "PAIRED_SEVERITY_ORDERING.csv",
    index=False,
)

# --------------------------------------------------
# 3. GAUSSIAN VS RICIAN COMPARISON
# --------------------------------------------------

noise_pairs = [
    ("gaussian_sigma_003", "rician_sigma_003", "0.03"),
    ("gaussian_sigma_006", "rician_sigma_006", "0.06"),
]

noise_results = []

for gaussian_name, rician_name, level in noise_pairs:
    g = df[df["condition"] == gaussian_name].set_index("subject_id")
    r = df[df["condition"] == rician_name].set_index("subject_id")

    common = g.index.intersection(r.index)

    if len(common) == 0:
        continue

    g = g.loc[common]
    r = r.loc[common]

    result = {
        "noise_level": level,
        "paired_n": len(common),
    }

    for metric in [
        "psnr_db",
        "nrmse",
        "mae",
        "ssim_brain_mask_mean",
        "high_frequency_energy_ratio",
    ]:
        difference = r[metric] - g[metric]

        result[f"rician_minus_gaussian_{metric}_mean"] = float(
            difference.mean()
        )
        result[f"absolute_difference_{metric}_mean"] = float(
            difference.abs().mean()
        )

    noise_results.append(result)

noise_df = pd.DataFrame(noise_results)

noise_df.to_csv(
    OUTPUT_DIR / "GAUSSIAN_RICIAN_PAIRED_COMPARISON.csv",
    index=False,
)

# --------------------------------------------------
# 4. SUMMARY
# --------------------------------------------------

summary_json = {
    "experiment": "RASC_MRI_EXP02A",
    "input_rows": int(len(df)),
    "unique_participants": int(df["subject_id"].nunique()),
    "unique_conditions": int(df["condition"].nunique()),
    "severity_comparisons": int(len(severity_df)),
    "gaussian_rician_comparisons": int(len(noise_df)),
    "interpretation": (
        "This is a paired benchmark-severity diagnostic. "
        "It does not establish clinical realism or anatomical safety."
    ),
}

with open(
    OUTPUT_DIR / "SEVERITY_VALIDATION_SUMMARY.json",
    "w",
    encoding="utf-8",
) as f:
    json.dump(summary_json, f, indent=2)

print("\n========== EXPERIMENT 02A ==========")
print(json.dumps(summary_json, indent=2))

print("\n========== PAIRED SEVERITY ORDERING ==========")
print(severity_df.to_string(index=False))

print("\n========== GAUSSIAN VS RICIAN ==========")
print(noise_df.to_string(index=False))

print("\nOutputs:")
print(OUTPUT_DIR)
