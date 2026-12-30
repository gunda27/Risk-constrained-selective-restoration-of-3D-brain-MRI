
"""
RASC-MRI Experiment 02B
Comprehensive validation of the existing synthetic degradation benchmark.

Reads the existing Experiment 02 manifest and images.
Does not modify source images, masks, clean references or degraded images.

Outputs:
    RESULTS/EXP02B_COMPREHENSIVE_VALIDATION/
"""

from pathlib import Path
import json
import traceback

import nibabel as nib
import numpy as np
import pandas as pd

from scipy.ndimage import (
    binary_erosion,
    binary_dilation,
    gaussian_filter,
    sobel,
)

from scipy.stats import skew, kurtosis


# ============================================================
# CONFIGURATION
# ============================================================

RUN_DIR = Path(
    r"G:\RASC_MRI_TMI\05_DEGRADATION_BENCHMARKS"
    r"\EXP02_20261227_133919"
)

MANIFEST_PATH = RUN_DIR / "RESULTS" / "DEGRADATION_MANIFEST.csv"

OUTPUT_DIR = (
    RUN_DIR / "RESULTS" / "EXP02B_COMPREHENSIVE_VALIDATION"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 20261227
MAX_RESIDUAL_SAMPLES = 500_000

REQUIRED_COLUMNS = [
    "subject_id",
    "split",
    "condition",
    "degradation_type",
    "severity",
    "random_seed",
    "clean_reference_path",
    "degraded_image_path",
    "source_mask_path",
]


# ============================================================
# UTILITIES
# ============================================================

def log(message):
    print(message, flush=True)


def load_nifti(path):
    image = nib.load(str(path))
    data = np.asarray(image.dataobj, dtype=np.float32)

    if data.ndim != 3:
        raise ValueError(f"Expected 3D image: {path}")

    if not np.all(np.isfinite(data)):
        raise ValueError(f"Non-finite voxel values: {path}")

    spacing = tuple(
        float(x) for x in image.header.get_zooms()[:3]
    )

    return data, image.affine, spacing


def sample_values(values, rng):
    values = np.asarray(values).reshape(-1)

    if values.size > MAX_RESIDUAL_SAMPLES:
        indices = rng.choice(
            values.size,
            MAX_RESIDUAL_SAMPLES,
            replace=False,
        )
        values = values[indices]

    return values.astype(np.float64)


def distribution_metrics(values, rng):
    values = sample_values(values, rng)

    return {
        "sample_count": int(values.size),
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "skewness": float(skew(values)),
        "excess_kurtosis": float(kurtosis(values)),
        "p01": float(np.percentile(values, 1)),
        "p05": float(np.percentile(values, 5)),
        "p50": float(np.percentile(values, 50)),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
    }


def masked_gradient_energy(image, mask, spacing):
    """
    Physical-space gradient energy inside the brain mask.
    Uses voxel spacing in mm.
    """

    total = 0.0

    for axis in range(3):
        gradient = np.gradient(
            image,
            spacing[axis],
            axis=axis,
        )

        total += float(
            np.mean(
                np.square(gradient[mask], dtype=np.float64)
            )
        )

        del gradient

    return total


def masked_high_frequency_energy(image, mask):
    """
    High-frequency residual energy inside the brain mask.

    Uses a 1-voxel Gaussian smoothing scale.
    This is a voxel-space diagnostic, not a physical-resolution
    invariant metric.
    """

    smooth = gaussian_filter(
        image,
        sigma=1.0,
    )

    residual = image - smooth

    result = float(
        np.mean(
            np.square(residual[mask], dtype=np.float64)
        )
    )

    del smooth, residual

    return result


def boundary_metrics(clean, degraded, mask):
    """
    Compare absolute restoration-target error near the mask boundary
    with error in the interior.

    This measures boundary-associated error, not a direct proof of
    visible discontinuity.
    """

    structure = np.ones((3, 3, 3), dtype=bool)

    eroded = binary_erosion(
        mask,
        structure=structure,
        iterations=2,
        border_value=0,
    )

    boundary_inside = mask & ~eroded

    dilated = binary_dilation(
        mask,
        structure=structure,
        iterations=2,
    )

    boundary_outside = dilated & ~mask

    error = np.abs(degraded - clean)

    interior = eroded

    return {
        "boundary_inside_voxels": int(boundary_inside.sum()),
        "boundary_outside_voxels": int(boundary_outside.sum()),
        "boundary_inside_mae": (
            float(error[boundary_inside].mean())
            if boundary_inside.any() else None
        ),
        "brain_interior_mae": (
            float(error[interior].mean())
            if interior.any() else None
        ),
        "boundary_outside_mae": (
            float(error[boundary_outside].mean())
            if boundary_outside.any() else None
        ),
    }


# ============================================================
# MAIN PER-VOLUME VALIDATION
# ============================================================

def validate_row(row):

    rng = np.random.default_rng(
        int(row["random_seed"])
    )

    subject = str(row["subject_id"])
    condition = str(row["condition"])
    kind = str(row["degradation_type"])

    clean, clean_affine, spacing = load_nifti(
        row["clean_reference_path"]
    )

    degraded, degraded_affine, degraded_spacing = load_nifti(
        row["degraded_image_path"]
    )

    mask_data, mask_affine, mask_spacing = load_nifti(
        row["source_mask_path"]
    )

    if not (
        clean.shape == degraded.shape == mask_data.shape
    ):
        raise ValueError("Image/mask shape mismatch.")

    if not (
        np.allclose(clean_affine, degraded_affine, atol=1e-4)
        and np.allclose(clean_affine, mask_affine, atol=1e-4)
    ):
        raise ValueError("Affine mismatch.")

    if not (
        np.allclose(spacing, degraded_spacing, atol=1e-4)
        and np.allclose(spacing, mask_spacing, atol=1e-4)
    ):
        raise ValueError("Voxel-spacing mismatch.")

    mask = mask_data > 0.5

    if int(mask.sum()) < 1000:
        raise ValueError("Invalid brain mask.")

    if not np.all(np.isfinite(clean[mask])):
        raise ValueError("Invalid clean brain values.")

    if not np.all(np.isfinite(degraded[mask])):
        raise ValueError("Invalid degraded brain values.")

    residual = (
        degraded[mask].astype(np.float64)
        - clean[mask].astype(np.float64)
    )

    result = {
        "subject_id": subject,
        "split": str(row["split"]),
        "condition": condition,
        "degradation_type": kind,
        "severity": float(row["severity"]),
        "random_seed": int(row["random_seed"]),
        "mask_voxels": int(mask.sum()),
        "voxel_spacing_x_mm": spacing[0],
        "voxel_spacing_y_mm": spacing[1],
        "voxel_spacing_z_mm": spacing[2],
        "brain_residual_mae": float(np.mean(np.abs(residual))),
        "brain_residual_rmse": float(
            np.sqrt(np.mean(np.square(residual)))
        ),
        "brain_residual_mean": float(np.mean(residual)),
        "brain_residual_std": float(np.std(residual)),
        "clipped_at_zero_fraction": float(
            np.mean(degraded[mask] <= 1e-7)
        ),
        "clipped_at_one_fraction": float(
            np.mean(degraded[mask] >= 1.0 - 1e-7)
        ),
    }

    # --------------------------------------------------------
    # Mask-aware spatial measurements
    # --------------------------------------------------------

    clean_gradient = masked_gradient_energy(
        clean, mask, spacing
    )

    degraded_gradient = masked_gradient_energy(
        degraded, mask, spacing
    )

    clean_hf = masked_high_frequency_energy(
        clean, mask
    )

    degraded_hf = masked_high_frequency_energy(
        degraded, mask
    )

    result.update({
        "gradient_energy_clean_brain": clean_gradient,
        "gradient_energy_degraded_brain": degraded_gradient,
        "gradient_energy_ratio_brain": (
            degraded_gradient / clean_gradient
            if clean_gradient > 1e-15 else None
        ),
        "hf_energy_clean_brain": clean_hf,
        "hf_energy_degraded_brain": degraded_hf,
        "hf_energy_ratio_brain": (
            degraded_hf / clean_hf
            if clean_hf > 1e-15 else None
        ),
    })

    # --------------------------------------------------------
    # Boundary measurements
    # --------------------------------------------------------

    result.update(
        boundary_metrics(clean, degraded, mask)
    )

    # --------------------------------------------------------
    # Gaussian and Rician noise
    # --------------------------------------------------------

    if kind in ("gaussian", "rician"):

        noise_stats = distribution_metrics(
            residual, rng
        )

        for key, value in noise_stats.items():
            result[f"residual_{key}"] = value

        # Signal-dependent residual mean.
        clean_values = clean[mask].astype(np.float64)

        quartiles = np.quantile(
            clean_values,
            [0.25, 0.50, 0.75],
        )

        bins = [
            clean_values <= quartiles[0],
            (clean_values > quartiles[0])
            & (clean_values <= quartiles[1]),
            (clean_values > quartiles[1])
            & (clean_values <= quartiles[2]),
            clean_values > quartiles[2],
        ]

        for i, selected in enumerate(bins, start=1):
            result[f"signal_bin_{i}_residual_mean"] = (
                float(np.mean(residual[selected]))
                if selected.any() else None
            )

            result[f"signal_bin_{i}_residual_std"] = (
                float(np.std(residual[selected]))
                if selected.any() else None
            )

    # --------------------------------------------------------
    # Bias field
    # --------------------------------------------------------

    if kind == "bias":

        valid = mask & (clean > 0.03)

        ratio = (
            degraded[valid].astype(np.float64)
            / clean[valid].astype(np.float64)
        )

        ratio = ratio[np.isfinite(ratio)]

        if ratio.size == 0:
            raise ValueError("No valid bias-field ratio values.")

        result.update({
            "bias_ratio_mean": float(np.mean(ratio)),
            "bias_ratio_std": float(np.std(ratio)),
            "bias_ratio_cv": float(
                np.std(ratio) / max(abs(np.mean(ratio)), 1e-12)
            ),
            "bias_ratio_p01": float(np.percentile(ratio, 1)),
            "bias_ratio_p05": float(np.percentile(ratio, 5)),
            "bias_ratio_p50": float(np.percentile(ratio, 50)),
            "bias_ratio_p95": float(np.percentile(ratio, 95)),
            "bias_ratio_p99": float(np.percentile(ratio, 99)),
        })

    # --------------------------------------------------------
    # Resolution metadata
    # --------------------------------------------------------

    if kind == "resolution":

        factor = float(row["severity"])

        result.update({
            "resolution_downsample_factor": factor,
            "nominal_effective_spacing_x_mm": spacing[0] * factor,
            "nominal_effective_spacing_y_mm": spacing[1] * factor,
            "nominal_effective_spacing_z_mm": spacing[2] * factor,
        })

    return result


# ============================================================
# CONDITION SUMMARY
# ============================================================

def summarize_results(df):

    numeric = [
        "brain_residual_mae",
        "brain_residual_rmse",
        "brain_residual_mean",
        "brain_residual_std",
        "clipped_at_zero_fraction",
        "clipped_at_one_fraction",
        "gradient_energy_ratio_brain",
        "hf_energy_ratio_brain",
        "boundary_inside_mae",
        "brain_interior_mae",
        "boundary_outside_mae",
        "residual_skewness",
        "residual_excess_kurtosis",
        "residual_mean",
        "residual_std",
        "bias_ratio_cv",
    ]

    available = [
        col for col in numeric if col in df.columns
    ]

    summary = (
        df.groupby(
            ["degradation_type", "condition", "severity"],
            dropna=False,
        )[available]
        .agg(["mean", "std", "median"])
        .reset_index()
    )

    summary.columns = [
        "_".join(str(x) for x in col if str(x) != "")
        if isinstance(col, tuple) else str(col)
        for col in summary.columns
    ]

    return summary


# ============================================================
# MAIN
# ============================================================

def main():

    if not MANIFEST_PATH.is_file():
        raise FileNotFoundError(MANIFEST_PATH)

    manifest = pd.read_csv(MANIFEST_PATH)

    missing = [
        col for col in REQUIRED_COLUMNS
        if col not in manifest.columns
    ]

    if missing:
        raise ValueError(
            f"Missing manifest columns: {missing}"
        )

    log(f"Manifest rows: {len(manifest)}")
    log(f"Participants: {manifest['subject_id'].nunique()}")
    log(f"Conditions: {manifest['condition'].nunique()}")

    if manifest.duplicated(
        ["subject_id", "condition"]
    ).any():
        raise ValueError("Duplicate participant-condition pairs.")

    results = []
    errors = []

    for index, row in manifest.iterrows():

        label = (
            f"{index + 1}/{len(manifest)} "
            f"{row['subject_id']} | {row['condition']}"
        )

        log(f"\nProcessing {label}")

        try:
            result = validate_row(row)
            results.append(result)

            log(
                "PASS | "
                f"MAE={result['brain_residual_mae']:.5f} "
                f"| Gradient ratio="
                f"{result['gradient_energy_ratio_brain']:.4f}"
            )

        except Exception as exc:

            errors.append({
                "manifest_row": int(index),
                "subject_id": str(row["subject_id"]),
                "condition": str(row["condition"]),
                "error": str(exc),
                "traceback": traceback.format_exc(),
            })

            log(f"FAIL | {exc}")

    results_df = pd.DataFrame(results)
    errors_df = pd.DataFrame(errors)

    results_path = (
        OUTPUT_DIR / "PARTICIPANT_CONDITION_VALIDATION.csv"
    )

    errors_path = OUTPUT_DIR / "VALIDATION_ERRORS.csv"

    results_df.to_csv(results_path, index=False)
    errors_df.to_csv(errors_path, index=False)

    if not results_df.empty:

        summary_df = summarize_results(results_df)

        summary_df.to_csv(
            OUTPUT_DIR / "CONDITION_VALIDATION_SUMMARY.csv",
            index=False,
        )

    # --------------------------------------------------------
    # Gaussian versus Rician distribution summary
    # --------------------------------------------------------

    noise_df = results_df[
        results_df["degradation_type"].isin(
            ["gaussian", "rician"]
        )
    ].copy()

    if not noise_df.empty:

        noise_columns = [
            "residual_mean",
            "residual_std",
            "residual_skewness",
            "residual_excess_kurtosis",
            "clipped_at_zero_fraction",
            "clipped_at_one_fraction",
            "signal_bin_1_residual_mean",
            "signal_bin_2_residual_mean",
            "signal_bin_3_residual_mean",
            "signal_bin_4_residual_mean",
        ]

        noise_columns = [
            c for c in noise_columns if c in noise_df.columns
        ]

        noise_summary = (
            noise_df.groupby(
                ["degradation_type", "condition"]
            )[noise_columns]
            .agg(["mean", "std", "median"])
        )

        noise_summary.to_csv(
            OUTPUT_DIR / "GAUSSIAN_RICIAN_COMPARISON.csv"
        )

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    summary = {
        "experiment": "RASC_MRI_EXP02B",
        "description": (
            "Comprehensive validation of existing "
            "synthetic degradation benchmark"
        ),
        "manifest_rows": int(len(manifest)),
        "participants": int(manifest["subject_id"].nunique()),
        "conditions": int(manifest["condition"].nunique()),
        "successful_rows": int(len(results_df)),
        "failed_rows": int(len(errors_df)),
        "mask_aware_gradient_metrics": True,
        "mask_aware_high_frequency_metrics": True,
        "gaussian_rician_distribution_analysis": True,
        "bias_field_ratio_analysis": True,
        "resolution_spacing_analysis": True,
        "boundary_error_analysis": True,
        "source_images_modified": False,
        "source_masks_modified": False,
        "clean_references_modified": False,
        "degraded_images_modified": False,
        "training_performed": False,
        "restoration_performed": False,
        "status": (
            "AUDIT_COMPLETED_WITHOUT_ERRORS"
            if len(errors_df) == 0
            and len(results_df) == len(manifest)
            else "AUDIT_COMPLETED_WITH_ERRORS"
        ),
        "interpretation_warning": (
            "Synthetic degradation metrics do not establish "
            "clinical realism, scanner robustness, anatomical "
            "safety or clinical utility."
        ),
    }

    with open(
        OUTPUT_DIR / "EXP02B_SUMMARY.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(summary, f, indent=2)

    log("\n========== EXPERIMENT 02B SUMMARY ==========")
    log(json.dumps(summary, indent=2))
    log(f"\nOutput directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
