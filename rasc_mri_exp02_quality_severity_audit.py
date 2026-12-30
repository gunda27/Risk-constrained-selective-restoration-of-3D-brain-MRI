
"""
RASC-MRI Experiment 02
Image-quality and degradation-severity audit.

Reads:
  RESULTS/DEGRADATION_MANIFEST.csv
  CLEAN_REFERENCES/
  DEGRADED_IMAGES/
  source masks referenced in the manifest

Writes:
  RESULTS/QUALITY_SEVERITY_AUDIT/
      PARTICIPANT_LEVEL_AUDIT.csv
      CONDITION_LEVEL_SUMMARY.csv
      INTEGRITY_AUDIT.csv
      AUDIT_SUMMARY.json

This script does not modify source images, masks, or degraded images.
It does not train or evaluate a restoration network.
"""

from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import nibabel as nib

from scipy.ndimage import (
    gaussian_filter,
    sobel,
)

# ------------------------------------------------------------
# CONFIGURATION
# ------------------------------------------------------------

RUN_DIR = Path(
    r"G:\RASC_MRI_TMI\05_DEGRADATION_BENCHMARKS"
    r"\EXP02_20261227_133919"
)

MANIFEST_PATH = RUN_DIR / "RESULTS" / "DEGRADATION_MANIFEST.csv"

OUTPUT_DIR = RUN_DIR / "RESULTS" / "QUALITY_SEVERITY_AUDIT"

# SSIM is optional. The script continues if scikit-image is absent.
try:
    from skimage.metrics import structural_similarity
    SKIMAGE_AVAILABLE = True
except ImportError:
    structural_similarity = None
    SKIMAGE_AVAILABLE = False


# ------------------------------------------------------------
# GENERAL UTILITIES
# ------------------------------------------------------------

def safe_float(value):
    try:
        value = float(value)
        return value if np.isfinite(value) else None
    except (TypeError, ValueError):
        return None


def load_nifti(path: str):
    path = Path(str(path))

    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    nii = nib.load(str(path))
    data = np.asarray(nii.get_fdata(dtype=np.float32))

    if data.ndim != 3:
        raise ValueError(
            f"Expected 3D NIfTI, got shape {data.shape}: {path}"
        )

    if not np.isfinite(data).all():
        raise ValueError(f"Non-finite voxel values: {path}")

    return data, nii.affine, nii.header.get_zooms()[:3]


def affine_matches(a, b, atol=1e-4):
    return bool(np.allclose(a, b, atol=atol, rtol=0))


def gradient_energy(image):
    """Mean squared 3D gradient magnitude."""
    gx = sobel(image, axis=0, mode="nearest") / 8.0
    gy = sobel(image, axis=1, mode="nearest") / 8.0
    gz = sobel(image, axis=2, mode="nearest") / 8.0

    return float(np.mean(gx * gx + gy * gy + gz * gz))


def high_frequency_energy(image):
    """Residual energy after removing smooth intensity variation."""
    smooth = gaussian_filter(image, sigma=1.0)
    residual = image - smooth
    return float(np.mean(residual * residual))


def compute_ssim(clean, degraded, mask):
    """
    Calculate 3D SSIM and average its local SSIM map inside the brain mask.

    Returns None if scikit-image is unavailable or the crop is too small.
    """
    if not SKIMAGE_AVAILABLE:
        return None

    coordinates = np.where(mask)

    if len(coordinates[0]) == 0:
        return None

    slices = tuple(
        slice(max(0, int(axis.min()) - 4),
              min(mask.shape[i], int(axis.max()) + 5))
        for i, axis in enumerate(coordinates)
    )

    c = clean[slices]
    d = degraded[slices]
    m = mask[slices]

    if min(c.shape) < 7:
        return None

    try:
        score, score_map = structural_similarity(
            c,
            d,
            data_range=1.0,
            gaussian_weights=True,
            sigma=1.5,
            use_sample_covariance=False,
            full=True,
        )

        # Mean local SSIM inside the brain mask.
        # The global score is also retained for reference.
        masked_score = float(np.mean(score_map[m]))

        return {
            "ssim_brain_mask_mean": masked_score,
            "ssim_crop_global": float(score),
        }

    except Exception:
        return None


# ------------------------------------------------------------
# IMAGE METRICS
# ------------------------------------------------------------

def calculate_metrics(clean, degraded, mask):
    c = clean[mask].astype(np.float64)
    d = degraded[mask].astype(np.float64)

    if c.size < 1000:
        raise ValueError("Brain mask contains fewer than 1000 voxels")

    difference = d - c

    mae = float(np.mean(np.abs(difference)))
    mse = float(np.mean(difference ** 2))
    rmse = float(np.sqrt(mse))

    reference_range = float(
        np.percentile(c, 95) - np.percentile(c, 5)
    )

    if mse <= 1e-15:
        psnr = float("inf")
    else:
        psnr = float(10.0 * np.log10(1.0 / mse))

    nrmse = (
        rmse / reference_range
        if reference_range > 1e-12
        else None
    )

    # Full-volume gradient and high-frequency measurements.
    # Both images have already been normalized to [0,1].
    clean_gradient = gradient_energy(clean)
    degraded_gradient = gradient_energy(degraded)

    clean_hf = high_frequency_energy(clean)
    degraded_hf = high_frequency_energy(degraded)

    gradient_ratio = (
        degraded_gradient / clean_gradient
        if clean_gradient > 1e-15
        else None
    )

    hf_ratio = (
        degraded_hf / clean_hf
        if clean_hf > 1e-15
        else None
    )

    # Difference outside the brain mask.
    outside = ~mask

    if np.any(outside):
        outside_difference = np.abs(
            degraded[outside] - clean[outside]
        )

        outside_mae = float(np.mean(outside_difference))
        outside_max_abs = float(np.max(outside_difference))
    else:
        outside_mae = None
        outside_max_abs = None

    # Estimate a smooth multiplicative intensity field.
    # This is a diagnostic proxy, not a calibrated bias-field estimate.
    ratio = np.ones_like(clean, dtype=np.float32)

    valid = mask & (clean > 0.03)

    ratio[valid] = (
        degraded[valid] / (clean[valid] + 1e-6)
    )

    smooth_ratio = gaussian_filter(ratio, sigma=8.0)
    field_values = smooth_ratio[valid]

    if field_values.size > 1000:
        field_mean = float(np.mean(field_values))
        field_cv = (
            float(np.std(field_values) / abs(field_mean))
            if abs(field_mean) > 1e-12
            else None
        )
    else:
        field_cv = None

    ssim_values = compute_ssim(clean, degraded, mask)

    return {
        "brain_voxels": int(c.size),
        "clean_brain_min": float(np.min(c)),
        "clean_brain_max": float(np.max(c)),
        "degraded_brain_min": float(np.min(d)),
        "degraded_brain_max": float(np.max(d)),
        "degraded_out_of_range_voxels": int(
            np.sum((d < -1e-5) | (d > 1.00001))
        ),
        "mae": mae,
        "rmse": rmse,
        "psnr_db": psnr,
        "nrmse": nrmse,
        "gradient_energy_clean": clean_gradient,
        "gradient_energy_degraded": degraded_gradient,
        "gradient_energy_ratio": gradient_ratio,
        "high_frequency_energy_clean": clean_hf,
        "high_frequency_energy_degraded": degraded_hf,
        "high_frequency_energy_ratio": hf_ratio,
        "outside_mask_mae": outside_mae,
        "outside_mask_max_abs_change": outside_max_abs,
        "smooth_intensity_field_cv_proxy": field_cv,
        "ssim_brain_mask_mean": (
            ssim_values["ssim_brain_mask_mean"]
            if ssim_values else None
        ),
        "ssim_crop_global": (
            ssim_values["ssim_crop_global"]
            if ssim_values else None
        ),
    }


# ------------------------------------------------------------
# AUDIT ONE MANIFEST ROW
# ------------------------------------------------------------

def audit_row(row):
    subject_id = str(row["subject_id"])
    condition = str(row["condition"])

    clean_path = str(row["clean_reference_path"])
    degraded_path = str(row["degraded_image_path"])
    mask_path = str(row["source_mask_path"])

    clean, clean_affine, clean_zooms = load_nifti(clean_path)
    degraded, degraded_affine, degraded_zooms = load_nifti(
        degraded_path
    )
    mask_data, mask_affine, mask_zooms = load_nifti(mask_path)

    shape_match = (
        clean.shape == degraded.shape == mask_data.shape
    )

    affine_match = (
        affine_matches(clean_affine, degraded_affine)
        and affine_matches(clean_affine, mask_affine)
    )

    zoom_match = (
        np.allclose(clean_zooms, degraded_zooms, atol=1e-4)
        and np.allclose(clean_zooms, mask_zooms, atol=1e-4)
    )

    if not shape_match:
        raise ValueError(
            f"Shape mismatch for {subject_id}, {condition}: "
            f"clean={clean.shape}, degraded={degraded.shape}, "
            f"mask={mask_data.shape}"
        )

    if not affine_match:
        raise ValueError(
            f"Affine mismatch for {subject_id}, {condition}"
        )

    mask = mask_data > 0.5

    if int(mask.sum()) < 1000:
        raise ValueError(
            f"Invalid/small brain mask for {subject_id}"
        )

    if np.min(clean) < -1e-4 or np.max(clean) > 1.0001:
        raise ValueError(
            f"Clean reference outside expected [0,1] range: "
            f"{subject_id}"
        )

    metrics = calculate_metrics(clean, degraded, mask)

    result = {
        "subject_id": subject_id,
        "split": str(row["split"]),
        "condition": condition,
        "degradation_type": str(row["degradation_type"]),
        "severity": str(row["severity"]),
        "random_seed": row["random_seed"],
        "shape": str(clean.shape),
        "voxel_spacing": str(tuple(round(float(x), 5) for x in clean_zooms)),
        "shape_match": shape_match,
        "affine_match": affine_match,
        "voxel_spacing_match": zoom_match,
        "geometry_pass": bool(
            shape_match and affine_match and zoom_match
        ),
        "mask_voxels": int(mask.sum()),
        "clean_reference_path": clean_path,
        "degraded_image_path": degraded_path,
        "source_mask_path": mask_path,
    }

    result.update(metrics)

    return result


# ------------------------------------------------------------
# CONDITION-LEVEL SUMMARY
# ------------------------------------------------------------

def summarize_conditions(audit_df):
    metric_columns = [
        "mae",
        "rmse",
        "psnr_db",
        "nrmse",
        "ssim_brain_mask_mean",
        "gradient_energy_ratio",
        "high_frequency_energy_ratio",
        "outside_mask_mae",
        "outside_mask_max_abs_change",
        "smooth_intensity_field_cv_proxy",
    ]

    grouping = [
        "condition",
        "degradation_type",
        "severity",
    ]

    summary = (
        audit_df
        .groupby(grouping, dropna=False)[metric_columns]
        .agg(["count", "mean", "std", "min", "max"])
    )

    summary.columns = [
        f"{metric}_{stat}"
        for metric, stat in summary.columns
    ]

    summary = summary.reset_index()

    counts = (
        audit_df.groupby(grouping, dropna=False)
        .size()
        .reset_index(name="participant_count")
    )

    return summary.merge(counts, on=grouping, how="left")


# ------------------------------------------------------------
# MAIN
# ------------------------------------------------------------

def main():
    print("=" * 70)
    print("RASC-MRI EXPERIMENT 02 QUALITY/SEVERITY AUDIT")
    print("=" * 70)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not MANIFEST_PATH.is_file():
        raise FileNotFoundError(
            f"Manifest not found: {MANIFEST_PATH}"
        )

    manifest = pd.read_csv(MANIFEST_PATH)

    required_columns = [
        "subject_id",
        "split",
        "condition",
        "degradation_type",
        "severity",
        "random_seed",
        "clean_reference_path",
        "degraded_image_path",
        "source_mask_path",
        "output_shape",
        "geometry_verified",
    ]

    missing = [
        column for column in required_columns
        if column not in manifest.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required manifest columns: {missing}"
        )

    print(f"Manifest rows: {len(manifest)}")
    print(
        f"Unique participants: "
        f"{manifest['subject_id'].nunique()}"
    )
    print(
        f"Unique conditions: "
        f"{manifest['condition'].nunique()}"
    )

    duplicate_pairs = int(
        manifest.duplicated(
            subset=["subject_id", "condition"]
        ).sum()
    )

    print(f"Duplicate participant-condition pairs: {duplicate_pairs}")

    if duplicate_pairs:
        raise ValueError(
            "Duplicate participant-condition records detected"
        )

    records = []
    errors = []

    for index, row in manifest.iterrows():
        label = (
            f"{index + 1}/{len(manifest)} "
            f"{row['subject_id']} | {row['condition']}"
        )

        print(f"\nAuditing {label}")

        try:
            result = audit_row(row)
            records.append(result)

            print(
                f"  PASS | PSNR={result['psnr_db']:.3f} dB"
                f" | NRMSE={result['nrmse']:.5f}"
                f" | MAE={result['mae']:.5f}"
            )

        except Exception as exc:
            errors.append({
                "manifest_row": int(index),
                "subject_id": str(row.get("subject_id", "")),
                "condition": str(row.get("condition", "")),
                "error": str(exc),
            })

            print(f"  FAIL | {exc}")

    audit_df = pd.DataFrame(records)

    if not audit_df.empty:
        audit_df.to_csv(
            OUTPUT_DIR / "PARTICIPANT_LEVEL_AUDIT.csv",
            index=False,
        )

        condition_df = summarize_conditions(audit_df)

        condition_df.to_csv(
            OUTPUT_DIR / "CONDITION_LEVEL_SUMMARY.csv",
            index=False,
        )

    error_df = pd.DataFrame(errors)

    error_df.to_csv(
        OUTPUT_DIR / "INTEGRITY_AUDIT.csv",
        index=False,
    )

    # Expected number of records per condition is 40 in this pilot.
    condition_counts = (
        manifest.groupby("condition")["subject_id"]
        .nunique()
        .to_dict()
    )

    expected_per_condition = 40

    condition_count_checks = {
        str(condition): {
            "unique_participants": int(count),
            "expected_participants": expected_per_condition,
            "pass": bool(count == expected_per_condition),
        }
        for condition, count in condition_counts.items()
    }

    geometry_passes = (
        int(audit_df["geometry_pass"].sum())
        if not audit_df.empty else 0
    )

    outside_mask_max = (
        float(audit_df["outside_mask_max_abs_change"].max())
        if not audit_df.empty else None
    )

    summary = {
        "experiment": "RASC_MRI_EXP02_QUALITY_SEVERITY_AUDIT",
        "run_directory": str(RUN_DIR),
        "manifest_path": str(MANIFEST_PATH),
        "manifest_rows": int(len(manifest)),
        "unique_participants": int(
            manifest["subject_id"].nunique()
        ),
        "unique_conditions": int(
            manifest["condition"].nunique()
        ),
        "duplicate_participant_condition_pairs": duplicate_pairs,
        "successful_audits": int(len(audit_df)),
        "failed_audits": int(len(errors)),
        "geometry_passes": geometry_passes,
        "all_successful_geometry_checks_passed": bool(
            len(audit_df) > 0
            and geometry_passes == len(audit_df)
        ),
        "condition_participant_count_checks": condition_count_checks,
        "maximum_outside_mask_absolute_change": outside_mask_max,
        "ssim_available": SKIMAGE_AVAILABLE,
        "ssim_note": (
            "3D local SSIM map averaged within brain mask."
            if SKIMAGE_AVAILABLE
            else "Not calculated: install scikit-image."
        ),
        "source_images_modified": False,
        "source_masks_modified": False,
        "degraded_images_modified": False,
        "training_performed": False,
        "restoration_performed": False,
        "audit_status": (
            "AUDIT_COMPLETED_WITHOUT_FILE_ERRORS"
            if len(errors) == 0
            else "AUDIT_COMPLETED_WITH_ERRORS"
        ),
        "interpretation_warning": (
            "Metrics quantify differences from synthetic clean references. "
            "They do not establish clinical realism, anatomical safety, "
            "scanner robustness, or clinical utility."
        ),
    }

    with open(
        OUTPUT_DIR / "AUDIT_SUMMARY.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 70)
    print("AUDIT SUMMARY")
    print("=" * 70)

    print(json.dumps(summary, indent=2))

    print("\nOutput directory:")
    print(OUTPUT_DIR)

    if errors:
        print(
            "\nWARNING: Some records failed. "
            "Inspect INTEGRITY_AUDIT.csv."
        )
        return 2

    if len(audit_df) != len(manifest):
        print("\nWARNING: Audit row count does not match manifest.")
        return 3

    print("\nAll manifest records were processed.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc()
        sys.exit(1)
