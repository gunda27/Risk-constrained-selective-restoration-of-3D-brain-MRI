"""
RASC-MRI STAGE 4E — EXPANDED ANATOMICAL-PRESERVATION PROXY AUDIT
================================================================

Purpose
-------
Audit the 220 Stage 4D-D full-volume degraded/restored NIfTI pairs against
their validation brain masks. This is an image/mask proxy audit only. It does
NOT establish tissue-level anatomical preservation.

Inputs
------
G:\RASC_MRI_TMI\16_STAGE04D_D_EXPANDED_FULL_VOLUME\
    RUN_EXPANDED_VALIDATION\STAGE04D_D_RESULTS.csv

G:\RASC_MRI_TMI\11_STAGE04B_MULTIDEGRADATION_INDEX\
    RUN_20261228_145827\STAGE04B_DEVELOPMENT_PARTICIPANT_INDEX.csv

Outputs
-------
G:\RASC_MRI_TMI\17_STAGE04E_ANATOMICAL_PRESERVATION_AUDIT\RUN_<timestamp>\
    STAGE04E_PROXY_RESULTS.csv
    STAGE04E_GROUP_SUMMARY.csv
    STAGE04E_FAILURES.csv
    STAGE04E_SUMMARY.json

Run
---
& 'C:\Python314\python.exe' `
  'D:\Risk-constrained-selective-restoration-of-3D-brain-MRI\rasc_mri_stage04e_anatomical_proxy_audit.py'

The script does not open the held-out test index or test images.
It does not modify any source NIfTI, mask, or Stage 4D-D output.
"""

from __future__ import annotations

import json
import traceback
from datetime import datetime
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.ndimage import binary_dilation, binary_erosion


PROJECT_ROOT = Path(r"G:\RASC_MRI_TMI")

STAGE4B_ROOT = (
    PROJECT_ROOT
    / "11_STAGE04B_MULTIDEGRADATION_INDEX"
    / "RUN_20261228_145827"
)

STAGE4D_RESULTS = (
    PROJECT_ROOT
    / "16_STAGE04D_D_EXPANDED_FULL_VOLUME"
    / "RUN_EXPANDED_VALIDATION"
    / "STAGE04D_D_RESULTS.csv"
)

OUTPUT_BASE = PROJECT_ROOT / "17_STAGE04E_ANATOMICAL_PRESERVATION_AUDIT"

EXPECTED_ROWS = 220
EXPECTED_UNIQUE_PARTICIPANTS = 121
AFFINE_ATOL = 1e-4
INTENSITY_TOLERANCE = 1e-5


def stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, allow_nan=False)


def find_split_column(df: pd.DataFrame) -> str:
    for col in ("split", "existing_split", "data_split"):
        if col in df.columns:
            return col
    raise KeyError(
        "No recognized split column in Stage 4B development index. "
        f"Columns: {list(df.columns)}"
    )


def build_validation_mask_lookup() -> dict[str, str]:
    index_path = STAGE4B_ROOT / "STAGE04B_DEVELOPMENT_PARTICIPANT_INDEX.csv"
    if not index_path.is_file():
        raise FileNotFoundError(index_path)

    dev = pd.read_csv(index_path)
    required = {"participant_id", "mask_path"}
    missing = required - set(dev.columns)
    if missing:
        raise KeyError(f"Stage 4B development index missing columns: {sorted(missing)}")

    split_col = find_split_column(dev)
    dev["participant_id"] = dev["participant_id"].astype(str).str.strip()
    split = dev[split_col].astype(str).str.strip().str.lower()
    val = dev[split.isin({"validation", "val"})].copy()

    if val["participant_id"].duplicated().any():
        duplicated = val.loc[
            val["participant_id"].duplicated(keep=False), "participant_id"
        ].tolist()
        raise RuntimeError(
            "Duplicate validation participant IDs in development index: "
            f"{duplicated[:10]}"
        )

    lookup = {}
    for _, row in val.iterrows():
        pid = str(row["participant_id"]).strip()
        mask_path = str(row["mask_path"]).strip()
        if not mask_path or mask_path.lower() == "nan":
            raise RuntimeError(f"Missing mask_path for validation participant {pid}")
        lookup[pid] = mask_path

    if not lookup:
        raise RuntimeError("No validation participants found in Stage 4B index.")
    return lookup


def finite_array(name: str, arr: np.ndarray) -> None:
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} contains NaN or infinite values.")


def mean_abs(x: np.ndarray) -> float:
    return float(np.mean(np.abs(x), dtype=np.float64))


def safe_quantiles(x: np.ndarray) -> tuple[float, float, float]:
    q = np.percentile(x, [1, 50, 99])
    return float(q[0]), float(q[1]), float(q[2])


def audit_one(row: pd.Series, mask_lookup: dict[str, str]) -> dict:
    pid = str(row["participant_id"]).strip()
    degraded_path = Path(str(row["degraded_nifti"]))
    restored_path = Path(str(row["restored_nifti"]))

    if pid not in mask_lookup:
        raise RuntimeError(f"No validation brain mask found for {pid}")

    mask_path = Path(mask_lookup[pid])
    for p in (degraded_path, restored_path, mask_path):
        if not p.is_file():
            raise FileNotFoundError(p)

    degraded_nii = nib.load(str(degraded_path))
    restored_nii = nib.load(str(restored_path))
    mask_nii = nib.load(str(mask_path))

    if degraded_nii.shape != restored_nii.shape:
        raise ValueError("Degraded/restored image shape mismatch.")
    if degraded_nii.shape != mask_nii.shape:
        raise ValueError("Image/brain-mask shape mismatch.")
    if len(degraded_nii.shape) != 3:
        raise ValueError(f"Expected 3D images, got shape {degraded_nii.shape}.")
    if not np.allclose(
        degraded_nii.affine, restored_nii.affine, atol=AFFINE_ATOL, rtol=0
    ):
        raise ValueError("Degraded/restored affine mismatch.")
    if not np.allclose(
        degraded_nii.affine, mask_nii.affine, atol=AFFINE_ATOL, rtol=0
    ):
        raise ValueError("Image/brain-mask affine mismatch.")

    degraded = degraded_nii.get_fdata(dtype=np.float32)
    restored = restored_nii.get_fdata(dtype=np.float32)
    mask_raw = mask_nii.get_fdata(dtype=np.float32)

    finite_array("degraded image", degraded)
    finite_array("restored image", restored)
    finite_array("brain mask", mask_raw)

    mask = mask_raw > 0
    if not mask.any():
        raise ValueError("Brain mask is empty.")

    # Stage 4C output is clamped to [0, 1]. Allow tiny float serialization error.
    restored_min = float(np.min(restored))
    restored_max = float(np.max(restored))
    if restored_min < -INTENSITY_TOLERANCE or restored_max > 1.0 + INTENSITY_TOLERANCE:
        raise ValueError(
            f"Restored intensity outside expected [0,1]: "
            f"min={restored_min}, max={restored_max}"
        )

    inside = mask
    outside = ~mask
    n_inside = int(inside.sum())
    n_outside = int(outside.sum())

    d_in = degraded[inside]
    r_in = restored[inside]
    d_out = degraded[outside] if n_outside else np.zeros(0, dtype=np.float32)
    r_out = restored[outside] if n_outside else np.zeros(0, dtype=np.float32)

    d_q01, d_q50, d_q99 = safe_quantiles(d_in)
    r_q01, r_q50, r_q99 = safe_quantiles(r_in)

    # Boundary shell inside the brain mask and the immediately adjacent
    # outside-mask shell are kept distinct.
    eroded = binary_erosion(inside, iterations=1, border_value=0)
    dilated = binary_dilation(inside, iterations=1, border_value=0)
    inner_boundary = inside & ~eroded
    outer_boundary = dilated & ~inside

    inner_boundary_change = (
        mean_abs(restored[inner_boundary] - degraded[inner_boundary])
        if inner_boundary.any()
        else None
    )
    outer_boundary_abs_restored = (
        mean_abs(restored[outer_boundary]) if outer_boundary.any() else None
    )

    outside_abs_mean = mean_abs(r_out) if n_outside else 0.0
    outside_nonzero_fraction = (
        float(np.mean(np.abs(r_out) > INTENSITY_TOLERANCE))
        if n_outside
        else 0.0
    )

    # Mask support itself is unchanged; report intensity changes separately.
    inside_change = mean_abs(r_in - d_in)
    inside_mean_shift = float(np.mean(r_in) - np.mean(d_in))
    inside_sd_ratio = (
        float(np.std(r_in) / np.std(d_in))
        if float(np.std(d_in)) > 1e-12
        else None
    )

    # Keep all results numeric/JSON-safe; no tissue class is inferred.
    return {
        "recipe_key": str(row["recipe_key"]),
        "participant_id": pid,
        "degradation_type": str(row["degradation_type"]),
        "severity": str(row["severity"]),
        "status": "PASS",
        "image_shape": str(tuple(int(x) for x in degraded_nii.shape)),
        "mask_voxels": n_inside,
        "outside_mask_voxels": n_outside,
        "inner_boundary_voxels": int(inner_boundary.sum()),
        "outer_boundary_voxels": int(outer_boundary.sum()),
        "restored_min": restored_min,
        "restored_max": restored_max,
        "inside_degraded_mean": float(np.mean(d_in)),
        "inside_restored_mean": float(np.mean(r_in)),
        "inside_mean_intensity_shift": inside_mean_shift,
        "inside_degraded_sd": float(np.std(d_in)),
        "inside_restored_sd": float(np.std(r_in)),
        "inside_sd_ratio_restored_over_degraded": inside_sd_ratio,
        "inside_degraded_q01": d_q01,
        "inside_degraded_q50": d_q50,
        "inside_degraded_q99": d_q99,
        "inside_restored_q01": r_q01,
        "inside_restored_q50": r_q50,
        "inside_restored_q99": r_q99,
        "inside_mean_absolute_change_restored_vs_degraded": inside_change,
        "inner_boundary_mean_absolute_change": inner_boundary_change,
        "outer_boundary_mean_absolute_restored_intensity": outer_boundary_abs_restored,
        "outside_mask_mean_absolute_restored_intensity": outside_abs_mean,
        "outside_mask_fraction_abs_intensity_gt_1e-5": outside_nonzero_fraction,
        "geometry_verified": True,
        "test_split_accessed": False,
        "interpretation_limit": "Image/mask proxy only; not tissue-level anatomical evidence.",
    }


def main() -> None:
    if not STAGE4D_RESULTS.is_file():
        raise FileNotFoundError(
            f"Stage 4D-D results not found: {STAGE4D_RESULTS}\n"
            "Run Stage 4D-D successfully before Stage 4E."
        )

    df = pd.read_csv(STAGE4D_RESULTS)
    required = {
        "recipe_key", "participant_id", "degradation_type", "severity",
        "degraded_nifti", "restored_nifti", "status",
    }
    missing = required - set(df.columns)
    if missing:
        raise KeyError(f"Stage 4D-D results missing columns: {sorted(missing)}")

    if len(df) != EXPECTED_ROWS:
        raise RuntimeError(
            f"Expected exactly {EXPECTED_ROWS} Stage 4D-D rows, found {len(df)}."
        )
    if df["recipe_key"].astype(str).duplicated().any():
        raise RuntimeError("Duplicate recipe_key values in Stage 4D-D results.")
    if not (df["status"].astype(str).str.upper() == "PASS").all():
        raise RuntimeError("Stage 4D-D results contain non-PASS rows.")
    if "test_split_accessed" in df.columns:
        if (df["test_split_accessed"].astype(str).str.upper() != "FALSE").any():
            raise RuntimeError("Stage 4D-D reports test_split_accessed != FALSE.")

    unique_pids = int(df["participant_id"].astype(str).nunique())
    if unique_pids != EXPECTED_UNIQUE_PARTICIPANTS:
        raise RuntimeError(
            f"Expected {EXPECTED_UNIQUE_PARTICIPANTS} unique validation participants, "
            f"found {unique_pids}."
        )

    mask_lookup = build_validation_mask_lookup()
    out = OUTPUT_BASE / f"RUN_{stamp()}"
    out.mkdir(parents=True, exist_ok=False)

    rows = []
    failures = []

    print("=" * 78)
    print("RASC-MRI STAGE 4E — EXPANDED ANATOMICAL-PRESERVATION PROXY AUDIT")
    print("=" * 78)
    print(f"Recipes: {len(df)} | unique participants: {unique_pids}")
    print("Held-out test split: LOCKED / NOT ACCESSED")

    for i, row in df.iterrows():
        try:
            result = audit_one(row, mask_lookup)
            rows.append(result)
            print(
                f"[{i+1:03d}/{len(df)}] PASS | {result['participant_id']} | "
                f"{result['degradation_type']} | {result['severity']}"
            )
        except Exception as exc:
            failures.append({
                "recipe_key": row.get("recipe_key"),
                "participant_id": row.get("participant_id"),
                "degradation_type": row.get("degradation_type"),
                "severity": row.get("severity"),
                "status": "FAIL",
                "error": str(exc),
                "traceback": traceback.format_exc(),
            })
            print(
                f"[{i+1:03d}/{len(df)}] FAIL | {row.get('participant_id')} | {exc}"
            )

    result_df = pd.DataFrame(rows)
    failure_df = pd.DataFrame(failures)

    results_path = out / "STAGE04E_PROXY_RESULTS.csv"
    group_path = out / "STAGE04E_GROUP_SUMMARY.csv"
    failure_path = out / "STAGE04E_FAILURES.csv"

    result_df.to_csv(results_path, index=False)
    failure_df.to_csv(failure_path, index=False)

    if not result_df.empty:
        group_df = (
            result_df.groupby(["degradation_type", "severity"], dropna=False)
            .agg(
                recipes=("recipe_key", "count"),
                unique_participants=("participant_id", "nunique"),
                mean_inside_abs_change=(
                    "inside_mean_absolute_change_restored_vs_degraded", "mean"
                ),
                mean_inner_boundary_change=(
                    "inner_boundary_mean_absolute_change", "mean"
                ),
                mean_outside_mask_abs_intensity=(
                    "outside_mask_mean_absolute_restored_intensity", "mean"
                ),
                mean_outside_mask_nonzero_fraction=(
                    "outside_mask_fraction_abs_intensity_gt_1e-5", "mean"
                ),
                mean_inside_sd_ratio=(
                    "inside_sd_ratio_restored_over_degraded", "mean"
                ),
            )
            .reset_index()
        )
    else:
        group_df = pd.DataFrame()
    group_df.to_csv(group_path, index=False)

    completed = len(result_df) == EXPECTED_ROWS and len(failure_df) == 0
    summary = {
        "stage": "STAGE04E_EXPANDED_ANATOMICAL_PRESERVATION_PROXY_AUDIT",
        "run_timestamp": out.name.replace("RUN_", ""),
        "recipes_expected": EXPECTED_ROWS,
        "recipes_passed": int(len(result_df)),
        "failures": int(len(failure_df)),
        "unique_validation_participants": unique_pids,
        "test_split_accessed": False,
        "test_split_access_allowed": False,
        "tissue_level_anatomical_preservation_claim_supported": False,
        "interpretation": (
            "This audit quantifies mask-relative intensity behavior, boundary-shell "
            "changes, and out-of-mask intensity. These are preservation proxies only. "
            "They do not establish preservation of cortical thickness, gray/white matter "
            "boundaries, subcortical structures, ventricles, lesions, or landmarks."
        ),
        "limitations": [
            "The brain mask defines only a broad support region; it is not a tissue segmentation.",
            "The Stage 4D-D degraded image is the comparison reference, not the clean image.",
            "No independent tissue labels, cortical surfaces, landmarks, or expert anatomical ratings are used.",
            "The 220 recipes are repeated observations from 121 participants; recipe rows are not independent participants.",
            "Stage 4C resolution_proxy factors 2 and 3 both use effective factor 0.95 because the original clamp is preserved.",
        ],
        "results_csv": str(results_path),
        "group_summary_csv": str(group_path),
        "failures_csv": str(failure_path),
        "completed": completed,
    }
    write_json(out / "STAGE04E_SUMMARY.json", summary)

    print("\nSTAGE 4E SUMMARY")
    print(json.dumps(summary, indent=2))
    if not completed:
        raise RuntimeError(
            "Stage 4E incomplete. Inspect STAGE04E_FAILURES.csv before proceeding."
        )
    print("\nSTAGE 4E COMPLETED — PROXY AUDIT ONLY.")


if __name__ == "__main__":
    main()
