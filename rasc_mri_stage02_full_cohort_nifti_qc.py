
from pathlib import Path
from datetime import datetime
import csv
import json
import traceback

import nibabel as nib
import numpy as np
from scipy import ndimage


# ============================================================
# RASC-MRI STAGE 2
# Full-cohort NIfTI and SynthStrip mask technical QC
#
# Read-only with respect to original MRI and mask files.
# Uses real ABIDE-I participants from the existing manifest.
# ============================================================

# ============================================================
# PORTABLE PATH CONFIGURATION
# Set environment variables before running this script.
# ============================================================

import os

_DATA_ROOT_VALUE = os.environ.get("RASC_MRI_DATA_ROOT")
_OUTPUT_ROOT_VALUE = os.environ.get("RASC_MRI_OUTPUT_ROOT")

if not _DATA_ROOT_VALUE:
    raise RuntimeError(
        "Set RASC_MRI_DATA_ROOT before running Stage 2."
    )

if not _OUTPUT_ROOT_VALUE:
    raise RuntimeError(
        "Set RASC_MRI_OUTPUT_ROOT before running Stage 2."
    )

DATA_ROOT = Path(_DATA_ROOT_VALUE)
OUTPUT_ROOT_BASE = Path(_OUTPUT_ROOT_VALUE)

MANIFEST = (
    DATA_ROOT
    / "03_PREPROCESSED"
    / "02_PARTICIPANT_SPLIT"
    / "01_QARDNET_PARTICIPANT_SPLIT_MANIFEST.csv"
)

RESULTS = (
    DATA_ROOT
    / "03_PREPROCESSED"
    / "08_SYNTHSTRIP_FULL_COHORT"
    / "01_FULL_COHORT_SYNTHSTRIP_RESULTS.csv"
)

OUTPUT_ROOT = OUTPUT_ROOT_BASE / "06_FULL_COHORT_NIFTI_QC"

RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S")
OUT = OUTPUT_ROOT / f"RUN_{RUN_ID}"

# Geometry comparison tolerance, in affine coordinate units.
AFFINE_TOL = 1e-4

# Exploratory flags, not anatomical acceptance thresholds.
LOW_MASK_FRACTION = 0.05
HIGH_MASK_FRACTION = 0.35
LOW_BRAIN_VOLUME_ML = 500.0
HIGH_BRAIN_VOLUME_ML = 2500.0


def safe_float(value):
    try:
        return float(value)
    except Exception:
        return float("nan")


def check_geometry(img, mask):
    return (
        tuple(img.shape) == tuple(mask.shape)
        and np.allclose(
            img.affine,
            mask.affine,
            atol=AFFINE_TOL,
            rtol=0
        )
    )


def boundary_contact(mask):
    """Check whether foreground mask voxels touch volume faces."""
    return bool(
        np.any(mask[0, :, :])
        or np.any(mask[-1, :, :])
        or np.any(mask[:, 0, :])
        or np.any(mask[:, -1, :])
        or np.any(mask[:, :, 0])
        or np.any(mask[:, :, -1])
    )


def connected_component_statistics(mask):
    """
    6-connected component analysis.
    A disconnected component is a QC indicator, not automatically
    proof of anatomical failure.
    """
    structure = ndimage.generate_binary_structure(3, 1)
    labels, count = ndimage.label(mask, structure=structure)

    if count == 0:
        return 0, 0.0

    sizes = np.bincount(labels.ravel())[1:]
    largest = int(sizes.max()) if sizes.size else 0
    total = int(mask.sum())

    largest_fraction = (
        largest / total if total > 0 else 0.0
    )

    return int(count), float(largest_fraction)


def audit_one(row):
    sid = row["subject_id"]

    result = {
        "subject_id": sid,
        "site": row.get("site", row.get("SITE", "")),
        "diagnosis": row.get("diagnosis", row.get("DIAGNOSIS", "")),
        "split": row.get("split", row.get("existing_split", "")),
        "processing_type": row.get("processing_type", ""),
        "status": row.get("status", ""),
        "qc_status": "NOT_EVALUATED",
        "error_message": "",
        "warning_flags": "",
    }

    warnings = []

    input_path = Path(row["input_path"])
    stripped_path = Path(row["stripped_path"])
    mask_path = Path(row["mask_path"])

    result["input_exists"] = input_path.is_file()
    result["stripped_exists"] = stripped_path.is_file()
    result["mask_exists"] = mask_path.is_file()

    if not all([
        result["input_exists"],
        result["stripped_exists"],
        result["mask_exists"]
    ]):
        result["qc_status"] = "FAIL_MISSING_FILE"
        result["error_message"] = "One or more files missing"
        return result

    try:
        # Load actual source, stripped image and brain mask.
        source_img = nib.load(str(input_path))
        stripped_img = nib.load(str(stripped_path))
        mask_img = nib.load(str(mask_path))

        result["source_shape"] = str(tuple(source_img.shape))
        result["stripped_shape"] = str(tuple(stripped_img.shape))
        result["mask_shape"] = str(tuple(mask_img.shape))

        if (
            len(source_img.shape) != 3
            or len(stripped_img.shape) != 3
            or len(mask_img.shape) != 3
        ):
            raise ValueError("Expected three-dimensional NIfTI volumes")

        if (
            source_img.shape != stripped_img.shape
            or source_img.shape != mask_img.shape
        ):
            result["qc_status"] = "FAIL_SHAPE_MISMATCH"
            result["error_message"] = "Image/mask dimensions differ"
            return result

        source_affine = source_img.affine
        stripped_affine = stripped_img.affine
        mask_affine = mask_img.affine

        source_stripped_affine_ok = np.allclose(
            source_affine, stripped_affine,
            atol=AFFINE_TOL, rtol=0
        )

        source_mask_affine_ok = np.allclose(
            source_affine, mask_affine,
            atol=AFFINE_TOL, rtol=0
        )

        result["source_stripped_affine_ok"] = bool(
            source_stripped_affine_ok
        )
        result["source_mask_affine_ok"] = bool(
            source_mask_affine_ok
        )

        if not source_stripped_affine_ok or not source_mask_affine_ok:
            result["qc_status"] = "FAIL_AFFINE_MISMATCH"
            result["error_message"] = "Image/mask affine mismatch"
            return result

        # Read data as float32 to limit memory consumption.
        source = source_img.get_fdata(dtype=np.float32)
        stripped = stripped_img.get_fdata(dtype=np.float32)
        mask_data = mask_img.get_fdata(dtype=np.float32)

        source_finite = bool(np.isfinite(source).all())
        stripped_finite = bool(np.isfinite(stripped).all())
        mask_finite = bool(np.isfinite(mask_data).all())

        result["source_all_finite"] = source_finite
        result["stripped_all_finite"] = stripped_finite
        result["mask_all_finite"] = mask_finite

        if not (source_finite and stripped_finite and mask_finite):
            result["qc_status"] = "FAIL_NONFINITE"
            result["error_message"] = "Non-finite voxel values"
            return result

        # Verify that mask is binary within numerical tolerance.
        binary_ok = bool(
            np.all(
                (np.abs(mask_data) < 1e-6)
                | (np.abs(mask_data - 1.0) < 1e-6)
            )
        )

        result["mask_binary_ok"] = binary_ok

        if not binary_ok:
            result["qc_status"] = "FAIL_NON_BINARY_MASK"
            result["error_message"] = "Mask contains non-binary values"
            return result

        mask = mask_data > 0.5

        voxel_count = int(mask.sum())
        total_voxels = int(mask.size)

        result["mask_voxels"] = voxel_count
        result["total_voxels"] = total_voxels

        if voxel_count == 0:
            result["qc_status"] = "FAIL_EMPTY_MASK"
            result["error_message"] = "Brain mask is empty"
            return result

        voxel_sizes = np.asarray(
            stripped_img.header.get_zooms()[:3],
            dtype=np.float64
        )

        voxel_volume_mm3 = float(np.prod(voxel_sizes))
        brain_volume_ml = (
            voxel_count * voxel_volume_mm3 / 1000.0
        )

        mask_fraction = voxel_count / total_voxels

        result["voxel_size_x_mm"] = float(voxel_sizes[0])
        result["voxel_size_y_mm"] = float(voxel_sizes[1])
        result["voxel_size_z_mm"] = float(voxel_sizes[2])
        result["voxel_volume_mm3"] = voxel_volume_mm3
        result["brain_mask_volume_ml"] = brain_volume_ml
        result["mask_fraction"] = float(mask_fraction)

        # Exploratory distribution flags.
        if mask_fraction < LOW_MASK_FRACTION:
            warnings.append("LOW_MASK_FRACTION")

        if mask_fraction > HIGH_MASK_FRACTION:
            warnings.append("HIGH_MASK_FRACTION")

        if brain_volume_ml < LOW_BRAIN_VOLUME_ML:
            warnings.append("LOW_MASK_VOLUME")

        if brain_volume_ml > HIGH_BRAIN_VOLUME_ML:
            warnings.append("HIGH_MASK_VOLUME")

        # Connected components.
        components, largest_fraction = (
            connected_component_statistics(mask)
        )

        result["connected_components_6conn"] = components
        result["largest_component_fraction"] = largest_fraction

        if components > 1:
            warnings.append("MULTIPLE_CONNECTED_COMPONENTS")

        # Volume boundary contact.
        touches_boundary = boundary_contact(mask)
        result["mask_touches_volume_boundary"] = touches_boundary

        if touches_boundary:
            warnings.append("MASK_TOUCHES_VOLUME_BOUNDARY")

        # Intensity statistics inside mask.
        source_inside = source[mask]
        stripped_inside = stripped[mask]

        result["source_mask_mean"] = float(
            np.mean(source_inside)
        )
        result["source_mask_std"] = float(
            np.std(source_inside)
        )
        result["stripped_mask_mean"] = float(
            np.mean(stripped_inside)
        )
        result["stripped_mask_std"] = float(
            np.std(stripped_inside)
        )

        # Outside-mask change is informative but not an anatomy test.
        outside = ~mask

        if np.any(outside):
            outside_difference = np.abs(
                stripped[outside] - source[outside]
            )

            result["outside_mask_mae"] = float(
                np.mean(outside_difference)
            )
        else:
            result["outside_mask_mae"] = float("nan")

        result["warning_flags"] = ";".join(warnings)

        # Technical pass does not mean anatomical approval.
        result["qc_status"] = (
            "TECHNICAL_PASS_WITH_WARNINGS"
            if warnings else "TECHNICAL_PASS"
        )

    except Exception as exc:
        result["qc_status"] = "FAIL_EXCEPTION"
        result["error_message"] = (
            f"{type(exc).__name__}: {str(exc)}"
        )

    return result


def main():
    OUT.mkdir(parents=True, exist_ok=False)

    with MANIFEST.open(
        "r", newline="", encoding="utf-8-sig"
    ) as f:
        manifest_rows = list(csv.DictReader(f))

    with RESULTS.open(
        "r", newline="", encoding="utf-8-sig"
    ) as f:
        result_rows = list(csv.DictReader(f))

    manifest_ids = [r["subject_id"] for r in manifest_rows]
    result_ids = [r["subject_id"] for r in result_rows]

    if len(manifest_ids) != len(set(manifest_ids)):
        raise RuntimeError("Duplicate participant IDs in manifest")

    if len(result_ids) != len(set(result_ids)):
        raise RuntimeError("Duplicate participant IDs in results")

    if set(manifest_ids) != set(result_ids):
        raise RuntimeError(
            "Manifest/result participant sets do not match"
        )

    # Preserve manifest order and attach processing metadata.
    result_lookup = {r["subject_id"]: r for r in result_rows}

    ordered_rows = [
        result_lookup[sid] for sid in manifest_ids
    ]

    print(f"Participants to audit: {len(ordered_rows)}")
    print(f"Output directory: {OUT}")

    audited = []

    for index, row in enumerate(ordered_rows, start=1):
        item = audit_one(row)
        audited.append(item)

        print(
            f"[{index}/{len(ordered_rows)}] "
            f"{item['subject_id']} : {item['qc_status']}"
        )

    # Participant-level results.
    csv_path = OUT / "STAGE02_PARTICIPANT_NIFTI_QC.csv"

    fieldnames = sorted({
        key for item in audited for key in item.keys()
    })

    with csv_path.open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=fieldnames, extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(audited)

    # Summary counts.
    status_counts = {}
    processing_counts = {}
    warning_counts = {}

    for item in audited:
        status = item["qc_status"]
        status_counts[status] = status_counts.get(status, 0) + 1

        processing = item.get("processing_type", "UNKNOWN")
        processing_counts[processing] = (
            processing_counts.get(processing, 0) + 1
        )

        for warning in filter(
            None, item.get("warning_flags", "").split(";")
        ):
            warning_counts[warning] = (
                warning_counts.get(warning, 0) + 1
            )

    summary = {
        "stage": "RASC-MRI Stage 2",
        "run_id": RUN_ID,
        "participants_audited": len(audited),
        "status_counts": status_counts,
        "processing_type_counts": processing_counts,
        "warning_counts": warning_counts,
        "technical_pass_definition": (
            "NIfTI readability, 3D dimensions, matching geometry, "
            "finite values, nonempty binary mask"
        ),
        "anatomical_approval": (
            "NOT ESTABLISHED BY THIS TECHNICAL AUDIT"
        ),
    }

    with (OUT / "STAGE02_SUMMARY.json").open(
        "w", encoding="utf-8"
    ) as f:
        json.dump(summary, f, indent=2)

    # Human-readable report.
    report = [
        "RASC-MRI STAGE 2 FULL-COHORT NIFTI QC",
        "=" * 55,
        f"Run: {RUN_ID}",
        f"Participants: {len(audited)}",
        "",
        "QC STATUS COUNTS:",
    ]

    for key, value in sorted(status_counts.items()):
        report.append(f"{key}: {value}")

    report += ["", "WARNING COUNTS:"]

    for key, value in sorted(warning_counts.items()):
        report.append(f"{key}: {value}")

    report += [
        "",
        "IMPORTANT:",
        "Technical validation is not anatomical approval.",
        "Visual anatomical review remains necessary.",
        "No source MRI, mask, or split manifest was modified.",
    ]

    (OUT / "STAGE02_AUDIT_REPORT.txt").write_text(
        "\n".join(report),
        encoding="utf-8"
    )

    # Separate exception and technical failure records.
    failures = [
        x for x in audited
        if x["qc_status"].startswith("FAIL")
    ]

    with (OUT / "STAGE02_FAILURES.json").open(
        "w", encoding="utf-8"
    ) as f:
        json.dump(failures, f, indent=2)

    print("\n========== STAGE 2 COMPLETE ==========")
    print(json.dumps(summary, indent=2))
    print(f"\nResults: {OUT}")


if __name__ == "__main__":
    main()
