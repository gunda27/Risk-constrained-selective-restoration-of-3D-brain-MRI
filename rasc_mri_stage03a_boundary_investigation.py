
from __future__ import annotations

import os
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import nibabel as nib
import numpy as np


# ============================================================
# STAGE 3A: FULL INVESTIGATION OF 53 MASK-BOUNDARY WARNINGS
# Read-only. No MRI or mask files are modified.
# ============================================================


REPO = Path(__file__).resolve().parent

_DATA_ROOT_VALUE = os.environ.get("RASC_MRI_DATA_ROOT")
_OUTPUT_ROOT_VALUE = os.environ.get("RASC_MRI_OUTPUT_ROOT")

if not _DATA_ROOT_VALUE:
    raise RuntimeError(
        "Set the RASC_MRI_DATA_ROOT environment variable before running this script."
    )

if not _OUTPUT_ROOT_VALUE:
    raise RuntimeError(
        "Set the RASC_MRI_OUTPUT_ROOT environment variable before running this script."
    )

DATA_ROOT = Path(_DATA_ROOT_VALUE)
OUTPUT_ROOT_BASE = Path(_OUTPUT_ROOT_VALUE)

STAGE2_RUN = os.environ.get(
    "RASC_MRI_STAGE2_RUN",
    "RUN_20261227_160045"
)

STAGE2_DIR = (
    OUTPUT_ROOT_BASE
    / "06_FULL_COHORT_NIFTI_QC"
    / STAGE2_RUN
)

STAGE2_QC = (
    STAGE2_DIR / "STAGE02_PARTICIPANT_NIFTI_QC.csv"
)

WARNING_LIST = (
    STAGE2_DIR / "STAGE02_BOUNDARY_WARNING_PARTICIPANTS.csv"
)

SYNTHSTRIP_RESULTS = (
    DATA_ROOT
    / "03_PREPROCESSED"
    / "08_SYNTHSTRIP_FULL_COHORT"
    / "01_FULL_COHORT_SYNTHSTRIP_RESULTS.csv"
)

OUTPUT_ROOT = (
    OUTPUT_ROOT_BASE / "07_BOUNDARY_INVESTIGATION"
)

def norm(value):
    return (
        str(value).strip().lower().replace(" ", "_").replace("-", "_")
        if value is not None else ""
    )


def read_csv(path):
    if not path.exists():
        raise FileNotFoundError(f"Required CSV not found: {path}")

    with path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        headers = reader.fieldnames or []

    if not rows:
        raise RuntimeError(f"CSV contains no data rows: {path}")

    return rows, headers


def find_column(headers, candidates):
    normalized = {norm(h): h for h in headers}

    for candidate in candidates:
        if norm(candidate) in normalized:
            return normalized[norm(candidate)]

    # Conservative partial-name matching.
    for candidate in candidates:
        c = norm(candidate)
        for key, original in normalized.items():
            if c in key:
                return original

    return None


def get_value(row, headers, candidates):
    column = find_column(headers, candidates)
    if column:
        value = row.get(column)
        if value is not None and str(value).strip():
            return str(value).strip()
    return ""


ID_COLUMNS = [
    "subject_id", "participant_id", "participant", "subject",
    "bids_id", "sub_id", "id"
]

SOURCE_COLUMNS = [
    "source_image_path", "original_image_path",
    "input_image_path", "source_path", "original_path",
    "t1w_path", "t1_path", "input_path"
]

MASK_COLUMNS = [
    "brain_mask_path", "synthstrip_mask_path",
    "mask_path", "brainmask_path", "mask_file"
]

STRIPPED_COLUMNS = [
    "stripped_image_path", "brain_image_path",
    "synthstrip_image_path", "stripped_path",
    "output_image_path"
]


def opposite_direction(code):
    return {
        "L": "R", "R": "L",
        "A": "P", "P": "A",
        "S": "I", "I": "S"
    }.get(code, "UNKNOWN")


def anatomical_face(axis_code, side):
    if side == "HIGH":
        return axis_code
    return opposite_direction(axis_code)


def load_nifti(path, label):
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(f"{label} not found: {path}")

    image = nib.load(str(path))

    if len(image.shape) != 3:
        raise ValueError(
            f"{label} is not 3D: shape={image.shape}"
        )

    data = np.asarray(image.dataobj)

    if not np.all(np.isfinite(data)):
        raise ValueError(f"{label} contains non-finite values")

    return image, data


def inspect_participant(subject_id, qc_row, result_row,
                        qc_headers, result_headers, output_dir):

    source_path = (
        get_value(qc_row, qc_headers, SOURCE_COLUMNS)
        or get_value(result_row, result_headers, SOURCE_COLUMNS)
    )

    mask_path = (
        get_value(qc_row, qc_headers, MASK_COLUMNS)
        or get_value(result_row, result_headers, MASK_COLUMNS)
    )

    stripped_path = (
        get_value(qc_row, qc_headers, STRIPPED_COLUMNS)
        or get_value(result_row, result_headers, STRIPPED_COLUMNS)
    )

    if not source_path:
        raise ValueError("Could not identify original MRI path in CSVs")

    if not mask_path:
        raise ValueError("Could not identify brain-mask path in CSVs")

    source_img, source = load_nifti(source_path, "Original MRI")
    mask_img, mask_data = load_nifti(mask_path, "Brain mask")

    if source.shape != mask_data.shape:
        raise ValueError(
            f"Original MRI/mask shape mismatch: "
            f"{source.shape} vs {mask_data.shape}"
        )

    if not np.allclose(
        source_img.affine, mask_img.affine, atol=1e-4
    ):
        raise ValueError("Original MRI/mask affine mismatch")

    # Binary mask verification.
    unique_values = np.unique(mask_data)

    if not np.all(np.isin(unique_values, [0, 1])):
        raise ValueError(
            f"Mask is not binary. Unique values sample: "
            f"{unique_values[:10].tolist()}"
        )

    mask = mask_data.astype(bool)

    if not np.any(mask):
        raise ValueError("Brain mask is empty")

    # Optional stripped-image geometry check.
    stripped_geometry_status = "NOT_AVAILABLE"

    if stripped_path:
        stripped_img, stripped = load_nifti(
            stripped_path, "Stripped MRI"
        )

        if stripped.shape != source.shape:
            stripped_geometry_status = "SHAPE_MISMATCH"
        elif not np.allclose(
            stripped_img.affine, source_img.affine, atol=1e-4
        ):
            stripped_geometry_status = "AFFINE_MISMATCH"
        else:
            stripped_geometry_status = "PASS"

    axcodes = nib.aff2axcodes(source_img.affine)

    if any(code is None for code in axcodes):
        raise ValueError(f"Could not determine orientation: {axcodes}")

    shape = mask.shape
    total_mask_voxels = int(mask.sum())

    coordinates = np.where(mask)

    bbox_min = [int(np.min(axis)) for axis in coordinates]
    bbox_max = [int(np.max(axis)) for axis in coordinates]

    voxel_sizes = source_img.header.get_zooms()[:3]
    voxel_volume_mm3 = float(np.prod(voxel_sizes))
    mask_volume_ml = (
        total_mask_voxels * voxel_volume_mm3 / 1000.0
    )

    result = {
        "subject_id": subject_id,
        "status": "PASS",
        "source_path": str(source_path),
        "mask_path": str(mask_path),
        "stripped_path": str(stripped_path),
        "shape": str(shape),
        "orientation": str(axcodes),
        "voxel_sizes_mm": str(tuple(float(x) for x in voxel_sizes)),
        "mask_voxels": total_mask_voxels,
        "mask_volume_ml": round(mask_volume_ml, 4),
        "mask_fraction": round(
            total_mask_voxels / mask.size, 8
        ),
        "stripped_geometry_status": stripped_geometry_status,
    }

    for axis in range(3):
        axis_name = ["I", "J", "K"][axis]
        low_margin = bbox_min[axis]
        high_margin = shape[axis] - 1 - bbox_max[axis]

        result[f"{axis_name}_bbox_min"] = bbox_min[axis]
        result[f"{axis_name}_bbox_max"] = bbox_max[axis]
        result[f"{axis_name}_low_margin_voxels"] = low_margin
        result[f"{axis_name}_high_margin_voxels"] = high_margin

        for side in ("LOW", "HIGH"):
            index = 0 if side == "LOW" else shape[axis] - 1
            axis_code = axcodes[axis]
            anatomical = anatomical_face(axis_code, side)

            face_mask = (
                np.take(mask, index, axis=axis)
            )

            face_source = (
                np.take(source, index, axis=axis)
            )

            face_voxels = int(face_mask.sum())
            face_area = int(face_mask.size)

            occupancy = (
                face_voxels / face_area if face_area else 0.0
            )

            fraction_of_mask = (
                face_voxels / total_mask_voxels
            )

            intensities = face_source[face_mask]

            prefix = f"{axis_name}_{side}"

            result[f"{prefix}_anatomical_face"] = anatomical
            result[f"{prefix}_touches"] = face_voxels > 0
            result[f"{prefix}_mask_voxels"] = face_voxels
            result[f"{prefix}_face_occupancy"] = round(
                occupancy, 8
            )
            result[f"{prefix}_fraction_of_total_mask"] = round(
                fraction_of_mask, 8
            )

            if intensities.size:
                result[f"{prefix}_source_intensity_mean"] = float(
                    np.mean(intensities)
                )
                result[f"{prefix}_source_intensity_std"] = float(
                    np.std(intensities)
                )
                result[f"{prefix}_source_intensity_min"] = float(
                    np.min(intensities)
                )
                result[f"{prefix}_source_intensity_max"] = float(
                    np.max(intensities)
                )
            else:
                result[f"{prefix}_source_intensity_mean"] = ""
                result[f"{prefix}_source_intensity_std"] = ""
                result[f"{prefix}_source_intensity_min"] = ""
                result[f"{prefix}_source_intensity_max"] = ""

    return result


def main():
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = OUTPUT_ROOT / f"RUN_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=False)

    print("=" * 65)
    print("RASC-MRI STAGE 3A: BOUNDARY INVESTIGATION")
    print("=" * 65)

    qc_rows, qc_headers = read_csv(STAGE2_QC)
    result_rows, result_headers = read_csv(SYNTHSTRIP_RESULTS)

    qc_id_col = find_column(qc_headers, ID_COLUMNS)
    result_id_col = find_column(result_headers, ID_COLUMNS)

    if not qc_id_col or not result_id_col:
        raise RuntimeError(
            "Could not identify participant ID columns.\n"
            f"Stage2 headers: {qc_headers}\n"
            f"SynthStrip headers: {result_headers}"
        )

    qc_by_id = {
        str(row[qc_id_col]).strip(): row
        for row in qc_rows
        if row.get(qc_id_col)
    }

    results_by_id = {
        str(row[result_id_col]).strip(): row
        for row in result_rows
        if row.get(result_id_col)
    }

    # Use the saved warning list as the authoritative worklist.
    warning_rows, warning_headers = read_csv(WARNING_LIST)
    warning_id_col = find_column(warning_headers, ID_COLUMNS)

    if not warning_id_col:
        raise RuntimeError(
            "Could not identify participant ID column in warning list. "
            f"Headers: {warning_headers}"
        )

    warning_ids = sorted({
        str(row[warning_id_col]).strip()
        for row in warning_rows
        if row.get(warning_id_col)
    })

    if len(warning_ids) != 53:
        raise RuntimeError(
            f"Expected 53 warning participants, found {len(warning_ids)}. "
            "Stopping rather than silently investigating an incomplete list."
        )

    print(f"Stage2 QC rows: {len(qc_rows)}")
    print(f"SynthStrip result rows: {len(result_rows)}")
    print(f"Warning participants: {len(warning_ids)}")

    successful = []
    failures = []

    for number, subject_id in enumerate(warning_ids, start=1):
        print(
            f"[{number:02d}/53] Investigating {subject_id}",
            flush=True
        )

        try:
            if subject_id not in qc_by_id:
                raise KeyError("Participant missing from Stage2 QC CSV")

            if subject_id not in results_by_id:
                raise KeyError("Participant missing from SynthStrip results")

            row = inspect_participant(
                subject_id,
                qc_by_id[subject_id],
                results_by_id[subject_id],
                qc_headers,
                result_headers,
                output_dir
            )

            successful.append(row)

        except Exception as exc:
            failures.append({
                "subject_id": subject_id,
                "error": repr(exc)
            })
            print(f"  ERROR: {exc}")

    # Participant-level results.
    result_csv = output_dir / "STAGE03A_BOUNDARY_INVESTIGATION.csv"

    if successful:
        fields = list(successful[0].keys())

        with result_csv.open(
            "w", newline="", encoding="utf-8-sig"
        ) as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(successful)

    failure_json = output_dir / "STAGE03A_FAILURES.json"
    failure_json.write_text(
        json.dumps(failures, indent=2),
        encoding="utf-8"
    )

    # Aggregate face-level summary.
    face_summary = {}

    for axis_name in ("I", "J", "K"):
        for side in ("LOW", "HIGH"):
            key = f"{axis_name}_{side}"
            touched = [
                row for row in successful
                if row.get(f"{key}_touches") is True
            ]

            face_summary[key] = {
                "anatomical_direction_counts": {},
                "participants_touching_face": len(touched),
                "total_mask_voxels_on_face": sum(
                    int(row[f"{key}_mask_voxels"])
                    for row in touched
                ),
            }

            for row in touched:
                direction = row[f"{key}_anatomical_face"]
                counts = face_summary[key][
                    "anatomical_direction_counts"
                ]
                counts[direction] = counts.get(direction, 0) + 1

    summary = {
        "stage": "Stage 3A",
        "created": datetime.now().isoformat(),
        "warning_participants_expected": 53,
        "participants_successfully_investigated": len(successful),
        "participants_with_errors": len(failures),
        "input_stage2_rows": len(qc_rows),
        "input_synthstrip_rows": len(result_rows),
        "read_only": True,
        "anatomical_approval_established": False,
        "face_summary": face_summary,
        "interpretation": (
            "Boundary contact is a technical observation, not proof "
            "of anatomical damage. Results require targeted visual "
            "review before any exclusion or preprocessing decision."
        ),
    }

    summary_path = output_dir / "STAGE03A_SUMMARY.json"
    summary_path.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )

    print("\n" + "=" * 65)
    print("STAGE 3A COMPLETE")
    print("=" * 65)
    print(f"Expected participants: 53")
    print(f"Investigated successfully: {len(successful)}")
    print(f"Errors: {len(failures)}")
    print(f"Output directory: {output_dir}")
    print(f"Participant CSV: {result_csv}")
    print(f"Summary JSON: {summary_path}")
    print(f"Failure JSON: {failure_json}")

    if len(successful) != 53 or failures:
        print(
            "\nWARNING: Investigation incomplete. "
            "Resolve errors before interpreting the cohort."
        )
        sys.exit(2)

    print(
        "\nAll 53 warning participants were investigated technically. "
        "This does NOT constitute anatomical approval."
    )


if __name__ == "__main__":
    main()

