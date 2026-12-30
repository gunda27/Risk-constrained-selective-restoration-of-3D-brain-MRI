
from pathlib import Path
from datetime import datetime
import pandas as pd
import nibabel as nib
import numpy as np
import json
import re

# ============================================================
# RASC-MRI STAGE 4A
# FULL-COHORT RESTORATION DATA MANIFEST
# ============================================================

DATA_ROOT = Path(r"G:\QardNet_Project")
OUTPUT_ROOT = Path(r"G:\RASC_MRI_TMI")

SOURCE_MANIFEST = (
    DATA_ROOT
    / "03_PREPROCESSED"
    / "02_PARTICIPANT_SPLIT"
    / "01_QARDNET_PARTICIPANT_SPLIT_MANIFEST.csv"
)

IMAGE_ROOT = (
    DATA_ROOT
    / "03_PREPROCESSED"
    / "01_RAS_1MM_ISOTROPIC"
)

MASK_ROOT = (
    DATA_ROOT
    / "03_PREPROCESSED"
    / "08_SYNTHSTRIP_FULL_COHORT"
    / "BRAIN_MASKS"
)

EXPECTED_TOTAL = 1099
EXPECTED_SPLITS = {
    "train": 771,
    "validation": 164,
    "test": 164,
}

# ------------------------------------------------------------
# Helpers
# ------------------------------------------------------------

def find_column(df, candidates, description):
    for col in candidates:
        if col in df.columns:
            return col
    raise ValueError(
        f"Cannot identify {description} column.\n"
        f"Available columns: {list(df.columns)}"
    )


def normalize_split(value):
    value = str(value).strip().lower()

    mapping = {
        "train": "train",
        "training": "train",
        "val": "validation",
        "valid": "validation",
        "validation": "validation",
        "test": "test",
        "testing": "test",
    }

    return mapping.get(value, value)


def find_nifti_files(root):
    if not root.exists():
        raise FileNotFoundError(f"Directory does not exist: {root}")

    return sorted(
        list(root.rglob("*.nii")) +
        list(root.rglob("*.nii.gz"))
    )


def find_participant_file(files, subject_id):
    sid = str(subject_id).strip().lower()

    matches = []
    for path in files:
        name = path.name.lower()

        # Match participant ID as a distinct filename token.
        pattern = (
            r"(?<![a-z0-9])"
            + re.escape(sid)
            + r"(?![a-z0-9])"
        )

        if re.search(pattern, name):
            matches.append(path)

    if len(matches) == 0:
        return None, "MISSING"

    if len(matches) > 1:
        return None, "AMBIGUOUS"

    return matches[0], "FOUND"


def inspect_geometry(image_path, mask_path):
    try:
        image = nib.load(str(image_path))
        mask = nib.load(str(mask_path))

        image_shape = tuple(image.shape)
        mask_shape = tuple(mask.shape)

        if len(image_shape) != 3 or len(mask_shape) != 3:
            return {
                "status": "FAIL_NON_3D",
                "image_shape": str(image_shape),
                "mask_shape": str(mask_shape),
            }

        same_shape = image_shape == mask_shape

        same_affine = np.allclose(
            image.affine,
            mask.affine,
            atol=1e-4,
            rtol=0
        )

        if not same_shape:
            status = "FAIL_SHAPE_MISMATCH"
        elif not same_affine:
            status = "FAIL_AFFINE_MISMATCH"
        else:
            status = "PASS_GEOMETRY"

        return {
            "status": status,
            "image_shape": str(image_shape),
            "mask_shape": str(mask_shape),
            "same_affine": bool(same_affine),
            "image_voxel_sizes": str(
                tuple(round(float(x), 5)
                      for x in image.header.get_zooms()[:3])
            ),
            "mask_voxel_sizes": str(
                tuple(round(float(x), 5)
                      for x in mask.header.get_zooms()[:3])
            ),
        }

    except Exception as exc:
        return {
            "status": "ERROR",
            "error": str(exc),
        }


# ------------------------------------------------------------
# Load source participant manifest
# ------------------------------------------------------------

if not SOURCE_MANIFEST.is_file():
    raise FileNotFoundError(SOURCE_MANIFEST)

manifest = pd.read_csv(
    SOURCE_MANIFEST,
    dtype=str,
    keep_default_na=False
)

id_col = find_column(
    manifest,
    ["subject_id", "participant_id", "participant", "subject"],
    "participant ID"
)

split_col = find_column(
    manifest,
    ["split", "dataset_split", "data_split", "partition"],
    "participant split"
)

manifest[id_col] = manifest[id_col].astype(str).str.strip()
manifest["rasc_split"] = manifest[split_col].map(normalize_split)

if manifest[id_col].duplicated().any():
    raise ValueError("Duplicate participant IDs in source manifest.")

if manifest[id_col].eq("").any():
    raise ValueError("Blank participant IDs found.")

# ------------------------------------------------------------
# Inventory image and mask files
# ------------------------------------------------------------

print("Indexing structural images...")
image_files = find_nifti_files(IMAGE_ROOT)

print("Indexing brain masks...")
mask_files = find_nifti_files(MASK_ROOT)

print(f"Structural NIfTI files found: {len(image_files)}")
print(f"Brain-mask NIfTI files found: {len(mask_files)}")

# ------------------------------------------------------------
# Resolve each participant's files and inspect geometry
# ------------------------------------------------------------

records = []

for index, row in manifest.iterrows():
    sid = row[id_col]
    split = row["rasc_split"]

    image_path, image_status = find_participant_file(
        image_files, sid
    )

    mask_path, mask_status = find_participant_file(
        mask_files, sid
    )

    record = {
        "subject_id": sid,
        "split": split,
        "image_path": str(image_path) if image_path else "",
        "mask_path": str(mask_path) if mask_path else "",
        "image_match_status": image_status,
        "mask_match_status": mask_status,
        "geometry_status": "NOT_CHECKED",
        "image_shape": "",
        "mask_shape": "",
        "same_affine": "",
        "image_voxel_sizes": "",
        "mask_voxel_sizes": "",
    }

    # Preserve all other original manifest metadata.
    for col in manifest.columns:
        if col not in [id_col, split_col, "rasc_split"]:
            record[f"source_{col}"] = row[col]

    if image_status == "FOUND" and mask_status == "FOUND":
        geometry = inspect_geometry(image_path, mask_path)
        record.update({
            "geometry_status": geometry["status"],
            "image_shape": geometry.get("image_shape", ""),
            "mask_shape": geometry.get("mask_shape", ""),
            "same_affine": geometry.get("same_affine", ""),
            "image_voxel_sizes": geometry.get(
                "image_voxel_sizes", ""
            ),
            "mask_voxel_sizes": geometry.get(
                "mask_voxel_sizes", ""
            ),
            "geometry_error": geometry.get("error", ""),
        })

    records.append(record)

    if (index + 1) % 100 == 0:
        print(f"Processed {index + 1}/{len(manifest)}")

result = pd.DataFrame(records)

# ------------------------------------------------------------
# Classify readiness without excluding participants
# ------------------------------------------------------------

def classify(row):
    if row["image_match_status"] != "FOUND":
        return "IMAGE_" + row["image_match_status"]

    if row["mask_match_status"] != "FOUND":
        return "MASK_" + row["mask_match_status"]

    if row["geometry_status"] != "PASS_GEOMETRY":
        return row["geometry_status"]

    return "READY_FOR_RESTORATION_PIPELINE"

result["stage04a_status"] = result.apply(classify, axis=1)

# ------------------------------------------------------------
# Summary and split integrity
# ------------------------------------------------------------

split_counts = {
    str(k): int(v)
    for k, v in result["split"].value_counts().to_dict().items()
}

status_counts = {
    str(k): int(v)
    for k, v in result["stage04a_status"].value_counts().to_dict().items()
}

ready = int(
    (result["stage04a_status"] ==
     "READY_FOR_RESTORATION_PIPELINE").sum()
)

summary = {
    "stage": "STAGE_4A",
    "purpose": "Full-cohort restoration data manifest",
    "source_manifest": str(SOURCE_MANIFEST),
    "image_root": str(IMAGE_ROOT),
    "mask_root": str(MASK_ROOT),
    "participants": len(result),
    "unique_participants": int(result["subject_id"].nunique()),
    "expected_participants": EXPECTED_TOTAL,
    "split_counts": split_counts,
    "expected_split_counts": EXPECTED_SPLITS,
    "split_counts_match_expected": split_counts == EXPECTED_SPLITS,
    "ready_for_pipeline": ready,
    "not_ready": len(result) - ready,
    "status_counts": status_counts,
    "participants_excluded": 0,
    "original_split_assignments_modified": False,
    "image_data_modified": False,
    "mask_data_modified": False,
    "training_performed": False,
    "degradation_volumes_generated": False,
}

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
output_dir = (
    OUTPUT_ROOT
    / "10_STAGE04_RESTORATION_DATA_MANIFEST"
    / f"RUN_{timestamp}"
)
output_dir.mkdir(parents=True, exist_ok=False)

manifest_out = output_dir / "STAGE04A_RESTORATION_DATA_MANIFEST.csv"
exceptions_out = output_dir / "STAGE04A_NOT_READY_PARTICIPANTS.csv"
summary_json = output_dir / "STAGE04A_SUMMARY.json"
summary_txt = output_dir / "STAGE04A_SUMMARY.txt"

result.to_csv(
    manifest_out,
    index=False,
    encoding="utf-8-sig"
)

result[result["stage04a_status"] !=
       "READY_FOR_RESTORATION_PIPELINE"].to_csv(
    exceptions_out,
    index=False,
    encoding="utf-8-sig"
)

summary_json.write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

with summary_txt.open("w", encoding="utf-8") as f:
    f.write("RASC-MRI STAGE 4A — RESTORATION DATA MANIFEST\n")
    f.write("=" * 60 + "\n\n")
    for key, value in summary.items():
        f.write(f"{key}: {value}\n")

# ------------------------------------------------------------
# Console
# ------------------------------------------------------------

print("\nSTAGE 4A COMPLETED")
print("=" * 60)
print(f"Participants: {len(result)}")
print(f"Unique participants: {result['subject_id'].nunique()}")
print(f"Ready: {ready}")
print(f"Not ready: {len(result) - ready}")

print("\nSplit counts:")
for split, count in split_counts.items():
    print(f"{split}: {count}")

print("\nStatus counts:")
for status, count in status_counts.items():
    print(f"{status}: {count}")

print("\nOutput directory:")
print(output_dir)

print("\nNo participant was excluded.")
print("No source image or mask was modified.")
print("No training or degradation generation was performed.")
