
from pathlib import Path
from datetime import datetime
import pandas as pd
import nibabel as nib
import numpy as np
import re
import json

# ============================================================
# STAGE 4A2 — RECONCILE THE 40 PILOT MASKS
# Read-only with respect to all existing source files.
# ============================================================

DATA_ROOT = Path(r"G:\QardNet_Project")
RASC_ROOT = Path(r"G:\RASC_MRI_TMI")

STAGE4A_DIR = (
    RASC_ROOT
    / "10_STAGE04_RESTORATION_DATA_MANIFEST"
    / "RUN_20261228_140143"
)

STAGE4A_MANIFEST = (
    STAGE4A_DIR / "STAGE04A_RESTORATION_DATA_MANIFEST.csv"
)

PILOT_ROOT = (
    DATA_ROOT
    / "03_PREPROCESSED"
    / "06_SYNTHSTRIP_PILOT"
)

EXPECTED_MISSING_MASKS = 40
AFFINE_TOLERANCE = 1e-4


def participant_pattern(subject_id):
    return (
        r"(?<![a-z0-9])"
        + re.escape(str(subject_id).strip().lower())
        + r"(?![a-z0-9])"
    )


def find_id_column(df):
    for col in ["subject_id", "participant_id", "participant"]:
        if col in df.columns:
            return col
    raise ValueError(f"Participant ID column missing: {list(df.columns)}")


def find_nifti_files(root):
    if not root.exists():
        raise FileNotFoundError(
            f"Pilot directory does not exist: {root}"
        )

    return sorted(
        list(root.rglob("*.nii")) +
        list(root.rglob("*.nii.gz"))
    )


def is_valid_binary_mask(path):
    """
    Verify a candidate is a readable 3D finite nonempty binary mask.
    Returns (valid, details).
    """
    try:
        img = nib.load(str(path))

        if len(img.shape) != 3:
            return False, "NOT_3D"

        data = np.asanyarray(img.dataobj)

        if not np.isfinite(data).all():
            return False, "NONFINITE_VALUES"

        unique_values = np.unique(data)

        # Accept common binary encodings: 0/1 or 0/255.
        allowed = (
            np.isin(unique_values, [0, 1]).all()
            or np.isin(unique_values, [0, 255]).all()
        )

        if not allowed:
            return False, (
                "NOT_BINARY:"
                + str(unique_values[:12].tolist())
            )

        foreground = int(np.count_nonzero(data))

        if foreground == 0:
            return False, "EMPTY_MASK"

        return True, {
            "shape": str(tuple(img.shape)),
            "foreground_voxels": foreground,
            "unique_values": unique_values.tolist(),
            "affine": img.affine,
        }

    except Exception as exc:
        return False, f"READ_ERROR: {exc}"


def verify_pair(image_path, mask_path):
    try:
        image = nib.load(str(image_path))
        mask = nib.load(str(mask_path))

        same_shape = tuple(image.shape) == tuple(mask.shape)
        same_affine = np.allclose(
            image.affine,
            mask.affine,
            atol=AFFINE_TOLERANCE,
            rtol=0
        )

        if not same_shape:
            return False, "SHAPE_MISMATCH"

        if not same_affine:
            return False, "AFFINE_MISMATCH"

        return True, "PASS"

    except Exception as exc:
        return False, f"PAIR_READ_ERROR: {exc}"


# ------------------------------------------------------------
# Load Stage 4A manifest
# ------------------------------------------------------------

if not STAGE4A_MANIFEST.is_file():
    raise FileNotFoundError(STAGE4A_MANIFEST)

df = pd.read_csv(
    STAGE4A_MANIFEST,
    dtype=str,
    keep_default_na=False
)

id_col = find_id_column(df)

required = ["image_path", "mask_path", "mask_match_status"]
for col in required:
    if col not in df.columns:
        raise ValueError(f"Required column missing: {col}")

missing = df[
    df["mask_match_status"].astype(str).str.upper() != "FOUND"
].copy()

print(f"Participants in Stage 4A manifest: {len(df)}")
print(f"Participants needing mask recovery: {len(missing)}")

if len(missing) != EXPECTED_MISSING_MASKS:
    raise RuntimeError(
        f"Expected {EXPECTED_MISSING_MASKS} missing masks, "
        f"but found {len(missing)}. Stop and inspect."
    )

# ------------------------------------------------------------
# Inventory pilot NIfTI files
# ------------------------------------------------------------

print("\nIndexing pilot NIfTI files...")
pilot_files = find_nifti_files(PILOT_ROOT)
print(f"Pilot NIfTI files found: {len(pilot_files)}")

# ------------------------------------------------------------
# Match and validate missing masks
# ------------------------------------------------------------

recovery_records = []

for _, row in missing.iterrows():
    sid = str(row[id_col]).strip()
    pattern = participant_pattern(sid)

    candidates = [
        p for p in pilot_files
        if re.search(pattern, p.name.lower())
    ]

    valid_candidates = []

    for candidate in candidates:
        valid, details = is_valid_binary_mask(candidate)

        if valid:
            # Prefer files in a directory explicitly named for masks.
            path_text = str(candidate).lower()
            mask_named = any(
                token in path_text
                for token in ["mask", "brain_mask", "brainmask"]
            )

            valid_candidates.append(
                (candidate, details, mask_named)
            )

    # If multiple valid candidates exist, do not guess.
    selected = None
    status = ""

    if len(valid_candidates) == 0:
        status = "NO_VALID_PILOT_MASK"

    elif len(valid_candidates) == 1:
        selected = valid_candidates[0]
        status = "UNIQUE_VALID_PILOT_MASK"

    else:
        explicitly_named = [
            item for item in valid_candidates if item[2]
        ]

        if len(explicitly_named) == 1:
            selected = explicitly_named[0]
            status = "UNIQUE_MASK_NAMED_CANDIDATE"
        else:
            status = "AMBIGUOUS_MULTIPLE_VALID_MASKS"

    record = {
        "subject_id": sid,
        "pilot_candidate_count": len(candidates),
        "valid_binary_candidate_count": len(valid_candidates),
        "recovery_status": status,
        "recovered_mask_path": "",
        "geometry_status": "NOT_CHECKED",
        "mask_foreground_voxels": "",
        "candidate_paths": " | ".join(str(p) for p in candidates),
    }

    if selected is not None:
        candidate, details, _ = selected

        pair_ok, pair_status = verify_pair(
            row["image_path"],
            candidate
        )

        record["geometry_status"] = pair_status
        record["mask_foreground_voxels"] = details[
            "foreground_voxels"
        ]

        if pair_ok:
            record["recovered_mask_path"] = str(candidate)
            record["recovery_status"] = "RECOVERED_AND_GEOMETRY_VERIFIED"
        else:
            record["recovery_status"] = (
                "CANDIDATE_FOUND_BUT_" + pair_status
            )

    recovery_records.append(record)

    print(
        f"{sid}: {record['recovery_status']}"
    )

recovery = pd.DataFrame(recovery_records)

# ------------------------------------------------------------
# Create updated manifest in a new output directory
# ------------------------------------------------------------

updated = df.copy()

recovery_lookup = recovery.set_index("subject_id")

for idx, row in updated.iterrows():
    sid = str(row[id_col]).strip()

    if sid not in recovery_lookup.index:
        continue

    rec = recovery_lookup.loc[sid]

    if rec["recovery_status"] == "RECOVERED_AND_GEOMETRY_VERIFIED":
        updated.at[idx, "mask_path"] = rec["recovered_mask_path"]
        updated.at[idx, "mask_match_status"] = "FOUND_PILOT_RECOVERED"
        updated.at[idx, "geometry_status"] = "PASS_GEOMETRY"

        if "stage04a_status" in updated.columns:
            updated.at[
                idx, "stage04a_status"
            ] = "READY_FOR_RESTORATION_PIPELINE"

# ------------------------------------------------------------
# Final accounting
# ------------------------------------------------------------

updated_ready = int(
    updated["stage04a_status"].astype(str).eq(
        "READY_FOR_RESTORATION_PIPELINE"
    ).sum()
) if "stage04a_status" in updated.columns else 0

still_missing = updated[
    updated["mask_match_status"].astype(str).str.upper()
    != "FOUND"
]

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

output = (
    RASC_ROOT
    / "10_STAGE04_RESTORATION_DATA_MANIFEST"
    / f"RUN_4A2_{timestamp}"
)
output.mkdir(parents=True, exist_ok=False)

recovery.to_csv(
    output / "STAGE04A2_PILOT_MASK_RECOVERY_AUDIT.csv",
    index=False,
    encoding="utf-8-sig"
)

updated.to_csv(
    output / "STAGE04A2_UPDATED_RESTORATION_MANIFEST.csv",
    index=False,
    encoding="utf-8-sig"
)

still_missing.to_csv(
    output / "STAGE04A2_MASKS_STILL_UNRESOLVED.csv",
    index=False,
    encoding="utf-8-sig"
)

summary = {
    "stage": "STAGE_4A2",
    "participants_in_original_manifest": len(df),
    "missing_masks_before_recovery": len(missing),
    "pilot_nifti_files_indexed": len(pilot_files),
    "recovered_and_geometry_verified": int(
        (recovery["recovery_status"] ==
         "RECOVERED_AND_GEOMETRY_VERIFIED").sum()
    ),
    "unresolved_after_recovery": len(still_missing),
    "recovery_status_counts": {
        str(k): int(v)
        for k, v in recovery["recovery_status"].value_counts().items()
    },
    "ready_for_restoration_pipeline": updated_ready,
    "original_manifest_modified": False,
    "pilot_masks_modified": False,
    "new_masks_generated": False,
    "participants_excluded": 0,
}

(output / "STAGE04A2_SUMMARY.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

with (output / "STAGE04A2_SUMMARY.txt").open(
    "w", encoding="utf-8"
) as f:
    f.write("STAGE 4A2 — PILOT MASK RECOVERY SUMMARY\n")
    f.write("=" * 60 + "\n\n")
    for key, value in summary.items():
        f.write(f"{key}: {value}\n")

print("\nSTAGE 4A2 COMPLETED")
print("=" * 60)
print(f"Recovered and verified: {summary['recovered_and_geometry_verified']}")
print(f"Still unresolved: {summary['unresolved_after_recovery']}")
print(f"Ready for pipeline: {updated_ready}")
print(f"\nOutput directory:\n{output}")
print("\nOriginal manifest and masks were not modified.")
