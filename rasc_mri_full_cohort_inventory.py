
from pathlib import Path
import json
import numpy as np
import pandas as pd
import nibabel as nib

MANIFEST = Path(
    r"G:\QardNet_Project\03_PREPROCESSED"
    r"\02_PARTICIPANT_SPLIT"
    r"\01_QARDNET_PARTICIPANT_SPLIT_MANIFEST.csv"
)

OUT = Path(
    r"G:\RASC_MRI_TMI\03_FULL_COHORT_READINESS"
    r"\INVENTORY_1099"
)
OUT.mkdir(parents=True, exist_ok=True)

print("Loading participant manifest...")
df = pd.read_csv(MANIFEST)

required = [
    "subject_id", "output_path", "split",
    "DIAGNOSIS_LABEL", "PHENO_SITE_ID"
]
missing = [c for c in required if c not in df.columns]
if missing:
    raise ValueError(f"Missing required columns: {missing}")

if df["subject_id"].duplicated().any():
    duplicates = df.loc[
        df["subject_id"].duplicated(False), "subject_id"
    ].tolist()
    raise ValueError(f"Duplicate participant IDs: {duplicates[:20]}")

print("Manifest rows:", len(df))
print("Unique participants:", df["subject_id"].nunique())
print("\nExisting participant split:")
print(df["split"].value_counts(dropna=False))

records = []

for i, row in df.iterrows():
    subject = str(row["subject_id"])
    path = Path(str(row["output_path"]))

    result = {
        "subject_id": subject,
        "split": row["split"],
        "diagnosis": row["DIAGNOSIS_LABEL"],
        "site": row["PHENO_SITE_ID"],
        "output_path": str(path),
        "file_exists": path.is_file(),
        "load_status": "NOT_CHECKED",
        "dimensions": "",
        "orientation": "",
        "spacing": "",
        "finite_fraction": np.nan,
        "intensity_min": np.nan,
        "intensity_max": np.nan,
        "error": ""
    }

    try:
        if not path.is_file():
            result["load_status"] = "MISSING_FILE"
            records.append(result)
            continue

        img = nib.load(str(path))
        shape = img.shape
        zooms = img.header.get_zooms()[:3]
        orientation = nib.aff2axcodes(img.affine)

        result["dimensions"] = "x".join(map(str, shape))
        result["orientation"] = "".join(orientation)
        result["spacing"] = "x".join(
            f"{float(v):.4f}" for v in zooms
        )

        if len(shape) != 3:
            result["load_status"] = "NOT_3D"
            records.append(result)
            continue

        if not np.all(np.isfinite(img.affine)):
            result["load_status"] = "INVALID_AFFINE"
            records.append(result)
            continue

        if not np.all(np.isfinite(zooms)) or np.any(
            np.asarray(zooms) <= 0
        ):
            result["load_status"] = "INVALID_SPACING"
            records.append(result)
            continue

        # Load one participant at a time; no cohort-wide
        # MRI array is held in memory.
        data = np.asarray(img.dataobj, dtype=np.float32)
        finite = np.isfinite(data)
        fraction = float(finite.mean())

        result["finite_fraction"] = fraction

        if finite.any():
            values = data[finite]
            result["intensity_min"] = float(values.min())
            result["intensity_max"] = float(values.max())

        if fraction < 1.0:
            result["load_status"] = "NONFINITE_VOXELS"
        else:
            result["load_status"] = "PASS"

        del data

    except Exception as exc:
        result["load_status"] = "ERROR"
        result["error"] = str(exc)[:1000]

    records.append(result)

    if (i + 1) % 25 == 0 or i + 1 == len(df):
        print(f"Checked {i + 1}/{len(df)}")

audit = pd.DataFrame(records)

csv_path = OUT / "FULL_COHORT_IMAGE_INVENTORY.csv"
audit.to_csv(csv_path, index=False)

summary = {
    "manifest_rows": int(len(df)),
    "unique_participants": int(df["subject_id"].nunique()),
    "inventory_rows": int(len(audit)),
    "file_exists": int(audit["file_exists"].sum()),
    "pass": int((audit["load_status"] == "PASS").sum()),
    "missing_files": int(
        (audit["load_status"] == "MISSING_FILE").sum()
    ),
    "nonfinite_voxel_files": int(
        (audit["load_status"] == "NONFINITE_VOXELS").sum()
    ),
    "other_failures": int(
        (~audit["load_status"].isin(
            ["PASS", "MISSING_FILE", "NONFINITE_VOXELS"]
        )).sum()
    ),
    "split_counts": {
        str(k): int(v)
        for k, v in df["split"].value_counts(
            dropna=False
        ).items()
    },
    "status_counts": {
        str(k): int(v)
        for k, v in audit["load_status"].value_counts(
            dropna=False
        ).items()
    },
    "inventory_csv": str(csv_path)
}

json_path = OUT / "FULL_COHORT_INVENTORY_SUMMARY.json"
json_path.write_text(json.dumps(summary, indent=2))

print("\n========== INVENTORY SUMMARY ==========")
print(json.dumps(summary, indent=2))
print("\nSaved:", csv_path)
print("Saved:", json_path)
print("\nInspection only. No MRI files were modified.")
