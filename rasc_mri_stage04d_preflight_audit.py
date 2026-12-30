
from __future__ import annotations

import csv
import json
import traceback
from datetime import datetime
from pathlib import Path

import torch


# ============================================================
# RASC-MRI STAGE 4D PREFLIGHT AUDIT
# Full-volume baseline inference readiness
#
# Read-only with respect to original MRI data and checkpoints.
# Does not train, restore, or access held-out test participants.
# ============================================================

PROJECT_ROOT = Path(r"G:\RASC_MRI_TMI")

STAGE4B_ROOT = Path(
    r"G:\RASC_MRI_TMI\11_STAGE04B_MULTIGRADATION_INDEX"
    r"\RUN_20261228_145827"
)

STAGE4C_ROOT = Path(
    r"G:\RASC_MRI_TMI\12_STAGE04C_CONDITIONED_BASELINE"
)

STAGE4B_FILES = [
    "STAGE04B_DEVELOPMENT_PARTICIPANT_INDEX.csv",
    "STAGE04B_DEGRADATION_RECIPES.csv",
    "STAGE04B_BALANCED_VALIDATION_SAMPLE.csv",
]

CHECKPOINT_FILES = [
    (
        "original_epoch15",
        STAGE4C_ROOT / "RUN_20261228_154201"
        / "BEST_VALIDATION_MODEL.pt",
    ),
    (
        "best_resumed",
        STAGE4C_ROOT / "RUN_RESUME_EPOCH15_TO_100"
        / "BEST_VALIDATION_MODEL_EPOCH100.pt",
    ),
    (
        "latest_resumed",
        STAGE4C_ROOT / "RUN_RESUME_EPOCH15_TO_100"
        / "LATEST_RESUMED_MODEL.pt",
    ),
]

OUTPUT_ROOT = PROJECT_ROOT / "13_STAGE04D_PREFLIGHT_AUDIT"


def safe_json_write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=str)


def inspect_csv(path):
    result = {
        "file": str(path),
        "exists": path.is_file(),
        "rows": 0,
        "columns": [],
        "participant_column": None,
        "unique_participants": None,
        "duplicate_participant_rows": None,
        "error": None,
    }

    if not path.is_file():
        result["error"] = "FILE_NOT_FOUND"
        return result

    try:
        with open(
            path,
            "r",
            encoding="utf-8-sig",
            newline="",
        ) as f:
            reader = csv.DictReader(f)
            result["columns"] = reader.fieldnames or []

            participant_candidates = [
                "participant_id",
                "subject_id",
                "participant",
                "subject",
                "sub_id",
                "participant_key",
            ]

            lookup = {
                str(c).strip().lower(): c
                for c in result["columns"]
            }

            participant_col = None

            for candidate in participant_candidates:
                if candidate in lookup:
                    participant_col = lookup[candidate]
                    break

            result["participant_column"] = participant_col

            participants = set()
            participant_rows = 0

            for row in reader:
                result["rows"] += 1

                if participant_col:
                    value = str(
                        row.get(participant_col, "")
                    ).strip()

                    if value:
                        participants.add(value)
                        participant_rows += 1

            if participant_col:
                result["unique_participants"] = len(participants)
                result["duplicate_participant_rows"] = (
                    participant_rows - len(participants)
                )

    except Exception as exc:
        result["error"] = repr(exc)

    return result


def discover_stage4a_manifests():
    found = []

    if not PROJECT_ROOT.exists():
        return found

    patterns = [
        "*stage04a*manifest*.csv",
        "*restoration*manifest*.csv",
    ]

    for pattern in patterns:
        for path in PROJECT_ROOT.rglob(pattern):
            if path.is_file():
                found.append(path)

    return sorted(set(found))


def inspect_checkpoint(name, path):
    result = {
        "name": name,
        "path": str(path),
        "exists": path.is_file(),
        "size_bytes": None,
        "epoch": None,
        "model_parameter_entries": None,
        "optimizer_state_present": False,
        "validation_metrics": None,
        "error": None,
    }

    if not path.is_file():
        result["error"] = "CHECKPOINT_NOT_FOUND"
        return result

    result["size_bytes"] = path.stat().st_size

    try:
        # Only load your own trusted checkpoints.
        checkpoint = torch.load(
            path,
            map_location="cpu",
            weights_only=False,
        )

        if not isinstance(checkpoint, dict):
            raise TypeError("Checkpoint is not a dictionary.")

        result["epoch"] = checkpoint.get("epoch")

        model_state = checkpoint.get("model_state_dict")

        if isinstance(model_state, dict):
            result["model_parameter_entries"] = len(model_state)

        optimizer_state = checkpoint.get(
            "optimizer_state_dict"
        )

        result["optimizer_state_present"] = (
            isinstance(optimizer_state, dict)
        )

        result["validation_metrics"] = checkpoint.get(
            "validation_metrics"
        )

    except Exception as exc:
        result["error"] = repr(exc)

    return result


def main():
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    output_dir = OUTPUT_ROOT / f"RUN_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 68)
    print("RASC-MRI STAGE 4D PREFLIGHT AUDIT")
    print("=" * 68)

    summary = {
        "stage": "RASC-MRI Stage 4D",
        "purpose": "Full-volume inference readiness audit",
        "timestamp": timestamp,
        "test_set_accessed": False,
        "training_performed": False,
        "restoration_performed": False,
        "stage4b_csv": [],
        "stage4a_manifests": [],
        "checkpoints": [],
        "readiness": {},
    }

    # --------------------------------------------------------
    # 1. Stage 4B CSV audit
    # --------------------------------------------------------

    print("\n[1] STAGE 4B INPUT AUDIT")

    for filename in STAGE4B_FILES:
        path = STAGE4B_ROOT / filename
        result = inspect_csv(path)

        summary["stage4b_csv"].append(result)

        print(f"\nFile: {filename}")
        print("Exists:", result["exists"])
        print("Rows:", result["rows"])
        print("Columns:", result["columns"])
        print("Participant column:", result["participant_column"])
        print("Unique participants:", result["unique_participants"])
        print("Error:", result["error"])

    # --------------------------------------------------------
    # 2. Stage 4A manifest discovery
    # --------------------------------------------------------

    print("\n[2] STAGE 4A MANIFEST DISCOVERY")

    manifests = discover_stage4a_manifests()

    for path in manifests:
        result = inspect_csv(path)
        summary["stage4a_manifests"].append(result)

        print("\nManifest:", path)
        print("Rows:", result["rows"])
        print("Columns:", result["columns"])
        print("Error:", result["error"])

    if not manifests:
        print("No Stage 4A restoration manifest discovered.")

    # --------------------------------------------------------
    # 3. Stage 4C checkpoint inspection
    # --------------------------------------------------------

    print("\n[3] STAGE 4C CHECKPOINT AUDIT")

    for name, path in CHECKPOINT_FILES:
        result = inspect_checkpoint(name, path)
        summary["checkpoints"].append(result)

        print("\nCheckpoint:", name)
        print("Exists:", result["exists"])
        print("Embedded epoch:", result["epoch"])
        print(
            "Model entries:",
            result["model_parameter_entries"],
        )
        print(
            "Optimizer state:",
            result["optimizer_state_present"],
        )
        print("Error:", result["error"])

    # --------------------------------------------------------
    # 4. Readiness assessment
    # --------------------------------------------------------

    csv_ok = all(
        item["exists"] and item["error"] is None
        for item in summary["stage4b_csv"]
    )

    manifest_ok = len(manifests) > 0

    checkpoint_ok = all(
        item["exists"]
        and item["error"] is None
        and item["model_parameter_entries"] is not None
        for item in summary["checkpoints"]
    )

    summary["readiness"] = {
        "stage4b_csv_available": csv_ok,
        "stage4a_manifest_discovered": manifest_ok,
        "all_stage4c_checkpoints_readable": checkpoint_ok,
        "ready_for_full_volume_inference": (
            csv_ok and manifest_ok and checkpoint_ok
        ),
        "note": (
            "Readiness does not prove that the model architecture, "
            "preprocessing, image geometry, or degradation "
            "generation are compatible. Those require source-code "
            "and volume-level validation."
        ),
    }

    # --------------------------------------------------------
    # 5. Save audit reports
    # --------------------------------------------------------

    safe_json_write(
        output_dir / "STAGE04D_PREFLIGHT_SUMMARY.json",
        summary,
    )

    with open(
        output_dir / "STAGE04D_READINESS_REPORT.txt",
        "w",
        encoding="utf-8",
    ) as f:
        f.write("RASC-MRI STAGE 4D PREFLIGHT AUDIT\n")
        f.write("=" * 55 + "\n\n")

        for key, value in summary["readiness"].items():
            f.write(f"{key}: {value}\n")

        f.write("\nNo training or restoration was performed.\n")
        f.write("Held-out test data was not accessed.\n")

    print("\n" + "=" * 68)
    print("STAGE 4D PREFLIGHT COMPLETED")
    print("=" * 68)

    print(json.dumps(summary["readiness"], indent=2))
    print("\nOutput directory:")
    print(output_dir)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
