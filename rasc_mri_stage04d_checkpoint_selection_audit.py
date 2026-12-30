
from pathlib import Path
import json
import hashlib
import torch

# ============================================================
# RASC-MRI STAGE 4D — CHECKPOINT SELECTION AUDIT
# ============================================================

CHECKPOINTS = {
    "ORIGINAL_EPOCH15": Path(
        r"G:\RASC_MRI_TMI\12_STAGE04C_CONDITIONED_BASELINE"
        r"\RUN_20261228_154201\BEST_VALIDATION_MODEL.pt"
    ),

    "RESUMED_BEST_EPOCH96": Path(
        r"G:\RASC_MRI_TMI\12_STAGE04C_CONDITIONED_BASELINE"
        r"\RUN_RESUME_EPOCH15_TO_100\BEST_VALIDATION_MODEL_EPOCH100.pt"
    ),

    "RESUMED_LATEST_EPOCH100": Path(
        r"G:\RASC_MRI_TMI\12_STAGE04C_CONDITIONED_BASELINE"
        r"\RUN_RESUME_EPOCH15_TO_100\LATEST_RESUMED_MODEL.pt"
    ),
}

OUTPUT_ROOT = Path(
    r"G:\RASC_MRI_TMI\13_STAGE04D_PREFLIGHT_AUDIT"
)

OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

REPORT_PATH = (
    OUTPUT_ROOT / "STAGE04D_CHECKPOINT_SELECTION_AUDIT.json"
)

EXPECTED_PATCH_SIZE = 32
EXPECTED_CONTEXT_SIZE = 40
EXPECTED_BASE_SEED = 20261228


def sha256_file(path):
    digest = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def audit_checkpoint(label, path):

    result = {
        "label": label,
        "path": str(path),
        "exists": path.exists(),
        "status": "NOT_CHECKED",
    }

    if not path.exists():
        result["status"] = "MISSING"
        return result

    result["file_size_mb"] = round(
        path.stat().st_size / (1024 * 1024), 4
    )

    result["sha256"] = sha256_file(path)

    try:
        checkpoint = torch.load(
            path,
            map_location="cpu",
            weights_only=False
        )

        if not isinstance(checkpoint, dict):
            raise TypeError("Checkpoint is not a dictionary")

        state = checkpoint.get("model_state_dict")

        if not isinstance(state, dict):
            raise ValueError("model_state_dict missing or invalid")

        tensor_items = {
            key: value
            for key, value in state.items()
            if isinstance(value, torch.Tensor)
        }

        non_tensor_keys = [
            key for key, value in state.items()
            if not isinstance(value, torch.Tensor)
        ]

        nonfinite_keys = [
            key for key, value in tensor_items.items()
            if not torch.isfinite(value).all().item()
        ]

        parameter_count = sum(
            value.numel() for value in tensor_items.values()
        )

        result.update({
            "epoch": checkpoint.get("epoch"),
            "state_entries": len(state),
            "tensor_entries": len(tensor_items),
            "non_tensor_keys": non_tensor_keys,
            "nonfinite_tensor_keys": nonfinite_keys,
            "parameter_count": parameter_count,
            "patch_size": checkpoint.get("patch_size"),
            "context_size": checkpoint.get("context_size"),
            "base_seed": checkpoint.get("base_seed"),
            "condition_types": checkpoint.get("condition_types"),
            "validation_metrics": checkpoint.get(
                "validation_metrics"
            ),
            "optimizer_present": isinstance(
                checkpoint.get("optimizer_state_dict"), dict
            ),
            "state_shapes": {
                key: list(value.shape)
                for key, value in tensor_items.items()
            },
            "state_dtypes": {
                key: str(value.dtype)
                for key, value in tensor_items.items()
            },
        })

        result["metadata_checks"] = {
            "patch_size_correct":
                checkpoint.get("patch_size") == EXPECTED_PATCH_SIZE,

            "context_size_correct":
                checkpoint.get("context_size") == EXPECTED_CONTEXT_SIZE,

            "base_seed_correct":
                checkpoint.get("base_seed") == EXPECTED_BASE_SEED,
        }

        result["status"] = (
            "PASS"
            if (
                len(tensor_items) == len(state)
                and not nonfinite_keys
                and all(result["metadata_checks"].values())
            )
            else "REVIEW_REQUIRED"
        )

    except Exception as exc:
        result["status"] = "ERROR"
        result["error"] = repr(exc)

    return result


def main():

    print("=" * 75)
    print("RASC-MRI STAGE 4D CHECKPOINT SELECTION AUDIT")
    print("=" * 75)

    results = {}

    for label, path in CHECKPOINTS.items():

        print(f"\nAuditing: {label}")
        result = audit_checkpoint(label, path)
        results[label] = result

        print("Status:", result["status"])

        if "epoch" in result:
            print("Epoch:", result["epoch"])

        if "parameter_count" in result:
            print("Parameters:", result["parameter_count"])

        if "state_shapes" in result:
            print("State entries:", result["state_entries"])

    # Compare architecture state keys and tensor shapes.
    architecture_comparison = {}

    valid_results = [
        value for value in results.values()
        if value.get("state_shapes")
    ]

    if valid_results:
        reference = valid_results[0]["state_shapes"]

        for item in valid_results:
            architecture_comparison[item["label"]] = {
                "same_state_keys_and_shapes":
                    item["state_shapes"] == reference
            }

    report = {
        "audit_name": "STAGE04D_CHECKPOINT_SELECTION_AUDIT",
        "expected_metadata": {
            "patch_size": EXPECTED_PATCH_SIZE,
            "context_size": EXPECTED_CONTEXT_SIZE,
            "base_seed": EXPECTED_BASE_SEED,
        },
        "checkpoint_results": results,
        "architecture_comparison": architecture_comparison,
        "inference_performed": False,
        "full_volume_validation_performed": False,
    }

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)

    print("\n" + "=" * 75)
    print("ARCHITECTURE COMPARISON")
    print("=" * 75)

    print(json.dumps(architecture_comparison, indent=2))

    print("\nReport saved:")
    print(REPORT_PATH)

    print("\nIMPORTANT:")
    print("This script does not perform MRI inference.")
    print("It does not establish anatomical preservation.")
    print("It does not evaluate the held-out test set.")

    print("\nAUDIT COMPLETED")


if __name__ == "__main__":
    main()
