
from pathlib import Path
from datetime import datetime
import json
import torch


CHECKPOINT_PATH = Path(
    r"G:\RASC_MRI_TMI\12_STAGE04C_CONDITIONED_BASELINE"
    r"\RUN_20261228_154201\BEST_VALIDATION_MODEL.pt"
)

OUTPUT_DIR = Path(
    r"G:\RASC_MRI_TMI\13_STAGE04D_PREFLIGHT_AUDIT"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main():

    print("=" * 75)
    print("RASC-MRI CHECKPOINT STRUCTURAL AUDIT")
    print("=" * 75)

    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}"
        )

    print("\nCheckpoint:", CHECKPOINT_PATH)
    print("File size (MB):",
          round(CHECKPOINT_PATH.stat().st_size / (1024**2), 3))

    # Only load trusted locally generated checkpoints.
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=False
    )

    if not isinstance(checkpoint, dict):
        raise TypeError(
            "Expected checkpoint to be a dictionary."
        )

    print("\nTOP-LEVEL KEYS")
    for key, value in checkpoint.items():
        print(f"{key}: {type(value).__name__}")

    # --------------------------------------------------------
    # Model state
    # --------------------------------------------------------

    model_state = checkpoint.get("model_state_dict")

    if model_state is None:
        raise RuntimeError(
            "model_state_dict is missing."
        )

    if not isinstance(model_state, dict):
        raise TypeError(
            "model_state_dict is not a dictionary."
        )

    tensor_entries = 0
    non_tensor_entries = []

    model_parameters = 0
    invalid_tensors = []

    for key, value in model_state.items():

        if not torch.is_tensor(value):
            non_tensor_entries.append(str(key))
            continue

        tensor_entries += 1
        model_parameters += value.numel()

        if not torch.isfinite(value).all():
            invalid_tensors.append(str(key))

    print("\nMODEL STATE AUDIT")
    print("State entries:", len(model_state))
    print("Tensor entries:", tensor_entries)
    print("Parameter count:", model_parameters)
    print("Non-tensor entries:", non_tensor_entries)
    print("Non-finite tensors:", invalid_tensors)

    if non_tensor_entries:
        raise RuntimeError(
            "Unexpected non-tensor model-state entries."
        )

    if invalid_tensors:
        raise RuntimeError(
            "Non-finite model parameters detected."
        )

    # --------------------------------------------------------
    # Epoch and validation metadata
    # --------------------------------------------------------

    epoch_fields = {
        str(k): v
        for k, v in checkpoint.items()
        if "epoch" in str(k).lower()
    }

    validation_fields = {}

    for key, value in checkpoint.items():

        name = str(key).lower()

        if "validation" in name or "loss" in name or "psnr" in name:
            if isinstance(value, (str, int, float, bool)) or value is None:
                validation_fields[str(key)] = value

    print("\nEPOCH INFORMATION")
    print(epoch_fields)

    print("\nVALIDATION INFORMATION")
    print(validation_fields)

    # --------------------------------------------------------
    # Optimizer audit
    # --------------------------------------------------------

    optimizer_state = checkpoint.get(
        "optimizer_state_dict"
    )

    if isinstance(optimizer_state, dict):

        optimizer_entries = len(
            optimizer_state.get("state", {})
        )

        parameter_groups = len(
            optimizer_state.get("param_groups", [])
        )

        optimizer_status = "PRESENT"

    else:

        optimizer_entries = 0
        parameter_groups = 0
        optimizer_status = "MISSING_OR_INVALID"

    print("\nOPTIMIZER AUDIT")
    print("Status:", optimizer_status)
    print("State entries:", optimizer_entries)
    print("Parameter groups:", parameter_groups)

    # --------------------------------------------------------
    # Metadata audit
    # --------------------------------------------------------

    metadata_keys = [
        "config",
        "model_config",
        "condition_dim",
        "degradation_types",
        "normalization",
        "patch_size",
        "context_size",
        "base_seed",
    ]

    metadata = {
        key: checkpoint[key]
        for key in metadata_keys
        if key in checkpoint
    }

    print("\nAVAILABLE MODEL METADATA")
    print(metadata)

    # --------------------------------------------------------
    # Final report
    # --------------------------------------------------------

    report = {
        "audit_type": "CHECKPOINT_STRUCTURAL_AUDIT_ONLY",
        "timestamp": datetime.now().isoformat(),
        "checkpoint_path": str(CHECKPOINT_PATH),
        "checkpoint_size_bytes": CHECKPOINT_PATH.stat().st_size,
        "checkpoint_keys": list(checkpoint.keys()),
        "model_state_entries": len(model_state),
        "model_tensor_entries": tensor_entries,
        "model_parameter_count": model_parameters,
        "non_tensor_model_entries": non_tensor_entries,
        "non_finite_model_tensors": invalid_tensors,
        "epoch_fields": epoch_fields,
        "validation_fields": validation_fields,
        "optimizer_status": optimizer_status,
        "optimizer_state_entries": optimizer_entries,
        "optimizer_parameter_groups": parameter_groups,
        "metadata": metadata,
        "full_volume_inference_performed": False,
        "restoration_metrics_calculated": False,
        "anatomical_preservation_evaluated": False,
        "overall_status": "CHECKPOINT_STRUCTURALLY_READABLE",
    }

    output_path = (
        OUTPUT_DIR
        / "STAGE04D_CHECKPOINT_STRUCTURAL_AUDIT.json"
    )

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)

    print("\n" + "=" * 75)
    print("CHECKPOINT AUDIT COMPLETED")
    print("=" * 75)
    print("Status:", report["overall_status"])
    print("Report:", output_path)

    print("\nIMPORTANT:")
    print("This audit does not establish inference compatibility.")
    print("It does not perform MRI restoration or validation.")


if __name__ == "__main__":
    main()
