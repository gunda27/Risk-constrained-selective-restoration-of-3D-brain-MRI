
from pathlib import Path
import json
import torch
import torch.nn as nn
import torch.nn.functional as F

# ============================================================
# RASC-MRI STAGE 4D-A
# Model compatibility and forward-pass smoke test
# ============================================================

CHECKPOINT_PATH = Path(
    r"G:\RASC_MRI_TMI\12_STAGE04C_CONDITIONED_BASELINE"
    r"\RUN_RESUME_EPOCH15_TO_100"
    r"\BEST_VALIDATION_MODEL_EPOCH100.pt"
)

OUTPUT_ROOT = Path(
    r"G:\RASC_MRI_TMI\13_STAGE04D_PREFLIGHT_AUDIT"
)

OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

REPORT_PATH = (
    OUTPUT_ROOT / "STAGE04D_MODEL_COMPATIBILITY_TEST.json"
)

PATCH_SIZE = 32
CONTEXT_SIZE = 40
CONDITION_SIZE = 6


class ResidualBlock3D(nn.Module):

    def __init__(self, channels=16):
        super().__init__()

        self.conv1 = nn.Conv3d(
            channels, channels, kernel_size=3, padding=1
        )

        self.conv2 = nn.Conv3d(
            channels, channels, kernel_size=3, padding=1
        )

    def forward(self, x):
        residual = self.conv2(F.relu(self.conv1(x)))
        return F.relu(x + residual)


class ConditionedRestorationCNN(nn.Module):

    def __init__(self):

        super().__init__()

        self.condition_encoder = nn.Sequential(
            nn.Linear(6, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU()
        )

        self.input_conv = nn.Conv3d(
            9, 16, kernel_size=3, padding=1
        )

        self.blocks = nn.ModuleList([
            ResidualBlock3D(16)
            for _ in range(4)
        ])

        self.output_conv = nn.Conv3d(
            16, 1, kernel_size=3, padding=1
        )

    def forward(self, image, condition):

        if image.ndim != 5:
            raise ValueError(
                f"Expected 5D image tensor, got {image.shape}"
            )

        if condition.ndim != 2 or condition.shape[1] != 6:
            raise ValueError(
                f"Expected condition shape [B,6], got {condition.shape}"
            )

        if image.shape[1] != 1:
            raise ValueError("Expected one image channel")

        if tuple(image.shape[-3:]) != (
            CONTEXT_SIZE, CONTEXT_SIZE, CONTEXT_SIZE
        ):
            raise ValueError("Incorrect context dimensions")

        condition_features = self.condition_encoder(condition)

        condition_features = condition_features[
            :, :, None, None, None
        ].expand(
            -1, -1,
            image.shape[2],
            image.shape[3],
            image.shape[4]
        )

        x = torch.cat(
            [image, condition_features], dim=1
        )

        x = F.relu(self.input_conv(x))

        for block in self.blocks:
            x = block(x)

        residual = self.output_conv(x)

        # Central 32 x 32 x 32 target region
        margin = (CONTEXT_SIZE - PATCH_SIZE) // 2

        center = image[
            :,
            :,
            margin:margin + PATCH_SIZE,
            margin:margin + PATCH_SIZE,
            margin:margin + PATCH_SIZE
        ]

        restored = torch.clamp(
            center + residual[:, :, margin:margin + PATCH_SIZE,
                              margin:margin + PATCH_SIZE,
                              margin:margin + PATCH_SIZE],
            0.0,
            1.0
        )

        return restored


def main():

    print("=" * 75)
    print("RASC-MRI STAGE 4D-A MODEL COMPATIBILITY TEST")
    print("=" * 75)

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(CHECKPOINT_PATH)

    device = torch.device("cpu")

    print("Device:", device)
    print("Loading checkpoint:", CHECKPOINT_PATH)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=False
    )

    if checkpoint.get("epoch") != 96:
        raise RuntimeError(
            f"Expected best epoch 96, found {checkpoint.get('epoch')}"
        )

    model = ConditionedRestorationCNN().to(device)

    # Strict loading: no missing or unexpected parameters allowed.
    incompatible = model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model.eval()

    parameter_count = sum(
        p.numel() for p in model.parameters()
    )

    if parameter_count != 60009:
        raise RuntimeError(
            f"Unexpected parameter count: {parameter_count}"
        )

    print("\nSTRICT CHECKPOINT LOADING: PASS")
    print("Missing keys:", incompatible.missing_keys)
    print("Unexpected keys:", incompatible.unexpected_keys)
    print("Parameters:", parameter_count)

    # Synthetic input only; no participant MRI is loaded.
    image = torch.rand(
        1, 1,
        CONTEXT_SIZE,
        CONTEXT_SIZE,
        CONTEXT_SIZE,
        device=device
    )

    # Gaussian noise, medium severity (.50).
    condition = torch.tensor(
        [[1, 0, 0, 0, 0, 0.50]],
        dtype=torch.float32,
        device=device
    )

    with torch.inference_mode():
        restored = model(image, condition)

    expected_shape = (
        1, 1, PATCH_SIZE, PATCH_SIZE, PATCH_SIZE
    )

    if tuple(restored.shape) != expected_shape:
        raise RuntimeError(
            f"Unexpected output shape: {restored.shape}"
        )

    if not torch.isfinite(restored).all():
        raise RuntimeError("Output contains NaN or infinity")

    output_min = float(restored.min())
    output_max = float(restored.max())

    if output_min < 0 or output_max > 1:
        raise RuntimeError("Output outside expected [0,1] range")

    report = {
        "stage": "STAGE04D_A_MODEL_COMPATIBILITY",
        "checkpoint": str(CHECKPOINT_PATH),
        "checkpoint_epoch": checkpoint["epoch"],
        "strict_loading": True,
        "strict_loading_status": "PASS",
        "parameter_count": parameter_count,
        "device": str(device),
        "synthetic_input_shape": list(image.shape),
        "condition_vector": condition.cpu().tolist(),
        "output_shape": list(restored.shape),
        "output_min": output_min,
        "output_max": output_max,
        "finite_output": True,
        "synthetic_input_only": True,
        "real_mri_inference": False,
        "architecture_forward_semantics_verified_against_training_source": False
    }

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\nFORWARD-PASS TEST: PASS")
    print("Output shape:", tuple(restored.shape))
    print("Output range:", output_min, "to", output_max)
    print("Finite output: YES")

    print("\nReport:", REPORT_PATH)

    print("\nIMPORTANT:")
    print("This uses synthetic input, not real MRI.")
    print("It does not establish restoration quality.")
    print("Verify forward semantics against the Stage 4C source.")

    print("\nSTAGE 4D-A COMPLETED")


if __name__ == "__main__":
    main()
