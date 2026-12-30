
from pathlib import Path
import json
import torch
import torch.nn as nn

# ============================================================
# RASC-MRI STAGE 4D — EXACT STAGE 4C MODEL COMPATIBILITY
# ============================================================

CHECKPOINT = Path(
    r"G:\RASC_MRI_TMI\12_STAGE04C_CONDITIONED_BASELINE"
    r"\RUN_RESUME_EPOCH15_TO_100"
    r"\BEST_VALIDATION_MODEL_EPOCH100.pt"
)

OUTPUT_ROOT = Path(
    r"G:\RASC_MRI_TMI\13_STAGE04D_PREFLIGHT_AUDIT"
)

OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

REPORT = OUTPUT_ROOT / (
    "STAGE04D_EXACT_MODEL_COMPATIBILITY.json"
)

PATCH_SIZE = 32
CONDITION_TYPES = [
    "gaussian_noise",
    "rician_noise",
    "gaussian_blur",
    "resolution_proxy",
    "bias_field",
]


class ResidualBlock3D(nn.Module):

    def __init__(self, channels=16):
        super().__init__()

        self.conv1 = nn.Conv3d(
            channels, channels, 3, padding=1
        )

        self.conv2 = nn.Conv3d(
            channels, channels, 3, padding=1
        )

        self.activation = nn.ReLU(inplace=True)

    def forward(self, x):

        residual = self.conv1(x)
        residual = self.activation(residual)
        residual = self.conv2(residual)

        return self.activation(x + residual)


class ConditionedRestoration3D(nn.Module):

    def __init__(self):
        super().__init__()

        self.condition_encoder = nn.Sequential(
            nn.Linear(6, 16),
            nn.ReLU(inplace=True),
            nn.Linear(16, 8),
            nn.ReLU(inplace=True),
        )

        self.input_conv = nn.Conv3d(
            9, 16, kernel_size=3, padding=1
        )

        self.blocks = nn.Sequential(
            ResidualBlock3D(16),
            ResidualBlock3D(16),
            ResidualBlock3D(16),
            ResidualBlock3D(16),
        )

        self.output_conv = nn.Conv3d(
            16, 1, kernel_size=3, padding=1
        )

    def forward(self, image, condition):

        condition_embedding = self.condition_encoder(
            condition
        )

        condition_embedding = (
            condition_embedding
            .unsqueeze(-1)
            .unsqueeze(-1)
            .unsqueeze(-1)
        )

        condition_map = condition_embedding.expand(
            -1,
            -1,
            image.shape[2],
            image.shape[3],
            image.shape[4],
        )

        combined_input = torch.cat(
            [image, condition_map],
            dim=1,
        )

        x = self.input_conv(combined_input)
        x = self.blocks(x)

        residual = self.output_conv(x)

        return torch.clamp(
            image + residual,
            0.0,
            1.0,
        )


def main():

    print("=" * 75)
    print("RASC-MRI EXACT STAGE 4C MODEL COMPATIBILITY")
    print("=" * 75)

    if not CHECKPOINT.exists():
        raise FileNotFoundError(CHECKPOINT)

    checkpoint = torch.load(
        CHECKPOINT,
        map_location="cpu",
        weights_only=False,
    )

    if checkpoint.get("epoch") != 96:
        raise RuntimeError(
            "Expected best checkpoint epoch 96."
        )

    if checkpoint.get("condition_types") != CONDITION_TYPES:
        raise RuntimeError(
            "Condition type ordering mismatch."
        )

    model = ConditionedRestoration3D()

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    model.eval()

    parameter_count = sum(
        p.numel() for p in model.parameters()
    )

    if parameter_count != 60009:
        raise RuntimeError("Parameter count mismatch.")

    # Original Stage 4C model receives 32³ patches.
    test_image = torch.rand(
        1, 1, 32, 32, 32
    )

    condition = torch.tensor(
        [[1, 0, 0, 0, 0, 0.50]],
        dtype=torch.float32,
    )

    with torch.inference_mode():
        prediction = model(test_image, condition)

    if prediction.shape != test_image.shape:
        raise RuntimeError(
            f"Unexpected output shape: {prediction.shape}"
        )

    if not torch.isfinite(prediction).all():
        raise RuntimeError("Non-finite model output.")

    report = {
        "stage": "STAGE04D_EXACT_MODEL_COMPATIBILITY",
        "checkpoint": str(CHECKPOINT),
        "checkpoint_epoch": 96,
        "strict_loading": True,
        "architecture": "ConditionedRestoration3D",
        "parameter_count": parameter_count,
        "input_shape": list(test_image.shape),
        "output_shape": list(prediction.shape),
        "output_min": float(prediction.min()),
        "output_max": float(prediction.max()),
        "finite_output": True,
        "uses_original_stage4c_forward": True,
        "real_mri_inference": False,
    }

    with open(REPORT, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\nSTRICT LOADING: PASS")
    print("Parameters:", parameter_count)
    print("Input shape:", tuple(test_image.shape))
    print("Output shape:", tuple(prediction.shape))
    print("Output range:",
          float(prediction.min()),
          float(prediction.max()))

    print("\nReport:", REPORT)
    print("\nEXACT MODEL COMPATIBILITY TEST COMPLETED")


if __name__ == "__main__":
    main()
