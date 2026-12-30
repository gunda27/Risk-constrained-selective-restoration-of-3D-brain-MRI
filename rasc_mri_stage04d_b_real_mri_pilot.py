
from pathlib import Path
from datetime import datetime
import hashlib
import json
import traceback

import numpy as np
import pandas as pd
import nibabel as nib
from scipy.ndimage import gaussian_filter, uniform_filter

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# RASC-MRI STAGE 4D-C — FULL-VOLUME VALIDATION PILOT
# ============================================================

STAGE4B_ROOT = Path(
    r"G:\RASC_MRI_TMI\11_STAGE04B_MULTIDEGRADATION_INDEX"
    r"\RUN_20261228_145827"
)

CHECKPOINT = Path(
    r"G:\RASC_MRI_TMI\12_STAGE04C_CONDITIONED_BASELINE"
    r"\RUN_RESUME_EPOCH15_TO_100"
    r"\BEST_VALIDATION_MODEL_EPOCH100.pt"
)

OUTPUT_BASE = Path(
    r"G:\RASC_MRI_TMI\15_STAGE04D_C_FULL_VOLUME_PILOT"
)

BASE_SEED = 20261228
PATCH_SIZE = 32
STRIDE = 16

CONDITION_TYPES = [
    "gaussian_noise",
    "rician_noise",
    "gaussian_blur",
    "resolution_proxy",
    "bias_field",
]

EXPECTED_CHECKPOINT_EPOCH = 96
EXPECTED_PARAMETERS = 60009
RECIPES_PER_CONDITION = 1

# Gaussian blending window: positive floor prevents zero-weight edges.
BLEND_SIGMA = 0.5
BLEND_MINIMUM = 0.05

# Local 3D SSIM window.
SSIM_WINDOW = 7


# ============================================================
# EXACT STAGE 4C MODEL
# ============================================================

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
            9, 16, 3, padding=1
        )

        self.blocks = nn.Sequential(
            ResidualBlock3D(16),
            ResidualBlock3D(16),
            ResidualBlock3D(16),
            ResidualBlock3D(16),
        )

        self.output_conv = nn.Conv3d(
            16, 1, 3, padding=1
        )

    def forward(self, image, condition):

        embedding = self.condition_encoder(condition)

        embedding = (
            embedding.unsqueeze(-1)
            .unsqueeze(-1)
            .unsqueeze(-1)
        )

        condition_map = embedding.expand(
            -1,
            -1,
            image.shape[2],
            image.shape[3],
            image.shape[4],
        )

        combined = torch.cat(
            [image, condition_map], dim=1
        )

        # Exact Stage 4C forward; no extra activation.
        x = self.input_conv(combined)
        x = self.blocks(x)
        residual = self.output_conv(x)

        return torch.clamp(
            image + residual, 0.0, 1.0
        )


# ============================================================
# REPRODUCIBILITY AND NORMALIZATION
# ============================================================

def stable_seed(*parts):

    value = "|".join(str(x) for x in parts)

    digest = hashlib.sha256(
        value.encode("utf-8")
    ).hexdigest()

    return int(digest[:8], 16)


def normalize_volume(volume, mask):

    volume = np.asarray(volume, dtype=np.float32)
    mask_bool = np.asarray(mask) > 0

    values = volume[mask_bool]

    if values.size == 0:
        raise ValueError("Empty brain mask.")

    if not np.isfinite(values).all():
        raise ValueError(
            "Non-finite image values inside brain mask."
        )

    low = np.percentile(values, 0.5)
    high = np.percentile(values, 99.5)

    if high <= low:
        raise ValueError("Invalid normalization range.")

    volume = (volume - low) / (high - low)
    volume = np.clip(volume, 0.0, 1.0)
    volume[~np.isfinite(volume)] = 0.0

    return (
        volume.astype(np.float32),
        mask_bool.astype(np.uint8),
    )


# ============================================================
# EXACT STAGE 4C DEGRADATION IMPLEMENTATIONS
# ============================================================

def apply_gaussian_noise(image, params, rng):

    sigma = float(
        params.get(
            "sigma",
            params.get("noise_sigma", 0.05)
        )
    )

    noise = rng.normal(
        0.0, sigma, image.shape
    ).astype(np.float32)

    return np.clip(
        image + noise, 0.0, 1.0
    ).astype(np.float32)


def apply_rician_noise(image, params, rng):

    sigma = float(
        params.get(
            "sigma",
            params.get("noise_sigma", 0.05)
        )
    )

    n1 = rng.normal(
        0.0, sigma, image.shape
    ).astype(np.float32)

    n2 = rng.normal(
        0.0, sigma, image.shape
    ).astype(np.float32)

    result = np.sqrt(
        np.square(image + n1) + np.square(n2)
    )

    return np.clip(
        result, 0.0, 1.0
    ).astype(np.float32)


def apply_gaussian_blur(image, params, rng):

    sigma = float(
        params.get(
            "sigma",
            params.get("sigma_mm", 1.0)
        )
    )

    return gaussian_filter(
        image,
        sigma=max(0.1, sigma),
    ).clip(0.0, 1.0).astype(np.float32)


def apply_resolution_proxy(image, params, rng):

    factor = float(
        params.get(
            "factor",
            params.get("downsample_factor", 0.5)
        )
    )

    # Preserve original Stage 4C clamp behaviour.
    factor = min(max(factor, 0.2), 0.95)

    tensor = torch.from_numpy(
        image[None, None]
    ).float()

    small_size = [
        max(4, int(round(size * factor)))
        for size in image.shape
    ]

    small = F.interpolate(
        tensor,
        size=small_size,
        mode="trilinear",
        align_corners=False,
    )

    restored = F.interpolate(
        small,
        size=image.shape,
        mode="trilinear",
        align_corners=False,
    )

    return (
        restored[0, 0]
        .numpy()
        .clip(0.0, 1.0)
        .astype(np.float32)
    )


def apply_bias_field(image, params, rng):

    strength = float(
        params.get(
            "strength",
            params.get("bias_strength", 0.25)
        )
    )

    random_field = rng.normal(
        0.0, 1.0, image.shape
    ).astype(np.float32)

    smooth_field = gaussian_filter(
        random_field,
        sigma=max(3.0, min(image.shape) / 8.0),
    )

    smooth_field -= smooth_field.mean()
    smooth_field /= smooth_field.std() + 1e-6

    bias = np.exp(
        np.clip(strength * smooth_field, -1.0, 1.0)
    )

    return (
        (image * bias)
        .clip(0.0, 1.0)
        .astype(np.float32)
    )


def apply_degradation(image, degradation_type, params, rng):

    functions = {
        "gaussian_noise": apply_gaussian_noise,
        "rician_noise": apply_rician_noise,
        "gaussian_blur": apply_gaussian_blur,
        "resolution_proxy": apply_resolution_proxy,
        "bias_field": apply_bias_field,
    }

    if degradation_type not in functions:
        raise ValueError(
            f"Unknown degradation: {degradation_type}"
        )

    return functions[degradation_type](
        image, params, rng
    )


# ============================================================
# CONDITION VECTOR — EXACT STAGE 4C
# ============================================================

def make_condition(degradation_type, severity):

    condition = np.zeros(6, dtype=np.float32)

    if degradation_type not in CONDITION_TYPES:
        raise ValueError(
            f"Unknown degradation type: {degradation_type}"
        )

    condition[
        CONDITION_TYPES.index(degradation_type)
    ] = 1.0

    severity_text = str(severity).strip().lower()

    severity_map = {
        "low": 0.25,
        "mild": 0.25,
        "medium": 0.50,
        "moderate": 0.50,
        "high": 0.75,
        "severe": 1.00,
        "very_high": 1.00,
    }

    try:
        severity_value = float(severity_text)
        if severity_value > 1.0:
            severity_value /= 100.0
    except ValueError:
        if severity_text not in severity_map:
            raise ValueError(
                f"Unrecognized severity: {severity_text}"
            )
        severity_value = severity_map[severity_text]

    condition[5] = np.clip(
        severity_value, 0.0, 1.0
    )

    return condition


# ============================================================
# VALIDATION RECIPE LOADING
# ============================================================

def load_pilot_recipes():

    development_file = (
        STAGE4B_ROOT /
        "STAGE04B_DEVELOPMENT_PARTICIPANT_INDEX.csv"
    )

    validation_file = (
        STAGE4B_ROOT /
        "STAGE04B_BALANCED_VALIDATION_SAMPLE.csv"
    )

    for path in [development_file, validation_file]:
        if not path.exists():
            raise FileNotFoundError(path)

    development = pd.read_csv(development_file)
    validation = pd.read_csv(validation_file)

    required_dev = {
        "participant_id", "image_path", "mask_path"
    }

    required_val = {
        "participant_id",
        "degradation_type",
        "severity",
        "parameters_json",
    }

    if not required_dev.issubset(development.columns):
        raise ValueError(
            "Development index missing columns: "
            f"{required_dev - set(development.columns)}"
        )

    if not required_val.issubset(validation.columns):
        raise ValueError(
            "Validation sample missing columns: "
            f"{required_val - set(validation.columns)}"
        )

    split_col = next(
        (
            c for c in
            ["split", "existing_split", "data_split"]
            if c in development.columns
        ),
        None,
    )

    if split_col is None:
        raise ValueError(
            "Cannot establish participant split."
        )

    development["participant_id"] = (
        development["participant_id"]
        .astype(str).str.strip()
    )

    validation["participant_id"] = (
        validation["participant_id"]
        .astype(str).str.strip()
    )

    development[split_col] = (
        development[split_col]
        .astype(str).str.strip().str.lower()
    )

    if development["participant_id"].duplicated().any():
        raise RuntimeError(
            "Duplicate participant IDs in development index."
        )

    # Explicitly exclude all non-validation participants.
    validation_ids = set(
        development.loc[
            development[split_col] == "validation",
            "participant_id"
        ]
    )

    test_ids = set(
        development.loc[
            development[split_col] == "test",
            "participant_id"
        ]
    )

    merged = validation.merge(
        development.loc[
            development[split_col] == "validation",
            ["participant_id", "image_path", "mask_path"]
        ],
        on="participant_id",
        how="inner",
        validate="many_to_one",
    )

    if merged.empty:
        raise RuntimeError(
            "No validation recipes matched."
        )

    if set(merged["participant_id"]) & test_ids:
        raise RuntimeError(
            "Test participant leakage detected."
        )

    if not set(merged["participant_id"]).issubset(validation_ids):
        raise RuntimeError(
            "Non-validation participant detected."
        )

    merged["degradation_type"] = (
        merged["degradation_type"]
        .astype(str).str.strip().str.lower()
    )

    selected = []

    for degradation in CONDITION_TYPES:

        group = merged[
            merged["degradation_type"] == degradation
        ]

        if len(group) < RECIPES_PER_CONDITION:
            raise RuntimeError(
                f"Insufficient recipes for {degradation}"
            )

        selected.append(
            group.iloc[:RECIPES_PER_CONDITION]
        )

    pilot = pd.concat(
        selected, ignore_index=True
    )

    if len(pilot) != len(CONDITION_TYPES):
        raise RuntimeError(
            "Unexpected number of selected recipes."
        )

    if pilot["participant_id"].duplicated().any():
        raise RuntimeError(
            "Pilot unexpectedly selected duplicate participants."
        )

    return pilot


# ============================================================
# SLIDING-WINDOW INFERENCE
# ============================================================

def window_starts(length, patch_size=PATCH_SIZE, stride=STRIDE):

    if length <= patch_size:
        return [0]

    starts = list(
        range(0, length - patch_size + 1, stride)
    )

    final_start = length - patch_size

    if starts[-1] != final_start:
        starts.append(final_start)

    return starts


def make_blending_window():

    axis = np.arange(PATCH_SIZE, dtype=np.float32)
    center = (PATCH_SIZE - 1) / 2.0
    sigma = PATCH_SIZE * BLEND_SIGMA / 2.0

    one_d = np.exp(
        -0.5 * np.square((axis - center) / sigma)
    )

    one_d /= one_d.max()

    window = (
        one_d[:, None, None]
        * one_d[None, :, None]
        * one_d[None, None, :]
    )

    window = np.maximum(
        window, BLEND_MINIMUM
    )

    return window.astype(np.float32)


def sliding_window_restore(
    degraded,
    condition,
    model,
    device,
):

    original_shape = degraded.shape

    padded_shape = tuple(
        max(PATCH_SIZE, int(size))
        for size in original_shape
    )

    pad_width = tuple(
        (0, padded_shape[d] - original_shape[d])
        for d in range(3)
    )

    padded = np.pad(
        degraded,
        pad_width,
        mode="edge",
    ).astype(np.float32)

    starts = [
        window_starts(padded.shape[d])
        for d in range(3)
    ]

    blend_window = make_blending_window()

    accumulator = np.zeros(
        padded.shape, dtype=np.float32
    )

    weight_sum = np.zeros(
        padded.shape, dtype=np.float32
    )

    condition_tensor = torch.from_numpy(
        condition[None].copy()
    ).float().to(device)

    total = (
        len(starts[0])
        * len(starts[1])
        * len(starts[2])
    )

    completed = 0

    with torch.inference_mode():

        for x in starts[0]:
            for y in starts[1]:
                for z in starts[2]:

                    patch = padded[
                        x:x + PATCH_SIZE,
                        y:y + PATCH_SIZE,
                        z:z + PATCH_SIZE,
                    ]

                    if patch.shape != (
                        PATCH_SIZE,
                        PATCH_SIZE,
                        PATCH_SIZE,
                    ):
                        raise RuntimeError(
                            "Sliding-window patch shape error."
                        )

                    tensor = torch.from_numpy(
                        patch[None, None].copy()
                    ).float().to(device)

                    prediction = model(
                        tensor,
                        condition_tensor,
                    )

                    output = (
                        prediction[0, 0]
                        .detach()
                        .cpu()
                        .numpy()
                        .astype(np.float32)
                    )

                    if not np.isfinite(output).all():
                        raise RuntimeError(
                            "Non-finite sliding-window prediction."
                        )

                    region = (
                        slice(x, x + PATCH_SIZE),
                        slice(y, y + PATCH_SIZE),
                        slice(z, z + PATCH_SIZE),
                    )

                    accumulator[region] += (
                        output * blend_window
                    )

                    weight_sum[region] += blend_window

                    completed += 1

                    if completed % 100 == 0:
                        print(
                            f"  Windows: {completed}/{total}"
                        )

    if np.any(weight_sum <= 0):
        raise RuntimeError(
            "Uncovered voxels in sliding-window reconstruction."
        )

    restored = accumulator / weight_sum

    restored = restored[
        :original_shape[0],
        :original_shape[1],
        :original_shape[2],
    ]

    restored = np.clip(
        restored, 0.0, 1.0
    ).astype(np.float32)

    return restored, total


# ============================================================
# FULL-VOLUME METRICS
# ============================================================

def basic_metrics(clean, comparison, mask_bool):

    a = clean[mask_bool].astype(np.float64)
    b = comparison[mask_bool].astype(np.float64)

    if a.size == 0:
        raise ValueError("No masked voxels for metrics.")

    difference = b - a

    mae = float(np.mean(np.abs(difference)))
    mse = float(np.mean(np.square(difference)))
    rmse = float(np.sqrt(mse))

    clean_std = float(np.std(a))

    nrmse = float(
        rmse / max(clean_std, 1e-8)
    )

    psnr = (
        None if mse <= 0
        else float(10.0 * np.log10(1.0 / mse))
    )

    return {
        "mae": mae,
        "rmse": rmse,
        "nrmse": nrmse,
        "psnr_db": psnr,
    }


def local_ssim_3d(clean, comparison, mask_bool):

    clean = clean.astype(np.float32)
    comparison = comparison.astype(np.float32)

    mu_x = uniform_filter(
        clean, size=SSIM_WINDOW, mode="nearest"
    )

    mu_y = uniform_filter(
        comparison, size=SSIM_WINDOW, mode="nearest"
    )

    sigma_x2 = (
        uniform_filter(
            clean * clean,
            size=SSIM_WINDOW,
            mode="nearest",
        ) - mu_x * mu_x
    )

    sigma_y2 = (
        uniform_filter(
            comparison * comparison,
            size=SSIM_WINDOW,
            mode="nearest",
        ) - mu_y * mu_y
    )

    sigma_xy = (
        uniform_filter(
            clean * comparison,
            size=SSIM_WINDOW,
            mode="nearest",
        ) - mu_x * mu_y
    )

    sigma_x2 = np.maximum(sigma_x2, 0.0)
    sigma_y2 = np.maximum(sigma_y2, 0.0)

    c1 = 0.01 ** 2
    c2 = 0.03 ** 2

    numerator = (
        (2.0 * mu_x * mu_y + c1)
        * (2.0 * sigma_xy + c2)
    )

    denominator = (
        (mu_x * mu_x + mu_y * mu_y + c1)
        * (sigma_x2 + sigma_y2 + c2)
    )

    ssim = numerator / np.maximum(
        denominator, 1e-12
    )

    values = ssim[mask_bool]

    return float(np.mean(values))


def gradient_mae_3d(clean, comparison, mask_bool):

    clean_grad = np.gradient(clean.astype(np.float32))
    comparison_grad = np.gradient(
        comparison.astype(np.float32)
    )

    clean_magnitude = np.sqrt(
        sum(component * component for component in clean_grad)
    )

    comparison_magnitude = np.sqrt(
        sum(
            component * component
            for component in comparison_grad
        )
    )

    return float(
        np.mean(
            np.abs(
                clean_magnitude[mask_bool]
                - comparison_magnitude[mask_bool]
            )
        )
    )


def calculate_full_metrics(clean, degraded, restored, mask):

    mask_bool = mask > 0

    degraded_metrics = basic_metrics(
        clean, degraded, mask_bool
    )

    restored_metrics = basic_metrics(
        clean, restored, mask_bool
    )

    degraded_ssim = local_ssim_3d(
        clean, degraded, mask_bool
    )

    restored_ssim = local_ssim_3d(
        clean, restored, mask_bool
    )

    degraded_gradient_mae = gradient_mae_3d(
        clean, degraded, mask_bool
    )

    restored_gradient_mae = gradient_mae_3d(
        clean, restored, mask_bool
    )

    return {
        "masked_voxels": int(mask_bool.sum()),

        "degraded_mae": degraded_metrics["mae"],
        "restored_mae": restored_metrics["mae"],

        "degraded_rmse": degraded_metrics["rmse"],
        "restored_rmse": restored_metrics["rmse"],

        "degraded_nrmse": degraded_metrics["nrmse"],
        "restored_nrmse": restored_metrics["nrmse"],

        "degraded_psnr_db": degraded_metrics["psnr_db"],
        "restored_psnr_db": restored_metrics["psnr_db"],

        "degraded_ssim3d": degraded_ssim,
        "restored_ssim3d": restored_ssim,

        "degraded_gradient_mae": degraded_gradient_mae,
        "restored_gradient_mae": restored_gradient_mae,

        "mae_improved": bool(
            restored_metrics["mae"]
            < degraded_metrics["mae"]
        ),

        "ssim_improved": bool(
            restored_ssim > degraded_ssim
        ),

        "gradient_error_improved": bool(
            restored_gradient_mae
            < degraded_gradient_mae
        ),
    }


# ============================================================
# NIFTI OUTPUT — PRESERVE SOURCE GEOMETRY
# ============================================================

def save_nifti_like_source(
    data,
    source_nii,
    output_path,
):

    header = source_nii.header.copy()
    header.set_data_dtype(np.float32)

    output_nii = nib.Nifti1Image(
        np.asarray(data, dtype=np.float32),
        source_nii.affine,
        header=header,
    )

    qform, qcode = source_nii.get_qform(coded=True)
    sform, scode = source_nii.get_sform(coded=True)

    if qform is not None:
        output_nii.set_qform(qform, int(qcode))

    if sform is not None:
        output_nii.set_sform(sform, int(scode))

    nib.save(output_nii, str(output_path))

    # Reopen and verify saved geometry.
    check = nib.load(str(output_path))

    if check.shape != source_nii.shape:
        raise RuntimeError(
            "Saved NIfTI shape does not match source."
        )

    if not np.allclose(
        check.affine,
        source_nii.affine,
        atol=1e-5,
        rtol=0,
    ):
        raise RuntimeError(
            "Saved NIfTI affine does not match source."
        )


# ============================================================
# MAIN
# ============================================================

def main():

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    output_root = (
        OUTPUT_BASE / f"RUN_{timestamp}"
    )

    output_root.mkdir(
        parents=True, exist_ok=False
    )

    degraded_dir = output_root / "DEGRADED_NIFTI"
    restored_dir = output_root / "RESTORED_NIFTI"

    degraded_dir.mkdir()
    restored_dir.mkdir()

    print("=" * 75)
    print("RASC-MRI STAGE 4D-C — FULL-VOLUME VALIDATION PILOT")
    print("=" * 75)

    if not CHECKPOINT.exists():
        raise FileNotFoundError(CHECKPOINT)

    checkpoint = torch.load(
        CHECKPOINT,
        map_location="cpu",
        weights_only=False,
    )

    if checkpoint.get("epoch") != EXPECTED_CHECKPOINT_EPOCH:
        raise RuntimeError("Checkpoint epoch mismatch.")

    if checkpoint.get("condition_types") != CONDITION_TYPES:
        raise RuntimeError("Condition ordering mismatch.")

    model = ConditionedRestoration3D()

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    parameter_count = sum(
        p.numel() for p in model.parameters()
    )

    if parameter_count != EXPECTED_PARAMETERS:
        raise RuntimeError(
            f"Parameter count mismatch: {parameter_count}"
        )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model.to(device)
    model.eval()

    print("Checkpoint epoch:", checkpoint["epoch"])
    print("Parameters:", parameter_count)
    print("Device:", device)
    print("Patch size:", PATCH_SIZE)
    print("Stride:", STRIDE)

    pilot = load_pilot_recipes()

    print("\nSelected validation recipes:")
    print(
        pilot[
            [
                "participant_id",
                "degradation_type",
                "severity",
            ]
        ].to_string(index=False)
    )

    results = []
    failures = []

    for index, row in pilot.iterrows():

        participant_id = str(row["participant_id"])
        degradation_type = str(
            row["degradation_type"]
        ).strip().lower()
        severity = str(row["severity"])

        print("\n" + "-" * 75)
        print(
            f"Participant {index + 1}/{len(pilot)}: "
            f"{participant_id} | "
            f"{degradation_type} | {severity}"
        )

        try:

            image_path = Path(str(row["image_path"]))
            mask_path = Path(str(row["mask_path"]))

            if not image_path.exists():
                raise FileNotFoundError(image_path)

            if not mask_path.exists():
                raise FileNotFoundError(mask_path)

            image_nii = nib.load(str(image_path))
            mask_nii = nib.load(str(mask_path))

            if len(image_nii.shape) != 3:
                raise ValueError("Image is not 3D.")

            if len(mask_nii.shape) != 3:
                raise ValueError("Mask is not 3D.")

            if image_nii.shape != mask_nii.shape:
                raise ValueError("Image/mask shape mismatch.")

            if not np.allclose(
                image_nii.affine,
                mask_nii.affine,
                atol=1e-4,
                rtol=0,
            ):
                raise ValueError("Image/mask affine mismatch.")

            image = image_nii.get_fdata(
                dtype=np.float32
            )

            mask = mask_nii.get_fdata(
                dtype=np.float32
            )

            clean, mask = normalize_volume(
                image, mask
            )

            if not np.isfinite(clean).all():
                raise ValueError("Non-finite normalized image.")

            params_value = row["parameters_json"]

            if isinstance(params_value, dict):
                params = params_value
            else:
                params = json.loads(str(params_value))

            if not isinstance(params, dict):
                raise ValueError(
                    "parameters_json is not a JSON object."
                )

            # Deterministic full-volume degradation seed.
            # This is not the same random array as Stage 4D-B's
            # 40-cube context degradation.
            degradation_seed = stable_seed(
                "stage04d_c_full_volume",
                participant_id,
                degradation_type,
                severity,
                BASE_SEED,
            )

            rng = np.random.default_rng(
                degradation_seed
            )

            degraded = apply_degradation(
                clean,
                degradation_type,
                params,
                rng,
            )

            condition = make_condition(
                degradation_type,
                severity,
            )

            print("Running sliding-window inference...")

            restored, window_count = sliding_window_restore(
                degraded,
                condition,
                model,
                device,
            )

            if restored.shape != clean.shape:
                raise RuntimeError(
                    "Restored volume shape mismatch."
                )

            if not np.isfinite(restored).all():
                raise RuntimeError(
                    "Non-finite restored volume."
                )

            metrics = calculate_full_metrics(
                clean,
                degraded,
                restored,
                mask,
            )

            # Save local participant volumes only.
            safe_id = "".join(
                c if c.isalnum() or c in "-_" else "_"
                for c in participant_id
            )

            degraded_path = (
                degraded_dir /
                f"{safe_id}_{degradation_type}_degraded.nii.gz"
            )

            restored_path = (
                restored_dir /
                f"{safe_id}_{degradation_type}_restored.nii.gz"
            )

            save_nifti_like_source(
                degraded,
                image_nii,
                degraded_path,
            )

            save_nifti_like_source(
                restored,
                image_nii,
                restored_path,
            )

            result = {
                "participant_id": participant_id,
                "degradation_type": degradation_type,
                "severity": severity,
                "parameters": params,
                "degradation_seed": int(degradation_seed),
                "image_shape": list(clean.shape),
                "condition_vector": condition.tolist(),
                "sliding_window_patch_size": PATCH_SIZE,
                "sliding_window_stride": STRIDE,
                "sliding_window_count": int(window_count),
                "blend_method": "GAUSSIAN_WEIGHTED_OVERLAP",
                "degraded_nifti": str(degraded_path),
                "restored_nifti": str(restored_path),
                "nifti_geometry_verified": True,
                "status": "PASS",
                "metrics": metrics,
            }

            if degradation_type == "resolution_proxy":

                original_factor = float(
                    params.get(
                        "factor",
                        params.get("downsample_factor", 0.5),
                    )
                )

                result["resolution_proxy"] = {
                    "recipe_factor": original_factor,
                    "effective_stage4c_factor": min(
                        max(original_factor, 0.2),
                        0.95,
                    ),
                    "faithful_original_stage4c_behavior": True,
                }

            results.append(result)

            print("STATUS: PASS")
            print("Sliding windows:", window_count)
            print(
                "Degraded MAE:",
                metrics["degraded_mae"]
            )
            print(
                "Restored MAE:",
                metrics["restored_mae"]
            )
            print(
                "Degraded SSIM:",
                metrics["degraded_ssim3d"]
            )
            print(
                "Restored SSIM:",
                metrics["restored_ssim3d"]
            )

        except Exception as exc:

            failure = {
                "participant_id": participant_id,
                "degradation_type": degradation_type,
                "severity": severity,
                "status": "FAIL",
                "error": str(exc),
                "traceback": traceback.format_exc(),
            }

            failures.append(failure)

            print("STATUS: FAIL")
            print("ERROR:", exc)

    # ========================================================
    # REPORTS
    # ========================================================

    summary = {
        "stage": "STAGE04D_C_FULL_VOLUME_VALIDATION_PILOT",
        "run_timestamp": timestamp,
        "checkpoint": str(CHECKPOINT),
        "checkpoint_epoch": EXPECTED_CHECKPOINT_EPOCH,
        "architecture": "ConditionedRestoration3D",
        "parameter_count": parameter_count,
        "device": str(device),
        "base_seed": BASE_SEED,
        "patch_size": PATCH_SIZE,
        "stride": STRIDE,
        "blend_method": "GAUSSIAN_WEIGHTED_OVERLAP",
        "recipes_selected": int(len(pilot)),
        "recipes_passed": int(len(results)),
        "recipes_failed": int(len(failures)),
        "test_split_accessed": False,
        "full_volume_inference": True,
        "participant_nifti_files_written": bool(results),
        "nifti_geometry_verified_for_all_saved_outputs": (
            bool(results)
            and all(
                r["nifti_geometry_verified"]
                for r in results
            )
        ),
        "degradation_algorithms_reproduced": True,
        "full_volume_random_sequence_matches_stage04d_b": False,
        "results": results,
        "failures": failures,
    }

    summary_path = (
        output_root /
        "STAGE04D_C_FULL_VOLUME_VALIDATION_PILOT_SUMMARY.json"
    )

    with open(
        summary_path, "w", encoding="utf-8"
    ) as f:
        json.dump(summary, f, indent=2)

    rows = []

    for result in results:

        row_data = {
            "participant_id": result["participant_id"],
            "degradation_type": result["degradation_type"],
            "severity": result["severity"],
            "status": result["status"],
            "sliding_window_count": result["sliding_window_count"],
            "nifti_geometry_verified": (
                result["nifti_geometry_verified"]
            ),
        }

        row_data.update(result["metrics"])
        rows.append(row_data)

    results_csv = (
        output_root /
        "STAGE04D_C_FULL_VOLUME_VALIDATION_PILOT_RESULTS.csv"
    )

    pd.DataFrame(rows).to_csv(
        results_csv,
        index=False,
    )

    failures_csv = (
        output_root /
        "STAGE04D_C_FULL_VOLUME_VALIDATION_PILOT_FAILURES.csv"
    )

    pd.DataFrame(
        failures,
        columns=[
            "participant_id",
            "degradation_type",
            "severity",
            "status",
            "error",
            "traceback",
        ],
    ).to_csv(
        failures_csv,
        index=False,
    )

    print("\n" + "=" * 75)
    print("STAGE 4D-C FINISHED")
    print("=" * 75)

    print("Recipes selected:", len(pilot))
    print("Recipes passed:", len(results))
    print("Recipes failed:", len(failures))

    print("\nSummary:", summary_path)
    print("Results:", results_csv)
    print("Failures:", failures_csv)

    if failures:
        print(
            "\nSTAGE 4D-C STATUS: FAILED/INCOMPLETE — "
            "inspect failures before proceeding."
        )
    elif len(results) != len(pilot):
        print(
            "\nSTAGE 4D-C STATUS: INCOMPLETE"
        )
    else:
        print(
            "\nSTAGE 4D-C STATUS: COMPLETED — "
            "audit full-volume metrics and NIfTI outputs."
        )


if __name__ == "__main__":
    main()
