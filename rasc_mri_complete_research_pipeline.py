"""
RASC-MRI COMPLETE RESEARCH PIPELINE
===================================

Executable stages:
  4D-D : Expanded full-volume validation of exact Stage 4C baseline
  4E   : Anatomical-preservation proxy audit

Stages 5A–10 remain gated pending a prespecified research protocol.
They are not falsely represented as implemented.

Stage 4D-D:
  - Reads the 220 balanced validation recipes.
  - Checks 20 recipes for each of 11 degradation/severity groups.
  - Uses the exact Stage 4C architecture and degradation functions.
  - Performs full-volume sliding-window inference.
  - Saves degraded/restored NIfTI files and metrics.
  - Resumes completed PASS recipes.
  - Does not access held-out test participants.

IMPORTANT:
The original Stage 4C resolution-proxy clamp is intentionally preserved.
Recipe factors 2 and 3 both become effective factor 0.95.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import traceback
from datetime import datetime
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter, uniform_filter


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(r"G:\RASC_MRI_TMI")

STAGE4B_ROOT = (
    PROJECT_ROOT
    / "11_STAGE04B_MULTIDEGRADATION_INDEX"
    / "RUN_20261228_145827"
)

CHECKPOINT = (
    PROJECT_ROOT
    / "12_STAGE04C_CONDITIONED_BASELINE"
    / "RUN_RESUME_EPOCH15_TO_100"
    / "BEST_VALIDATION_MODEL_EPOCH100.pt"
)

STAGE4D_OUTPUT_BASE = (
    PROJECT_ROOT / "16_STAGE04D_D_EXPANDED_FULL_VOLUME"
)

STAGE4E_OUTPUT_BASE = (
    PROJECT_ROOT / "17_STAGE04E_ANATOMICAL_PRESERVATION_AUDIT"
)

BASE_SEED = 20261228

PATCH_SIZE = 32
STRIDE = 16

BLEND_SIGMA = 0.5
BLEND_MINIMUM = 0.05

SSIM_WINDOW = 7

EXPECTED_CHECKPOINT_EPOCH = 96
EXPECTED_PARAMETERS = 60009

EXPECTED_VALIDATION_RECIPES = 220
EXPECTED_PER_CONDITION = 20
EXPECTED_GROUPS = 11

CONDITION_TYPES = [
    "gaussian_noise",
    "rician_noise",
    "gaussian_blur",
    "resolution_proxy",
    "bias_field",
]

TEST_SPLIT_ACCESS_ALLOWED = False


# ============================================================
# EXACT STAGE 4C MODEL
# ============================================================

class ResidualBlock3D(nn.Module):

    def __init__(self, channels: int = 16):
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
            embedding
            .unsqueeze(-1)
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
            [image, condition_map],
            dim=1,
        )

        # Exact Stage 4C: no additional activation here.
        x = self.input_conv(combined)

        x = self.blocks(x)

        residual = self.output_conv(x)

        return torch.clamp(
            image + residual,
            0.0,
            1.0,
        )


# ============================================================
# COMMON UTILITIES
# ============================================================

def now_stamp():

    return datetime.now().strftime("%Y%m%d_%H%M%S")


def stable_seed(*parts):

    value = "|".join(str(x) for x in parts)

    digest = hashlib.sha256(
        value.encode("utf-8")
    ).hexdigest()

    return int(digest[:8], 16)


def write_json(path, payload):

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            payload,
            f,
            indent=2,
            allow_nan=False,
        )


def normalize_volume(volume, mask):

    volume = np.asarray(
        volume,
        dtype=np.float32,
    )

    mask_bool = np.asarray(mask) > 0

    values = volume[mask_bool]

    if values.size == 0:
        raise ValueError("Empty brain mask.")

    if not np.isfinite(values).all():
        raise ValueError(
            "Non-finite image values inside brain mask."
        )

    low = float(np.percentile(values, 0.5))
    high = float(np.percentile(values, 99.5))

    if high <= low:
        raise ValueError(
            "Invalid normalization range."
        )

    volume = np.clip(
        (volume - low) / (high - low),
        0.0,
        1.0,
    )

    volume[~np.isfinite(volume)] = 0.0

    return (
        volume.astype(np.float32),
        mask_bool.astype(np.uint8),
    )


def make_condition(degradation_type, severity):

    condition = np.zeros(
        6,
        dtype=np.float32,
    )

    if degradation_type not in CONDITION_TYPES:
        raise ValueError(
            f"Unknown degradation type: {degradation_type}"
        )

    condition[
        CONDITION_TYPES.index(degradation_type)
    ] = 1.0

    text = str(severity).strip().lower()

    mapping = {
        "low": 0.25,
        "mild": 0.25,
        "medium": 0.50,
        "moderate": 0.50,
        "high": 0.75,
        "severe": 1.0,
        "very_high": 1.0,
    }

    try:
        value = float(text)

        if value > 1.0:
            value /= 100.0

    except ValueError:

        if text not in mapping:
            raise ValueError(
                f"Unrecognized severity: {text}"
            )

        value = mapping[text]

    condition[5] = np.clip(
        value,
        0.0,
        1.0,
    )

    return condition


# ============================================================
# EXACT STAGE 4C DEGRADATION FUNCTIONS
# ============================================================

def apply_degradation(image, kind, params, rng):

    if kind == "gaussian_noise":

        sigma = float(
            params.get(
                "sigma",
                params.get("noise_sigma", 0.05),
            )
        )

        noise = rng.normal(
            0.0,
            sigma,
            image.shape,
        ).astype(np.float32)

        return np.clip(
            image + noise,
            0,
            1,
        ).astype(np.float32)

    if kind == "rician_noise":

        sigma = float(
            params.get(
                "sigma",
                params.get("noise_sigma", 0.05),
            )
        )

        n1 = rng.normal(
            0.0,
            sigma,
            image.shape,
        ).astype(np.float32)

        n2 = rng.normal(
            0.0,
            sigma,
            image.shape,
        ).astype(np.float32)

        result = np.sqrt(
            (image + n1) ** 2 + n2 ** 2
        )

        return np.clip(
            result,
            0,
            1,
        ).astype(np.float32)

    if kind == "gaussian_blur":

        sigma = float(
            params.get(
                "sigma",
                params.get("sigma_mm", 1.0),
            )
        )

        return gaussian_filter(
            image,
            sigma=max(0.1, sigma),
        ).clip(0, 1).astype(np.float32)

    if kind == "resolution_proxy":

        factor = float(
            params.get(
                "factor",
                params.get("downsample_factor", 0.5),
            )
        )

        # Preserve exact original Stage 4C behavior.
        factor = min(
            max(factor, 0.2),
            0.95,
        )

        tensor = torch.from_numpy(
            image[None, None]
        ).float()

        small_size = [
            max(4, int(round(s * factor)))
            for s in image.shape
        ]

        small = F.interpolate(
            tensor,
            size=small_size,
            mode="trilinear",
            align_corners=False,
        )

        up = F.interpolate(
            small,
            size=image.shape,
            mode="trilinear",
            align_corners=False,
        )

        return (
            up[0, 0]
            .numpy()
            .clip(0, 1)
            .astype(np.float32)
        )

    if kind == "bias_field":

        strength = float(
            params.get(
                "strength",
                params.get("bias_strength", 0.25),
            )
        )

        field = rng.normal(
            0.0,
            1.0,
            image.shape,
        ).astype(np.float32)

        field = gaussian_filter(
            field,
            sigma=max(
                3.0,
                min(image.shape) / 8.0,
            ),
        )

        field -= field.mean()

        field /= field.std() + 1e-6

        bias = np.exp(
            np.clip(
                strength * field,
                -1.0,
                1.0,
            )
        )

        return (
            image * bias
        ).clip(0, 1).astype(np.float32)

    raise ValueError(
        f"Unknown degradation: {kind}"
    )


# ============================================================
# VALIDATION RECIPE LOADING AND INTEGRITY CHECKS
# ============================================================

def load_validation_recipes():

    dev_path = (
        STAGE4B_ROOT
        / "STAGE04B_DEVELOPMENT_PARTICIPANT_INDEX.csv"
    )

    val_path = (
        STAGE4B_ROOT
        / "STAGE04B_BALANCED_VALIDATION_SAMPLE.csv"
    )

    for path in (dev_path, val_path):

        if not path.is_file():
            raise FileNotFoundError(path)

    dev = pd.read_csv(dev_path)
    val = pd.read_csv(val_path)

    required_dev = {
        "participant_id",
        "image_path",
        "mask_path",
    }

    required_val = {
        "participant_id",
        "degradation_type",
        "severity",
        "parameters_json",
    }

    if not required_dev.issubset(dev.columns):

        raise ValueError(
            "Development index missing columns: "
            f"{required_dev - set(dev.columns)}"
        )

    if not required_val.issubset(val.columns):

        raise ValueError(
            "Validation sample missing columns: "
            f"{required_val - set(val.columns)}"
        )

    split_col = next(
        (
            c
            for c in (
                "split",
                "existing_split",
                "data_split",
            )
            if c in dev.columns
        ),
        None,
    )

    if split_col is None:
        raise ValueError(
            "Cannot establish participant split."
        )

    dev["participant_id"] = (
        dev["participant_id"]
        .astype(str)
        .str.strip()
    )

    val["participant_id"] = (
        val["participant_id"]
        .astype(str)
        .str.strip()
    )

    dev[split_col] = (
        dev[split_col]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    if dev["participant_id"].duplicated().any():

        raise RuntimeError(
            "Duplicate participant IDs in development index."
        )

    validation_dev = dev.loc[
        dev[split_col].isin(
            ["validation", "val"]
        ),
        [
            "participant_id",
            "image_path",
            "mask_path",
        ],
    ].copy()

    if validation_dev["participant_id"].duplicated().any():

        raise RuntimeError(
            "Duplicate validation participant IDs."
        )

    merged = val.merge(
        validation_dev,
        on="participant_id",
        how="inner",
        validate="many_to_one",
    )

    if len(merged) != len(val):

        missing = sorted(
            set(val["participant_id"])
            - set(validation_dev["participant_id"])
        )

        raise RuntimeError(
            "Some recipes did not map to validation participants: "
            f"{missing[:10]}"
        )

    merged["degradation_type"] = (
        merged["degradation_type"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    merged["severity"] = (
        merged["severity"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    if len(merged) != EXPECTED_VALIDATION_RECIPES:

        raise RuntimeError(
            f"Expected {EXPECTED_VALIDATION_RECIPES} "
            f"validation recipes, found {len(merged)}."
        )

    # --------------------------------------------------------
    # CORRECTED VALIDATION GROUPING
    #
    # Stage 4B samples 20 recipes per degradation_type x severity.
    # It does NOT sample 20 recipes per degradation_type alone.
    #
    # 3 Gaussian-noise groups
    # 2 Rician-noise groups
    # 2 Gaussian-blur groups
    # 2 Resolution-proxy groups
    # 2 Bias-field groups
    #
    # Total: 11 groups x 20 = 220 recipes.
    # --------------------------------------------------------

    expected_groups = {
        ("gaussian_noise", "low"),
        ("gaussian_noise", "medium"),
        ("gaussian_noise", "high"),

        ("rician_noise", "low"),
        ("rician_noise", "medium"),

        ("gaussian_blur", "low"),
        ("gaussian_blur", "high"),

        ("resolution_proxy", "low"),
        ("resolution_proxy", "high"),

        ("bias_field", "low"),
        ("bias_field", "high"),
    }

    group_counts = (
        merged
        .groupby(
            [
                "degradation_type",
                "severity",
            ],
            dropna=False,
        )
        .size()
        .to_dict()
    )

    observed_groups = set(group_counts)

    if observed_groups != expected_groups:

        missing_groups = sorted(
            expected_groups - observed_groups
        )

        unexpected_groups = sorted(
            observed_groups - expected_groups
        )

        raise RuntimeError(
            "Validation degradation/severity groups "
            "do not match the Stage 4B design. "
            f"Missing groups: {missing_groups}; "
            f"unexpected groups: {unexpected_groups}."
        )

    if len(group_counts) != EXPECTED_GROUPS:

        raise RuntimeError(
            f"Expected {EXPECTED_GROUPS} groups, "
            f"found {len(group_counts)}."
        )

    bad_groups = {
        group: int(group_counts[group])
        for group in expected_groups
        if int(group_counts[group]) != EXPECTED_PER_CONDITION
    }

    if bad_groups:

        raise RuntimeError(
            "Expected exactly 20 recipes in every "
            "degradation/severity group. "
            f"Incorrect counts: {bad_groups}"
        )

    total = sum(
        int(v)
        for v in group_counts.values()
    )

    if total != EXPECTED_VALIDATION_RECIPES:

        raise RuntimeError(
            f"Expected {EXPECTED_VALIDATION_RECIPES} "
            f"recipes across 11 groups; found {total}."
        )

    if "split" in merged.columns:

        if (
            merged["split"]
            .astype(str)
            .str.lower()
            .eq("test")
            .any()
        ):

            raise RuntimeError(
                "Test split marker found in validation recipes."
            )

    print("\nVALIDATION RECIPE INTEGRITY: PASS")

    print(
        f"Total recipes: {len(merged)}"
    )

    print(
        f"Degradation/severity groups: {len(group_counts)}"
    )

    print("\nGroup counts:")

    for group in sorted(group_counts):

        print(
            f"  {group[0]:20s} | "
            f"{group[1]:8s} | "
            f"{group_counts[group]}"
        )

    return merged.reset_index(drop=True)


# ============================================================
# CHECKPOINT LOADING
# ============================================================

def load_model_and_device():

    if not CHECKPOINT.is_file():

        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT}"
        )

    ckpt = torch.load(
        CHECKPOINT,
        map_location="cpu",
        weights_only=False,
    )

    if ckpt.get("epoch") != EXPECTED_CHECKPOINT_EPOCH:

        raise RuntimeError(
            f"Expected checkpoint epoch "
            f"{EXPECTED_CHECKPOINT_EPOCH}, "
            f"got {ckpt.get('epoch')}"
        )

    if ckpt.get("condition_types") != CONDITION_TYPES:

        raise RuntimeError(
            "Checkpoint condition order mismatch."
        )

    model = ConditionedRestoration3D()

    model.load_state_dict(
        ckpt["model_state_dict"],
        strict=True,
    )

    n_params = sum(
        p.numel()
        for p in model.parameters()
    )

    if n_params != EXPECTED_PARAMETERS:

        raise RuntimeError(
            f"Expected {EXPECTED_PARAMETERS} parameters, "
            f"got {n_params}"
        )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    model.to(device)
    model.eval()

    return model, device, ckpt, n_params


# ============================================================
# SLIDING-WINDOW INFERENCE
# ============================================================

def window_starts(length):

    if length <= PATCH_SIZE:
        return [0]

    starts = list(
        range(
            0,
            length - PATCH_SIZE + 1,
            STRIDE,
        )
    )

    last = length - PATCH_SIZE

    if starts[-1] != last:
        starts.append(last)

    return starts


def make_blending_window():

    axis = np.arange(
        PATCH_SIZE,
        dtype=np.float32,
    )

    center = (PATCH_SIZE - 1) / 2.0

    sigma = PATCH_SIZE * BLEND_SIGMA / 2.0

    one = np.exp(
        -0.5 * ((axis - center) / sigma) ** 2
    )

    one /= one.max()

    window = (
        one[:, None, None]
        * one[None, :, None]
        * one[None, None, :]
    )

    return np.maximum(
        window,
        BLEND_MINIMUM,
    ).astype(np.float32)


def sliding_window_restore(
    degraded,
    condition,
    model,
    device,
):

    original_shape = degraded.shape

    padded_shape = tuple(
        max(PATCH_SIZE, int(s))
        for s in original_shape
    )

    pad = tuple(
        (
            0,
            padded_shape[d] - original_shape[d],
        )
        for d in range(3)
    )

    padded = np.pad(
        degraded,
        pad,
        mode="edge",
    ).astype(np.float32)

    starts = [
        window_starts(padded.shape[d])
        for d in range(3)
    ]

    blend = make_blending_window()

    accum = np.zeros(
        padded.shape,
        dtype=np.float32,
    )

    weights = np.zeros(
        padded.shape,
        dtype=np.float32,
    )

    cond = torch.from_numpy(
        condition[None].copy()
    ).float().to(device)

    total = math.prod(
        len(s)
        for s in starts
    )

    done = 0

    with torch.inference_mode():

        for x in starts[0]:

            for y in starts[1]:

                for z in starts[2]:

                    patch = padded[
                        x:x + PATCH_SIZE,
                        y:y + PATCH_SIZE,
                        z:z + PATCH_SIZE,
                    ]

                    tensor = torch.from_numpy(
                        patch[None, None].copy()
                    ).float().to(device)

                    pred = (
                        model(tensor, cond)[0, 0]
                        .cpu()
                        .numpy()
                        .astype(np.float32)
                    )

                    if not np.isfinite(pred).all():

                        raise RuntimeError(
                            "Non-finite patch prediction."
                        )

                    region = (
                        slice(x, x + PATCH_SIZE),
                        slice(y, y + PATCH_SIZE),
                        slice(z, z + PATCH_SIZE),
                    )

                    accum[region] += pred * blend
                    weights[region] += blend

                    done += 1

                    if done % 250 == 0:

                        print(
                            f"    windows {done}/{total}",
                            flush=True,
                        )

    if np.any(weights <= 0):

        raise RuntimeError(
            "Sliding-window reconstruction "
            "has uncovered voxels."
        )

    restored = (
        accum / weights
    )[
        :original_shape[0],
        :original_shape[1],
        :original_shape[2],
    ]

    return (
        np.clip(restored, 0, 1).astype(np.float32),
        total,
    )


# ============================================================
# METRICS
# ============================================================

def basic_metrics(clean, comparison, mask_bool):

    a = clean[mask_bool].astype(np.float64)
    b = comparison[mask_bool].astype(np.float64)

    d = b - a

    mse = float(np.mean(d * d))

    rmse = float(np.sqrt(mse))

    return {
        "mae": float(np.mean(np.abs(d))),
        "rmse": rmse,
        "nrmse": float(
            rmse / max(float(np.std(a)), 1e-8)
        ),
        "psnr_db": (
            None
            if mse <= 0
            else float(10 * np.log10(1.0 / mse))
        ),
    }


def local_ssim_3d(clean, comp, mask_bool):

    x = clean.astype(np.float32)
    y = comp.astype(np.float32)

    ux = uniform_filter(
        x,
        size=SSIM_WINDOW,
        mode="nearest",
    )

    uy = uniform_filter(
        y,
        size=SSIM_WINDOW,
        mode="nearest",
    )

    vx = np.maximum(
        uniform_filter(
            x * x,
            size=SSIM_WINDOW,
            mode="nearest",
        ) - ux * ux,
        0,
    )

    vy = np.maximum(
        uniform_filter(
            y * y,
            size=SSIM_WINDOW,
            mode="nearest",
        ) - uy * uy,
        0,
    )

    cov = (
        uniform_filter(
            x * y,
            size=SSIM_WINDOW,
            mode="nearest",
        ) - ux * uy
    )

    c1 = 0.01 ** 2
    c2 = 0.03 ** 2

    s = (
        (2 * ux * uy + c1)
        * (2 * cov + c2)
    ) / np.maximum(
        (ux * ux + uy * uy + c1)
        * (vx + vy + c2),
        1e-12,
    )

    return float(
        np.mean(s[mask_bool])
    )


def gradient_mae_3d(clean, comp, mask_bool):

    gx = np.gradient(
        clean.astype(np.float32)
    )

    gy = np.gradient(
        comp.astype(np.float32)
    )

    mx = np.sqrt(
        sum(v * v for v in gx)
    )

    my = np.sqrt(
        sum(v * v for v in gy)
    )

    return float(
        np.mean(
            np.abs(
                mx[mask_bool] - my[mask_bool]
            )
        )
    )


def calculate_metrics(
    clean,
    degraded,
    restored,
    mask,
):

    mb = mask > 0

    dm = basic_metrics(
        clean,
        degraded,
        mb,
    )

    rm = basic_metrics(
        clean,
        restored,
        mb,
    )

    ds = local_ssim_3d(
        clean,
        degraded,
        mb,
    )

    rs = local_ssim_3d(
        clean,
        restored,
        mb,
    )

    dg = gradient_mae_3d(
        clean,
        degraded,
        mb,
    )

    rg = gradient_mae_3d(
        clean,
        restored,
        mb,
    )

    return {
        "masked_voxels": int(mb.sum()),

        "degraded_mae": dm["mae"],
        "restored_mae": rm["mae"],

        "degraded_rmse": dm["rmse"],
        "restored_rmse": rm["rmse"],

        "degraded_nrmse": dm["nrmse"],
        "restored_nrmse": rm["nrmse"],

        "degraded_psnr_db": dm["psnr_db"],
        "restored_psnr_db": rm["psnr_db"],

        "degraded_ssim3d": ds,
        "restored_ssim3d": rs,

        "degraded_gradient_mae": dg,
        "restored_gradient_mae": rg,

        "mae_improved": bool(
            rm["mae"] < dm["mae"]
        ),

        "ssim_improved": bool(
            rs > ds
        ),

        "gradient_error_improved": bool(
            rg < dg
        ),
    }


# ============================================================
# NIFTI SAVING AND GEOMETRY VERIFICATION
# ============================================================

def save_nifti_like_source(data, source, path):

    header = source.header.copy()

    header.set_data_dtype(np.float32)

    out = nib.Nifti1Image(
        np.asarray(
            data,
            dtype=np.float32,
        ),
        source.affine,
        header=header,
    )

    qform, qcode = source.get_qform(
        coded=True
    )

    sform, scode = source.get_sform(
        coded=True
    )

    if qform is not None:

        out.set_qform(
            qform,
            int(qcode),
        )

    if sform is not None:

        out.set_sform(
            sform,
            int(scode),
        )

    nib.save(
        out,
        str(path),
    )

    check = nib.load(
        str(path)
    )

    if check.shape != source.shape:

        raise RuntimeError(
            f"Saved NIfTI shape verification failed: {path}"
        )

    if not np.allclose(
        check.affine,
        source.affine,
        atol=1e-5,
        rtol=0,
    ):

        raise RuntimeError(
            f"Saved NIfTI geometry verification failed: {path}"
        )


# ============================================================
# STAGE 4D-D
# ============================================================

def stage4d_d():

    print("=" * 78)
    print(
        "RASC-MRI STAGE 4D-D — "
        "EXPANDED FULL-VOLUME VALIDATION"
    )
    print("=" * 78)

    pilot = load_validation_recipes()

    model, device, ckpt, n_params = (
        load_model_and_device()
    )

    run_root = (
        STAGE4D_OUTPUT_BASE
        / "RUN_EXPANDED_VALIDATION"
    )

    run_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    degraded_dir = run_root / "DEGRADED_NIFTI"
    restored_dir = run_root / "RESTORED_NIFTI"

    degraded_dir.mkdir(exist_ok=True)
    restored_dir.mkdir(exist_ok=True)

    results_path = (
        run_root / "STAGE04D_D_RESULTS.csv"
    )

    failures_path = (
        run_root / "STAGE04D_D_FAILURES.csv"
    )

    summary_path = (
        run_root / "STAGE04D_D_SUMMARY.json"
    )

    # Stable recipe identity for resumability.
    pilot["recipe_key"] = pilot.apply(
        lambda r: hashlib.sha256(
            (
                f"{r['participant_id']}|"
                f"{r['degradation_type']}|"
                f"{r['severity']}|"
                f"{r['parameters_json']}"
            ).encode()
        ).hexdigest()[:20],
        axis=1,
    )

    completed = {}

    if results_path.exists():

        old = pd.read_csv(
            results_path
        )

        if {
            "recipe_key",
            "status",
        }.issubset(old.columns):

            completed = {
                str(r["recipe_key"]): r.to_dict()
                for _, r in old.iterrows()
                if str(r["status"]) == "PASS"
            }

    # Ignore old failed records when determining PASS completion.
    rows = list(
        completed.values()
    )

    failures = []

    print(
        f"Recipes: {len(pilot)} | "
        f"already completed PASS: {len(completed)}"
    )

    print(
        f"Device: {device}; "
        f"checkpoint epoch: {ckpt['epoch']}; "
        f"parameters: {n_params}"
    )

    for i, row in pilot.iterrows():

        key = row["recipe_key"]

        if key in completed:
            continue

        pid = str(
            row["participant_id"]
        )

        kind = str(
            row["degradation_type"]
        ).lower()

        severity = str(
            row["severity"]
        )

        print(
            f"\n[{i + 1}/{len(pilot)}] "
            f"{pid} | {kind} | {severity}",
            flush=True,
        )

        try:

            image_path = Path(
                str(row["image_path"])
            )

            mask_path = Path(
                str(row["mask_path"])
            )

            if (
                not image_path.is_file()
                or not mask_path.is_file()
            ):

                raise FileNotFoundError(
                    f"Image or mask missing: "
                    f"{image_path} ; {mask_path}"
                )

            image_nii = nib.load(
                str(image_path)
            )

            mask_nii = nib.load(
                str(mask_path)
            )

            if (
                len(image_nii.shape) != 3
                or len(mask_nii.shape) != 3
            ):

                raise ValueError(
                    "Image and mask must both be 3D."
                )

            if image_nii.shape != mask_nii.shape:

                raise ValueError(
                    "Image/mask shape mismatch."
                )

            if not np.allclose(
                image_nii.affine,
                mask_nii.affine,
                atol=1e-4,
                rtol=0,
            ):

                raise ValueError(
                    "Image/mask affine mismatch."
                )

            image = image_nii.get_fdata(
                dtype=np.float32
            )

            mask_data = mask_nii.get_fdata(
                dtype=np.float32
            )

            clean, mask = normalize_volume(
                image,
                mask_data,
            )

            params = json.loads(
                str(row["parameters_json"])
            )

            if not isinstance(params, dict):

                raise ValueError(
                    "parameters_json must decode to an object."
                )

            seed = stable_seed(
                "stage04d_d_full_volume",
                pid,
                kind,
                severity,
                BASE_SEED,
            )

            degraded = apply_degradation(
                clean,
                kind,
                params,
                np.random.default_rng(seed),
            )

            condition = make_condition(
                kind,
                severity,
            )

            restored, n_windows = (
                sliding_window_restore(
                    degraded,
                    condition,
                    model,
                    device,
                )
            )

            if (
                restored.shape != clean.shape
                or not np.isfinite(restored).all()
            ):

                raise RuntimeError(
                    "Restored volume shape/finiteness check failed."
                )

            metrics = calculate_metrics(
                clean,
                degraded,
                restored,
                mask,
            )

            safe_id = "".join(
                c
                if c.isalnum() or c in "-_"
                else "_"
                for c in pid
            )

            # Include severity and recipe key to prevent filename collisions.
            safe_severity = "".join(
                c
                if c.isalnum() or c in "-_"
                else "_"
                for c in severity
            )

            dpath = (
                degraded_dir
                / f"{safe_id}_{kind}_{safe_severity}_{key}_degraded.nii.gz"
            )

            rpath = (
                restored_dir
                / f"{safe_id}_{kind}_{safe_severity}_{key}_restored.nii.gz"
            )

            save_nifti_like_source(
                degraded,
                image_nii,
                dpath,
            )

            save_nifti_like_source(
                restored,
                image_nii,
                rpath,
            )

            result = {
                "recipe_key": key,
                "participant_id": pid,
                "degradation_type": kind,
                "severity": severity,

                "parameters_json": json.dumps(
                    params,
                    sort_keys=True,
                ),

                "degradation_seed": int(seed),

                "image_shape": json.dumps(
                    list(clean.shape)
                ),

                "sliding_window_count": int(
                    n_windows
                ),

                "blend_method": (
                    "GAUSSIAN_WEIGHTED_OVERLAP"
                ),

                "degraded_nifti": str(dpath),
                "restored_nifti": str(rpath),

                "nifti_geometry_verified": True,
                "test_split_accessed": False,
                "status": "PASS",

                **metrics,
            }

            if kind == "resolution_proxy":

                original_factor = float(
                    params.get(
                        "factor",
                        params.get(
                            "downsample_factor",
                            0.5,
                        ),
                    )
                )

                result[
                    "resolution_recipe_factor"
                ] = original_factor

                result[
                    "resolution_effective_stage4c_factor"
                ] = min(
                    max(original_factor, 0.2),
                    0.95,
                )

            rows.append(result)

            pd.DataFrame(
                rows
            ).to_csv(
                results_path,
                index=False,
            )

            print(
                f"PASS | windows={n_windows} | "
                f"MAE {metrics['degraded_mae']:.6f} -> "
                f"{metrics['restored_mae']:.6f} | "
                f"SSIM {metrics['degraded_ssim3d']:.5f} -> "
                f"{metrics['restored_ssim3d']:.5f}",
                flush=True,
            )

        except Exception as exc:

            failure = {
                "recipe_key": key,
                "participant_id": pid,
                "degradation_type": kind,
                "severity": severity,
                "status": "FAIL",
                "error": str(exc),
                "traceback": traceback.format_exc(),
            }

            failures.append(failure)

            pd.DataFrame(
                failures
            ).to_csv(
                failures_path,
                index=False,
            )

            print(
                f"FAIL: {exc}",
                flush=True,
            )

    result_df = pd.DataFrame(
        rows
    )

    if not result_df.empty:

        result_df.to_csv(
            results_path,
            index=False,
        )

    if failures:

        pd.DataFrame(
            failures
        ).to_csv(
            failures_path,
            index=False,
        )

    elif not failures_path.exists():

        pd.DataFrame(
            columns=[
                "recipe_key",
                "participant_id",
                "degradation_type",
                "severity",
                "status",
                "error",
                "traceback",
            ]
        ).to_csv(
            failures_path,
            index=False,
        )

    pass_count = (
        int(
            (result_df["status"] == "PASS").sum()
        )
        if not result_df.empty
        else 0
    )

    summary = {
        "stage": (
            "STAGE04D_D_EXPANDED_FULL_VOLUME_VALIDATION"
        ),

        "run_timestamp": now_stamp(),

        "recipes_expected": int(
            len(pilot)
        ),

        "recipes_passed": pass_count,

        "failures_this_run": len(failures),

        "unique_validation_participants": int(
            pilot["participant_id"].nunique()
        ),

        "condition_counts": (
            pilot["degradation_type"]
            .value_counts()
            .to_dict()
        ),

        "degradation_severity_group_counts": {
            f"{k[0]}__{k[1]}": int(v)
            for k, v in (
                pilot.groupby(
                    [
                        "degradation_type",
                        "severity",
                    ]
                ).size().to_dict().items()
            )
        },

        "checkpoint": str(CHECKPOINT),

        "checkpoint_epoch": int(
            ckpt["epoch"]
        ),

        "parameter_count": int(
            n_params
        ),

        "device": str(device),

        "test_split_accessed": False,

        "test_split_access_allowed": False,

        "resumable": True,

        "results_csv": str(
            results_path
        ),

        "failures_csv": str(
            failures_path
        ),

        "completed": (
            pass_count == len(pilot)
            and len(failures) == 0
        ),

        "method_note": (
            "Full-volume deterministic corruptions; "
            "not byte-identical to Stage 4D-B patch corruptions. "
            "The original Stage 4C resolution factor clamp is "
            "preserved, so recipe factors 2 and 3 both become "
            "effective factor 0.95."
        ),
    }

    write_json(
        summary_path,
        summary,
    )

    print(
        "\nSTAGE 4D-D SUMMARY"
    )

    print(
        json.dumps(
            summary,
            indent=2,
        )
    )

    if not summary["completed"]:

        raise RuntimeError(
            "Stage 4D-D incomplete. "
            "Fix failures and rerun; PASS recipes will be skipped."
        )

    print(
        "\nSTAGE 4D-D COMPLETED."
    )


# ============================================================
# STAGE 4E: ANATOMICAL-PRESERVATION PROXY AUDIT
# ============================================================

def stage4e():

    """
    Image/mask-based preservation proxy audit.

    These measures do not establish tissue-level anatomical
    preservation. No tissue segmentation or landmark reference
    is available in the current project inputs.
    """

    source_csv = (
        STAGE4D_OUTPUT_BASE
        / "RUN_EXPANDED_VALIDATION"
        / "STAGE04D_D_RESULTS.csv"
    )

    if not source_csv.is_file():

        raise FileNotFoundError(
            f"Run Stage 4D-D first: {source_csv}"
        )

    df = pd.read_csv(
        source_csv
    )

    if (
        len(df) != EXPECTED_VALIDATION_RECIPES
        or not (df["status"] == "PASS").all()
    ):

        raise RuntimeError(
            "Stage 4D-D must contain 220 PASS rows "
            "before Stage 4E."
        )

    out = (
        STAGE4E_OUTPUT_BASE
        / f"RUN_{now_stamp()}"
    )

    out.mkdir(
        parents=True,
        exist_ok=False,
    )

    rows = []
    failures = []

    # Load development index once, not once per recipe.
    dev = pd.read_csv(
        STAGE4B_ROOT
        / "STAGE04B_DEVELOPMENT_PARTICIPANT_INDEX.csv"
    )

    split_col = next(
        (
            c
            for c in (
                "split",
                "existing_split",
                "data_split",
            )
            if c in dev.columns
        ),
        None,
    )

    if split_col is None:

        raise RuntimeError(
            "Cannot identify split column for Stage 4E."
        )

    dev["participant_id"] = (
        dev["participant_id"]
        .astype(str)
        .str.strip()
    )

    dev[split_col] = (
        dev[split_col]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    validation_dev = dev[
        dev[split_col].isin(
            ["validation", "val"]
        )
    ].copy()

    if validation_dev["participant_id"].duplicated().any():

        raise RuntimeError(
            "Duplicate validation participant IDs in development index."
        )

    mask_lookup = validation_dev.set_index(
        "participant_id"
    )["mask_path"].to_dict()

    for i, r in df.iterrows():

        try:

            pid = str(
                r["participant_id"]
            ).strip()

            if pid not in mask_lookup:

                raise RuntimeError(
                    "Could not recover validation mask path."
                )

            source = nib.load(
                str(r["degraded_nifti"])
            )

            restored_nii = nib.load(
                str(r["restored_nifti"])
            )

            mask_path = Path(
                str(mask_lookup[pid])
            )

            mask_nii = nib.load(
                str(mask_path)
            )

            if (
                source.shape != restored_nii.shape
                or source.shape != mask_nii.shape
            ):

                raise RuntimeError(
                    "NIfTI shape mismatch."
                )

            if not np.allclose(
                source.affine,
                restored_nii.affine,
                atol=1e-5,
                rtol=0,
            ):

                raise RuntimeError(
                    "Degraded/restored affine mismatch."
                )

            if not np.allclose(
                source.affine,
                mask_nii.affine,
                atol=1e-4,
                rtol=0,
            ):

                raise RuntimeError(
                    "Image/mask affine mismatch."
                )

            degraded = source.get_fdata(
                dtype=np.float32
            )

            restored = restored_nii.get_fdata(
                dtype=np.float32
            )

            mask = (
                mask_nii.get_fdata(
                    dtype=np.float32
                ) > 0
            )

            if not mask.any():

                raise RuntimeError(
                    "Empty brain mask."
                )

            if not np.isfinite(restored).all():

                raise RuntimeError(
                    "Non-finite restored data."
                )

            inside = mask
            outside = ~mask

            outside_abs_mean = (
                float(
                    np.mean(
                        np.abs(restored[outside])
                    )
                )
                if outside.any()
                else 0.0
            )

            inside_mean = float(
                np.mean(restored[inside])
            )

            inside_std = float(
                np.std(restored[inside])
            )

            smooth_mask = uniform_filter(
                mask.astype(np.float32),
                size=3,
                mode="constant",
            )

            boundary = (
                (smooth_mask > 0)
                & (smooth_mask < 1)
            )

            boundary_count = int(
                boundary.sum()
            )

            boundary_mae = (
                float(
                    np.mean(
                        np.abs(
                            restored[boundary]
                            - degraded[boundary]
                        )
                    )
                )
                if boundary_count
                else None
            )

            gd = np.gradient(
                degraded
            )

            gr = np.gradient(
                restored
            )

            md = np.sqrt(
                sum(v * v for v in gd)
            )

            mr = np.sqrt(
                sum(v * v for v in gr)
            )

            grad_delta = float(
                np.mean(
                    np.abs(
                        mr[inside] - md[inside]
                    )
                )
            )

            rows.append({
                "participant_id": pid,

                "degradation_type": r["degradation_type"],

                "severity": r["severity"],

                "mask_voxels": int(
                    inside.sum()
                ),

                "outside_mask_voxels": int(
                    outside.sum()
                ),

                "outside_mask_mean_absolute_intensity": (
                    outside_abs_mean
                ),

                "inside_mask_mean_intensity": (
                    inside_mean
                ),

                "inside_mask_intensity_sd": (
                    inside_std
                ),

                "boundary_voxels": (
                    boundary_count
                ),

                "boundary_mean_abs_change_restored_vs_degraded": (
                    boundary_mae
                ),

                "inside_mask_gradient_magnitude_change": (
                    grad_delta
                ),

                "geometry_verified": True,

                "status": "PASS",

                "interpretation_limit": (
                    "Proxy audit only; not tissue-level "
                    "anatomical preservation evidence."
                ),
            })

        except Exception as exc:

            failures.append({
                "participant_id": r.get(
                    "participant_id"
                ),

                "degradation_type": r.get(
                    "degradation_type"
                ),

                "status": "FAIL",

                "error": str(exc),

                "traceback": traceback.format_exc(),
            })

        if (i + 1) % 20 == 0:

            print(
                f"Stage 4E audited {i + 1}/{len(df)}"
            )

    rows_path = (
        out
        / "STAGE04E_ANATOMICAL_PRESERVATION_PROXY_RESULTS.csv"
    )

    fail_path = (
        out
        / "STAGE04E_FAILURES.csv"
    )

    pd.DataFrame(
        rows
    ).to_csv(
        rows_path,
        index=False,
    )

    pd.DataFrame(
        failures
    ).to_csv(
        fail_path,
        index=False,
    )

    summary = {
        "stage": (
            "STAGE04E_ANATOMICAL_PRESERVATION_PROXY_AUDIT"
        ),

        "recipes_expected": int(
            len(df)
        ),

        "passed": len(rows),

        "failed": len(failures),

        "test_split_accessed": False,

        "tissue_level_anatomical_preservation_claim_supported": False,

        "reason": (
            "A brain mask and image-derived proxies do not "
            "establish preservation of cerebral tissue classes, "
            "cortical boundaries, subcortical structures, "
            "or landmarks. Independent segmentation/landmark "
            "references and a prespecified evaluation protocol "
            "are required for that claim."
        ),

        "results_csv": str(
            rows_path
        ),

        "failures_csv": str(
            fail_path
        ),

        "completed": (
            len(rows) == len(df)
            and not failures
        ),
    }

    write_json(
        out / "STAGE04E_SUMMARY.json",
        summary,
    )

    print(
        json.dumps(
            summary,
            indent=2,
        )
    )

    if failures:

        raise RuntimeError(
            "Stage 4E had failures; inspect its report."
        )


# ============================================================
# RESEARCH STAGE REGISTER / FAIL-CLOSED GATES
# ============================================================

GATED_STAGES = {
    "5a": (
        "Specify and freeze the quality-aware adaptive "
        "restoration architecture and quality targets."
    ),

    "5b": (
        "Implement and train the proposed model using "
        "development data only; validation-selected checkpoint."
    ),

    "6a": (
        "Specify uncertainty estimator and training/inference protocol."
    ),

    "6b": (
        "Calibrate uncertainty on validation data; report "
        "calibration and subgroup/site behavior."
    ),

    "7a": (
        "Define restoration risk endpoint and validation-derived "
        "risk bound before implementing constraints."
    ),

    "7b": (
        "Implement selective restoration/abstention with "
        "validation-calibrated thresholds and coverage-risk curves."
    ),

    "8a": (
        "Freeze degradation-appropriate conventional comparators "
        "and validation tuning protocol."
    ),

    "8b": (
        "Run fair baseline/proposed-model comparisons "
        "on identical validation recipes."
    ),

    "8c": (
        "Run prespecified ablations of quality conditioning, "
        "adaptive strength, uncertainty, and risk control."
    ),

    "9a": (
        "Implement participant-level confidence intervals "
        "and paired statistical tests, with multiplicity handling."
    ),

    "9b": (
        "Implement site-stratified/cross-site validation analyses "
        "and prespecified generalization metrics."
    ),

    "10": (
        "Only after all design/training/calibration choices "
        "are locked: run the untouched 164-participant test set once."
    ),
}


def show_status():

    print(
        "RASC-MRI COMPLETE RESEARCH PIPELINE — STAGE STATUS"
    )

    print(
        "Stage 4D-D results:",
        STAGE4D_OUTPUT_BASE
        / "RUN_EXPANDED_VALIDATION"
        / "STAGE04D_D_RESULTS.csv",
    )

    print(
        "Stage 4E output base:",
        STAGE4E_OUTPUT_BASE,
    )

    print(
        "\nGated stages (not silently fabricated):"
    )

    for key, desc in GATED_STAGES.items():

        print(
            f"  {key.upper()}: {desc}"
        )

    print(
        "\nHeld-out test access is disabled in this script."
    )


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--stage",
        required=True,
        choices=[
            "4d-d",
            "4e",
            "status",
        ] + list(GATED_STAGES.keys()),

        help=(
            "Select one auditable stage. "
            "Gated stages stop until their design is specified."
        ),
    )

    args = parser.parse_args()

    if args.stage == "4d-d":

        stage4d_d()

    elif args.stage == "4e":

        stage4e()

    elif args.stage == "status":

        show_status()

    else:

        raise RuntimeError(
            f"Stage {args.stage.upper()} is intentionally gated. "
            f"Required design: {GATED_STAGES[args.stage]}\n"
            "No model, threshold, anatomical ground truth, "
            "or test result has been invented."
        )


if __name__ == "__main__":

    main()