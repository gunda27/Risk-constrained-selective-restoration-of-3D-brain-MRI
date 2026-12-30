#!/usr/bin/env python
"""
RASC-MRI Stage 07 — Frozen Independent-Cohort Confirmation

This updated version automatically creates the Stage 07 manifest template
when it is missing. It then stops safely until the user populates the template.

Do not use ABIDE-I participants for independent confirmation.
Do not access the held-out test split.
Do not add MRI data, participant manifests, predictions or checkpoints to Git.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path

import nibabel as nib
import numpy as np
import rasc_mri_degradation_ops_v2 as degradation_ops
import pandas as pd
from scipy.ndimage import gaussian_filter
from scipy.stats import spearmanr

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT = Path(r"G:\RASC_MRI_TMI")

INPUT_ROOT = (
    PROJECT / "24_STAGE07_INDEPENDENT_CONFIRMATION"
)

MANIFEST = (
    INPUT_ROOT / "INDEPENDENT_COHORT_MANIFEST.csv"
)

OUTPUT_ROOT = INPUT_ROOT / "RUNS"

STAGE6A_RUN = (
    PROJECT
    / "19_STAGE06A_UNCERTAINTY_ENSEMBLE"
    / "RUN_20261230_094709"
)

BASELINE_CKPT = (
    PROJECT
    / "12_STAGE04C_CONDITIONED_BASELINE"
    / "RUN_RESUME_EPOCH15_TO_100"
    / "BEST_VALIDATION_MODEL_EPOCH100.pt"
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

PATCH_SIZE = 32
CONTEXT_SIZE = 40

MEMBER_IDS = (1, 2, 3)

EXPECTED_BASELINE_EPOCH = 96
EXPECTED_BASELINE_PARAMETERS = 60009

BASE_SEED = 20270107
N_BOOTSTRAP = 5000

DEGRADATION_TYPES = [
    "gaussian_noise",
    "rician_noise",
    "gaussian_blur",
    "resolution_proxy",
    "bias_field",
]


# ============================================================
# 2. MANIFEST SCHEMA
# ============================================================

REQUIRED_COLUMNS = [
    "participant_id",
    "site_id",
    "cohort_id",
    "acquisition_dataset",
    "image_path",
    "mask_path",
    "independent_of_training",
    "independent_of_model_selection",
    "independent_of_calibration",
    "independent_of_stage06c_stage06d_analysis",
]

INDEPENDENCE_COLUMNS = [
    "independent_of_training",
    "independent_of_model_selection",
    "independent_of_calibration",
    "independent_of_stage06c_stage06d_analysis",
]


def create_manifest_template():

    INPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True
    )

    if MANIFEST.exists():
        print(
            "\nExisting manifest detected. "
            "It will NOT be overwritten."
        )
        return

    template = pd.DataFrame(
        columns=REQUIRED_COLUMNS
    )

    template.to_csv(
        MANIFEST,
        index=False,
        encoding="utf-8"
    )

    print("\n" + "=" * 78)
    print("STAGE 07 MANIFEST TEMPLATE CREATED")
    print("=" * 78)

    print(f"\nLocation:\n{MANIFEST}")

    print(
        "\nPopulate this CSV with verified external-cohort "
        "participant records."
    )

    print(
        "\nAll four independence fields must contain YES."
    )

    print(
        "\nRequired fields:"
    )

    for column in REQUIRED_COLUMNS:
        print(f"  - {column}")

    print(
        "\nThe script has stopped safely. "
        "No model was loaded and no MRI was evaluated."
    )


def parse_yes(value):

    return str(value).strip().lower() in {
        "yes",
        "true",
        "1",
        "y",
    }


def load_manifest():

    create_manifest_template()

    if not MANIFEST.exists():
        raise FileNotFoundError(
            f"Could not create manifest: {MANIFEST}"
        )

    df = pd.read_csv(
        MANIFEST,
        dtype=str
    ).fillna("")

    missing = sorted(
        set(REQUIRED_COLUMNS) - set(df.columns)
    )

    if missing:
        raise ValueError(
            f"Manifest missing columns: {missing}"
        )

    if df.empty:

        raise SystemExit(
            "\nSTAGE 07 NOT STARTED.\n"
            "The manifest template exists but contains no participants.\n"
            f"Populate this file first:\n{MANIFEST}"
        )

    for column in REQUIRED_COLUMNS:

        df[column] = (
            df[column]
            .astype(str)
            .str.strip()
        )

    if df["participant_id"].eq("").any():

        raise ValueError(
            "Blank participant IDs detected."
        )

    if df["participant_id"].duplicated().any():

        duplicates = (
            df.loc[
                df["participant_id"].duplicated(),
                "participant_id"
            ]
            .tolist()
        )

        raise ValueError(
            f"Duplicate participant IDs: {duplicates[:10]}"
        )

    if df["cohort_id"].nunique() != 1:

        raise ValueError(
            "Use one independent cohort per Stage 07 run."
        )

    if df["acquisition_dataset"].nunique() != 1:

        raise ValueError(
            "Use one acquisition dataset per Stage 07 run."
        )

    cohort = df["cohort_id"].iloc[0].lower()

    dataset = (
        df["acquisition_dataset"]
        .iloc[0]
        .lower()
    )

    if "abide" in cohort or "abide" in dataset:

        raise RuntimeError(
            "ABIDE-I is not accepted as an independent "
            "confirmation cohort."
        )

    for column in INDEPENDENCE_COLUMNS:

        invalid = ~df[column].map(parse_yes)

        if invalid.any():

            raise RuntimeError(
                f"{invalid.sum()} participants do not have "
                f"verified YES declarations in {column}."
            )

    for column in ("image_path", "mask_path"):

        missing_paths = [
            value
            for value in df[column]
            if not Path(value).is_file()
        ]

        if missing_paths:

            raise FileNotFoundError(
                f"{len(missing_paths)} missing files in "
                f"{column}. First missing path: "
                f"{missing_paths[0]}"
            )

    return df


# ============================================================
# 3. REPRODUCIBILITY
# ============================================================

def stamp():

    return datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )


def stable_seed(*parts):

    raw = "|".join(
        map(str, parts)
    ).encode("utf-8")

    return int(
        hashlib.sha256(raw).hexdigest()[:8],
        16
    )


# ============================================================
# 4. FROZEN MODEL ARCHITECTURES
# ============================================================

class ResidualBlock3D(nn.Module):

    def __init__(self, channels=16):

        super().__init__()

        self.conv1 = nn.Conv3d(
            channels,
            channels,
            3,
            padding=1
        )

        self.conv2 = nn.Conv3d(
            channels,
            channels,
            3,
            padding=1
        )

        self.activation = nn.ReLU(
            inplace=True
        )

    def forward(self, x):

        residual = self.activation(
            self.conv1(x)
        )

        residual = self.conv2(residual)

        return self.activation(
            x + residual
        )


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
            9,
            16,
            3,
            padding=1
        )

        self.blocks = nn.Sequential(
            *[
                ResidualBlock3D(16)
                for _ in range(4)
            ]
        )

        self.output_conv = nn.Conv3d(
            16,
            1,
            3,
            padding=1
        )

    def forward(self, image, condition):

        embedding = self.condition_encoder(
            condition
        )

        condition_map = embedding[
            :, :, None, None, None
        ].expand(
            -1,
            -1,
            image.shape[2],
            image.shape[3],
            image.shape[4]
        )

        x = self.input_conv(
            torch.cat(
                [image, condition_map],
                dim=1
            )
        )

        x = self.blocks(x)

        return torch.clamp(
            image + self.output_conv(x),
            0.0,
            1.0
        )


class QualityAwareStrengthGate3D(nn.Module):

    def __init__(self):

        super().__init__()

        self.feature_extractor = nn.Sequential(
            nn.Conv3d(1, 8, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv3d(8, 8, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool3d(1),
        )

        self.regressor = nn.Sequential(
            nn.Linear(14, 16),
            nn.ReLU(inplace=True),
            nn.Linear(16, 8),
            nn.ReLU(inplace=True),
            nn.Linear(8, 1),
            nn.Sigmoid(),
        )

    def forward(self, degraded, condition):

        features = self.feature_extractor(
            degraded
        ).flatten(1)

        return self.regressor(
            torch.cat(
                [features, condition],
                dim=1
            )
        )


# ============================================================
# 5. LOAD FROZEN CHECKPOINTS
# ============================================================

def load_models():

    required_files = [
        BASELINE_CKPT
    ] + [
        STAGE6A_RUN
        / f"ENSEMBLE_MEMBER_{member}_BEST.pt"
        for member in MEMBER_IDS
    ]

    for path in required_files:

        if not path.is_file():

            raise FileNotFoundError(
                f"Required frozen checkpoint missing:\n{path}"
            )

    baseline_data = torch.load(
        BASELINE_CKPT,
        map_location=DEVICE,
        weights_only=False
    )

    if int(
        baseline_data.get("epoch", -1)
    ) != EXPECTED_BASELINE_EPOCH:

        raise ValueError(
            "Baseline checkpoint epoch mismatch."
        )

    if baseline_data.get(
        "condition_types"
    ) != DEGRADATION_TYPES:

        raise ValueError(
            "Baseline degradation condition order mismatch."
        )

    if int(
        baseline_data.get("patch_size", -1)
    ) != PATCH_SIZE:

        raise ValueError(
            "Baseline patch-size metadata mismatch."
        )

    baseline = ConditionedRestoration3D().to(
        DEVICE
    )

    baseline.load_state_dict(
        baseline_data["model_state_dict"],
        strict=True
    )

    parameter_count = sum(
        parameter.numel()
        for parameter in baseline.parameters()
    )

    if parameter_count != EXPECTED_BASELINE_PARAMETERS:

        raise ValueError(
            f"Baseline parameter count mismatch: "
            f"{parameter_count}"
        )

    baseline.eval()

    for parameter in baseline.parameters():
        parameter.requires_grad_(False)

    gates = []

    for member in MEMBER_IDS:

        checkpoint_path = (
            STAGE6A_RUN
            / f"ENSEMBLE_MEMBER_{member}_BEST.pt"
        )

        checkpoint = torch.load(
            checkpoint_path,
            map_location=DEVICE,
            weights_only=False
        )

        if int(
            checkpoint.get("member", -1)
        ) != member:

            raise ValueError(
                f"Ensemble member ID mismatch: {member}"
            )

        if int(
            checkpoint.get("baseline_epoch", -1)
        ) != EXPECTED_BASELINE_EPOCH:

            raise ValueError(
                f"Baseline epoch mismatch in member {member}"
            )

        if checkpoint.get(
            "condition_types"
        ) != DEGRADATION_TYPES:

            raise ValueError(
                f"Condition order mismatch in member {member}"
            )

        gate = QualityAwareStrengthGate3D().to(
            DEVICE
        )

        gate.load_state_dict(
            checkpoint["gate_state_dict"],
            strict=True
        )

        gate.eval()

        for parameter in gate.parameters():
            parameter.requires_grad_(False)

        gates.append(gate)

    return baseline, gates


# ============================================================
# 6. IMAGE NORMALIZATION AND PATCH EXTRACTION
# ============================================================

def normalize_volume(volume, mask):

    volume = np.asarray(
        volume,
        dtype=np.float32
    )

    mask = np.asarray(mask) > 0.5

    if volume.ndim != 3:
        raise ValueError(
            "MRI must be a 3-D volume."
        )

    if mask.shape != volume.shape:
        raise ValueError(
            "MRI and mask shapes do not match."
        )

    values = volume[mask]

    if values.size < 1000:

        raise ValueError(
            "Brain mask contains fewer than 1000 voxels."
        )

    if not np.isfinite(values).all():

        raise ValueError(
            "Non-finite masked MRI intensities detected."
        )

    low, high = np.percentile(
        values,
        [0.5, 99.5]
    )

    if high <= low:

        raise ValueError(
            "Invalid MRI intensity normalization range."
        )

    normalized = np.clip(
        (volume - low) / (high - low),
        0.0,
        1.0
    )

    normalized[~np.isfinite(normalized)] = 0.0

    return (
        normalized.astype(np.float32),
        mask.astype(np.float32)
    )


def get_patch(image, mask, participant_id):

    valid = np.argwhere(
        mask > 0
    )

    if len(valid) == 0:

        raise ValueError(
            f"Empty brain mask: {participant_id}"
        )

    index = stable_seed(
        "external-center",
        participant_id,
        image.shape
    ) % len(valid)

    center = valid[index]

    half = CONTEXT_SIZE // 2

    starts = [
        int(center[d]) - half
        for d in range(3)
    ]

    ends = [
        starts[d] + CONTEXT_SIZE
        for d in range(3)
    ]

    pads = [
        (
            max(0, -starts[d]),
            max(0, ends[d] - image.shape[d])
        )
        for d in range(3)
    ]

    padded_image = np.pad(
        image,
        pads,
        mode="constant"
    )

    padded_mask = np.pad(
        mask,
        pads,
        mode="constant"
    )

    starts = [
        starts[d] + pads[d][0]
        for d in range(3)
    ]

    context_slice = tuple(
        slice(
            starts[d],
            starts[d] + CONTEXT_SIZE
        )
        for d in range(3)
    )

    context = padded_image[
        context_slice
    ]

    context_mask = padded_mask[
        context_slice
    ]

    offset = (
        CONTEXT_SIZE - PATCH_SIZE
    ) // 2

    patch_slice = tuple(
        slice(
            offset,
            offset + PATCH_SIZE
        )
        for _ in range(3)
    )

    return (
        context,
        context_mask,
        context[patch_slice].copy(),
        context_mask[patch_slice].copy()
    )


# ============================================================
# 7. FIXED DEGRADATION RECIPES
# ============================================================

RECIPES = [
    ("gaussian_noise", "low", {"sigma": 0.03}),
    ("gaussian_noise", "medium", {"sigma": 0.06}),
    ("gaussian_noise", "high", {"sigma": 0.10}),

    ("rician_noise", "low", {"sigma": 0.03}),
    ("rician_noise", "medium", {"sigma": 0.06}),

    ("gaussian_blur", "low", {"sigma": 0.6}),
    ("gaussian_blur", "high", {"sigma": 1.0}),

    ("resolution_proxy", "low", {"factor": 2}),
    ("resolution_proxy", "high", {"factor": 3}),

    ("bias_field", "low", {"strength": 0.15}),
    ("bias_field", "high", {"strength": 0.30}),
]


def make_condition(kind, severity):

    condition = np.zeros(
        6,
        dtype=np.float32
    )

    condition[
        DEGRADATION_TYPES.index(kind)
    ] = 1.0

    condition[5] = {
        "low": 0.25,
        "medium": 0.50,
        "high": 0.75,
    }[severity]

    return condition


def apply_degradation(image, kind, params, rng):

    if kind == "gaussian_noise":

        sigma = float(params["sigma"])

        return np.clip(
            image + rng.normal(
                0,
                sigma,
                image.shape
            ),
            0,
            1
        ).astype(np.float32)

    if kind == "rician_noise":

        sigma = float(params["sigma"])

        n1 = rng.normal(
            0,
            sigma,
            image.shape
        )

        n2 = rng.normal(
            0,
            sigma,
            image.shape
        )

        return np.sqrt(
            (image + n1) ** 2 + n2 ** 2
        ).clip(
            0,
            1
        ).astype(np.float32)

    if kind == "gaussian_blur":

        return gaussian_filter(
            image,
            sigma=float(params["sigma"])
        ).clip(
            0,
            1
        ).astype(np.float32)

    if kind == "resolution_proxy":

        # Preserve the existing Stage 4C clamp behaviour.
        factor = min(
            max(float(params["factor"]), 0.2),
            0.95
        )

        tensor = torch.from_numpy(
            image[None, None]
        ).float()

        small_size = [
            max(
                4,
                int(round(size * factor))
            )
            for size in image.shape
        ]

        small = F.interpolate(
            tensor,
            size=small_size,
            mode="trilinear",
            align_corners=False
        )

        restored = F.interpolate(
            small,
            size=image.shape,
            mode="trilinear",
            align_corners=False
        )

        return restored[0, 0].numpy().clip(
            0,
            1
        ).astype(np.float32)

    if kind == "bias_field":

        strength = float(
            params["strength"]
        )

        field = rng.normal(
            0,
            1,
            image.shape
        ).astype(np.float32)

        smooth = gaussian_filter(
            field,
            sigma=max(
                3.0,
                min(image.shape) / 8.0
            )
        )

        smooth -= smooth.mean()

        smooth /= smooth.std() + 1e-6

        bias = np.exp(
            np.clip(
                strength * smooth,
                -1.0,
                1.0
            )
        )

        return (
            image * bias
        ).clip(
            0,
            1
        ).astype(np.float32)

    raise ValueError(
        f"Unsupported degradation type: {kind}"
    )


# ============================================================
# 8. METRICS AND PARTICIPANT BOOTSTRAP
# ============================================================

def masked_mae(prediction, target, mask):

    numerator = (
        torch.abs(
            prediction - target
        ) * mask
    ).sum()

    denominator = mask.sum().clamp_min(
        1.0
    )

    return float(
        (numerator / denominator).item()
    )


def bootstrap_spearman(x, y, seed):

    x = np.asarray(
        x,
        dtype=float
    )

    y = np.asarray(
        y,
        dtype=float
    )

    valid = (
        np.isfinite(x)
        & np.isfinite(y)
    )

    x = x[valid]
    y = y[valid]

    n = len(x)

    if n < 4:

        return {
            "n": int(n),
            "rho": None,
            "p_value": None,
            "ci95_low": None,
            "ci95_high": None,
        }

    if (
        len(np.unique(x)) < 2
        or len(np.unique(y)) < 2
    ):

        return {
            "n": int(n),
            "rho": None,
            "p_value": None,
            "ci95_low": None,
            "ci95_high": None,
        }

    result = spearmanr(
        x,
        y
    )

    rho = float(result.statistic)
    p_value = float(result.pvalue)

    rng = np.random.default_rng(
        seed
    )

    bootstrap_values = []

    for _ in range(N_BOOTSTRAP):

        indices = rng.integers(
            0,
            n,
            n
        )

        xb = x[indices]
        yb = y[indices]

        if (
            len(np.unique(xb)) < 2
            or len(np.unique(yb)) < 2
        ):
            continue

        value = spearmanr(
            xb,
            yb
        ).statistic

        if np.isfinite(value):
            bootstrap_values.append(
                float(value)
            )

    if bootstrap_values:

        low, high = np.percentile(
            bootstrap_values,
            [2.5, 97.5]
        )

    else:

        low, high = np.nan, np.nan

    return {
        "n": int(n),
        "rho": rho,
        "p_value": p_value,
        "ci95_low": float(low),
        "ci95_high": float(high),
        "bootstrap_replicates_valid": len(
            bootstrap_values
        ),
    }


# ============================================================
# 9. MAIN EVALUATION
# ============================================================

def main():

    print("=" * 78)
    print(
        "RASC-MRI STAGE 07 — "
        "FROZEN INDEPENDENT-COHORT CONFIRMATION"
    )
    print("=" * 78)

    # This creates the missing CSV template automatically.
    participants = load_manifest()

    print(
        f"\nIndependent participants: {len(participants)}"
    )

    print(
        f"Cohort: {participants.cohort_id.iloc[0]}"
    )

    print(
        f"Dataset: {participants.acquisition_dataset.iloc[0]}"
    )

    print(
        f"Device: {DEVICE}"
    )

    baseline, gates = load_models()

    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True
    )

    output = (
        OUTPUT_ROOT
        / f"RUN_{stamp()}"
    )

    output.mkdir(
        parents=True,
        exist_ok=False
    )

    recipe_rows = []
    member_rows = []

    with torch.inference_mode():

        for participant_index, row in participants.iterrows():

            participant_id = row["participant_id"]

            print(
                f"\nParticipant "
                f"{participant_index + 1}/{len(participants)}: "
                f"{participant_id}",
                flush=True
            )

            image_nii = nib.load(
                row["image_path"]
            )

            mask_nii = nib.load(
                row["mask_path"]
            )

            if (
                len(image_nii.shape) != 3
                or len(mask_nii.shape) != 3
            ):

                raise ValueError(
                    f"Non-3D image or mask: {participant_id}"
                )

            if image_nii.shape != mask_nii.shape:

                raise ValueError(
                    f"Image/mask shape mismatch: {participant_id}"
                )

            if not np.allclose(
                image_nii.affine,
                mask_nii.affine,
                atol=1e-4,
                rtol=0
            ):

                raise ValueError(
                    f"Image/mask affine mismatch: {participant_id}"
                )

            image = image_nii.get_fdata(
                dtype=np.float32
            )

            mask = mask_nii.get_fdata(
                dtype=np.float32
            )

            clean, mask = normalize_volume(
                image,
                mask
            )

            context, _, target_np, mask_np = get_patch(
                clean,
                mask,
                participant_id
            )

            target = torch.from_numpy(
                target_np[None, None]
            ).to(DEVICE)

            patch_mask = torch.from_numpy(
                mask_np[None, None]
            ).to(DEVICE)

            for recipe_index, recipe in enumerate(
                RECIPES,
                start=1
            ):

                kind, severity, parameters = recipe

                rng = np.random.default_rng(
                    stable_seed(
                        BASE_SEED,
                        participant_id,
                        kind,
                        severity
                    )
                )

                degraded_context = apply_degradation(
                    context,
                    kind,
                    parameters,
                    rng
                )

                offset = (
                    CONTEXT_SIZE - PATCH_SIZE
                ) // 2

                patch_slice = tuple(
                    slice(
                        offset,
                        offset + PATCH_SIZE
                    )
                    for _ in range(3)
                )

                degraded_np = (
                    degraded_context[
                        patch_slice
                    ].copy()
                )

                degraded = torch.from_numpy(
                    degraded_np[None, None]
                ).to(DEVICE)

                condition = torch.from_numpy(
                    make_condition(
                        kind,
                        severity
                    )[None]
                ).to(DEVICE)

                baseline_prediction = baseline(
                    degraded,
                    condition
                )

                identity_error = masked_mae(
                    degraded,
                    target,
                    patch_mask
                )

                baseline_error = masked_mae(
                    baseline_prediction,
                    target,
                    patch_mask
                )

                alpha_values = []
                adaptive_errors = []

                for member_id, gate in zip(
                    MEMBER_IDS,
                    gates
                ):

                    alpha_tensor = gate(
                        degraded,
                        condition
                    ).view(
                        1, 1, 1, 1, 1
                    )

                    adaptive_prediction = torch.clamp(
                        degraded
                        + alpha_tensor
                        * (
                            baseline_prediction
                            - degraded
                        ),
                        0.0,
                        1.0
                    )

                    alpha = float(
                        alpha_tensor.item()
                    )

                    adaptive_error = masked_mae(
                        adaptive_prediction,
                        target,
                        patch_mask
                    )

                    alpha_values.append(
                        alpha
                    )

                    adaptive_errors.append(
                        adaptive_error
                    )

                    member_rows.append({
                        "participant_id": participant_id,
                        "site_id": row["site_id"],
                        "member": member_id,
                        "degradation_type": kind,
                        "severity": severity,
                        "alpha": alpha,
                        "adaptive_mae": adaptive_error,
                        "baseline_mae": baseline_error,
                        "excess_mae_vs_baseline": (
                            adaptive_error - baseline_error
                        ),
                    })

                recipe_rows.append({
                    "participant_id": participant_id,
                    "site_id": row["site_id"],
                    "cohort_id": row["cohort_id"],
                    "recipe_id": f"R{recipe_index:02d}",
                    "degradation_type": kind,
                    "severity": severity,
                    "alpha_mean": float(
                        np.mean(alpha_values)
                    ),
                    "alpha_disagreement": float(
                        np.std(
                            alpha_values,
                            ddof=1
                        )
                    ),
                    "member_error_sd": float(
                        np.std(
                            adaptive_errors,
                            ddof=1
                        )
                    ),
                    "identity_mae": identity_error,
                    "baseline_mae": baseline_error,
                    "adaptive_mae": float(
                        np.mean(adaptive_errors)
                    ),
                    "excess_mae_vs_baseline": float(
                        np.mean(adaptive_errors)
                        - baseline_error
                    ),
                })

    # ========================================================
    # 10. PARTICIPANT-LEVEL AGGREGATION
    # ========================================================

    recipes = pd.DataFrame(
        recipe_rows
    )

    members = pd.DataFrame(
        member_rows
    )

    participant_results = recipes.groupby(
        [
            "participant_id",
            "site_id",
            "cohort_id"
        ],
        as_index=False
    ).agg(
        recipes=(
            "recipe_id",
            "count"
        ),
        alpha_disagreement_mean=(
            "alpha_disagreement",
            "mean"
        ),
        member_error_sd_mean=(
            "member_error_sd",
            "mean"
        ),
        adaptive_mae=(
            "adaptive_mae",
            "mean"
        ),
        baseline_mae=(
            "baseline_mae",
            "mean"
        ),
        identity_mae=(
            "identity_mae",
            "mean"
        ),
        excess_mae_vs_baseline=(
            "excess_mae_vs_baseline",
            "mean"
        ),
    )

    participant_results.to_csv(
        output / "STAGE07_PARTICIPANT_RESULTS.csv",
        index=False
    )

    recipes.to_csv(
        output / "STAGE07_RECIPE_RESULTS.csv",
        index=False
    )

    members.to_csv(
        output / "STAGE07_MEMBER_PREDICTIONS.csv",
        index=False
    )

    # ========================================================
    # 11. PRIMARY AND SECONDARY CONFIRMATION ANALYSIS
    # ========================================================

    primary = bootstrap_spearman(
        participant_results[
            "alpha_disagreement_mean"
        ],
        participant_results[
            "excess_mae_vs_baseline"
        ],
        BASE_SEED + 71
    )

    secondary = bootstrap_spearman(
        participant_results[
            "member_error_sd_mean"
        ],
        participant_results[
            "excess_mae_vs_baseline"
        ],
        BASE_SEED + 72
    )

    summary = {
        "stage": (
            "RASC-MRI Stage 07 "
            "Frozen Independent-Cohort Confirmation"
        ),

        "status": "COMPLETED",

        "created_local": datetime.now().isoformat(
            timespec="seconds"
        ),

        "cohort_id": str(
            participants["cohort_id"].iloc[0]
        ),

        "acquisition_dataset": str(
            participants["acquisition_dataset"].iloc[0]
        ),

        "participants": int(
            participant_results[
                "participant_id"
            ].nunique()
        ),

        "recipes_per_participant": len(
            RECIPES
        ),

        "recipe_rows": int(
            len(recipes)
        ),

        "member_prediction_rows": int(
            len(members)
        ),

        "ensemble_members": len(
            MEMBER_IDS
        ),

        "primary_endpoint": (
            "Participant-level mean adaptive MAE "
            "minus baseline MAE"
        ),

        "primary_signal": (
            "Participant-level mean ensemble alpha disagreement"
        ),

        "primary_spearman_bootstrap": primary,

        "secondary_member_error_sd_spearman_bootstrap": secondary,

        "mean_adaptive_mae": float(
            participant_results[
                "adaptive_mae"
            ].mean()
        ),

        "mean_baseline_mae": float(
            participant_results[
                "baseline_mae"
            ].mean()
        ),

        "mean_identity_mae": float(
            participant_results[
                "identity_mae"
            ].mean()
        ),

        "mean_excess_mae_vs_baseline": float(
            participant_results[
                "excess_mae_vs_baseline"
            ].mean()
        ),

        "adaptive_better_than_baseline_participants": int(
            (
                participant_results[
                    "adaptive_mae"
                ]
                <
                participant_results[
                    "baseline_mae"
                ]
            ).sum()
        ),

        "test_split_accessed": False,

        "training_or_tuning_performed": False,

        "threshold_tuning_performed": False,

        "full_volume_restoration_claimed": False,

        "limitations": [
            "One deterministic patch per participant and recipe.",
            "Synthetic corruption benchmark.",
            "No calibrated uncertainty or formal risk guarantee.",
            "No tissue-level anatomical ground truth.",
            "No clinical safety endpoint.",
            "Independence relies on verified cohort provenance.",
        ],

        "output_directory": str(output),
    }

    with open(
        output / "STAGE07_SUMMARY.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=2,
            allow_nan=False
        )

    print("\n" + "=" * 78)
    print("STAGE 07 COMPLETED")
    print("=" * 78)

    print(
        json.dumps(
            summary,
            indent=2
        )
    )

    print(
        f"\nOutput directory:\n{output}"
    )


# ============================================================
# 12. ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()
