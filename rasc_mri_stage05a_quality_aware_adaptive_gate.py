"""
RASC-MRI STAGE 5A/5B
QUALITY-AWARE ADAPTIVE RESTORATION-STRENGTH GATE
=================================================

Purpose
-------
Train a lightweight quality-aware gate on development data only. The exact
Stage 4C baseline is frozen. The gate predicts alpha in [0,1] and blends:

    adaptive = degraded + alpha * (Stage4C_baseline - degraded)

alpha=0 is identity/no-op; alpha=1 is the full Stage 4C restoration.
This gives the model a learnable conservative fallback when full restoration
does not improve the patch.

Training targets:
- Clean training T1 patches from Stage 4B training recipes.
- Oracle alpha is selected from a prespecified grid using TRAINING targets only.
- Validation selects the gate checkpoint; it does not train the gate.

Important limitations:
- This is a first quality-aware adaptive-strength model, not yet a calibrated
  risk-constrained/uncertainty-aware system.
- Stage 4C's original resolution-proxy clamp is deliberately preserved for
  fair baseline comparability: factors 2 and 3 both clamp to 0.95.
- The 220 validation recipes include repeated participants (121 unique); do
  not treat recipes as independent participants in final statistical claims.
- No held-out test index or test image is opened.
- Anatomical preservation is not established by this script.

Run:
  & 'C:\\Python314\\python.exe' `
    'D:\\Risk-constrained-selective-restoration-of-3D-brain-MRI\\rasc_mri_stage05a_quality_aware_adaptive_gate.py'

Output:
  G:\\RASC_MRI_TMI\\18_STAGE05_QUALITY_AWARE_ADAPTIVE_MODEL\\RUN_<timestamp>
"""

from __future__ import annotations

import hashlib
import json
import random
import traceback
from collections import OrderedDict
from datetime import datetime
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, RandomSampler


# ---------------------------------------------------------------------
# FROZEN INPUTS AND PRE-REGISTERED DEVELOPMENT SETTINGS
# ---------------------------------------------------------------------

PROJECT_ROOT = Path(r"G:\RASC_MRI_TMI")
STAGE4B_ROOT = (
    PROJECT_ROOT / "11_STAGE04B_MULTIDEGRADATION_INDEX" / "RUN_20261228_145827"
)
BASELINE_CHECKPOINT = (
    PROJECT_ROOT / "12_STAGE04C_CONDITIONED_BASELINE"
    / "RUN_RESUME_EPOCH15_TO_100" / "BEST_VALIDATION_MODEL_EPOCH100.pt"
)
OUTPUT_BASE = PROJECT_ROOT / "18_STAGE05_QUALITY_AWARE_ADAPTIVE_MODEL"

BASE_SEED = 20261228
PATCH_SIZE = 32
CONTEXT_SIZE = 40
CACHE_SIZE = 4
BATCH_SIZE = 1
STEPS_PER_EPOCH = 400
MAX_EPOCHS = 20
PATIENCE = 6
LEARNING_RATE = 2e-4
WEIGHT_DECAY = 1e-5
ORACLE_ALPHA_GRID = (0.0, 0.25, 0.50, 0.75, 1.0)
ORACLE_SUPERVISION_WEIGHT = 0.05

EXPECTED_TRAIN_RECIPES = 8481
EXPECTED_TRAIN_PARTICIPANTS = 771
EXPECTED_VALIDATION_RECIPES = 220
EXPECTED_VALIDATION_PARTICIPANTS = 121
EXPECTED_VALIDATION_GROUPS = 11
EXPECTED_PER_VALIDATION_GROUP = 20
EXPECTED_BASELINE_EPOCH = 96
EXPECTED_BASELINE_PARAMETERS = 60009

DEGRADATION_TYPES = [
    "gaussian_noise",
    "rician_noise",
    "gaussian_blur",
    "resolution_proxy",
    "bias_field",
]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------
# REPRODUCIBILITY / UTILITIES
# ---------------------------------------------------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def stable_seed(*parts) -> int:
    value = "|".join(str(x) for x in parts)
    return int(hashlib.sha256(value.encode("utf-8")).hexdigest()[:8], 16)


def parse_parameters(value) -> dict:
    if isinstance(value, dict):
        return value
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return {}
    try:
        parsed = json.loads(str(value))
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


def find_column(df: pd.DataFrame, candidates: list[str]) -> str:
    for name in candidates:
        if name in df.columns:
            return name
    raise KeyError(f"Could not find any of {candidates}; columns={list(df.columns)}")


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, allow_nan=False)


def stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


# ---------------------------------------------------------------------
# EXACT STAGE 4C BASELINE ARCHITECTURE (FROZEN TEACHER)
# ---------------------------------------------------------------------

class ResidualBlock3D(nn.Module):
    def __init__(self, channels: int = 16):
        super().__init__()
        self.conv1 = nn.Conv3d(channels, channels, 3, padding=1)
        self.conv2 = nn.Conv3d(channels, channels, 3, padding=1)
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
        self.input_conv = nn.Conv3d(9, 16, 3, padding=1)
        self.blocks = nn.Sequential(*[ResidualBlock3D(16) for _ in range(4)])
        self.output_conv = nn.Conv3d(16, 1, 3, padding=1)

    def forward(self, image, condition):
        embedding = self.condition_encoder(condition)
        condition_map = embedding[:, :, None, None, None].expand(
            -1, -1, image.shape[2], image.shape[3], image.shape[4]
        )
        x = torch.cat([image, condition_map], dim=1)
        x = self.input_conv(x)  # No extra ReLU here: exact Stage 4C topology.
        x = self.blocks(x)
        residual = self.output_conv(x)
        return torch.clamp(image + residual, 0.0, 1.0)


# ---------------------------------------------------------------------
# QUALITY-AWARE GATE
# ---------------------------------------------------------------------

class QualityAwareStrengthGate3D(nn.Module):
    """
    Predicts one conservative restoration-strength alpha per 32^3 patch.
    Input: degraded image patch + six-dimensional degradation condition.
    Output: alpha in [0,1].
    """
    def __init__(self):
        super().__init__()
        self.feature_extractor = nn.Sequential(
            nn.Conv3d(1, 8, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv3d(8, 8, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool3d(1),
        )
        self.regressor = nn.Sequential(
            nn.Linear(8 + 6, 16),
            nn.ReLU(inplace=True),
            nn.Linear(16, 8),
            nn.ReLU(inplace=True),
            nn.Linear(8, 1),
            nn.Sigmoid(),
        )

    def forward(self, degraded, condition):
        features = self.feature_extractor(degraded).flatten(1)
        return self.regressor(torch.cat([features, condition], dim=1))


# ---------------------------------------------------------------------
# DATA RECONSTRUCTION — MATCHES STAGE 4C PREPROCESSING / CORRUPTIONS
# ---------------------------------------------------------------------

def normalize_volume(volume, mask):
    volume = np.asarray(volume, dtype=np.float32)
    mask = np.asarray(mask) > 0
    values = volume[mask]
    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError("Empty mask or non-finite masked image values.")
    low, high = np.percentile(values, [0.5, 99.5])
    if high <= low:
        raise ValueError("Invalid normalization range.")
    volume = np.clip((volume - low) / (high - low), 0.0, 1.0)
    volume[~np.isfinite(volume)] = 0.0
    return volume.astype(np.float32), mask.astype(np.float32)


def apply_gaussian_noise(image, params, rng):
    sigma = float(params.get("sigma", params.get("noise_sigma", 0.05)))
    noise = rng.normal(0.0, sigma, image.shape).astype(np.float32)
    return np.clip(image + noise, 0.0, 1.0).astype(np.float32)


def apply_rician_noise(image, params, rng):
    sigma = float(params.get("sigma", params.get("noise_sigma", 0.05)))
    n1 = rng.normal(0.0, sigma, image.shape).astype(np.float32)
    n2 = rng.normal(0.0, sigma, image.shape).astype(np.float32)
    result = np.sqrt(np.square(image + n1) + np.square(n2))
    return np.clip(result, 0.0, 1.0).astype(np.float32)


def apply_gaussian_blur(image, params, rng):
    sigma = float(params.get("sigma", params.get("sigma_mm", 1.0)))
    return gaussian_filter(image, sigma=max(0.1, sigma)).clip(0, 1).astype(np.float32)


def apply_resolution_proxy(image, params, rng):
    # Deliberately preserve exact Stage 4C behavior for fair baseline comparison.
    factor = float(params.get("factor", params.get("downsample_factor", 0.5)))
    factor = min(max(factor, 0.2), 0.95)
    tensor = torch.from_numpy(image[None, None]).float()
    small_size = [max(4, int(round(s * factor))) for s in image.shape]
    small = F.interpolate(tensor, size=small_size, mode="trilinear", align_corners=False)
    restored = F.interpolate(
        small, size=image.shape, mode="trilinear", align_corners=False
    )
    return restored[0, 0].numpy().clip(0, 1).astype(np.float32)


def apply_bias_field(image, params, rng):
    strength = float(params.get("strength", params.get("bias_strength", 0.25)))
    random_field = rng.normal(0.0, 1.0, image.shape).astype(np.float32)
    smooth = gaussian_filter(random_field, sigma=max(3.0, min(image.shape) / 8.0))
    smooth -= smooth.mean()
    smooth /= smooth.std() + 1e-6
    bias = np.exp(np.clip(strength * smooth, -1.0, 1.0))
    return (image * bias).clip(0, 1).astype(np.float32)


def apply_degradation(image, degradation_type, params, rng):
    functions = {
        "gaussian_noise": apply_gaussian_noise,
        "rician_noise": apply_rician_noise,
        "gaussian_blur": apply_gaussian_blur,
        "resolution_proxy": apply_resolution_proxy,
        "bias_field": apply_bias_field,
    }
    if degradation_type not in functions:
        raise ValueError(f"Unknown degradation type: {degradation_type}")
    return functions[degradation_type](image, params, rng)


def make_condition(degradation_type, severity):
    condition = np.zeros(6, dtype=np.float32)
    if degradation_type not in DEGRADATION_TYPES:
        raise ValueError(f"Unknown degradation type: {degradation_type}")
    condition[DEGRADATION_TYPES.index(degradation_type)] = 1.0
    text = str(severity).strip().lower()
    mapping = {
        "low": 0.25, "mild": 0.25,
        "medium": 0.50, "moderate": 0.50,
        "high": 0.75, "severe": 1.0, "very_high": 1.0,
    }
    try:
        value = float(text)
        if value > 1.0:
            value /= 100.0
    except ValueError:
        if text not in mapping:
            raise ValueError(f"Unknown severity: {severity}")
        value = mapping[text]
    condition[5] = np.clip(value, 0.0, 1.0)
    return condition


class RestorationPatchDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, training: bool):
        self.df = frame.reset_index(drop=True)
        self.training = training
        self.cache = OrderedDict()

    def __len__(self):
        return len(self.df)

    def load_pair(self, image_path, mask_path):
        key = (str(image_path), str(mask_path))
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        image_nii = nib.load(str(image_path))
        mask_nii = nib.load(str(mask_path))
        if image_nii.shape != mask_nii.shape:
            raise ValueError(f"Image/mask shape mismatch: {image_path}")
        if not np.allclose(image_nii.affine, mask_nii.affine, atol=1e-4, rtol=0):
            raise ValueError(f"Image/mask affine mismatch: {image_path}")
        image, mask = normalize_volume(
            image_nii.get_fdata(dtype=np.float32),
            mask_nii.get_fdata(dtype=np.float32),
        )
        self.cache[key] = (image, mask)
        while len(self.cache) > CACHE_SIZE:
            self.cache.popitem(last=False)
        return image, mask

    def extract_context(self, image, mask, rng, participant_id):
        valid = np.argwhere(mask > 0)
        if len(valid) == 0:
            raise ValueError("No foreground brain-mask voxels.")
        if self.training:
            center = valid[rng.integers(0, len(valid))]
        else:
            index = stable_seed(
                "validation-center", participant_id, image.shape, len(valid)
            ) % len(valid)
            center = valid[index]

        half = CONTEXT_SIZE // 2
        starts = [int(center[d]) - half for d in range(3)]
        ends = [starts[d] + CONTEXT_SIZE for d in range(3)]
        pad = []
        for d in range(3):
            pad.append((max(0, -starts[d]), max(0, ends[d] - image.shape[d])))
        padded_image = np.pad(image, pad, mode="constant")
        padded_mask = np.pad(mask, pad, mode="constant")
        starts = [starts[d] + pad[d][0] for d in range(3)]
        sl = tuple(slice(starts[d], starts[d] + CONTEXT_SIZE) for d in range(3))
        context = padded_image[sl]
        context_mask = padded_mask[sl]
        offset = (CONTEXT_SIZE - PATCH_SIZE) // 2
        ps = tuple(slice(offset, offset + PATCH_SIZE) for _ in range(3))
        return context, context[ps], context_mask[ps]

    def __getitem__(self, index):
        row = self.df.iloc[index]
        image, mask = self.load_pair(row["image_path"], row["mask_path"])
        if self.training:
            rng = np.random.default_rng(
                stable_seed(BASE_SEED, index, random.randrange(0, 2**31))
            )
        else:
            rng = np.random.default_rng(
                stable_seed(
                    row["participant_id"], row["degradation_type"],
                    row["severity"], BASE_SEED
                )
            )
        context, target, target_mask = self.extract_context(
            image, mask, rng, row["participant_id"]
        )
        params = parse_parameters(row.get("parameters_json", {}))
        degraded_context = apply_degradation(
            context, row["degradation_type"], params, rng
        )
        offset = (CONTEXT_SIZE - PATCH_SIZE) // 2
        ps = tuple(slice(offset, offset + PATCH_SIZE) for _ in range(3))
        degraded = degraded_context[ps].copy()
        condition = make_condition(row["degradation_type"], row["severity"])
        return {
            "degraded": torch.from_numpy(degraded[None]).float(),
            "target": torch.from_numpy(target[None].copy()).float(),
            "mask": torch.from_numpy(target_mask[None].copy()).float(),
            "condition": torch.from_numpy(condition).float(),
            "participant_id": str(row["participant_id"]),
            "degradation_type": str(row["degradation_type"]),
            "severity": str(row["severity"]),
        }


# ---------------------------------------------------------------------
# INPUT AUDIT
# ---------------------------------------------------------------------

def load_and_audit_stage4b():
    participant_path = STAGE4B_ROOT / "STAGE04B_DEVELOPMENT_PARTICIPANT_INDEX.csv"
    recipe_path = STAGE4B_ROOT / "STAGE04B_DEGRADATION_RECIPES.csv"
    validation_path = STAGE4B_ROOT / "STAGE04B_BALANCED_VALIDATION_SAMPLE.csv"
    for path in (participant_path, recipe_path, validation_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    participants = pd.read_csv(participant_path)
    recipes = pd.read_csv(recipe_path)
    validation = pd.read_csv(validation_path)

    for df in (participants, recipes, validation):
        if "participant_id" not in df.columns:
            if "subject_id" not in df.columns:
                raise KeyError("participant_id/subject_id missing")
            df.rename(columns={"subject_id": "participant_id"}, inplace=True)
        df["participant_id"] = df["participant_id"].astype(str).str.strip()

    image_col = find_column(
        participants,
        ["image_path", "t1_path", "t1w_path", "stripped_image_path", "brain_image_path"]
    )
    mask_col = find_column(participants, ["mask_path", "brain_mask_path", "brainmask_path"])
    split_col = find_column(participants, ["split", "existing_split"])
    participants = participants.rename(
        columns={image_col: "image_path", mask_col: "mask_path", split_col: "participant_split"}
    )
    if participants["participant_id"].duplicated().any():
        raise ValueError("Duplicate participant IDs in Stage 4B participant index.")

    for frame in (recipes, validation):
        for col in ("degradation_type", "severity"):
            if col not in frame.columns:
                raise KeyError(f"Missing recipe column: {col}")
            frame[col] = frame[col].astype(str).str.strip().str.lower()

    if "split" not in recipes.columns:
        raise KeyError("Stage 4B recipe file has no split column.")
    train = recipes[
        recipes["split"].astype(str).str.strip().str.lower() == "train"
    ].copy()

    join_cols = ["participant_id", "image_path", "mask_path", "participant_split"]
    train = train.merge(participants[join_cols], on="participant_id", how="left", validate="many_to_one")
    validation = validation.merge(
        participants[join_cols], on="participant_id", how="left", validate="many_to_one"
    )

    if len(train) != EXPECTED_TRAIN_RECIPES:
        raise ValueError(f"Expected {EXPECTED_TRAIN_RECIPES} train recipes; found {len(train)}")
    if len(validation) != EXPECTED_VALIDATION_RECIPES:
        raise ValueError(f"Expected {EXPECTED_VALIDATION_RECIPES} validation recipes; found {len(validation)}")
    if train["participant_id"].nunique() != EXPECTED_TRAIN_PARTICIPANTS:
        raise ValueError("Training participant count mismatch.")
    if validation["participant_id"].nunique() != EXPECTED_VALIDATION_PARTICIPANTS:
        raise ValueError("Validation participant count mismatch.")
    if set(train["participant_id"]) & set(validation["participant_id"]):
        raise ValueError("Training/validation participant overlap.")
    if not (train["participant_split"].str.lower() == "train").all():
        raise ValueError("Non-training participant found in training recipes.")
    if not (validation["participant_split"].str.lower() == "validation").all():
        raise ValueError("Non-validation participant found in validation recipes.")
    if train[["image_path", "mask_path"]].isna().any().any():
        raise ValueError("Missing training image/mask path.")
    if validation[["image_path", "mask_path"]].isna().any().any():
        raise ValueError("Missing validation image/mask path.")

    groups = validation.groupby(["degradation_type", "severity"]).size()
    if len(groups) != EXPECTED_VALIDATION_GROUPS or not (groups == EXPECTED_PER_VALIDATION_GROUP).all():
        raise ValueError("Validation is not exactly 11 groups × 20 recipes.")
    if validation.duplicated(["participant_id", "degradation_type", "severity"]).any():
        raise ValueError("Duplicate validation participant/type/severity rows.")

    for frame_name, frame in (("train", train), ("validation", validation)):
        for p in frame["image_path"].drop_duplicates():
            if not Path(str(p)).is_file():
                raise FileNotFoundError(f"{frame_name} image missing: {p}")
        for p in frame["mask_path"].drop_duplicates():
            if not Path(str(p)).is_file():
                raise FileNotFoundError(f"{frame_name} mask missing: {p}")

    return train.reset_index(drop=True), validation.reset_index(drop=True), groups


# ---------------------------------------------------------------------
# CHECKPOINT LOAD AND LOSS / METRICS
# ---------------------------------------------------------------------

def load_frozen_baseline():
    if not BASELINE_CHECKPOINT.is_file():
        raise FileNotFoundError(BASELINE_CHECKPOINT)
    checkpoint = torch.load(BASELINE_CHECKPOINT, map_location=DEVICE, weights_only=False)
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError("Stage 4C checkpoint lacks model_state_dict.")
    epoch = int(checkpoint.get("epoch", -1))
    if epoch != EXPECTED_BASELINE_EPOCH:
        raise ValueError(f"Expected epoch-{EXPECTED_BASELINE_EPOCH} best checkpoint; found {epoch}.")
    if checkpoint.get("condition_types") != DEGRADATION_TYPES:
        raise ValueError("Checkpoint degradation condition order mismatch.")
    if int(checkpoint.get("patch_size", -1)) != PATCH_SIZE:
        raise ValueError("Checkpoint patch size mismatch.")
    model = ConditionedRestoration3D().to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    count = sum(p.numel() for p in model.parameters())
    if count != EXPECTED_BASELINE_PARAMETERS:
        raise ValueError(f"Baseline parameter count mismatch: {count}")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, epoch, count


def masked_mae(prediction, target, mask):
    denom = mask.sum().clamp_min(1.0)
    return (torch.abs(prediction - target) * mask).sum() / denom


def oracle_alpha(degraded, baseline, target, mask):
    best_alpha = torch.zeros(
        degraded.shape[0], 1, device=degraded.device, dtype=degraded.dtype
    )
    best_loss = torch.full(
        (degraded.shape[0],), float("inf"), device=degraded.device
    )
    for alpha in ORACLE_ALPHA_GRID:
        candidate = torch.clamp(degraded + alpha * (baseline - degraded), 0, 1)
        err = torch.abs(candidate - target) * mask
        loss = err.sum(dim=(1, 2, 3, 4)) / mask.sum(dim=(1, 2, 3, 4)).clamp_min(1.0)
        update = loss < best_loss
        best_loss = torch.where(update, loss, best_loss)
        best_alpha[:, 0] = torch.where(
            update, torch.full_like(best_alpha[:, 0], float(alpha)), best_alpha[:, 0]
        )
    return best_alpha


def evaluate(gate, teacher, loader):
    gate.eval()
    rows = []
    with torch.no_grad():
        for batch in loader:
            degraded = batch["degraded"].to(DEVICE, non_blocking=True)
            target = batch["target"].to(DEVICE, non_blocking=True)
            mask = batch["mask"].to(DEVICE, non_blocking=True)
            condition = batch["condition"].to(DEVICE, non_blocking=True)
            baseline = teacher(degraded, condition)
            alpha = gate(degraded, condition).view(-1, 1, 1, 1, 1)
            adaptive = torch.clamp(degraded + alpha * (baseline - degraded), 0, 1)
            identity_mae = masked_mae(degraded, target, mask).item()
            baseline_mae = masked_mae(baseline, target, mask).item()
            adaptive_mae = masked_mae(adaptive, target, mask).item()
            mse = (((adaptive - target) ** 2) * mask).sum() / mask.sum().clamp_min(1.0)
            psnr = 100.0 if mse.item() <= 1e-10 else 20.0 * np.log10(1.0 / np.sqrt(mse.item()))
            rows.append({
                "participant_id": batch["participant_id"][0],
                "degradation_type": batch["degradation_type"][0],
                "severity": batch["severity"][0],
                "alpha": float(alpha.item()),
                "identity_mae": float(identity_mae),
                "baseline_mae": float(baseline_mae),
                "adaptive_mae": float(adaptive_mae),
                "adaptive_psnr_db": float(psnr),
                "adaptive_better_than_identity": bool(adaptive_mae < identity_mae),
                "adaptive_better_than_baseline": bool(adaptive_mae < baseline_mae),
            })
    frame = pd.DataFrame(rows)
    return frame


# ---------------------------------------------------------------------
# TRAINING
# ---------------------------------------------------------------------

def main():
    set_seed(BASE_SEED)
    run_dir = OUTPUT_BASE / f"RUN_{stamp()}"
    run_dir.mkdir(parents=True, exist_ok=False)

    print("=" * 78)
    print("RASC-MRI STAGE 5A/5B — QUALITY-AWARE ADAPTIVE RESTORATION-STRENGTH GATE")
    print("=" * 78)
    print("Device:", DEVICE)
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
        print("CUDA memory GiB:", round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2))

    train_df, validation_df, validation_groups = load_and_audit_stage4b()
    teacher, teacher_epoch, teacher_params = load_frozen_baseline()

    # Participant-level split: model selection and later calibration are kept
    # separate. No participant appears in both subsets.
    validation_ids = np.array(sorted(validation_df["participant_id"].unique()))
    rng_split = np.random.default_rng(BASE_SEED + 505)
    rng_split.shuffle(validation_ids)
    calibration_count = max(1, int(round(0.30 * len(validation_ids))))
    calibration_ids = set(validation_ids[:calibration_count].tolist())
    selection_ids = set(validation_ids[calibration_count:].tolist())
    selection_df = validation_df[
        validation_df["participant_id"].isin(selection_ids)
    ].copy().reset_index(drop=True)
    calibration_df = validation_df[
        validation_df["participant_id"].isin(calibration_ids)
    ].copy().reset_index(drop=True)

    if not selection_ids or not calibration_ids:
        raise RuntimeError("Validation participant split produced an empty subset.")
    if selection_ids & calibration_ids:
        raise RuntimeError("Validation model-selection/calibration participant overlap.")
    for label, subset in (("model_selection", selection_df), ("calibration", calibration_df)):
        present = set(subset["degradation_type"] + "|" + subset["severity"])
        if len(present) != EXPECTED_VALIDATION_GROUPS:
            raise RuntimeError(
                f"{label} validation subset does not cover all 11 degradation-severity groups; "
                "do not continue with an incomplete calibration design."
            )

    input_audit = {
        "stage": "RASC-MRI Stage 5A/5B",
        "train_recipes": int(len(train_df)),
        "train_participants": int(train_df["participant_id"].nunique()),
        "validation_recipes_total": int(len(validation_df)),
        "validation_participants_total": int(validation_df["participant_id"].nunique()),
        "model_selection_recipes": int(len(selection_df)),
        "model_selection_participants": int(len(selection_ids)),
        "calibration_holdout_recipes": int(len(calibration_df)),
        "calibration_holdout_participants": int(len(calibration_ids)),
        "model_selection_calibration_participant_overlap": 0,
        "validation_group_counts": {
            f"{a}|{b}": int(n) for (a, b), n in validation_groups.items()
        },
        "training_validation_participant_overlap": 0,
        "baseline_checkpoint": str(BASELINE_CHECKPOINT),
        "baseline_epoch": teacher_epoch,
        "baseline_parameters": teacher_params,
        "held_out_test_accessed": False,
        "resolution_proxy_behavior": (
            "Exact Stage 4C clamp preserved; recipe factors 2 and 3 both "
            "become effective factor 0.95."
        ),
        "audit_passed": True,
    }
    write_json(run_dir / "STAGE05_INPUT_AUDIT.json", input_audit)

    train_dataset = RestorationPatchDataset(train_df, training=True)
    validation_dataset = RestorationPatchDataset(selection_df, training=False)
    calibration_dataset = RestorationPatchDataset(calibration_df, training=False)

    sampler = RandomSampler(
        train_dataset, replacement=True, num_samples=STEPS_PER_EPOCH * BATCH_SIZE
    )
    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, sampler=sampler,
        num_workers=0, pin_memory=torch.cuda.is_available()
    )
    validation_loader = DataLoader(
        validation_dataset, batch_size=1, shuffle=False,
        num_workers=0, pin_memory=torch.cuda.is_available()
    )
    calibration_loader = DataLoader(
        calibration_dataset, batch_size=1, shuffle=False,
        num_workers=0, pin_memory=torch.cuda.is_available()
    )

    gate = QualityAwareStrengthGate3D().to(DEVICE)
    optimizer = torch.optim.AdamW(
        gate.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2, min_lr=1e-6
    )

    history = []
    best_validation_mae = float("inf")
    best_epoch = None
    epochs_without_improvement = 0
    best_path = run_dir / "BEST_QUALITY_AWARE_GATE.pt"
    latest_path = run_dir / "LATEST_QUALITY_AWARE_GATE.pt"

    for epoch in range(1, MAX_EPOCHS + 1):
        gate.train()
        losses = []
        adaptive_losses = []
        alpha_losses = []

        for step, batch in enumerate(train_loader, start=1):
            degraded = batch["degraded"].to(DEVICE, non_blocking=True)
            target = batch["target"].to(DEVICE, non_blocking=True)
            mask = batch["mask"].to(DEVICE, non_blocking=True)
            condition = batch["condition"].to(DEVICE, non_blocking=True)

            with torch.no_grad():
                baseline = teacher(degraded, condition)
                target_alpha = oracle_alpha(degraded, baseline, target, mask)

            alpha = gate(degraded, condition)
            alpha_5d = alpha.view(-1, 1, 1, 1, 1)
            adaptive = torch.clamp(
                degraded + alpha_5d * (baseline - degraded), 0.0, 1.0
            )
            restoration_loss = masked_mae(adaptive, target, mask)
            alpha_loss = F.smooth_l1_loss(alpha, target_alpha)
            loss = restoration_loss + ORACLE_SUPERVISION_WEIGHT * alpha_loss

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(gate.parameters(), max_norm=5.0)
            optimizer.step()

            losses.append(float(loss.item()))
            adaptive_losses.append(float(restoration_loss.item()))
            alpha_losses.append(float(alpha_loss.item()))

            if step % 100 == 0:
                print(
                    f"Epoch {epoch:02d}/{MAX_EPOCHS} | step {step:03d}/{len(train_loader)} "
                    f"| loss={np.mean(losses):.6f} | adaptive_MAE={np.mean(adaptive_losses):.6f}"
                )

        val_frame = evaluate(gate, teacher, validation_loader)
        val_mae = float(val_frame["adaptive_mae"].mean())
        baseline_mae = float(val_frame["baseline_mae"].mean())
        identity_mae = float(val_frame["identity_mae"].mean())
        scheduler.step(val_mae)

        record = {
            "epoch": epoch,
            "train_loss_mean": float(np.mean(losses)),
            "train_adaptive_mae_mean": float(np.mean(adaptive_losses)),
            "train_alpha_supervision_loss_mean": float(np.mean(alpha_losses)),
            "validation_adaptive_mae_mean": val_mae,
            "validation_baseline_mae_mean": baseline_mae,
            "validation_identity_mae_mean": identity_mae,
            "validation_mean_alpha": float(val_frame["alpha"].mean()),
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
        }
        history.append(record)
        pd.DataFrame(history).to_csv(run_dir / "STAGE05_TRAINING_HISTORY.csv", index=False)
        val_frame.to_csv(run_dir / f"VALIDATION_EPOCH_{epoch:02d}.csv", index=False)

        print(
            f"Epoch {epoch:02d} complete | val adaptive MAE={val_mae:.6f} "
            f"| baseline={baseline_mae:.6f} | identity={identity_mae:.6f} "
            f"| mean alpha={record['validation_mean_alpha']:.4f}"
        )

        checkpoint = {
            "stage": "RASC-MRI Stage 5A/5B",
            "epoch": epoch,
            "gate_state_dict": gate.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "validation_adaptive_mae": val_mae,
            "validation_baseline_mae": baseline_mae,
            "validation_identity_mae": identity_mae,
            "gate_config": {
                "input_channels": 1,
                "condition_dimensions": 6,
                "output": "patch_scalar_alpha_0_to_1",
                "oracle_alpha_grid": list(ORACLE_ALPHA_GRID),
                "oracle_supervision_weight": ORACLE_SUPERVISION_WEIGHT,
            },
            "baseline_checkpoint": str(BASELINE_CHECKPOINT),
            "baseline_epoch": teacher_epoch,
            "condition_types": DEGRADATION_TYPES,
            "patch_size": PATCH_SIZE,
            "context_size": CONTEXT_SIZE,
            "base_seed": BASE_SEED,
            "held_out_test_accessed": False,
            "saved_at": datetime.now().isoformat(),
        }
        torch.save(checkpoint, latest_path)

        if val_mae < best_validation_mae:
            best_validation_mae = val_mae
            best_epoch = epoch
            torch.save(checkpoint, best_path)
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= PATIENCE:
            print(f"Early stopping after {PATIENCE} epochs without validation improvement.")
            break

    # Final best-checkpoint validation export.
    best_checkpoint = torch.load(best_path, map_location=DEVICE, weights_only=False)
    gate.load_state_dict(best_checkpoint["gate_state_dict"], strict=True)
    best_validation = evaluate(gate, teacher, validation_loader)
    best_validation.to_csv(run_dir / "STAGE05_MODEL_SELECTION_RESULTS.csv", index=False)

    # This participant-disjoint subset was not used for checkpoint selection.
    # Preserve it for later uncertainty/risk calibration analyses.
    calibration_results = evaluate(gate, teacher, calibration_loader)
    calibration_results.to_csv(
        run_dir / "STAGE05_CALIBRATION_HOLDOUT_RESULTS.csv", index=False
    )

    group_summary = (
        calibration_results.groupby(["degradation_type", "severity"])
        .agg(
            recipes=("participant_id", "size"),
            participants=("participant_id", "nunique"),
            identity_mae=("identity_mae", "mean"),
            baseline_mae=("baseline_mae", "mean"),
            adaptive_mae=("adaptive_mae", "mean"),
            mean_alpha=("alpha", "mean"),
            adaptive_better_than_identity=("adaptive_better_than_identity", "sum"),
            adaptive_better_than_baseline=("adaptive_better_than_baseline", "sum"),
        )
        .reset_index()
    )
    group_summary.to_csv(run_dir / "STAGE05_CALIBRATION_GROUP_SUMMARY.csv", index=False)

    summary = {
        "stage": "RASC-MRI Stage 5A/5B",
        "status": "COMPLETED",
        "best_epoch": int(best_epoch),
        "epochs_run": int(len(history)),
        "best_validation_adaptive_mae": float(best_validation_mae),
        "validation_identity_mae_mean": float(best_validation["identity_mae"].mean()),
        "validation_baseline_mae_mean": float(best_validation["baseline_mae"].mean()),
        "model_selection_adaptive_mae_mean": float(best_validation["adaptive_mae"].mean()),
        "model_selection_baseline_mae_mean": float(best_validation["baseline_mae"].mean()),
        "model_selection_identity_mae_mean": float(best_validation["identity_mae"].mean()),
        "model_selection_recipes": int(len(best_validation)),
        "model_selection_unique_participants": int(best_validation["participant_id"].nunique()),
        "calibration_holdout_adaptive_mae_mean": float(calibration_results["adaptive_mae"].mean()),
        "calibration_holdout_baseline_mae_mean": float(calibration_results["baseline_mae"].mean()),
        "calibration_holdout_identity_mae_mean": float(calibration_results["identity_mae"].mean()),
        "calibration_holdout_recipes": int(len(calibration_results)),
        "calibration_holdout_unique_participants": int(calibration_results["participant_id"].nunique()),
        "calibration_holdout_adaptive_better_than_identity_recipes": int(calibration_results["adaptive_better_than_identity"].sum()),
        "calibration_holdout_adaptive_better_than_baseline_recipes": int(calibration_results["adaptive_better_than_baseline"].sum()),
        "mean_predicted_alpha_calibration_holdout": float(calibration_results["alpha"].mean()),
        "best_checkpoint": str(best_path),
        "latest_checkpoint": str(latest_path),
        "held_out_test_accessed": False,
        "risk_constraint_implemented": False,
        "uncertainty_estimation_implemented": False,
        "anatomical_tissue_ground_truth_used": False,
        "interpretation": (
            "This is a quality-aware adaptive restoration-strength model. "
            "It is not yet uncertainty-calibrated or risk-constrained. "
            "The participant-disjoint calibration holdout was not used for "
            "checkpoint selection and is reserved for subsequent calibration."
        ),
        "known_resolution_proxy_limitation": (
            "Original Stage 4C factor clamp preserved; factors 2 and 3 both "
            "become effective factor 0.95."
        ),
    }
    write_json(run_dir / "STAGE05_SUMMARY.json", summary)

    print("\n" + "=" * 78)
    print("STAGE 5A/5B COMPLETED")
    print(json.dumps(summary, indent=2))
    print("Output directory:", run_dir)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        print("\nSTAGE 5A/5B FAILED")
        traceback.print_exc()
        raise
