#!/usr/bin/env python
"""
RASC-MRI Stage 6C
Full-validation evaluation of the frozen Stage 6A three-member gate ensemble.

Evaluates every row in Stage 4B's full validation recipe split (expected:
1,804 recipes, 164 participants). It does not train, tune, or select models.
It does not open test recipes or test images.

The original Stage 6A 85/36 selection/calibration partition is reconstructed
from its balanced 220-recipe validation sample. The other validation
participants are labelled previously_untouched_validation (expected 43).

All CSVs contain participant IDs and must remain private. Only the aggregate
summary JSON is suitable for public review after manual inspection.
"""
from __future__ import annotations

import hashlib
import json
import math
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
from torch.utils.data import Dataset, DataLoader

PROJECT = Path(r"G:\RASC_MRI_TMI")
STAGE4B = PROJECT / "11_STAGE04B_MULTIDEGRADATION_INDEX" / "RUN_20261228_145827"
STAGE6A_RUN = PROJECT / "19_STAGE06A_UNCERTAINTY_ENSEMBLE" / "RUN_20261230_094709"
BASELINE_CKPT = (
    PROJECT / "12_STAGE04C_CONDITIONED_BASELINE"
    / "RUN_RESUME_EPOCH15_TO_100" / "BEST_VALIDATION_MODEL_EPOCH100.pt"
)
OUTPUT_ROOT = PROJECT / "21_STAGE06C_FULL_VALIDATION_ENSEMBLE_EVALUATION"

PARTICIPANT_FILE = STAGE4B / "STAGE04B_DEVELOPMENT_PARTICIPANT_INDEX.csv"
ALL_RECIPE_FILE = STAGE4B / "STAGE04B_DEGRADATION_RECIPES.csv"
BALANCED_VALIDATION_FILE = STAGE4B / "STAGE04B_BALANCED_VALIDATION_SAMPLE.csv"

EXPECTED_VALIDATION_PARTICIPANTS = 164
EXPECTED_VALIDATION_RECIPES = 1804
EXPECTED_BALANCED_RECIPES = 220
EXPECTED_BALANCED_PARTICIPANTS = 121
EXPECTED_SELECTION_PARTICIPANTS = 85
EXPECTED_CALIBRATION_PARTICIPANTS = 36
EXPECTED_UNTOUCHED_PARTICIPANTS = 43
EXPECTED_BASELINE_EPOCH = 96
EXPECTED_BASELINE_PARAMETERS = 60009

BASE_SEED = 20261228
PATCH_SIZE = 32
CONTEXT_SIZE = 40
CACHE_SIZE = 2
DEGRADATION_TYPES = [
    "gaussian_noise", "rician_noise", "gaussian_blur",
    "resolution_proxy", "bias_field",
]
MEMBER_IDS = (1, 2, 3)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def stamp():
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def stable_seed(*parts):
    value = "|".join(str(x) for x in parts)
    return int(hashlib.sha256(value.encode("utf-8")).hexdigest()[:8], 16)


def parse_parameters(value):
    if isinstance(value, dict):
        return value
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return {}
    try:
        obj = json.loads(str(value))
        return obj if isinstance(obj, dict) else {}
    except Exception:
        return {}


def find_column(df, candidates, label):
    for name in candidates:
        if name in df.columns:
            return name
    raise KeyError(f"{label}: none of {candidates} found; columns={list(df.columns)}")


class ResidualBlock3D(nn.Module):
    def __init__(self, channels=16):
        super().__init__()
        self.conv1 = nn.Conv3d(channels, channels, 3, padding=1)
        self.conv2 = nn.Conv3d(channels, channels, 3, padding=1)
        self.activation = nn.ReLU(inplace=True)

    def forward(self, x):
        residual = self.activation(self.conv1(x))
        residual = self.conv2(residual)
        return self.activation(x + residual)


class ConditionedRestoration3D(nn.Module):
    def __init__(self):
        super().__init__()
        self.condition_encoder = nn.Sequential(
            nn.Linear(6, 16), nn.ReLU(inplace=True),
            nn.Linear(16, 8), nn.ReLU(inplace=True),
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
        x = self.input_conv(x)
        x = self.blocks(x)
        return torch.clamp(image + self.output_conv(x), 0.0, 1.0)


class QualityAwareStrengthGate3D(nn.Module):
    def __init__(self):
        super().__init__()
        self.feature_extractor = nn.Sequential(
            nn.Conv3d(1, 8, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv3d(8, 8, 3, padding=1), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool3d(1),
        )
        self.regressor = nn.Sequential(
            nn.Linear(14, 16), nn.ReLU(inplace=True),
            nn.Linear(16, 8), nn.ReLU(inplace=True),
            nn.Linear(8, 1), nn.Sigmoid(),
        )

    def forward(self, degraded, condition):
        features = self.feature_extractor(degraded).flatten(1)
        return self.regressor(torch.cat([features, condition], dim=1))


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
    return np.sqrt(np.square(image + n1) + np.square(n2)).clip(0, 1).astype(np.float32)


def apply_gaussian_blur(image, params, rng):
    sigma = float(params.get("sigma", params.get("sigma_mm", 1.0)))
    return gaussian_filter(image, sigma=max(0.1, sigma)).clip(0, 1).astype(np.float32)


def apply_resolution_proxy(image, params, rng):
    # Preserve the original Stage 4C clamp for a faithful comparison.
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


def apply_degradation(image, kind, params, rng):
    funcs = {
        "gaussian_noise": apply_gaussian_noise,
        "rician_noise": apply_rician_noise,
        "gaussian_blur": apply_gaussian_blur,
        "resolution_proxy": apply_resolution_proxy,
        "bias_field": apply_bias_field,
    }
    if kind not in funcs:
        raise ValueError(f"Unknown degradation type: {kind}")
    return funcs[kind](image, params, rng)


def make_condition(kind, severity):
    cond = np.zeros(6, dtype=np.float32)
    if kind not in DEGRADATION_TYPES:
        raise ValueError(f"Unknown degradation type: {kind}")
    cond[DEGRADATION_TYPES.index(kind)] = 1.0
    text = str(severity).strip().lower()
    mapping = {
        "low": .25, "mild": .25, "medium": .50, "moderate": .50,
        "high": .75, "severe": 1.0, "very_high": 1.0,
    }
    try:
        value = float(text)
        if value > 1.0:
            value /= 100.0
    except ValueError:
        if text not in mapping:
            raise ValueError(f"Unknown severity: {severity}")
        value = mapping[text]
    cond[5] = np.clip(value, 0.0, 1.0)
    return cond


def reconstruct_partitions(balanced):
    ids = np.array(sorted(balanced["participant_id"].astype(str).unique()))
    if len(ids) != EXPECTED_BALANCED_PARTICIPANTS:
        raise ValueError(
            f"Balanced validation participant count {len(ids)}; "
            f"expected {EXPECTED_BALANCED_PARTICIPANTS}."
        )
    rng = np.random.default_rng(BASE_SEED + 505)
    rng.shuffle(ids)
    n_cal = max(1, int(round(.30 * len(ids))))
    cal_ids = set(ids[:n_cal].tolist())
    selection_ids = set(ids[n_cal:].tolist())
    if len(cal_ids) != EXPECTED_CALIBRATION_PARTICIPANTS:
        raise RuntimeError("Calibration partition size differs from Stage 6A.")
    if len(selection_ids) != EXPECTED_SELECTION_PARTICIPANTS:
        raise RuntimeError("Selection partition size differs from Stage 6A.")
    return selection_ids, cal_ids


def load_inputs():
    for path in (PARTICIPANT_FILE, ALL_RECIPE_FILE, BALANCED_VALIDATION_FILE,
                 BASELINE_CKPT):
        if not path.is_file():
            raise FileNotFoundError(path)
    for member in MEMBER_IDS:
        ckpt = STAGE6A_RUN / f"ENSEMBLE_MEMBER_{member}_BEST.pt"
        if not ckpt.is_file():
            raise FileNotFoundError(
                f"Missing Stage 6A member checkpoint: {ckpt}. "
                "Do not retrain or substitute another checkpoint automatically."
            )

    participants = pd.read_csv(PARTICIPANT_FILE)
    recipes = pd.read_csv(ALL_RECIPE_FILE)
    balanced = pd.read_csv(BALANCED_VALIDATION_FILE)
    for frame in (participants, recipes, balanced):
        if "participant_id" not in frame.columns:
            if "subject_id" not in frame.columns:
                raise KeyError("participant_id/subject_id column missing.")
            frame.rename(columns={"subject_id": "participant_id"}, inplace=True)
        frame["participant_id"] = frame["participant_id"].astype(str).str.strip()

    image_col = find_column(
        participants,
        ["image_path", "t1_path", "t1w_path", "stripped_image_path", "brain_image_path"],
        "participant index image path",
    )
    mask_col = find_column(
        participants, ["mask_path", "brain_mask_path", "brainmask_path"],
        "participant index mask path",
    )
    split_col = find_column(
        participants, ["split", "existing_split"], "participant index split"
    )
    participants = participants.rename(columns={
        image_col: "image_path", mask_col: "mask_path",
        split_col: "participant_split",
    })
    if participants.participant_id.duplicated().any():
        raise ValueError("Duplicate participant IDs in participant index.")

    if "split" not in recipes.columns:
        raise KeyError("Full degradation recipe file must contain split.")
    recipes["split"] = recipes["split"].astype(str).str.strip().str.lower()
    for c in ("degradation_type", "severity"):
        if c not in recipes.columns:
            raise KeyError(f"Recipe file missing {c}.")
        recipes[c] = recipes[c].astype(str).str.strip().str.lower()

    validation = recipes[recipes.split == "validation"].copy()
    if validation.empty:
        raise ValueError(
            "No validation rows found in STAGE04B_DEGRADATION_RECIPES.csv. "
            "Do not substitute the 220-row balanced sample; inspect the Stage 4B index."
        )
    if validation.duplicated(
        ["participant_id", "degradation_type", "severity"]
    ).any():
        raise ValueError("Duplicate participant/type/severity validation recipe.")

    join_cols = ["participant_id", "image_path", "mask_path", "participant_split"]
    validation = validation.merge(
        participants[join_cols], on="participant_id", how="left",
        validate="many_to_one",
    )
    if validation[["image_path", "mask_path", "participant_split"]].isna().any().any():
        raise ValueError("Missing image/mask/split mapping for validation recipes.")
    if not (validation.participant_split.astype(str).str.lower() == "validation").all():
        raise ValueError("Non-validation participant found in validation recipe rows.")
    if validation.participant_id.nunique() != EXPECTED_VALIDATION_PARTICIPANTS:
        raise ValueError(
            f"Expected {EXPECTED_VALIDATION_PARTICIPANTS} full validation participants; "
            f"found {validation.participant_id.nunique()}."
        )
    if len(validation) != EXPECTED_VALIDATION_RECIPES:
        raise ValueError(
            f"Expected {EXPECTED_VALIDATION_RECIPES} full validation recipes; "
            f"found {len(validation)}. Stop and inspect the Stage 4B recipe index."
        )
    if set(validation.participant_id) & set(
        participants.loc[
            participants.participant_split.astype(str).str.lower() == "test",
            "participant_id"
        ]
    ):
        raise RuntimeError("Test participant leakage detected.")
    for col in ("image_path", "mask_path"):
        for value in validation[col].drop_duplicates():
            if not Path(str(value)).is_file():
                raise FileNotFoundError(f"Missing validation {col}: {value}")
    for c in ("parameters_json",):
        if c not in validation.columns:
            raise KeyError(f"Full validation recipes missing {c}.")

    selection_ids, cal_ids = reconstruct_partitions(balanced)
    all_ids = set(validation.participant_id)
    if not selection_ids.issubset(all_ids) or not cal_ids.issubset(all_ids):
        raise RuntimeError("Stage 6A selection/calibration IDs not contained in full validation.")
    untouched = all_ids - selection_ids - cal_ids
    if len(untouched) != EXPECTED_UNTOUCHED_PARTICIPANTS:
        raise RuntimeError(
            f"Expected {EXPECTED_UNTOUCHED_PARTICIPANTS} untouched validation participants; "
            f"found {len(untouched)}."
        )
    return validation.reset_index(drop=True), selection_ids, cal_ids, untouched


class FullValidationDataset(Dataset):
    def __init__(self, frame):
        self.df = frame.reset_index(drop=True)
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

    def __getitem__(self, index):
        row = self.df.iloc[index]
        image, mask = self.load_pair(row.image_path, row.mask_path)
        valid = np.argwhere(mask > 0)
        if len(valid) == 0:
            raise ValueError(f"No mask voxels for {row.participant_id}")
        center_idx = stable_seed(
            "validation-center", row.participant_id, image.shape, len(valid)
        ) % len(valid)
        center = valid[center_idx]
        rng = np.random.default_rng(stable_seed(
            row.participant_id, row.degradation_type, row.severity, BASE_SEED
        ))
        half = CONTEXT_SIZE // 2
        starts = [int(center[d]) - half for d in range(3)]
        ends = [starts[d] + CONTEXT_SIZE for d in range(3)]
        pad = [
            (max(0, -starts[d]), max(0, ends[d] - image.shape[d]))
            for d in range(3)
        ]
        padded_image = np.pad(image, pad, mode="constant")
        padded_mask = np.pad(mask, pad, mode="constant")
        starts = [starts[d] + pad[d][0] for d in range(3)]
        sl = tuple(slice(starts[d], starts[d] + CONTEXT_SIZE) for d in range(3))
        context = padded_image[sl]
        context_mask = padded_mask[sl]
        offset = (CONTEXT_SIZE - PATCH_SIZE) // 2
        ps = tuple(slice(offset, offset + PATCH_SIZE) for _ in range(3))
        target = context[ps].copy()
        patch_mask = context_mask[ps].copy()
        params = parse_parameters(row.parameters_json)
        degraded_context = apply_degradation(
            context, row.degradation_type, params, rng
        )
        degraded = degraded_context[ps].copy()
        condition = make_condition(row.degradation_type, row.severity)
        return {
            "degraded": torch.from_numpy(degraded[None]).float(),
            "target": torch.from_numpy(target[None]).float(),
            "mask": torch.from_numpy(patch_mask[None]).float(),
            "condition": torch.from_numpy(condition).float(),
            "participant_id": str(row.participant_id),
            "degradation_type": str(row.degradation_type),
            "severity": str(row.severity),
        }


def masked_mae(pred, target, mask):
    return float(((torch.abs(pred - target) * mask).sum()
                  / mask.sum().clamp_min(1.0)).item())


def load_models():
    base = torch.load(BASELINE_CKPT, map_location=DEVICE, weights_only=False)
    if not isinstance(base, dict) or "model_state_dict" not in base:
        raise ValueError("Baseline checkpoint lacks model_state_dict.")
    epoch = int(base.get("epoch", -1))
    if epoch != EXPECTED_BASELINE_EPOCH:
        raise ValueError(f"Expected baseline epoch {EXPECTED_BASELINE_EPOCH}; got {epoch}.")
    if base.get("condition_types") != DEGRADATION_TYPES:
        raise ValueError("Baseline degradation condition order mismatch.")
    if int(base.get("patch_size", -1)) != PATCH_SIZE:
        raise ValueError("Baseline patch-size metadata mismatch.")
    teacher = ConditionedRestoration3D().to(DEVICE)
    teacher.load_state_dict(base["model_state_dict"], strict=True)
    count = sum(p.numel() for p in teacher.parameters())
    if count != EXPECTED_BASELINE_PARAMETERS:
        raise ValueError(f"Baseline parameter count mismatch: {count}")
    teacher.eval()
    for param in teacher.parameters():
        param.requires_grad_(False)

    gates = []
    for member in MEMBER_IDS:
        path = STAGE6A_RUN / f"ENSEMBLE_MEMBER_{member}_BEST.pt"
        ckpt = torch.load(path, map_location=DEVICE, weights_only=False)
        if int(ckpt.get("member", -1)) != member:
            raise ValueError(f"Member ID mismatch in {path}")
        if int(ckpt.get("baseline_epoch", -1)) != EXPECTED_BASELINE_EPOCH:
            raise ValueError(f"Baseline epoch mismatch in {path}")
        if ckpt.get("condition_types") != DEGRADATION_TYPES:
            raise ValueError(f"Condition order mismatch in {path}")
        if int(ckpt.get("patch_size", -1)) != PATCH_SIZE:
            raise ValueError(f"Patch size mismatch in {path}")
        gate = QualityAwareStrengthGate3D().to(DEVICE)
        gate.load_state_dict(ckpt["gate_state_dict"], strict=True)
        gate.eval()
        for param in gate.parameters():
            param.requires_grad_(False)
        gates.append(gate)
    return teacher, gates


def evaluate_all(frame, selection_ids, cal_ids, untouched_ids, teacher, gates, out):
    dataset = FullValidationDataset(frame)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    member_rows = []
    recipe_rows = []
    with torch.inference_mode():
        for idx, batch in enumerate(loader, start=1):
            degraded = batch["degraded"].to(DEVICE)
            target = batch["target"].to(DEVICE)
            mask = batch["mask"].to(DEVICE)
            condition = batch["condition"].to(DEVICE)
            baseline = teacher(degraded, condition)
            identity_error = masked_mae(degraded, target, mask)
            baseline_error = masked_mae(baseline, target, mask)
            alphas, adaptive_errors = [], []
            for member_id, gate in zip(MEMBER_IDS, gates):
                alpha_tensor = gate(degraded, condition).view(1, 1, 1, 1, 1)
                adaptive = torch.clamp(
                    degraded + alpha_tensor * (baseline - degraded), 0.0, 1.0
                )
                alpha = float(alpha_tensor.item())
                adaptive_error = masked_mae(adaptive, target, mask)
                alphas.append(alpha)
                adaptive_errors.append(adaptive_error)
                member_rows.append({
                    "member": member_id,
                    "participant_id": batch["participant_id"][0],
                    "degradation_type": batch["degradation_type"][0],
                    "severity": batch["severity"][0],
                    "alpha": alpha,
                    "identity_mae": identity_error,
                    "baseline_mae": baseline_error,
                    "adaptive_mae": adaptive_error,
                    "excess_mae_vs_baseline": adaptive_error - baseline_error,
                    "adaptive_better_than_baseline": bool(adaptive_error < baseline_error),
                })
            pid = batch["participant_id"][0]
            if pid in selection_ids:
                partition = "previous_checkpoint_selection_85"
            elif pid in cal_ids:
                partition = "previous_calibration_36"
            elif pid in untouched_ids:
                partition = "previously_untouched_validation_43"
            else:
                raise RuntimeError(f"Unassigned validation participant: {pid}")
            recipe_rows.append({
                "participant_id": pid,
                "validation_partition_history": partition,
                "degradation_type": batch["degradation_type"][0],
                "severity": batch["severity"][0],
                "alpha_mean": float(np.mean(alphas)),
                "alpha_std": float(np.std(alphas, ddof=1)),
                "adaptive_mae_mean": float(np.mean(adaptive_errors)),
                "adaptive_mae_std_members": float(np.std(adaptive_errors, ddof=1)),
                "identity_mae": identity_error,
                "baseline_mae": baseline_error,
                "excess_mae_vs_baseline": float(np.mean(adaptive_errors) - baseline_error),
                "ensemble_better_than_baseline": bool(np.mean(adaptive_errors) < baseline_error),
                "ensemble_better_than_identity": bool(np.mean(adaptive_errors) < identity_error),
            })
            if idx % 100 == 0 or idx == len(dataset):
                print(f"Evaluated {idx}/{len(dataset)} validation recipes")

    members = pd.DataFrame(member_rows)
    recipes = pd.DataFrame(recipe_rows)
    members.to_csv(out / "STAGE06C_ALL_VALIDATION_MEMBER_PREDICTIONS.csv", index=False)
    recipes.to_csv(out / "STAGE06C_ALL_VALIDATION_RECIPE_RESULTS.csv", index=False)

    participants = recipes.groupby(
        ["participant_id", "validation_partition_history"], as_index=False
    ).agg(
        recipes=("severity", "size"),
        alpha_mean=("alpha_mean", "mean"),
        alpha_disagreement_mean=("alpha_std", "mean"),
        adaptive_mae=("adaptive_mae_mean", "mean"),
        baseline_mae=("baseline_mae", "mean"),
        identity_mae=("identity_mae", "mean"),
        excess_mae_vs_baseline=("excess_mae_vs_baseline", "mean"),
        adaptive_better_than_baseline_recipes=("ensemble_better_than_baseline", "sum"),
    )
    participants.to_csv(out / "STAGE06C_ALL_VALIDATION_PARTICIPANT_RESULTS.csv", index=False)

    subgroup = participants.groupby("validation_partition_history", as_index=False).agg(
        participants=("participant_id", "nunique"),
        recipes=("recipes", "sum"),
        adaptive_mae_mean=("adaptive_mae", "mean"),
        baseline_mae_mean=("baseline_mae", "mean"),
        identity_mae_mean=("identity_mae", "mean"),
        excess_mae_mean=("excess_mae_vs_baseline", "mean"),
        alpha_mean=("alpha_mean", "mean"),
        alpha_disagreement_mean=("alpha_disagreement_mean", "mean"),
    )
    subgroup.to_csv(out / "STAGE06C_PARTITION_SUMMARY.csv", index=False)

    # Participant is the inferential unit; recipes are repeated measures.
    from scipy.stats import spearmanr
    def corr(x, y):
        a = pd.to_numeric(pd.Series(x), errors="coerce")
        b = pd.to_numeric(pd.Series(y), errors="coerce")
        ok = a.notna() & b.notna()
        if ok.sum() < 4 or a[ok].nunique() < 2 or b[ok].nunique() < 2:
            return {"rho": None, "p_value": None, "n": int(ok.sum())}
        r = spearmanr(a[ok], b[ok])
        return {"rho": float(r.statistic), "p_value": float(r.pvalue), "n": int(ok.sum())}

    summary = {
        "stage": "RASC-MRI Stage 6C full validation evaluation",
        "status": "COMPLETED",
        "created_local": datetime.now().isoformat(timespec="seconds"),
        "input_stage4b": str(STAGE4B),
        "input_stage6a_run": str(STAGE6A_RUN),
        "output_directory": str(out),
        "validation_recipes_evaluated": int(len(recipes)),
        "validation_participants_evaluated": int(participants.participant_id.nunique()),
        "member_prediction_rows": int(len(members)),
        "ensemble_members": 3,
        "participant_partition_counts": {
            "previous_checkpoint_selection": int(
                (participants.validation_partition_history == "previous_checkpoint_selection_85").sum()
            ),
            "previous_calibration": int(
                (participants.validation_partition_history == "previous_calibration_36").sum()
            ),
            "previously_untouched_validation": int(
                (participants.validation_partition_history == "previously_untouched_validation_43").sum()
            ),
        },
        "overall": {
            "adaptive_mae_mean": float(recipes.adaptive_mae_mean.mean()),
            "baseline_mae_mean": float(recipes.baseline_mae.mean()),
            "identity_mae_mean": float(recipes.identity_mae.mean()),
            "excess_mae_mean": float(recipes.excess_mae_vs_baseline.mean()),
            "adaptive_better_than_baseline_recipes": int(recipes.ensemble_better_than_baseline.sum()),
            "adaptive_better_than_identity_recipes": int(recipes.ensemble_better_than_identity.sum()),
            "alpha_mean": float(recipes.alpha_mean.mean()),
            "alpha_disagreement_mean": float(recipes.alpha_std.mean()),
        },
        "participant_level_correlations": {
            "alpha_disagreement_vs_adaptive_mae": corr(
                participants.alpha_disagreement_mean, participants.adaptive_mae),
            "alpha_disagreement_vs_excess_mae": corr(
                participants.alpha_disagreement_mean, participants.excess_mae_vs_baseline),
        },
        "partition_summary": subgroup.to_dict(orient="records"),
        "held_out_test_accessed": False,
        "models_retrained": False,
        "threshold_tuned": False,
        "risk_constraint_implemented": False,
        "formal_risk_guarantee": False,
        "clinical_safety_claim": False,
        "interpretation_limitations": [
            "All 164 participants belong to the development validation split, not the locked test split.",
            "85 selection and 36 calibration participants were previously used by Stage 6A.",
            "Only the 43 previously untouched validation participants are unused by Stage 6A selection/calibration.",
            "This is patch-level evaluation at one deterministic patch per participant/recipe, not full-volume inference.",
            "The Stage 4C resolution proxy clamp is intentionally unchanged.",
            "The ensemble alpha standard deviation is a disagreement proxy, not calibrated uncertainty.",
            "No anatomical tissue ground truth or clinical safety endpoint is used.",
        ],
    }
    with open(out / "STAGE06C_SUMMARY.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, allow_nan=False)
    return summary


def main():
    out = OUTPUT_ROOT / f"RUN_{stamp()}"
    out.mkdir(parents=True, exist_ok=False)
    print("=" * 76)
    print("RASC-MRI STAGE 6C — FULL VALIDATION EVALUATION (FROZEN MODELS)")
    print("=" * 76)
    print("Device:", DEVICE)
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
    validation, selection_ids, cal_ids, untouched_ids = load_inputs()
    print(
        f"Validated index: {len(validation)} recipes / "
        f"{validation.participant_id.nunique()} participants"
    )
    print(
        f"Historical groups: selection={len(selection_ids)}, "
        f"calibration={len(cal_ids)}, untouched={len(untouched_ids)}"
    )
    teacher, gates = load_models()
    summary = evaluate_all(
        validation, selection_ids, cal_ids, untouched_ids, teacher, gates, out
    )
    print(json.dumps(summary, indent=2))
    print(f"\nOUTPUT: {out}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nSTAGE 6C FAILED: {exc}")
        traceback.print_exc()
        raise
