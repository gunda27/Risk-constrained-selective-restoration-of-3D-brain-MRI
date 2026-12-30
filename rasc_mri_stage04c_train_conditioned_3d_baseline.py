
from pathlib import Path
from collections import OrderedDict
from datetime import datetime
import hashlib
import json
import random
import shutil
import traceback

import numpy as np
import pandas as pd
import nibabel as nib
from scipy.ndimage import gaussian_filter

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, RandomSampler


# ============================================================
# RASC-MRI STAGE 4C
# RESUME EPOCH 15 -> EPOCH 100
# ============================================================

PROJECT_ROOT = Path(
    r"D:\Risk-constrained-selective-restoration-of-3D-brain-MRI"
)

STAGE4B_ROOT = Path(
    r"G:\RASC_MRI_TMI\11_STAGE04B_MULTIDEGRADATION_INDEX"
    r"\RUN_20261228_145827"
)

RESUME_CHECKPOINT = Path(
    r"G:\RASC_MRI_TMI\12_STAGE04C_CONDITIONED_BASELINE"
    r"\RUN_20261228_154201"
    r"\BEST_VALIDATION_MODEL.pt"
)

OUTPUT_ROOT = Path(
    r"G:\RASC_MRI_TMI\12_STAGE04C_CONDITIONED_BASELINE"
    r"\RUN_RESUME_EPOCH15_TO_100"
)

OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)


# ============================================================
# CONFIGURATION
# ============================================================

PATCH_SIZE = 32
CONTEXT_SIZE = 40

RESUME_FROM_EPOCH = 15
TARGET_EPOCHS = 100
STEPS_PER_EPOCH = 400
BATCH_SIZE = 1

LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-5

BASE_SEED = 20261228
CACHE_SIZE = 4

EXPECTED_TRAINING_RECIPES = 8481
EXPECTED_VALIDATION_RECIPES = 220

EXPECTED_TRAINING_PARTICIPANTS = 771
EXPECTED_VALIDATION_PARTICIPANTS = 121

EXPECTED_VALIDATION_GROUPS = 11
EXPECTED_RECIPES_PER_VALIDATION_GROUP = 20

DEGRADATION_TYPES = [
    "gaussian_noise",
    "rician_noise",
    "gaussian_blur",
    "resolution_proxy",
    "bias_field",
]

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


set_seed(BASE_SEED)


# ============================================================
# UTILITIES
# ============================================================

def find_column(df, candidates, required=True):
    for name in candidates:
        if name in df.columns:
            return name

    if required:
        raise ValueError(
            f"Could not find columns {candidates}. "
            f"Available columns: {list(df.columns)}"
        )

    return None


def parse_parameters(value):
    if isinstance(value, dict):
        return value

    if value is None:
        return {}

    if isinstance(value, float) and np.isnan(value):
        return {}

    try:
        result = json.loads(str(value))
        if isinstance(result, dict):
            return result
    except Exception:
        pass

    return {}


def stable_seed(*parts):
    value = "|".join(str(x) for x in parts)
    digest = hashlib.sha256(
        value.encode("utf-8")
    ).hexdigest()

    return int(digest[:8], 16)


def resolve_path(value):
    if value is None or pd.isna(value):
        raise ValueError("Required image or mask path is missing.")

    path = Path(str(value))

    if not path.exists():
        raise FileNotFoundError(path)

    return path


def normalize_identifier(df):
    if "participant_id" not in df.columns:
        if "subject_id" in df.columns:
            df.rename(
                columns={"subject_id": "participant_id"},
                inplace=True,
            )
        else:
            raise ValueError(
                "participant_id/subject_id column is missing."
            )

    df["participant_id"] = (
        df["participant_id"].astype(str).str.strip()
    )

    return df


# ============================================================
# LOAD AND AUDIT STAGE 4B
# ============================================================

def load_stage4b():

    print("\n" + "=" * 70)
    print("LOADING STAGE 4B DATA")
    print("=" * 70)

    participant_file = (
        STAGE4B_ROOT
        / "STAGE04B_DEVELOPMENT_PARTICIPANT_INDEX.csv"
    )

    recipe_file = (
        STAGE4B_ROOT
        / "STAGE04B_DEGRADATION_RECIPES.csv"
    )

    validation_file = (
        STAGE4B_ROOT
        / "STAGE04B_BALANCED_VALIDATION_SAMPLE.csv"
    )

    for path in [
        participant_file,
        recipe_file,
        validation_file,
    ]:
        if not path.exists():
            raise FileNotFoundError(path)

    participants = pd.read_csv(participant_file)
    recipes = pd.read_csv(recipe_file)
    validation = pd.read_csv(validation_file)

    print("Participant index rows:", len(participants))
    print("Training recipe source rows:", len(recipes))
    print("Validation sample rows:", len(validation))

    participants = normalize_identifier(participants)
    recipes = normalize_identifier(recipes)
    validation = normalize_identifier(validation)

    for df in [recipes, validation]:

        for column in ["degradation_type", "severity"]:
            if column not in df.columns:
                raise ValueError(
                    f"Required column missing: {column}"
                )

        df["degradation_type"] = (
            df["degradation_type"]
            .astype(str).str.strip().str.lower()
        )

        df["severity"] = (
            df["severity"]
            .astype(str).str.strip().str.lower()
        )

    image_col = find_column(
        participants,
        [
            "image_path",
            "t1_path",
            "t1w_path",
            "stripped_image_path",
            "brain_image_path",
        ],
    )

    mask_col = find_column(
        participants,
        [
            "mask_path",
            "brain_mask_path",
            "brainmask_path",
        ],
    )

    split_col = find_column(
        participants,
        ["split", "existing_split"],
    )

    participants = participants.rename(
        columns={
            image_col: "image_path",
            mask_col: "mask_path",
            split_col: "participant_split",
        }
    )

    if participants["participant_id"].duplicated().any():
        raise ValueError(
            "Duplicate participant IDs in participant index."
        )

    for name, df in [
        ("Training", recipes),
        ("Validation", validation),
    ]:
        if df["severity"].isin(
            ["", "nan", "none"]
        ).any():
            raise ValueError(
                f"{name} data contain invalid severity values."
            )

    unknown_training = (
        set(recipes["degradation_type"].unique())
        - set(DEGRADATION_TYPES)
    )

    unknown_validation = (
        set(validation["degradation_type"].unique())
        - set(DEGRADATION_TYPES)
    )

    if unknown_training:
        raise ValueError(
            f"Unknown training degradation types: {unknown_training}"
        )

    if unknown_validation:
        raise ValueError(
            f"Unknown validation degradation types: {unknown_validation}"
        )

    # Training recipes
    train = recipes.copy()

    if "split" in train.columns:
        train = train[
            train["split"].astype(str).str.strip().str.lower()
            == "train"
        ].copy()

    participant_columns = [
        "participant_id",
        "image_path",
        "mask_path",
        "participant_split",
    ]

    train = train.merge(
        participants[participant_columns],
        on="participant_id",
        how="left",
        validate="many_to_one",
    )

    # Validation recipes
    validation = validation.merge(
        participants[participant_columns],
        on="participant_id",
        how="left",
        validate="many_to_one",
    )

    for name, df in [
        ("Training", train),
        ("Validation", validation),
    ]:
        if df["image_path"].isna().any():
            raise ValueError(
                f"{name} recipes contain unmatched participants."
            )

        if df["mask_path"].isna().any():
            raise ValueError(
                f"{name} recipes contain missing masks."
            )

    if len(train) != EXPECTED_TRAINING_RECIPES:
        raise ValueError(
            f"Expected {EXPECTED_TRAINING_RECIPES} training recipes, "
            f"found {len(train)}."
        )

    if len(validation) != EXPECTED_VALIDATION_RECIPES:
        raise ValueError(
            f"Expected {EXPECTED_VALIDATION_RECIPES} validation recipes, "
            f"found {len(validation)}."
        )

    # Validation balance: 11 degradation/severity groups.
    group_counts = (
        validation.groupby(
            ["degradation_type", "severity"],
            dropna=False,
        )
        .size()
        .reset_index(name="recipe_count")
        .sort_values(["degradation_type", "severity"])
        .reset_index(drop=True)
    )

    print("\nValidation type × severity distribution:")
    print(group_counts.to_string(index=False))

    if len(group_counts) != EXPECTED_VALIDATION_GROUPS:
        raise ValueError(
            f"Expected {EXPECTED_VALIDATION_GROUPS} validation groups, "
            f"found {len(group_counts)}."
        )

    if not (
        group_counts["recipe_count"]
        == EXPECTED_RECIPES_PER_VALIDATION_GROUP
    ).all():
        raise ValueError(
            "Validation sample is not balanced. "
            f"Expected {EXPECTED_RECIPES_PER_VALIDATION_GROUP} "
            "recipes per group."
        )

    duplicate_columns = [
        "participant_id",
        "degradation_type",
        "severity",
    ]

    if validation.duplicated(
        subset=duplicate_columns
    ).any():
        raise ValueError(
            "Duplicate participant/degradation/severity "
            "validation records found."
        )

    train_ids = set(train["participant_id"].unique())
    validation_ids = set(validation["participant_id"].unique())

    overlap = train_ids.intersection(validation_ids)

    if overlap:
        raise ValueError(
            f"Training/validation overlap: {len(overlap)} participants."
        )

    if len(train_ids) != EXPECTED_TRAINING_PARTICIPANTS:
        raise ValueError(
            f"Expected {EXPECTED_TRAINING_PARTICIPANTS} training "
            f"participants, found {len(train_ids)}."
        )

    if len(validation_ids) != EXPECTED_VALIDATION_PARTICIPANTS:
        raise ValueError(
            f"Expected {EXPECTED_VALIDATION_PARTICIPANTS} validation "
            f"participants, found {len(validation_ids)}."
        )

    if not (
        train["participant_split"]
        .astype(str).str.strip().str.lower()
        == "train"
    ).all():
        raise ValueError(
            "Non-training participant found in training data."
        )

    if not (
        validation["participant_split"]
        .astype(str).str.strip().str.lower()
        == "validation"
    ).all():
        raise ValueError(
            "Non-validation participant found in validation data."
        )

    print("\nChecking image and mask paths...")

    for name, df in [
        ("Training", train),
        ("Validation", validation),
    ]:
        unique_pairs = df[
            ["image_path", "mask_path"]
        ].drop_duplicates()

        for _, row in unique_pairs.iterrows():
            resolve_path(row["image_path"])
            resolve_path(row["mask_path"])

        print(
            f"{name} unique image/mask pairs checked: "
            f"{len(unique_pairs)}"
        )

    group_dictionary = {}

    for _, row in group_counts.iterrows():
        key = (
            f"{row['degradation_type']}|{row['severity']}"
        )
        group_dictionary[key] = int(row["recipe_count"])

    audit = {
        "stage": "RASC-MRI Stage 4C",
        "stage4b_root": str(STAGE4B_ROOT),
        "training_recipes": int(len(train)),
        "validation_recipes": int(len(validation)),
        "training_participants": int(len(train_ids)),
        "validation_participants": int(len(validation_ids)),
        "validation_degradation_types": int(
            validation["degradation_type"].nunique()
        ),
        "validation_degradation_severity_groups": int(
            len(group_counts)
        ),
        "validation_group_counts": group_dictionary,
        "participant_overlap": int(len(overlap)),
        "held_out_test_used": False,
        "audit_passed": True,
    }

    with open(
        OUTPUT_ROOT / "STAGE04C_INPUT_AUDIT.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(audit, f, indent=2)

    print("\nStage 4B input integrity checks PASSED.")

    return (
        train.reset_index(drop=True),
        validation.reset_index(drop=True),
    )


# ============================================================
# INTENSITY NORMALIZATION
# ============================================================

def normalize_volume(volume, mask):

    volume = np.asarray(volume, dtype=np.float32)
    mask = np.asarray(mask) > 0

    values = volume[mask]

    if values.size == 0:
        raise ValueError("Empty brain mask.")

    if not np.isfinite(values).all():
        raise ValueError(
            "Non-finite values inside brain mask."
        )

    low = np.percentile(values, 0.5)
    high = np.percentile(values, 99.5)

    if high <= low:
        raise ValueError("Invalid intensity range.")

    volume = (volume - low) / (high - low)
    volume = np.clip(volume, 0.0, 1.0)
    volume[~np.isfinite(volume)] = 0.0

    return (
        volume.astype(np.float32),
        mask.astype(np.float32),
    )


# ============================================================
# DEGRADATION FUNCTIONS
# ============================================================

def apply_gaussian_noise(image, params, rng):

    sigma = float(
        params.get("sigma", params.get("noise_sigma", 0.05))
    )

    noise = rng.normal(
        0.0, sigma, image.shape
    ).astype(np.float32)

    return np.clip(
        image + noise, 0.0, 1.0
    ).astype(np.float32)


def apply_rician_noise(image, params, rng):

    sigma = float(
        params.get("sigma", params.get("noise_sigma", 0.05))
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
        params.get("sigma", params.get("sigma_mm", 1.0))
    )

    return gaussian_filter(
        image,
        sigma=max(0.1, sigma),
    ).clip(0.0, 1.0).astype(np.float32)


def apply_resolution_proxy(image, params, rng):

    factor = float(
        params.get(
            "factor",
            params.get("downsample_factor", 0.5),
        )
    )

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
            params.get("bias_strength", 0.25),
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
# CONDITION VECTOR
# ============================================================

def make_condition(degradation_type, severity):

    condition = np.zeros(6, dtype=np.float32)

    if degradation_type not in DEGRADATION_TYPES:
        raise ValueError(
            f"Unknown degradation type: {degradation_type}"
        )

    condition[
        DEGRADATION_TYPES.index(degradation_type)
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
# DATASET
# ============================================================

class RestorationPatchDataset(Dataset):

    def __init__(self, dataframe, training=True):

        self.df = dataframe.reset_index(drop=True)
        self.training = training
        self.cache = OrderedDict()

    def __len__(self):
        return len(self.df)

    def load_volume(self, image_path, mask_path):

        key = (str(image_path), str(mask_path))

        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]

        image_nii = nib.load(str(image_path))
        mask_nii = nib.load(str(mask_path))

        if image_nii.shape != mask_nii.shape:
            raise ValueError(
                f"Image/mask shape mismatch: {image_path}"
            )

        if not np.allclose(
            image_nii.affine,
            mask_nii.affine,
            atol=1e-4,
        ):
            raise ValueError(
                f"Image/mask affine mismatch: {image_path}"
            )

        image = image_nii.get_fdata(dtype=np.float32)
        mask = mask_nii.get_fdata(dtype=np.float32)

        image, mask = normalize_volume(image, mask)

        self.cache[key] = (image, mask)

        while len(self.cache) > CACHE_SIZE:
            self.cache.popitem(last=False)

        return image, mask

    def extract_patch(self, volume, mask, rng, participant_id):

        valid = np.argwhere(mask > 0)

        if len(valid) == 0:
            raise ValueError("No valid brain-mask voxels.")

        if self.training:
            center = valid[
                rng.integers(0, len(valid))
            ]
        else:
            center_index = (
                stable_seed(
                    "validation-center",
                    participant_id,
                    volume.shape,
                    len(valid),
                )
                % len(valid)
            )
            center = valid[center_index]

        half = CONTEXT_SIZE // 2

        starts = [
            int(center[d]) - half
            for d in range(3)
        ]

        ends = [
            starts[d] + CONTEXT_SIZE
            for d in range(3)
        ]

        pad_width = []

        for d in range(3):
            before = max(0, -starts[d])
            after = max(0, ends[d] - volume.shape[d])
            pad_width.append((before, after))

        padded_volume = np.pad(
            volume, pad_width, mode="constant"
        )

        padded_mask = np.pad(
            mask, pad_width, mode="constant"
        )

        starts = [
            starts[d] + pad_width[d][0]
            for d in range(3)
        ]

        slices = tuple(
            slice(starts[d], starts[d] + CONTEXT_SIZE)
            for d in range(3)
        )

        context = padded_volume[slices]
        context_mask = padded_mask[slices]

        offset = (CONTEXT_SIZE - PATCH_SIZE) // 2

        patch_slices = tuple(
            slice(offset, offset + PATCH_SIZE)
            for _ in range(3)
        )

        target = context[patch_slices]
        target_mask = context_mask[patch_slices]

        return context, target, target_mask

    def __getitem__(self, index):

        row = self.df.iloc[index]

        image_path = resolve_path(row["image_path"])
        mask_path = resolve_path(row["mask_path"])

        image, mask = self.load_volume(
            image_path, mask_path
        )

        if self.training:
            rng = np.random.default_rng(
                stable_seed(
                    BASE_SEED,
                    index,
                    random.randrange(0, 2**31),
                )
            )
        else:
            rng = np.random.default_rng(
                stable_seed(
                    row["participant_id"],
                    row["degradation_type"],
                    row["severity"],
                    BASE_SEED,
                )
            )

        context, target, target_mask = self.extract_patch(
            image,
            mask,
            rng,
            row["participant_id"],
        )

        params = parse_parameters(
            row.get("parameters_json", {})
        )

        degradation_type = (
            str(row["degradation_type"]).strip().lower()
        )

        degraded = apply_degradation(
            context,
            degradation_type,
            params,
            rng,
        )

        condition = make_condition(
            degradation_type,
            row["severity"],
        )

        offset = (CONTEXT_SIZE - PATCH_SIZE) // 2

        patch_slices = tuple(
            slice(offset, offset + PATCH_SIZE)
            for _ in range(3)
        )

        degraded_patch = degraded[patch_slices]

        return {
            "degraded": torch.from_numpy(
                degraded_patch[None].copy()
            ).float(),

            "target": torch.from_numpy(
                target[None].copy()
            ).float(),

            "mask": torch.from_numpy(
                target_mask[None].copy()
            ).float(),

            "condition": torch.from_numpy(
                condition.copy()
            ).float(),
        }


# ============================================================
# CHECKPOINT-COMPATIBLE RESIDUAL BLOCK
# ============================================================

class ResidualBlock3D(nn.Module):

    def __init__(self, channels=16):

        super().__init__()

        self.conv1 = nn.Conv3d(
            channels,
            channels,
            kernel_size=3,
            padding=1,
        )

        self.conv2 = nn.Conv3d(
            channels,
            channels,
            kernel_size=3,
            padding=1,
        )

        self.activation = nn.ReLU(inplace=True)

    def forward(self, x):

        residual = self.conv1(x)
        residual = self.activation(residual)
        residual = self.conv2(residual)

        return self.activation(x + residual)


# ============================================================
# CHECKPOINT-COMPATIBLE CONDITIONED MODEL
# ============================================================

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
            kernel_size=3,
            padding=1,
        )

        self.blocks = nn.Sequential(
            ResidualBlock3D(16),
            ResidualBlock3D(16),
            ResidualBlock3D(16),
            ResidualBlock3D(16),
        )

        self.output_conv = nn.Conv3d(
            16,
            1,
            kernel_size=3,
            padding=1,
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


# ============================================================
# LOSS AND METRICS
# ============================================================

def masked_l1_loss(prediction, target, mask):

    error = torch.abs(prediction - target) * mask
    denominator = mask.sum().clamp_min(1.0)

    return error.sum() / denominator


def calculate_metrics(prediction, target, mask):

    valid = mask > 0

    if valid.sum().item() == 0:
        return np.nan, np.nan

    pred = prediction[valid]
    truth = target[valid]

    mae = torch.mean(
        torch.abs(pred - truth)
    ).item()

    mse = torch.mean(
        torch.square(pred - truth)
    ).item()

    psnr = (
        100.0
        if mse <= 1e-10
        else 20.0 * np.log10(1.0 / np.sqrt(mse))
    )

    return float(mae), float(psnr)


# ============================================================
# VALIDATION
# ============================================================

@torch.no_grad()
def validate(model, loader):

    model.eval()

    losses = []
    maes = []
    psnrs = []

    for batch in loader:

        degraded = batch["degraded"].to(DEVICE)
        target = batch["target"].to(DEVICE)
        mask = batch["mask"].to(DEVICE)
        condition = batch["condition"].to(DEVICE)

        prediction = model(degraded, condition)

        loss = masked_l1_loss(
            prediction, target, mask
        )

        mae, psnr = calculate_metrics(
            prediction, target, mask
        )

        losses.append(float(loss.item()))
        maes.append(mae)
        psnrs.append(psnr)

    if not losses:
        raise RuntimeError("Validation loader produced no batches.")

    validation_l1 = float(np.mean(losses))
    validation_mae = float(np.nanmean(maes))
    validation_psnr = float(np.nanmean(psnrs))

    return {
        "validation_loss": validation_l1,
        "validation_l1": validation_l1,
        "validation_mae": validation_mae,
        "validation_psnr": validation_psnr,
        "validation_psnr_db": validation_psnr,
    }


# ============================================================
# CHECKPOINT ARCHITECTURE AUDIT
# ============================================================

def audit_checkpoint_architecture(model, checkpoint):

    if "model_state_dict" not in checkpoint:
        raise KeyError(
            "Checkpoint has no model_state_dict."
        )

    checkpoint_state = checkpoint["model_state_dict"]
    current_state = model.state_dict()

    checkpoint_keys = set(checkpoint_state.keys())
    current_keys = set(current_state.keys())

    missing = sorted(current_keys - checkpoint_keys)
    unexpected = sorted(checkpoint_keys - current_keys)

    shape_mismatches = []

    for key in sorted(checkpoint_keys.intersection(current_keys)):

        checkpoint_shape = tuple(
            checkpoint_state[key].shape
        )

        current_shape = tuple(
            current_state[key].shape
        )

        if checkpoint_shape != current_shape:
            shape_mismatches.append({
                "key": key,
                "checkpoint_shape": checkpoint_shape,
                "current_shape": current_shape,
            })

    print("\n" + "=" * 70)
    print("CHECKPOINT ARCHITECTURE AUDIT")
    print("=" * 70)

    print("Checkpoint parameter entries:", len(checkpoint_state))
    print("Current model parameter entries:", len(current_state))
    print("Missing keys:", len(missing))
    print("Unexpected keys:", len(unexpected))
    print("Shape mismatches:", len(shape_mismatches))

    if missing:
        print("\nMissing keys:")
        for key in missing:
            print(" ", key)

    if unexpected:
        print("\nUnexpected keys:")
        for key in unexpected:
            print(" ", key)

    if shape_mismatches:
        print("\nShape mismatches:")
        for item in shape_mismatches:
            print(item)

    if missing or unexpected or shape_mismatches:
        raise RuntimeError(
            "Checkpoint architecture audit FAILED. "
            "No training was started."
        )

    print("\nCHECKPOINT ARCHITECTURE AUDIT PASSED.")

    return True


# ============================================================
# CHECKPOINT METADATA AUDIT
# ============================================================

def audit_checkpoint_metadata(checkpoint):

    epoch = int(checkpoint.get("epoch", -1))

    if epoch != RESUME_FROM_EPOCH:
        raise ValueError(
            f"Expected epoch-{RESUME_FROM_EPOCH} checkpoint, "
            f"but checkpoint epoch is {epoch}."
        )

    saved_patch = checkpoint.get("patch_size")
    saved_context = checkpoint.get("context_size")

    # The original checkpoint records these as top-level fields.
    if saved_patch is not None and int(saved_patch) != PATCH_SIZE:
        raise ValueError(
            f"Checkpoint patch_size={saved_patch}; "
            f"current patch_size={PATCH_SIZE}."
        )

    if saved_context is not None and int(saved_context) != CONTEXT_SIZE:
        raise ValueError(
            f"Checkpoint context_size={saved_context}; "
            f"current context_size={CONTEXT_SIZE}."
        )

    saved_types = checkpoint.get("condition_types")

    if saved_types is not None:
        saved_types = list(saved_types)

        if saved_types != DEGRADATION_TYPES:
            raise ValueError(
                "Checkpoint condition_types do not match the "
                "current degradation-condition order.\n"
                f"Checkpoint: {saved_types}\n"
                f"Current:    {DEGRADATION_TYPES}"
            )

    print("\nCHECKPOINT METADATA AUDIT PASSED.")
    print("Checkpoint epoch:", epoch)
    print("Patch size:", saved_patch)
    print("Context size:", saved_context)
    print("Condition types:", saved_types)

    return epoch


# ============================================================
# LOAD EPOCH-15 CHECKPOINT
# ============================================================

def load_resume_checkpoint(model, optimizer):

    if not RESUME_CHECKPOINT.exists():
        raise FileNotFoundError(
            f"Resume checkpoint not found:\n{RESUME_CHECKPOINT}"
        )

    print("\n" + "=" * 70)
    print("LOADING EXISTING EPOCH-15 CHECKPOINT")
    print("=" * 70)

    print(RESUME_CHECKPOINT)

    checkpoint = torch.load(
        RESUME_CHECKPOINT,
        map_location=DEVICE,
        weights_only=False,
    )

    if not isinstance(checkpoint, dict):
        raise TypeError(
            "Checkpoint is not a dictionary."
        )

    # Metadata must match the intended resume configuration.
    start_epoch = audit_checkpoint_metadata(checkpoint)

    # Strict architecture audit.
    audit_checkpoint_architecture(model, checkpoint)

    # Strict model loading.
    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    print("Model state loaded strictly.")

    # Optimizer restoration is mandatory for a true resume.
    if "optimizer_state_dict" not in checkpoint:
        raise KeyError(
            "Checkpoint does not contain optimizer_state_dict. "
            "Cannot perform the requested true optimizer resume."
        )

    try:
        optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )
    except Exception as exc:
        raise RuntimeError(
            "Optimizer state restoration FAILED. "
            "Training has been stopped to avoid silently "
            "restarting the optimizer."
        ) from exc

    optimizer_loaded = True

    optimizer_state_count = len(
        checkpoint["optimizer_state_dict"].get("state", {})
    )

    print("Optimizer state restored successfully.")
    print("Optimizer state entries:", optimizer_state_count)

    if optimizer_state_count == 0:
        raise RuntimeError(
            "Optimizer state dictionary is empty. "
            "Cannot confirm a genuine optimizer resume."
        )

    # Recover the saved best validation metric.
    saved_best_loss = checkpoint.get(
        "best_validation_loss"
    )

    recovered_from = "best_validation_loss"

    if saved_best_loss is None:

        metrics = checkpoint.get(
            "validation_metrics", {}
        )

        if isinstance(metrics, dict):

            for key in (
                "validation_l1",
                "validation_loss",
                "validation_mae",
            ):
                value = metrics.get(key)

                if value is not None:
                    saved_best_loss = float(value)
                    recovered_from = (
                        f"validation_metrics.{key}"
                    )
                    break

    if saved_best_loss is None:
        raise ValueError(
            "Checkpoint has no recoverable validation loss."
        )

    saved_best_loss = float(saved_best_loss)

    if not np.isfinite(saved_best_loss):
        raise ValueError(
            "Checkpoint validation loss is not finite."
        )

    print("\nRESUME CHECKPOINT CONFIRMED")
    print("Checkpoint epoch:", start_epoch)
    print("Best validation L1 source:", recovered_from)
    print(
        f"Recovered best validation L1: {saved_best_loss:.12f}"
    )
    print("Optimizer restored:", optimizer_loaded)

    return (
        start_epoch,
        saved_best_loss,
        optimizer_loaded,
        checkpoint,
    )


# ============================================================
# SAVE CHECKPOINT
# ============================================================

def save_checkpoint(
    path,
    epoch,
    model,
    optimizer,
    best_validation_loss,
    validation_metrics,
):

    checkpoint = {
        "epoch": int(epoch),

        "model_state_dict": model.state_dict(),

        "optimizer_state_dict": optimizer.state_dict(),

        "best_validation_loss": float(
            best_validation_loss
        ),

        "validation_metrics": validation_metrics,

        "condition_types": list(DEGRADATION_TYPES),

        "patch_size": PATCH_SIZE,

        "context_size": CONTEXT_SIZE,

        "base_seed": BASE_SEED,

        "stage4b_root": str(STAGE4B_ROOT),

        "model_config": {
            "patch_size": PATCH_SIZE,
            "context_size": CONTEXT_SIZE,
            "condition_dimensions": 6,
            "degradation_types": DEGRADATION_TYPES,
            "input_channels": 9,
            "feature_channels": 16,
            "residual_blocks": 4,
            "condition_embedding_channels": 8,
        },

        "training_config": {
            "target_epochs": TARGET_EPOCHS,
            "steps_per_epoch": STEPS_PER_EPOCH,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "seed": BASE_SEED,
        },

        "resumed_from": str(RESUME_CHECKPOINT),

        "saved_at": datetime.now().isoformat(),
    }

    temporary_path = path.with_suffix(".tmp")

    torch.save(checkpoint, temporary_path)
    temporary_path.replace(path)


# ============================================================
# PROGRESS FILE
# ============================================================

def write_progress(
    status,
    start_epoch,
    current_epoch,
    best_validation_loss,
    latest_checkpoint,
    best_checkpoint,
):

    progress = {
        "stage": "RASC-MRI Stage 4C",
        "status": status,
        "starting_epoch": int(start_epoch),
        "current_epoch": int(current_epoch),
        "target_epoch": int(TARGET_EPOCHS),
        "completed_additional_epochs": int(
            current_epoch - start_epoch
        ),
        "remaining_epochs": int(
            max(0, TARGET_EPOCHS - current_epoch)
        ),
        "best_validation_loss": float(
            best_validation_loss
        ),
        "latest_checkpoint": str(latest_checkpoint),
        "best_checkpoint": str(best_checkpoint),
        "updated_at": datetime.now().isoformat(),
    }

    with open(
        OUTPUT_ROOT / "STAGE04C_PROGRESS.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(progress, f, indent=2)


# ============================================================
# MAIN TRAINING
# ============================================================

def main():

    print("=" * 70)
    print("RASC-MRI STAGE 4C")
    print("RESUME EPOCH 15 AND COMPLETE THROUGH EPOCH 100")
    print("=" * 70)

    print("Device:", DEVICE)

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
        print(
            "CUDA memory:",
            round(
                torch.cuda.get_device_properties(0).total_memory
                / (1024 ** 3),
                2,
            ),
            "GB",
        )

    # --------------------------------------------------------
    # LOAD DATA
    # --------------------------------------------------------

    train_df, validation_df = load_stage4b()

    print("\n" + "=" * 70)
    print("STAGE 4C DATA SUMMARY")
    print("=" * 70)

    print("Training recipes:", len(train_df))
    print("Validation recipes:", len(validation_df))

    print(
        "Training participants:",
        train_df["participant_id"].nunique(),
    )

    print(
        "Validation participants:",
        validation_df["participant_id"].nunique(),
    )

    # --------------------------------------------------------
    # DATASETS
    # --------------------------------------------------------

    train_dataset = RestorationPatchDataset(
        train_df,
        training=True,
    )

    validation_dataset = RestorationPatchDataset(
        validation_df,
        training=False,
    )

    sampler = RandomSampler(
        train_dataset,
        replacement=True,
        num_samples=STEPS_PER_EPOCH * BATCH_SIZE,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        sampler=sampler,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    if len(train_loader) != STEPS_PER_EPOCH:
        raise RuntimeError(
            f"Expected {STEPS_PER_EPOCH} training steps per epoch, "
            f"but DataLoader has {len(train_loader)}."
        )

    if len(validation_loader) != EXPECTED_VALIDATION_RECIPES:
        raise RuntimeError(
            "Validation loader length does not match "
            "the expected 220 recipes."
        )

    # --------------------------------------------------------
    # MODEL AND OPTIMIZER
    # --------------------------------------------------------

    model = ConditionedRestoration3D().to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    # The original epoch-15 checkpoint does not contain
    # scheduler state. A new scheduler is initialized here.
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=5,
        min_lr=1e-6,
    )

    # --------------------------------------------------------
    # RESUME CHECKPOINT
    # --------------------------------------------------------

    (
        start_epoch,
        best_validation_loss,
        optimizer_loaded,
        original_checkpoint,
    ) = load_resume_checkpoint(
        model,
        optimizer,
    )

    if start_epoch != RESUME_FROM_EPOCH:
        raise RuntimeError(
            f"Expected to resume from epoch {RESUME_FROM_EPOCH}, "
            f"but loaded epoch {start_epoch}."
        )

    if start_epoch >= TARGET_EPOCHS:
        raise ValueError(
            f"Checkpoint epoch {start_epoch} is already at or "
            f"beyond target epoch {TARGET_EPOCHS}."
        )

    remaining_epochs = TARGET_EPOCHS - start_epoch

    # --------------------------------------------------------
    # OUTPUT PATHS
    # --------------------------------------------------------

    history_file = (
        OUTPUT_ROOT
        / "STAGE04C_RESUMED_TRAINING_HISTORY.csv"
    )

    best_checkpoint = (
        OUTPUT_ROOT
        / "BEST_VALIDATION_MODEL_EPOCH100.pt"
    )

    latest_checkpoint = (
        OUTPUT_ROOT
        / "LATEST_RESUMED_MODEL.pt"
    )

    # --------------------------------------------------------
    # PRESERVE ORIGINAL CHECKPOINT
    # --------------------------------------------------------

    if not best_checkpoint.exists():

        shutil.copy2(
            RESUME_CHECKPOINT,
            best_checkpoint,
        )

        print(
            "\nOriginal epoch-15 checkpoint copied into "
            "the resume output directory as the initial best model."
        )

        print(
            "This copy will be replaced only if a later epoch "
            "achieves a better validation L1."
        )

    # --------------------------------------------------------
    # TRAINING CONFIGURATION SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("RESUMPTION CONFIGURATION")
    print("=" * 70)

    print("Starting checkpoint epoch:", start_epoch)
    print("Target total epochs:", TARGET_EPOCHS)
    print("Remaining epochs:", remaining_epochs)
    print("Steps per epoch:", STEPS_PER_EPOCH)

    print(
        "Additional optimizer steps:",
        remaining_epochs * STEPS_PER_EPOCH,
    )

    print(
        "Target cumulative optimizer steps:",
        TARGET_EPOCHS * STEPS_PER_EPOCH,
    )

    print("Patch size:", PATCH_SIZE)
    print("Context size:", CONTEXT_SIZE)
    print("Batch size:", BATCH_SIZE)

    print(
        f"Initial best validation L1: "
        f"{best_validation_loss:.12f}"
    )

    print("Optimizer state restored:", optimizer_loaded)
    print(
        "Scheduler state: NOT present in original checkpoint; "
        "new scheduler initialized."
    )

    print("\nTraining will execute epochs 16 through 100.")
    print("Epochs 1 through 15 will NOT be repeated.")

    # --------------------------------------------------------
    # HISTORY
    # --------------------------------------------------------

    history = []

    print("\n" + "=" * 70)
    print("STARTING RESUMED TRAINING")
    print("=" * 70)

    write_progress(
        "RUNNING",
        start_epoch,
        start_epoch,
        best_validation_loss,
        latest_checkpoint,
        best_checkpoint,
    )

    # --------------------------------------------------------
    # EPOCH LOOP: 16 THROUGH 100
    # --------------------------------------------------------

    for epoch in range(
        start_epoch + 1,
        TARGET_EPOCHS + 1,
    ):

        model.train()
        training_losses = []

        print(f"\nSTARTING EPOCH {epoch}/{TARGET_EPOCHS}")

        # ----------------------------------------------------
        # TRAINING BATCHES
        # ----------------------------------------------------

        for step, batch in enumerate(
            train_loader,
            start=1,
        ):

            degraded = batch["degraded"].to(DEVICE)
            target = batch["target"].to(DEVICE)
            mask = batch["mask"].to(DEVICE)
            condition = batch["condition"].to(DEVICE)

            optimizer.zero_grad(set_to_none=True)

            prediction = model(degraded, condition)

            loss = masked_l1_loss(
                prediction,
                target,
                mask,
            )

            if not torch.isfinite(loss):
                raise ValueError(
                    f"Non-finite training loss at "
                    f"epoch {epoch}, step {step}."
                )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0,
            )

            optimizer.step()

            training_losses.append(float(loss.item()))

            if step % 10 == 0:
                print(
                    f"Epoch {epoch:03d}/{TARGET_EPOCHS} "
                    f"Step {step:03d}/{STEPS_PER_EPOCH} "
                    f"Loss {loss.item():.6f}"
                )

        if len(training_losses) != STEPS_PER_EPOCH:
            raise RuntimeError(
                f"Epoch {epoch} completed "
                f"{len(training_losses)} steps; "
                f"expected {STEPS_PER_EPOCH}."
            )

        mean_training_loss = float(
            np.mean(training_losses)
        )

        # ----------------------------------------------------
        # VALIDATION
        # ----------------------------------------------------

        validation_metrics = validate(
            model,
            validation_loader,
        )

        validation_loss = float(
            validation_metrics["validation_l1"]
        )

        if not np.isfinite(validation_loss):
            raise ValueError(
                f"Non-finite validation L1 at epoch {epoch}."
            )

        scheduler.step(validation_loss)

        current_lr = float(
            optimizer.param_groups[0]["lr"]
        )

        # ----------------------------------------------------
        # UPDATE BEST VALIDATION LOSS
        # ----------------------------------------------------

        improved = (
            validation_loss < best_validation_loss
        )

        if improved:
            best_validation_loss = validation_loss

        # ----------------------------------------------------
        # HISTORY
        # ----------------------------------------------------

        record = {
            "epoch": int(epoch),
            "training_loss": mean_training_loss,
            "validation_loss": validation_loss,
            "validation_l1": validation_loss,
            "validation_mae": (
                validation_metrics["validation_mae"]
            ),
            "validation_psnr": (
                validation_metrics["validation_psnr"]
            ),
            "validation_psnr_db": (
                validation_metrics["validation_psnr_db"]
            ),
            "learning_rate": current_lr,
            "best_validation_loss": float(
                best_validation_loss
            ),
        }

        history.append(record)

        pd.DataFrame(history).to_csv(
            history_file,
            index=False,
        )

        # ----------------------------------------------------
        # PRINT METRICS
        # ----------------------------------------------------

        print("\n" + "=" * 70)
        print(f"EPOCH {epoch:03d}/{TARGET_EPOCHS} COMPLETED")
        print("=" * 70)

        print(
            f"Training loss: {mean_training_loss:.6f}"
        )

        print(
            f"Validation L1: {validation_loss:.6f}"
        )

        print(
            f"Validation MAE: "
            f"{validation_metrics['validation_mae']:.6f}"
        )

        print(
            f"Validation PSNR: "
            f"{validation_metrics['validation_psnr']:.4f} dB"
        )

        print(
            f"Learning rate: {current_lr:.8f}"
        )

        # ----------------------------------------------------
        # SAVE LATEST CHECKPOINT
        # ----------------------------------------------------

        save_checkpoint(
            path=latest_checkpoint,
            epoch=epoch,
            model=model,
            optimizer=optimizer,
            best_validation_loss=best_validation_loss,
            validation_metrics=validation_metrics,
        )

        # ----------------------------------------------------
        # SAVE BEST CHECKPOINT
        # ----------------------------------------------------

        if improved:

            save_checkpoint(
                path=best_checkpoint,
                epoch=epoch,
                model=model,
                optimizer=optimizer,
                best_validation_loss=best_validation_loss,
                validation_metrics=validation_metrics,
            )

            print("\nNEW BEST CHECKPOINT SAVED.")
            print("Epoch:", epoch)

            print(
                f"Best validation L1: "
                f"{best_validation_loss:.6f}"
            )

        else:

            print("\nNo improvement over previous best.")

            print(
                f"Best validation L1 remains: "
                f"{best_validation_loss:.6f}"
            )

        # ----------------------------------------------------
        # PROGRESS
        # ----------------------------------------------------

        write_progress(
            "RUNNING",
            start_epoch,
            epoch,
            best_validation_loss,
            latest_checkpoint,
            best_checkpoint,
        )

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    final_epoch = start_epoch + len(history)

    if final_epoch != TARGET_EPOCHS:
        raise RuntimeError(
            f"Training ended at epoch {final_epoch}, "
            f"not the target epoch {TARGET_EPOCHS}."
        )

    summary = {
        "stage": "RASC-MRI Stage 4C",

        "description": (
            "Resumed original conditioned 3D restoration baseline"
        ),

        "status": "COMPLETED",

        "completed_at": datetime.now().isoformat(),

        "device": str(DEVICE),

        "gpu": (
            torch.cuda.get_device_name(0)
            if torch.cuda.is_available()
            else None
        ),

        "resume_checkpoint": str(RESUME_CHECKPOINT),

        "resume_checkpoint_epoch": int(start_epoch),

        "optimizer_state_restored": bool(optimizer_loaded),

        "scheduler_state_restored": False,

        "scheduler_note": (
            "Original checkpoint did not contain scheduler state; "
            "scheduler was initialized at resume."
        ),

        "target_total_epochs": int(TARGET_EPOCHS),

        "additional_epochs_completed": int(len(history)),

        "final_epoch": int(final_epoch),

        "steps_per_epoch": int(STEPS_PER_EPOCH),

        "additional_optimizer_steps": int(
            len(history) * STEPS_PER_EPOCH
        ),

        "training_recipes": int(len(train_df)),

        "training_participants": int(
            train_df["participant_id"].nunique()
        ),

        "validation_recipes": int(len(validation_df)),

        "validation_participants": int(
            validation_df["participant_id"].nunique()
        ),

        "validation_degradation_types": int(
            validation_df["degradation_type"].nunique()
        ),

        "validation_degradation_severity_groups": int(
            validation_df.groupby(
                ["degradation_type", "severity"]
            ).ngroups
        ),

        "best_validation_loss": float(
            best_validation_loss
        ),

        "best_checkpoint": str(best_checkpoint),

        "latest_checkpoint": str(latest_checkpoint),

        "training_history": str(history_file),

        "held_out_test_used": False,

        "quality_aware_risk_constraint_implemented": False,

        "adaptive_restoration_strength_implemented": False,

        "uncertainty_estimation_implemented": False,

        "selective_abstention_implemented": False,

        "anatomical_preservation_evaluation_completed": False,
    }

    with open(
        OUTPUT_ROOT / "STAGE04C_RESUMED_SUMMARY.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(summary, f, indent=2)

    write_progress(
        "COMPLETED",
        start_epoch,
        final_epoch,
        best_validation_loss,
        latest_checkpoint,
        best_checkpoint,
    )

    print("\n" + "=" * 70)
    print("STAGE 4C RESUMED TRAINING COMPLETED")
    print("=" * 70)

    print("Starting checkpoint epoch:", start_epoch)
    print("Final epoch:", final_epoch)
    print("Additional epochs:", len(history))

    print(
        f"Best validation L1: "
        f"{best_validation_loss:.6f}"
    )

    print("\nBest checkpoint:", best_checkpoint)
    print("Latest checkpoint:", latest_checkpoint)
    print("Training history:", history_file)
    print("Output directory:", OUTPUT_ROOT)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    try:
        main()

    except Exception as exc:

        print("\n" + "=" * 70)
        print("STAGE 4C RESUMED TRAINING FAILED")
        print("=" * 70)

        print(f"{type(exc).__name__}: {exc}")
        traceback.print_exc()

        raise
