
from __future__ import annotations

import os
import csv
import json
import random
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# RASC-MRI EXPERIMENT 01
# Controlled 3D T1 MRI Gaussian-denoising baseline
#
# This is a development experiment, NOT final TMI validation.
# Original source images and masks are read-only.
# ============================================================

# ============================================================
# CONFIGURABLE DATA AND OUTPUT PATHS
# ============================================================

ROOT = Path(
    os.environ.get(
        "RASC_MRI_DATA_ROOT",
        "PATH_TO_YOUR_MRI_DATA_ROOT"
    )
)

N4_DIR = (
    ROOT / "03_PREPROCESSED" / "04_N4_PILOT"
    / "CORRECTED_IMAGES"
)

MASK_DIR = (
    ROOT / "03_PREPROCESSED" / "06_SYNTHSTRIP_PILOT"
    / "BRAIN_MASKS"
)

OUTPUT_ROOT = Path(
    os.environ.get(
        "RASC_MRI_OUTPUT_ROOT",
        "PATH_TO_YOUR_EXPERIMENT_OUTPUT_ROOT"
    )
)

RUN_NAME = time.strftime("EXP01_%Y%m%d_%H%M%S")
RUN_DIR = OUTPUT_ROOT / "04_BASELINE_MODELS" / RUN_NAME
PATCH_SIZE = 32
EPOCHS = 20
PATCHES_PER_SUBJECT_PER_EPOCH = 4
VALIDATION_PATCHES = 8
TEST_PATCHES = 16

CHANNELS = 8
LEARNING_RATE = 1e-3
NOISE_SIGMA_MIN = 0.03
NOISE_SIGMA_MAX = 0.10
TEST_NOISE_SIGMA = 0.06

SEED = 20261227
TRAIN_FRACTION = 0.70
VALIDATION_FRACTION = 0.15

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# REPRODUCIBILITY
# ============================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

torch.set_num_threads(2)

if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


# ============================================================
# OUTPUT DIRECTORIES
# ============================================================

RUN_DIR.mkdir(parents=True, exist_ok=True)
(RUN_DIR / "CHECKPOINTS").mkdir(exist_ok=True)
(RUN_DIR / "RESULTS").mkdir(exist_ok=True)


def log(message):
    print(message, flush=True)


# ============================================================
# DATA DISCOVERY
# ============================================================

def discover_participants():

    if not N4_DIR.exists():
        raise FileNotFoundError(
            f"N4 directory not found:\n{N4_DIR}"
        )

    if not MASK_DIR.exists():
        raise FileNotFoundError(
            f"SynthStrip pilot mask directory not found:\n{MASK_DIR}"
        )

    records = []

    for image_path in sorted(
        N4_DIR.glob("ABIDE_*_T1w_RAS_1mm_N4.nii.gz")
    ):

        subject_id = image_path.name.split("_T1w_")[0]

        mask_path = (
            MASK_DIR / f"{subject_id}_T1w_brain_mask.nii.gz"
        )

        if not mask_path.exists():
            continue

        records.append({
            "subject_id": subject_id,
            "image_path": image_path,
            "mask_path": mask_path,
        })

    if len(records) == 0:
        raise RuntimeError(
            "No matching N4-corrected images and pilot brain masks found.\n"
            f"N4 directory: {N4_DIR}\n"
            f"Mask directory: {MASK_DIR}"
        )

    return records


# ============================================================
# PARTICIPANT-LEVEL SPLIT
# ============================================================

def make_split(records):

    rng = random.Random(SEED)

    shuffled = records.copy()
    rng.shuffle(shuffled)

    n = len(shuffled)

    n_train = int(round(n * TRAIN_FRACTION))
    n_val = int(round(n * VALIDATION_FRACTION))

    train = shuffled[:n_train]
    val = shuffled[n_train:n_train + n_val]
    test = shuffled[n_train + n_val:]

    if len(train) == 0 or len(val) == 0 or len(test) == 0:
        raise RuntimeError("Invalid participant split.")

    return train, val, test


def save_split(train, val, test):

    path = RUN_DIR / "PARTICIPANT_SPLIT.csv"

    with open(path, "w", newline="", encoding="utf-8") as f:

        writer = csv.writer(f)

        writer.writerow([
            "subject_id",
            "split",
            "n4_image_path",
            "brain_mask_path",
        ])

        for split_name, group in [
            ("TRAIN", train),
            ("VALIDATION", val),
            ("TEST", test),
        ]:

            for record in group:

                writer.writerow([
                    record["subject_id"],
                    split_name,
                    str(record["image_path"]),
                    str(record["mask_path"]),
                ])

    return path


# ============================================================
# IMAGE LOADING AND NORMALIZATION
# ============================================================

def load_volume(record):

    image = nib.load(str(record["image_path"]))
    mask_image = nib.load(str(record["mask_path"]))

    if image.shape != mask_image.shape:
        raise RuntimeError(
            f"Image/mask shape mismatch: {record['subject_id']}\n"
            f"Image: {image.shape}\nMask: {mask_image.shape}"
        )

    if len(image.shape) != 3:
        raise RuntimeError(
            f"Expected 3D image: {record['subject_id']}"
        )

    if not np.allclose(
        image.affine,
        mask_image.affine,
        atol=1e-4
    ):
        raise RuntimeError(
            f"Image/mask affine mismatch: {record['subject_id']}"
        )

    volume = image.get_fdata(dtype=np.float32)
    mask = mask_image.get_fdata(dtype=np.float32)

    mask = (mask > 0.5).astype(np.float32)

    if not np.isfinite(volume).all():
        raise RuntimeError(
            f"Non-finite image values: {record['subject_id']}"
        )

    if mask.sum() < 1000:
        raise RuntimeError(
            f"Brain mask is empty or too small: {record['subject_id']}"
        )

    brain_values = volume[mask > 0]

    p1, p99 = np.percentile(brain_values, [1, 99])

    if p99 <= p1:
        raise RuntimeError(
            f"Invalid intensity range: {record['subject_id']}"
        )

    volume = (volume - p1) / (p99 - p1)
    volume = np.clip(volume, 0.0, 1.0)

    # Do not change the original NIfTI file.
    volume = volume.astype(np.float32)

    return volume, mask


# ============================================================
# PATCH EXTRACTION
# ============================================================

def extract_patch(volume, mask, center, patch_size):

    starts = []

    for axis in range(3):

        start = int(center[axis]) - patch_size // 2

        start = max(0, min(
            start,
            volume.shape[axis] - patch_size
        ))

        starts.append(start)

    slices = tuple(
        slice(start, start + patch_size)
        for start in starts
    )

    image_patch = volume[slices]
    mask_patch = mask[slices]

    if image_patch.shape != (
        patch_size, patch_size, patch_size
    ):
        raise RuntimeError("Unexpected patch dimensions.")

    return image_patch, mask_patch


def random_brain_patch(volume, mask, rng):

    coords = np.argwhere(mask > 0)

    if len(coords) == 0:
        raise RuntimeError("No brain voxels available.")

    for _ in range(100):

        center = coords[
            rng.integers(0, len(coords))
        ]

        patch, patch_mask = extract_patch(
            volume,
            mask,
            center,
            PATCH_SIZE
        )

        if patch_mask.mean() >= 0.05:
            return patch, patch_mask

    raise RuntimeError(
        "Could not extract a usable brain patch."
    )


# ============================================================
# SYNTHETIC GAUSSIAN NOISE
# ============================================================

def corrupt_gaussian(clean, sigma, rng):

    noise = rng.normal(
        0.0,
        sigma,
        size=clean.shape
    ).astype(np.float32)

    degraded = clean + noise

    return np.clip(degraded, 0.0, 1.0).astype(np.float32)


# ============================================================
# 3D RESIDUAL CNN
# ============================================================

class ResidualDenoisingCNN(nn.Module):

    def __init__(self, channels=8):

        super().__init__()

        self.network = nn.Sequential(

            nn.Conv3d(1, channels, 3, padding=1),
            nn.ReLU(inplace=True),

            nn.Conv3d(channels, channels, 3, padding=1),
            nn.ReLU(inplace=True),

            nn.Conv3d(channels, channels, 3, padding=1),
            nn.ReLU(inplace=True),

            nn.Conv3d(channels, 1, 3, padding=1),
        )

        # Start close to identity mapping.
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, x):

        predicted_residual = self.network(x)

        return torch.clamp(
            x + predicted_residual,
            0.0,
            1.0
        )


# ============================================================
# TENSOR CONVERSION
# ============================================================

def to_tensor(array):

    return torch.from_numpy(
        array[None, None].astype(np.float32)
    ).to(DEVICE)


# ============================================================
# MASKED LOSS
# ============================================================

def masked_l1(prediction, target, mask):

    error = torch.abs(prediction - target) * mask

    return error.sum() / torch.clamp(mask.sum(), min=1.0)


# ============================================================
# TRAINING
# ============================================================

def train_one_epoch(model, optimizer, train_records, epoch):

    model.train()

    rng = np.random.default_rng(SEED + epoch)

    total_loss = 0.0
    total_patches = 0

    for record in train_records:

        volume, mask = load_volume(record)

        for _ in range(PATCHES_PER_SUBJECT_PER_EPOCH):

            clean, patch_mask = random_brain_patch(
                volume,
                mask,
                rng
            )

            sigma = rng.uniform(
                NOISE_SIGMA_MIN,
                NOISE_SIGMA_MAX
            )

            degraded = corrupt_gaussian(
                clean,
                sigma,
                rng
            )

            x = to_tensor(degraded)
            y = to_tensor(clean)
            m = to_tensor(patch_mask)

            optimizer.zero_grad(set_to_none=True)

            prediction = model(x)

            loss = masked_l1(
                prediction,
                y,
                m
            )

            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss.")

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            optimizer.step()

            total_loss += float(loss.detach().cpu())
            total_patches += 1

            del x, y, m, prediction, loss

        del volume, mask

    return total_loss / max(total_patches, 1)


# ============================================================
# VALIDATION
# ============================================================

def evaluate_records(
    model,
    records,
    patches_per_subject,
    noise_sigma,
    seed
):

    model.eval()

    rng = np.random.default_rng(seed)

    results = []

    with torch.no_grad():

        for record in records:

            volume, mask = load_volume(record)

            patch_metrics = []

            for _ in range(patches_per_subject):

                clean, patch_mask = random_brain_patch(
                    volume,
                    mask,
                    rng
                )

                degraded = corrupt_gaussian(
                    clean,
                    noise_sigma,
                    rng
                )

                x = to_tensor(degraded)
                y = to_tensor(clean)
                m = to_tensor(patch_mask)

                prediction = model(x)

                valid = m > 0.5

                target_values = y[valid]
                input_values = x[valid]
                output_values = prediction[valid]

                input_mse = torch.mean(
                    (input_values - target_values) ** 2
                ).item()

                output_mse = torch.mean(
                    (output_values - target_values) ** 2
                ).item()

                input_rmse = np.sqrt(max(input_mse, 1e-12))
                output_rmse = np.sqrt(max(output_mse, 1e-12))

                input_psnr = 20.0 * np.log10(
                    1.0 / input_rmse
                )

                output_psnr = 20.0 * np.log10(
                    1.0 / output_rmse
                )

                target_range = (
                    target_values.max() -
                    target_values.min()
                ).item()

                target_range = max(target_range, 1e-6)

                input_nrmse = input_rmse / target_range
                output_nrmse = output_rmse / target_range

                patch_metrics.append({
                    "input_psnr": input_psnr,
                    "output_psnr": output_psnr,
                    "input_nrmse": input_nrmse,
                    "output_nrmse": output_nrmse,
                })

                del x, y, m, prediction

            results.append({
                "subject_id": record["subject_id"],
                "input_psnr": float(np.mean([
                    v["input_psnr"] for v in patch_metrics
                ])),
                "output_psnr": float(np.mean([
                    v["output_psnr"] for v in patch_metrics
                ])),
                "input_nrmse": float(np.mean([
                    v["input_nrmse"] for v in patch_metrics
                ])),
                "output_nrmse": float(np.mean([
                    v["output_nrmse"] for v in patch_metrics
                ])),
            })

            del volume, mask

    return results


# ============================================================
# CSV EXPORT
# ============================================================

def write_csv(path, rows):

    if not rows:
        return

    with open(path, "w", newline="", encoding="utf-8") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)


# ============================================================
# MAIN
# ============================================================

def main():

    log("=" * 70)
    log("RASC-MRI EXPERIMENT 01")
    log("CONTROLLED 3D MRI GAUSSIAN DENOISING BASELINE")
    log("=" * 70)

    log(f"Project root: {ROOT}")
    log(f"Output: {RUN_DIR}")
    log(f"Device: {DEVICE}")

    if torch.cuda.is_available():

        log(f"GPU: {torch.cuda.get_device_name(0)}")

        log(
            "GPU memory: "
            f"{torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GB"
        )

    records = discover_participants()

    log(f"Matching N4 image/mask pairs: {len(records)}")

    if len(records) != 40:

        log(
            "WARNING: Expected the historical 40-participant pilot. "
            "The number of matched pairs differs."
        )

    # Verify all image/mask pairs before training.
    verified = []

    for index, record in enumerate(records, start=1):

        volume, mask = load_volume(record)

        verified.append(record)

        log(
            f"Verified {index}/{len(records)}: "
            f"{record['subject_id']} "
            f"shape={volume.shape} "
            f"brain_voxels={int(mask.sum())}"
        )

        del volume, mask

    train_records, val_records, test_records = make_split(
        verified
    )

    train_ids = {r["subject_id"] for r in train_records}
    val_ids = {r["subject_id"] for r in val_records}
    test_ids = {r["subject_id"] for r in test_records}

    assert not (train_ids & val_ids)
    assert not (train_ids & test_ids)
    assert not (val_ids & test_ids)

    split_path = save_split(
        train_records,
        val_records,
        test_records
    )

    log("-" * 70)
    log(f"Training participants: {len(train_records)}")
    log(f"Validation participants: {len(val_records)}")
    log(f"Test participants: {len(test_records)}")
    log(f"Split file: {split_path}")
    log("-" * 70)

    model = ResidualDenoisingCNN(
        channels=CHANNELS
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=1e-5
    )

    history = []

    best_validation_loss = float("inf")

    for epoch in range(1, EPOCHS + 1):

        start = time.time()

        train_loss = train_one_epoch(
            model,
            optimizer,
            train_records,
            epoch
        )

        validation_results = evaluate_records(
            model,
            val_records,
            VALIDATION_PATCHES,
            TEST_NOISE_SIGMA,
            SEED + 10000 + epoch
        )

        validation_psnr = float(np.mean([
            r["output_psnr"]
            for r in validation_results
        ]))

        validation_nrmse = float(np.mean([
            r["output_nrmse"]
            for r in validation_results
        ]))

        validation_loss = validation_nrmse

        epoch_time = time.time() - start

        row = {
            "epoch": epoch,
            "train_l1": train_loss,
            "validation_psnr": validation_psnr,
            "validation_nrmse": validation_nrmse,
            "epoch_seconds": epoch_time,
        }

        history.append(row)

        log(
            f"Epoch {epoch:03d}/{EPOCHS} | "
            f"Train L1={train_loss:.6f} | "
            f"Val PSNR={validation_psnr:.3f} dB | "
            f"Val NRMSE={validation_nrmse:.6f} | "
            f"Time={epoch_time:.1f}s"
        )

        if validation_loss < best_validation_loss:

            best_validation_loss = validation_loss

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "validation_nrmse": validation_nrmse,
                    "configuration": {
                        "patch_size": PATCH_SIZE,
                        "channels": CHANNELS,
                        "noise_sigma_min": NOISE_SIGMA_MIN,
                        "noise_sigma_max": NOISE_SIGMA_MAX,
                        "seed": SEED,
                    },
                },
                RUN_DIR / "CHECKPOINTS" / "best_model.pt"
            )

    write_csv(
        RUN_DIR / "RESULTS" / "TRAINING_HISTORY.csv",
        history
    )

    # Load the best validation checkpoint.
    checkpoint = torch.load(
        RUN_DIR / "CHECKPOINTS" / "best_model.pt",
        map_location=DEVICE,
        weights_only=False
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    log("-" * 70)
    log("FINAL HELD-OUT TEST")
    log("-" * 70)

    test_results = evaluate_records(
        model,
        test_records,
        TEST_PATCHES,
        TEST_NOISE_SIGMA,
        SEED + 900000
    )

    write_csv(
        RUN_DIR / "RESULTS" / "HELD_OUT_TEST_RESULTS.csv",
        test_results
    )

    mean_input_psnr = float(np.mean([
        r["input_psnr"] for r in test_results
    ]))

    mean_output_psnr = float(np.mean([
        r["output_psnr"] for r in test_results
    ]))

    mean_input_nrmse = float(np.mean([
        r["input_nrmse"] for r in test_results
    ]))

    mean_output_nrmse = float(np.mean([
        r["output_nrmse"] for r in test_results
    ]))

    summary = {
        "experiment": "RASC_MRI_EXP01",
        "description": "Controlled synthetic Gaussian denoising baseline",
        "run_directory": str(RUN_DIR),
        "participants_total": len(verified),
        "train_participants": len(train_records),
        "validation_participants": len(val_records),
        "test_participants": len(test_records),
        "patch_size": PATCH_SIZE,
        "epochs": EPOCHS,
        "test_noise_sigma": TEST_NOISE_SIGMA,
        "best_epoch": checkpoint["epoch"],
        "test_input_psnr_db": mean_input_psnr,
        "test_output_psnr_db": mean_output_psnr,
        "test_input_nrmse": mean_input_nrmse,
        "test_output_nrmse": mean_output_nrmse,
        "psnr_improvement_db": mean_output_psnr - mean_input_psnr,
        "nrmse_reduction": mean_input_nrmse - mean_output_nrmse,
        "device": str(DEVICE),
        "research_status": "PILOT_BASELINE_ONLY",
        "selective_restoration_implemented": False,
        "anatomical_risk_constraint_implemented": False,
        "uncertainty_abstention_implemented": False,
        "independent_dataset_validation": False,
        "clinical_validation": False,
        "cohort_freeze_claimed": False,
    }

    with open(
        RUN_DIR / "RESULTS" / "EXPERIMENT_SUMMARY.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(summary, f, indent=2)

    log("=" * 70)
    log("EXPERIMENT 01 FINISHED")
    log("=" * 70)

    log(f"Best epoch: {checkpoint['epoch']}")

    log(
        f"Input PSNR: {mean_input_psnr:.3f} dB"
    )

    log(
        f"Restored PSNR: {mean_output_psnr:.3f} dB"
    )

    log(
        f"Input NRMSE: {mean_input_nrmse:.6f}"
    )

    log(
        f"Restored NRMSE: {mean_output_nrmse:.6f}"
    )

    log(
        f"PSNR improvement: "
        f"{mean_output_psnr - mean_input_psnr:.3f} dB"
    )

    log(f"Results saved in: {RUN_DIR}")

    log(
        "IMPORTANT: This experiment does not establish "
        "anatomical safety, selective-restoration novelty, "
        "or TMI readiness."
    )


if __name__ == "__main__":

    try:
        main()

    except Exception as exc:

        log("=" * 70)
        log("EXPERIMENT STOPPED")
        log(f"Reason: {type(exc).__name__}: {exc}")
        log("=" * 70)

        raise
