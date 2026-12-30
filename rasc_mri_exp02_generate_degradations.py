
from __future__ import annotations

import csv
import hashlib
import json
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import rasc_mri_degradation_ops_v2 as degradation_ops



# ============================================================
# RASC-MRI EXPERIMENT 02
# Controlled multi-degradation benchmark generation
#
# Reads original N4 images and SynthStrip masks.
# Does NOT modify source images or masks.
# Reuses the exact Experiment 01 participant split.
# ============================================================

PROJECT_ROOT = Path(r"D:\Risk-constrained-selective-restoration-of-3D-brain-MRI")
DATA_ROOT = Path(r"G:\QardNet_Project")
OUTPUT_ROOT = Path(r"G:\RASC_MRI_TMI\05_DEGRADATION_BENCHMARKS")

EXP01_DIR = (
    Path(r"G:\RASC_MRI_TMI\04_BASELINE_MODELS")
    / "EXP01_20261227_121325"
)

SPLIT_CSV = EXP01_DIR / "PARTICIPANT_SPLIT.csv"

N4_DIR = (
    DATA_ROOT / "03_PREPROCESSED" / "04_N4_PILOT"
    / "CORRECTED_IMAGES"
)

MASK_DIR = (
    DATA_ROOT / "03_PREPROCESSED" / "06_SYNTHSTRIP_PILOT"
    / "BRAIN_MASKS"
)

SEED = 20261228

RUN_DIR = OUTPUT_ROOT / time.strftime("EXP02_%Y%m%d_%H%M%S")

CLEAN_DIR = RUN_DIR / "CLEAN_REFERENCES"
DEGRADED_DIR = RUN_DIR / "DEGRADED_IMAGES"
RESULTS_DIR = RUN_DIR / "RESULTS"


# Each condition is generated independently.
CONDITIONS = {
    "gaussian_sigma_003": ("gaussian", 0.03),
    "gaussian_sigma_006": ("gaussian", 0.06),
    "gaussian_sigma_010": ("gaussian", 0.10),

    "rician_sigma_003": ("rician", 0.03),
    "rician_sigma_006": ("rician", 0.06),

    "gaussian_blur_sigma_06": ("blur", 0.6),
    "gaussian_blur_sigma_10": ("blur", 1.0),

    "resolution_downsample_2x": ("resolution", 2),
    "resolution_downsample_3x": ("resolution", 3),

    "bias_field_15pct": ("bias", 0.15),
    "bias_field_30pct": ("bias", 0.30),
}


def log(message):
    print(message, flush=True)


def sha256_file(path):
    digest = hashlib.sha256()

    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def participant_seed(subject_id, condition):
    value = f"{SEED}|{subject_id}|{condition}"
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


def load_split():
    if not SPLIT_CSV.is_file():
        raise FileNotFoundError(
            f"Experiment 01 split manifest not found: {SPLIT_CSV}"
        )

    with open(SPLIT_CSV, "r", newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))

    required = {
        "subject_id",
        "split",
        "n4_image_path",
        "brain_mask_path",
    }

    if not rows:
        raise RuntimeError("Participant split manifest is empty.")

    missing = required - set(rows[0].keys())

    if missing:
        raise RuntimeError(
            f"Missing split manifest columns: {sorted(missing)}"
        )

    ids = [row["subject_id"] for row in rows]

    if len(ids) != len(set(ids)):
        raise RuntimeError("Duplicate participant IDs in split manifest.")

    if len(rows) != 40:
        raise RuntimeError(
            f"Expected 40 pilot participants; found {len(rows)}."
        )

    split_counts = {}

    for row in rows:
        split = row["split"].strip().upper()

        if split not in {"TRAIN", "VALIDATION", "TEST"}:
            raise RuntimeError(
                f"Unexpected split for {row['subject_id']}: {split}"
            )

        split_counts[split] = split_counts.get(split, 0) + 1

    expected = {"TRAIN": 28, "VALIDATION": 6, "TEST": 6}

    if split_counts != expected:
        raise RuntimeError(
            f"Unexpected participant split: {split_counts}; "
            f"expected {expected}"
        )

    return rows


def load_and_normalize(row):
    subject_id = row["subject_id"]

    image_path = Path(row["n4_image_path"])
    mask_path = Path(row["brain_mask_path"])

    if not image_path.is_file():
        raise FileNotFoundError(image_path)

    if not mask_path.is_file():
        raise FileNotFoundError(mask_path)

    image = nib.load(str(image_path))
    mask_image = nib.load(str(mask_path))

    if image.shape != mask_image.shape:
        raise RuntimeError(f"Shape mismatch: {subject_id}")

    if len(image.shape) != 3:
        raise RuntimeError(f"Non-3D image: {subject_id}")

    if not np.allclose(image.affine, mask_image.affine, atol=1e-4):
        raise RuntimeError(f"Affine mismatch: {subject_id}")

    volume = image.get_fdata(dtype=np.float32)
    mask = mask_image.get_fdata(dtype=np.float32) > 0.5

    if not np.isfinite(volume).all():
        raise RuntimeError(f"Non-finite image values: {subject_id}")

    if mask.sum() < 1000:
        raise RuntimeError(f"Invalid brain mask: {subject_id}")

    brain_values = volume[mask]
    p1, p99 = np.percentile(brain_values, [1, 99])

    if not np.isfinite(p1) or not np.isfinite(p99) or p99 <= p1:
        raise RuntimeError(f"Invalid intensity range: {subject_id}")

    volume = (volume - p1) / (p99 - p1)
    volume = np.clip(volume, 0.0, 1.0).astype(np.float32)

    return volume, mask.astype(bool), image


def _apply_masked_shared(clean, mask, kind, params, rng):
    clean = np.asarray(clean, dtype=np.float32)
    mask = np.asarray(mask, dtype=bool)

    if clean.shape != mask.shape:
        raise ValueError("Image and brain mask shapes differ.")

    degraded = degradation_ops.apply_degradation(
        clean, kind, params, rng
    )

    output = clean.copy()
    output[mask] = degraded[mask]

    return np.clip(output, 0.0, 1.0).astype(np.float32)


def corrupt_gaussian(clean, mask, sigma, rng):
    output = clean.copy()

    noise = rng.normal(
        loc=0.0,
        scale=sigma,
        size=clean.shape
    ).astype(np.float32)

    output[mask] = clean[mask] + noise[mask]

    return np.clip(output, 0.0, 1.0).astype(np.float32)


def corrupt_rician(clean, mask, sigma, rng):
    output = clean.copy()

    noise_real = rng.normal(
        0.0, sigma, size=clean.shape
    ).astype(np.float32)

    noise_imag = rng.normal(
        0.0, sigma, size=clean.shape
    ).astype(np.float32)

    magnitude = np.sqrt(
        (clean + noise_real) ** 2 + noise_imag ** 2
    )

    output[mask] = magnitude[mask]

    return np.clip(output, 0.0, 1.0).astype(np.float32)


def corrupt_blur(clean, mask, sigma):
    blurred = gaussian_filter(
        clean,
        sigma=float(sigma)
    ).astype(np.float32)

    output = clean.copy()
    output[mask] = blurred[mask]

    return np.clip(output, 0.0, 1.0).astype(np.float32)


def corrupt_resolution(clean, mask, factor):
    factor = int(factor)

    # Anti-aliasing before downsampling.
    smoothed = gaussian_filter(
        clean,
        sigma=max(0.5, factor / 2.0)
    )

    reduced = zoom(
        smoothed,
        zoom=(1.0 / factor,) * 3,
        order=1
    )

    restored = zoom(
        reduced,
        zoom=(
            clean.shape[0] / reduced.shape[0],
            clean.shape[1] / reduced.shape[1],
            clean.shape[2] / reduced.shape[2],
        ),
        order=1
    )

    # Guarantee original array dimensions.
    restored = restored[
        :clean.shape[0],
        :clean.shape[1],
        :clean.shape[2]
    ]

    if restored.shape != clean.shape:
        raise RuntimeError("Resolution resampling shape error.")

    output = clean.copy()
    output[mask] = restored[mask]

    return np.clip(output, 0.0, 1.0).astype(np.float32)


def corrupt_bias_field(clean, mask, amplitude, rng):
    # Generate a smooth, spatially varying multiplicative field.
    random_field = rng.normal(
        0.0, 1.0, size=clean.shape
    ).astype(np.float32)

    smooth_field = gaussian_filter(
        random_field,
        sigma=(
            max(2, clean.shape[0] / 8),
            max(2, clean.shape[1] / 8),
            max(2, clean.shape[2] / 8),
        )
    )

    standard_deviation = float(smooth_field.std())

    if standard_deviation < 1e-8:
        raise RuntimeError("Bias-field generation failed.")

    smooth_field /= standard_deviation

    # Exponential field remains strictly positive.
    field = np.exp(float(amplitude) * smooth_field)

    # Normalize field to mean one inside the brain.
    field /= float(field[mask].mean())

    output = clean.copy()
    output[mask] = clean[mask] * field[mask]

    return np.clip(output, 0.0, 1.0).astype(np.float32)


def generate_degradation(clean, mask, kind, severity, rng):
    mapping = {
        "gaussian": lambda: corrupt_gaussian(
            clean, mask, severity, rng
        ),
        "rician": lambda: corrupt_rician(
            clean, mask, severity, rng
        ),
        "blur": lambda: corrupt_blur(
            clean, mask, severity
        ),
        "resolution": lambda: corrupt_resolution(
            clean, mask, severity
        ),
        "bias": lambda: corrupt_bias_field(
            clean, mask, severity, rng
        ),
    }

    if kind not in mapping:
        raise ValueError(f"Unknown degradation type: {kind}")

    return mapping[kind]()


def save_nifti(data, reference_image, output_path):
    header = reference_image.header.copy()
    header.set_data_dtype(np.float32)

    output_image = nib.Nifti1Image(
        data.astype(np.float32),
        reference_image.affine,
        header
    )

    output_image.set_qform(
        reference_image.get_qform(),
        code=int(reference_image.header["qform_code"])
    )

    output_image.set_sform(
        reference_image.get_sform(),
        code=int(reference_image.header["sform_code"])
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(output_image, str(output_path))


def main():
    log("=" * 70)
    log("RASC-MRI EXPERIMENT 02")
    log("CONTROLLED MULTI-DEGRADATION BENCHMARK")
    log("=" * 70)

    if not N4_DIR.is_dir() or not MASK_DIR.is_dir():
        raise FileNotFoundError(
            "Required N4 image or SynthStrip mask directory missing."
        )

    rows = load_split()

    CLEAN_DIR.mkdir(parents=True, exist_ok=False)
    DEGRADED_DIR.mkdir(parents=True, exist_ok=False)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    manifest = []
    participant_records = []

    for index, row in enumerate(rows, start=1):
        subject_id = row["subject_id"]
        split = row["split"].upper()

        log(f"[{index}/{len(rows)}] {subject_id} ({split})")

        clean, mask, reference = load_and_normalize(row)

        original_image = Path(row["n4_image_path"])
        original_mask = Path(row["brain_mask_path"])

        clean_path = CLEAN_DIR / f"{subject_id}_clean.nii.gz"

        save_nifti(clean, reference, clean_path)

        participant_records.append({
            "subject_id": subject_id,
            "split": split,
            "shape": list(clean.shape),
            "brain_voxels": int(mask.sum()),
            "image_sha256": sha256_file(original_image),
            "mask_sha256": sha256_file(original_mask),
            "clean_reference_path": str(clean_path),
        })

        for condition, specification in CONDITIONS.items():
            kind, severity = specification

            rng = np.random.default_rng(
                participant_seed(subject_id, condition)
            )

            degraded = generate_degradation(
                clean, mask, kind, severity, rng
            )

            condition_dir = DEGRADED_DIR / condition
            output_path = condition_dir / f"{subject_id}.nii.gz"

            save_nifti(degraded, reference, output_path)

            # Geometry and shape verification after saving.
            check = nib.load(str(output_path))

            if check.shape != reference.shape:
                raise RuntimeError(
                    f"Output shape mismatch: {subject_id}/{condition}"
                )

            if not np.allclose(
                check.affine, reference.affine, atol=1e-4
            ):
                raise RuntimeError(
                    f"Output affine mismatch: {subject_id}/{condition}"
                )

            manifest.append({
                "subject_id": subject_id,
                "split": split,
                "condition": condition,
                "degradation_type": kind,
                "severity": severity,
                "random_seed": participant_seed(subject_id, condition),
                "clean_reference_path": str(clean_path),
                "degraded_image_path": str(output_path),
                "source_image_path": str(original_image),
                "source_mask_path": str(original_mask),
                "output_shape": str(tuple(check.shape)),
                "geometry_verified": True,
            })

        del clean, mask, reference

    # Save provenance manifests.
    with open(
        RESULTS_DIR / "DEGRADATION_MANIFEST.csv",
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=list(manifest[0].keys())
        )
        writer.writeheader()
        writer.writerows(manifest)

    with open(
        RESULTS_DIR / "PARTICIPANT_PROVENANCE.csv",
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=list(participant_records[0].keys())
        )
        writer.writeheader()
        writer.writerows(participant_records)

    split_counts = {}

    for row in rows:
        key = row["split"].upper()
        split_counts[key] = split_counts.get(key, 0) + 1

    summary = {
        "experiment": "RASC_MRI_EXP02",
        "description": "Controlled multi-degradation benchmark generation",
        "run_directory": str(RUN_DIR),
        "participants_total": len(rows),
        "participant_split_counts": split_counts,
        "degradation_conditions": len(CONDITIONS),
        "degraded_volumes_generated": len(manifest),
        "clean_reference_volumes": len(participant_records),
        "expected_degraded_volumes": len(rows) * len(CONDITIONS),
        "all_geometry_checks_passed": all(
            item["geometry_verified"] for item in manifest
        ),
        "normalization": "Per-participant brain-mask 1st/99th percentile, clipped to [0,1]",
        "seed": SEED,
        "source_images_modified": False,
        "source_masks_modified": False,
        "training_performed": False,
        "restoration_performed": False,
        "research_status": "DEGRADATION_BENCHMARK_GENERATION",
    }

    with open(
        RESULTS_DIR / "EXPERIMENT02_SUMMARY.json",
        "w", encoding="utf-8"
    ) as stream:
        json.dump(summary, stream, indent=2)

    log("=" * 70)
    log("EXPERIMENT 02 GENERATION COMPLETED")
    log(json.dumps(summary, indent=2))
    log("=" * 70)


if __name__ == "__main__":
    main()
