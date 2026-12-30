from pathlib import Path
from datetime import datetime
import hashlib
import json
import re
import sys

import numpy as np
import pandas as pd
import nibabel as nib


# ============================================================
# STAGE 4B: FULL-COHORT MULTI-DEGRADATION DATA INDEX
# ============================================================

DATA_ROOT = Path(r"G:\QardNet_Project")
RASC_ROOT = Path(r"G:\RASC_MRI_TMI")

STAGE4A2_ROOT = (
    RASC_ROOT
    / "10_STAGE04_RESTORATION_DATA_MANIFEST"
    / "RUN_4A2_20261228_140300"
)

OUTPUT_ROOT = RASC_ROOT / "11_STAGE04B_MULTIDEGRADATION_INDEX"

EXPECTED_PARTICIPANTS = 1099

EXPECTED_SPLITS = {
    "train": 771,
    "validation": 164,
    "test": 164,
}

BASE_SEED = 20261228

# Balanced validation sampling:
# 20 recipes from each degradation_type × severity group.
VALIDATION_SAMPLES_PER_CONDITION = 20

# E02 degradation conditions.
# These are synthetic experimental proxies,
# not scanner-calibrated models.
DEGRADATIONS = [
    ("gaussian_noise", "low", {"sigma": 0.03}),
    ("gaussian_noise", "medium", {"sigma": 0.06}),
    ("gaussian_noise", "high", {"sigma": 0.10}),

    ("rician_noise", "low", {"sigma": 0.03}),
    ("rician_noise", "medium", {"sigma": 0.06}),

    ("gaussian_blur", "low", {"sigma_mm": 0.6}),
    ("gaussian_blur", "high", {"sigma_mm": 1.0}),

    ("resolution_proxy", "low", {"factor": 2}),
    ("resolution_proxy", "high", {"factor": 3}),

    ("bias_field", "low", {"bias_log_amplitude": 0.15}),
    ("bias_field", "high", {"bias_log_amplitude": 0.30}),
]


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def stop(message):
    raise RuntimeError(message)


def normalized_name(value):
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def find_column(df, aliases, required=True):

    lookup = {
        normalized_name(c): c
        for c in df.columns
    }

    for alias in aliases:
        key = normalized_name(alias)

        if key in lookup:
            return lookup[key]

    if required:
        stop(
            "Could not identify required column.\n"
            f"Accepted names: {aliases}\n"
            f"Available columns: {list(df.columns)}"
        )

    return None


def locate_manifest(root):

    candidates = list(root.rglob("*.csv"))

    candidates = [
        p for p in candidates
        if "manifest" in p.name.lower()
        and "restoration" in p.name.lower()
        and "recovery_audit" not in p.name.lower()
        and "unresolved" not in p.name.lower()
    ]

    if not candidates:
        stop(
            "No updated restoration manifest CSV found in:\n"
            f"{root}"
        )

    preferred = [
        p for p in candidates
        if "updated" in p.name.lower()
        or "stage04a2" in p.name.lower()
        or "4a2" in p.name.lower()
    ]

    if len(preferred) == 1:
        return preferred[0]

    if len(candidates) == 1:
        return candidates[0]

    print("\nMultiple possible manifests found:")

    for p in candidates:
        print(" ", p)

    stop(
        "Manifest selection is ambiguous. "
        "Set the exact manifest path manually."
    )


def deterministic_seed(*parts):

    value = "|".join(str(x) for x in parts)

    digest = hashlib.sha256(
        value.encode("utf-8")
    ).hexdigest()

    return int(digest[:8], 16)


def resolve_path(value):

    if pd.isna(value) or not str(value).strip():
        return None

    p = Path(str(value).strip())

    if not p.is_absolute():
        p = DATA_ROOT / p

    return p


def inspect_pair(image_path, mask_path):

    if image_path is None or mask_path is None:
        return False, "EMPTY_PATH"

    if not image_path.is_file():
        return False, "IMAGE_MISSING"

    if not mask_path.is_file():
        return False, "MASK_MISSING"

    try:

        image = nib.load(str(image_path))
        mask = nib.load(str(mask_path))

        if len(image.shape) != 3 or len(mask.shape) != 3:
            return False, "NOT_3D"

        if image.shape != mask.shape:
            return False, "SHAPE_MISMATCH"

        if not np.allclose(
            image.affine,
            mask.affine,
            atol=1e-4,
            rtol=0
        ):
            return False, "AFFINE_MISMATCH"

        image_data = np.asarray(
            image.dataobj,
            dtype=np.float32
        )

        mask_data = np.asarray(
            mask.dataobj
        )

        if not np.isfinite(image_data).all():
            return False, "IMAGE_NONFINITE"

        if not np.isfinite(mask_data).all():
            return False, "MASK_NONFINITE"

        if np.count_nonzero(mask_data) == 0:
            return False, "EMPTY_MASK"

        unique_values = np.unique(mask_data)

        if not np.all(np.isin(unique_values, [0, 1])):
            return False, "MASK_NOT_BINARY"

        return True, "PASS"

    except Exception as exc:

        return False, "READ_ERROR: " + str(exc)


def validate_validation_sample(
    validation_df,
    validation_sample,
    expected_conditions
):
    """
    Validate balanced validation sampling.

    Requirements:
      - Every degradation_type × severity group exists.
      - Every group has at least the requested sample size.
      - Exactly 20 rows are selected per group.
      - Total sample rows equal number of groups × 20.
      - No duplicate participant-condition-severity records.
      - Required schema is preserved.
    """

    required_columns = [
        "participant_id",
        "split",
        "degradation_type",
        "severity",
        "seed",
        "parameters_json",
        "generation_mode",
        "clean_reference_available",
    ]

    print("\n" + "=" * 65)
    print("BALANCED VALIDATION SAMPLE AUDIT")
    print("=" * 65)

    # --------------------------------------------------------
    # Schema checks
    # --------------------------------------------------------

    missing_columns = [
        col for col in required_columns
        if col not in validation_sample.columns
    ]

    if missing_columns:
        stop(
            "Validation sample schema failure. "
            f"Missing columns: {missing_columns}"
        )

    if validation_sample.empty:
        stop("Validation sample is empty.")

    if not (validation_sample["split"] == "validation").all():
        stop(
            "Validation sample contains non-validation participants."
        )

    print("Schema check: PASS")
    print("Validation split check: PASS")

    # --------------------------------------------------------
    # Expected condition checks
    # --------------------------------------------------------

    expected_group_keys = {
        (degradation, severity)
        for degradation, severity, _ in DEGRADATIONS
    }

    actual_group_keys = set(
        zip(
            validation_df["degradation_type"],
            validation_df["severity"]
        )
    )

    if actual_group_keys != expected_group_keys:
        stop(
            "Validation condition mismatch.\n"
            f"Expected: {sorted(expected_group_keys)}\n"
            f"Actual: {sorted(actual_group_keys)}"
        )

    print(
        "Expected degradation groups:",
        len(expected_group_keys)
    )

    # --------------------------------------------------------
    # Per-group sample size checks
    # --------------------------------------------------------

    group_counts = (
        validation_sample
        .groupby(
            ["degradation_type", "severity"]
        )
        .size()
    )

    expected_group_count = len(expected_group_keys)

    if len(group_counts) != expected_group_count:
        stop(
            "Incorrect number of sampled condition groups. "
            f"Expected {expected_group_count}, "
            f"found {len(group_counts)}."
        )

    incorrect_groups = group_counts[
        group_counts != VALIDATION_SAMPLES_PER_CONDITION
    ]

    if not incorrect_groups.empty:
        stop(
            "Balanced validation sample group-size failure:\n"
            f"{incorrect_groups}"
        )

    # --------------------------------------------------------
    # Total row count check
    # --------------------------------------------------------

    expected_rows = (
        expected_group_count
        * VALIDATION_SAMPLES_PER_CONDITION
    )

    actual_rows = len(validation_sample)

    if actual_rows != expected_rows:
        stop(
            "Validation sample row-count mismatch. "
            f"Expected {expected_rows}, found {actual_rows}."
        )

    print("Expected validation sample rows:", expected_rows)
    print("Actual validation sample rows:", actual_rows)

    # --------------------------------------------------------
    # Duplicate checks
    # --------------------------------------------------------

    duplicate_columns = [
        "participant_id",
        "degradation_type",
        "severity",
    ]

    duplicate_count = int(
        validation_sample.duplicated(
            subset=duplicate_columns
        ).sum()
    )

    if duplicate_count:
        stop(
            "Duplicate participant-condition-severity records "
            f"detected: {duplicate_count}"
        )

    print("Duplicate participant-condition records: 0")

    # --------------------------------------------------------
    # Participant availability check
    # --------------------------------------------------------

    available_participants = set(
        validation_df["participant_id"].astype(str)
    )

    sampled_participants = set(
        validation_sample["participant_id"].astype(str)
    )

    unexpected_participants = (
        sampled_participants - available_participants
    )

    if unexpected_participants:
        stop(
            "Validation sample contains participants "
            "not present in the validation recipe index."
        )

    print(
        "Unique participants in balanced sample:",
        len(sampled_participants)
    )

    # --------------------------------------------------------
    # Diagnostics
    # --------------------------------------------------------

    print("\nSample counts by degradation condition:")

    print(
        group_counts
        .reset_index(name="sample_count")
        .to_string(index=False)
    )

    print("\nValidation sample audit: PASS")

    return {
        "expected_validation_sample_rows": int(expected_rows),
        "actual_validation_sample_rows": int(actual_rows),
        "validation_condition_groups": int(expected_group_count),
        "samples_per_condition": int(
            VALIDATION_SAMPLES_PER_CONDITION
        ),
        "unique_validation_sample_participants": int(
            len(sampled_participants)
        ),
        "duplicate_condition_records": int(duplicate_count),
        "schema_check": "PASS",
        "balanced_group_check": "PASS",
        "row_count_check": "PASS",
        "participant_membership_check": "PASS",
        "overall_validation_sample_status": "PASS",
    }


# ============================================================
# MAIN
# ============================================================

def main():

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    output_dir = (
        OUTPUT_ROOT
        / f"RUN_{timestamp}"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=False
    )

    manifest_path = locate_manifest(STAGE4A2_ROOT)

    print("=" * 65)
    print("RASC-MRI STAGE 4B")
    print("FULL-COHORT MULTI-DEGRADATION INDEX")
    print("=" * 65)

    print("Input manifest:", manifest_path)
    print("Output:", output_dir)

    df = pd.read_csv(manifest_path)

    # --------------------------------------------------------
    # Identify manifest columns
    # --------------------------------------------------------

    participant_col = find_column(
        df,
        [
            "participant_id",
            "subject_id",
            "participant",
            "subject"
        ]
    )

    split_col = find_column(
        df,
        [
            "split",
            "data_split",
            "dataset_split",
            "existing_split"
        ]
    )

    image_col = find_column(
        df,
        [
            "structural_image_path",
            "image_path",
            "stripped_image_path",
            "nifti_path",
            "image_file"
        ]
    )

    mask_col = find_column(
        df,
        [
            "brain_mask_path",
            "mask_path",
            "brainmask_path",
            "mask_file"
        ]
    )

    status_col = find_column(
        df,
        [
            "readiness_status",
            "pipeline_status",
            "status"
        ],
        required=False
    )

    print("\nDetected columns:")

    print("Participant:", participant_col)
    print("Split:", split_col)
    print("Image:", image_col)
    print("Mask:", mask_col)
    print("Status:", status_col)

    df[participant_col] = (
        df[participant_col]
        .astype(str)
        .str.strip()
    )

    df[split_col] = (
        df[split_col]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    # --------------------------------------------------------
    # Cohort checks
    # --------------------------------------------------------

    if len(df) != EXPECTED_PARTICIPANTS:
        stop(
            f"Expected {EXPECTED_PARTICIPANTS} rows, "
            f"found {len(df)}."
        )

    if df[participant_col].isna().any():
        stop("Missing participant IDs detected.")

    if df[participant_col].duplicated().any():
        stop("Participant IDs are not unique.")

    actual_split_counts = (
        df[split_col]
        .value_counts()
        .to_dict()
    )

    print("\nParticipant split counts:")
    print(actual_split_counts)

    if set(actual_split_counts) != set(EXPECTED_SPLITS):
        stop(
            "Unexpected split labels detected.\n"
            f"Expected: {list(EXPECTED_SPLITS)}\n"
            f"Actual: {list(actual_split_counts)}"
        )

    for split, expected in EXPECTED_SPLITS.items():

        actual = actual_split_counts.get(split, 0)

        if actual != expected:
            stop(
                f"Split mismatch for {split}: "
                f"expected {expected}, found {actual}"
            )

    print("Cohort and split checks: PASS")

    # --------------------------------------------------------
    # Verify all 1,099 image-mask pairs
    # --------------------------------------------------------

    print("\nVerifying image-mask pairs...")

    audit_rows = []

    for i, row in df.iterrows():

        participant = row[participant_col]

        image_path = resolve_path(
            row[image_col]
        )

        mask_path = resolve_path(
            row[mask_col]
        )

        passed, reason = inspect_pair(
            image_path,
            mask_path
        )

        audit_rows.append({
            "participant_id": participant,
            "split": row[split_col],
            "image_path": (
                str(image_path)
                if image_path else ""
            ),
            "mask_path": (
                str(mask_path)
                if mask_path else ""
            ),
            "pair_validation": reason,
            "passed": passed,
        })

        if (i + 1) % 100 == 0:
            print(
                f"Checked {i + 1}/{len(df)}"
            )

    audit = pd.DataFrame(audit_rows)

    audit_path = (
        output_dir
        / "STAGE04B_IMAGE_MASK_PAIR_AUDIT.csv"
    )

    audit.to_csv(
        audit_path,
        index=False
    )

    failures = audit.loc[
        ~audit["passed"]
    ]

    if len(failures):

        failures.to_csv(
            output_dir / "STAGE04B_FAILED_PAIRS.csv",
            index=False
        )

        stop(
            f"{len(failures)} image-mask pairs failed. "
            "No degradation plan was generated."
        )

    print(
        "\nImage-mask pairs passed:",
        len(audit)
    )

    # --------------------------------------------------------
    # Development index: train + validation
    # Test remains untouched.
    # --------------------------------------------------------

    development = audit[
        audit["split"].isin(
            ["train", "validation"]
        )
    ].copy()

    test = audit[
        audit["split"] == "test"
    ].copy()

    if len(development) != (
        EXPECTED_SPLITS["train"]
        + EXPECTED_SPLITS["validation"]
    ):
        stop("Development participant count mismatch.")

    if len(test) != EXPECTED_SPLITS["test"]:
        stop("Held-out test participant count mismatch.")

    development_rows = []
    recipe_rows = []

    # --------------------------------------------------------
    # Generate deterministic degradation recipes
    # --------------------------------------------------------

    for _, row in development.iterrows():

        participant = row["participant_id"]
        split = row["split"]

        development_rows.append({
            "participant_id": participant,
            "split": split,
            "image_path": row["image_path"],
            "mask_path": row["mask_path"],
        })

        for degradation, severity, parameters in DEGRADATIONS:

            seed = deterministic_seed(
                BASE_SEED,
                participant,
                split,
                degradation,
                severity
            )

            recipe_rows.append({
                "participant_id": participant,
                "split": split,
                "degradation_type": degradation,
                "severity": severity,
                "seed": seed,
                "parameters_json": json.dumps(
                    parameters,
                    sort_keys=True
                ),
                "generation_mode": "ON_THE_FLY",
                "clean_reference_available": True,
            })

    development_index = pd.DataFrame(
        development_rows
    )

    recipes = pd.DataFrame(
        recipe_rows
    )

    test_index = test[
        [
            "participant_id",
            "split",
            "image_path",
            "mask_path"
        ]
    ].copy()

    # --------------------------------------------------------
    # Recipe schema and row-count checks
    # --------------------------------------------------------

    expected_recipe_columns = [
        "participant_id",
        "split",
        "degradation_type",
        "severity",
        "seed",
        "parameters_json",
        "generation_mode",
        "clean_reference_available",
    ]

    if list(recipes.columns) != expected_recipe_columns:
        stop(
            "Degradation recipe schema mismatch.\n"
            f"Expected: {expected_recipe_columns}\n"
            f"Actual: {list(recipes.columns)}"
        )

    expected_recipe_rows = (
        len(development)
        * len(DEGRADATIONS)
    )

    if len(recipes) != expected_recipe_rows:
        stop(
            "Development recipe row-count mismatch. "
            f"Expected {expected_recipe_rows}, "
            f"found {len(recipes)}."
        )

    expected_development_rows = (
        EXPECTED_SPLITS["train"]
        + EXPECTED_SPLITS["validation"]
    )

    if len(development_index) != expected_development_rows:
        stop("Development participant index row-count mismatch.")

    if len(test_index) != EXPECTED_SPLITS["test"]:
        stop("Held-out test index row-count mismatch.")

    print("\nDevelopment recipe checks: PASS")
    print("Development participants:", len(development_index))
    print("Development recipe rows:", len(recipes))
    print("Expected recipe rows:", expected_recipe_rows)

    # --------------------------------------------------------
    # Balanced validation sample
    # --------------------------------------------------------

    validation_df = recipes[
        recipes["split"] == "validation"
    ].copy()

    if validation_df.empty:
        stop("No validation recipes available.")

    validation_group_sizes = (
        validation_df
        .groupby(
            ["degradation_type", "severity"]
        )
        .size()
    )

    insufficient_groups = validation_group_sizes[
        validation_group_sizes
        < VALIDATION_SAMPLES_PER_CONDITION
    ]

    if not insufficient_groups.empty:
        stop(
            "Insufficient validation recipes for balanced sampling:\n"
            f"{insufficient_groups}"
        )

    # Balanced sampling: 20 rows per degradation_type × severity.
    validation_sample = (
        validation_df
        .groupby(
            ["degradation_type", "severity"],
            group_keys=False
        )
        .sample(
            n=VALIDATION_SAMPLES_PER_CONDITION,
            random_state=BASE_SEED
        )
        .reset_index(drop=True)
    )

    validation_sample_audit = validate_validation_sample(
        validation_df=validation_df,
        validation_sample=validation_sample,
        expected_conditions=DEGRADATIONS
    )

    # --------------------------------------------------------
    # Held-out test integrity checks
    # --------------------------------------------------------

    if (test_index["split"] != "test").any():
        stop(
            "Held-out test index contains non-test records."
        )

    if test_index["participant_id"].duplicated().any():
        stop(
            "Duplicate participant IDs in held-out test index."
        )

    development_ids = set(
        development_index["participant_id"]
    )

    test_ids = set(
        test_index["participant_id"]
    )

    if development_ids.intersection(test_ids):
        stop(
            "Development/test participant leakage detected."
        )

    if len(recipes[recipes["split"] == "test"]) != 0:
        stop(
            "Test degradation recipes were unexpectedly generated."
        )

    print("\nHeld-out test integrity: PASS")
    print("Test participants:", len(test_index))
    print("Test degradation recipes: 0")
    print("Development/test participant overlap: 0")

    # --------------------------------------------------------
    # Save outputs
    # --------------------------------------------------------

    development_index.to_csv(
        output_dir
        / "STAGE04B_DEVELOPMENT_PARTICIPANT_INDEX.csv",
        index=False
    )

    recipes.to_csv(
        output_dir
        / "STAGE04B_DEGRADATION_RECIPES.csv",
        index=False
    )

    test_index.to_csv(
        output_dir
        / "STAGE04B_HELD_OUT_TEST_INDEX.csv",
        index=False
    )

    validation_sample.to_csv(
        output_dir
        / "STAGE04B_BALANCED_VALIDATION_SAMPLE.csv",
        index=False
    )

    condition_summary = (
        recipes
        .groupby(
            [
                "split",
                "degradation_type",
                "severity"
            ]
        )
        .size()
        .reset_index(
            name="participant_count"
        )
    )

    condition_summary.to_csv(
        output_dir
        / "STAGE04B_CONDITION_SUMMARY.csv",
        index=False
    )

    # Separate balanced validation sample summary.
    validation_sample_summary = (
        validation_sample
        .groupby(
            [
                "degradation_type",
                "severity"
            ]
        )
        .size()
        .reset_index(
            name="sample_count"
        )
    )

    validation_sample_summary.to_csv(
        output_dir
        / "STAGE04B_BALANCED_VALIDATION_SAMPLE_SUMMARY.csv",
        index=False
    )

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    summary = {
        "stage": "04B",
        "created": timestamp,
        "input_manifest": str(manifest_path),

        "total_participants": int(len(audit)),

        "image_mask_pairs_passed": int(
            audit["passed"].sum()
        ),

        "image_mask_pair_failures": int(
            (~audit["passed"]).sum()
        ),

        "train_participants": int(
            (
                development_index["split"]
                == "train"
            ).sum()
        ),

        "validation_participants": int(
            (
                development_index["split"]
                == "validation"
            ).sum()
        ),

        "test_participants": int(
            len(test_index)
        ),

        "degradation_conditions": int(
            len(DEGRADATIONS)
        ),

        "development_recipe_rows": int(
            len(recipes)
        ),

        "validation_recipe_rows_full": int(
            len(validation_df)
        ),

        "balanced_validation_sample_rows": int(
            len(validation_sample)
        ),

        "validation_samples_per_condition": int(
            VALIDATION_SAMPLES_PER_CONDITION
        ),

        "validation_condition_groups": int(
            len(validation_sample_summary)
        ),

        "validation_sample_audit": (
            validation_sample_audit
        ),

        "test_degradation_recipes_created": 0,

        "degradation_generation": "ON_THE_FLY",

        "full_volume_corruptions_written": 0,

        "base_seed": BASE_SEED,

        "status": "STAGE04B_INDEX_READY",
    }

    summary_path = (
        output_dir
        / "STAGE04B_SUMMARY.json"
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            summary,
            f,
            indent=2
        )

    # --------------------------------------------------------
    # Final console report
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("STAGE 4B COMPLETED")
    print("=" * 65)

    print(
        "Image-mask pairs passed:",
        len(audit)
    )

    print(
        "Training participants:",
        summary["train_participants"]
    )

    print(
        "Validation participants:",
        summary["validation_participants"]
    )

    print(
        "Held-out test participants:",
        summary["test_participants"]
    )

    print(
        "Degradation conditions:",
        len(DEGRADATIONS)
    )

    print(
        "Development recipes:",
        len(recipes)
    )

    print(
        "Full validation recipes:",
        len(validation_df)
    )

    print(
        "Balanced validation sample:",
        len(validation_sample)
    )

    print(
        "Samples per degradation condition:",
        VALIDATION_SAMPLES_PER_CONDITION
    )

    print(
        "Test recipes:",
        0
    )

    print(
        "Full-volume corruptions written:",
        0
    )

    print("\nValidation sample audit: PASS")

    print("\nOutput directory:")
    print(output_dir)

    print("\nGenerated files:")
    print("1. STAGE04B_IMAGE_MASK_PAIR_AUDIT.csv")
    print("2. STAGE04B_DEVELOPMENT_PARTICIPANT_INDEX.csv")
    print("3. STAGE04B_DEGRADATION_RECIPES.csv")
    print("4. STAGE04B_HELD_OUT_TEST_INDEX.csv")
    print("5. STAGE04B_BALANCED_VALIDATION_SAMPLE.csv")
    print("6. STAGE04B_CONDITION_SUMMARY.csv")
    print("7. STAGE04B_BALANCED_VALIDATION_SAMPLE_SUMMARY.csv")
    print("8. STAGE04B_SUMMARY.json")


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    try:
        main()

    except Exception as exc:

        print("\nSTAGE 4B STOPPED")
        print(str(exc))

        sys.exit(1)