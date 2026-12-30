#!/usr/bin/env python
"""
RASC-MRI STAGE 08 — FROZEN VALIDATION COMPARATOR / ABLATION

Validation-only evaluation. No training, tuning, checkpoint selection,
or held-out test access.

Methods:
  identity
  fixed alpha 0.25, 0.50, 0.75
  frozen baseline (alpha 1.00)
  learned gate members 1, 2, 3
  learned ensemble mean alpha

Participant is the inferential unit. Recipes are repeated measurements.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch


PROJECT = Path(r"G:\RASC_MRI_TMI")
REPO = Path(r"D:\Risk-constrained-selective-restoration-of-3D-brain-MRI")

STAGE6C_SCRIPT = (
    REPO / "rasc_mri_stage06c_full_validation_ensemble_evaluation.py"
)

STAGE6C_RUN = (
    PROJECT
    / "21_STAGE06C_FULL_VALIDATION_ENSEMBLE_EVALUATION"
    / "RUN_20261230_115252"
)

OUTPUT_ROOT = (
    PROJECT / "25_STAGE08_VALIDATION_COMPARATOR_ABLATION"
)

FIXED_ALPHAS = (0.25, 0.50, 0.75)
BOOTSTRAP_REPS = 5000
BOOTSTRAP_SEED = 20261230


def timestamp():
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def write_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, allow_nan=False)


def log_message(message, log_path):
    print(message, flush=True)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(str(message) + "\n")


def load_stage6c_module():
    if not STAGE6C_SCRIPT.is_file():
        raise FileNotFoundError(
            f"Stage 6C source script not found: {STAGE6C_SCRIPT}"
        )

    spec = importlib.util.spec_from_file_location(
        "rasc_stage06c_frozen",
        STAGE6C_SCRIPT
    )

    if spec is None or spec.loader is None:
        raise RuntimeError("Could not import Stage 6C module.")

    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    return module


def calculate_metrics(prediction, target, mask):
    valid = mask > 0.5

    pred = prediction[valid]
    truth = target[valid]

    if pred.numel() == 0:
        raise ValueError("Empty brain mask encountered.")

    difference = pred - truth

    mae = torch.mean(torch.abs(difference))
    rmse = torch.sqrt(torch.mean(difference.square()))

    psnr = -20.0 * torch.log10(
        torch.clamp(rmse, min=1e-12)
    )

    return (
        float(mae.item()),
        float(rmse.item()),
        float(psnr.item())
    )


def participant_bootstrap(
    participant_results,
    method_a,
    method_b
):
    """
    Paired participant-cluster bootstrap.

    Difference = method_a MAE - method_b MAE.
    Negative values favour method_a.
    """

    wide = participant_results.pivot(
        index="participant_id",
        columns="method",
        values="mae"
    )

    if method_a not in wide.columns:
        return {"status": "MISSING_METHOD_A"}

    if method_b not in wide.columns:
        return {"status": "MISSING_METHOD_B"}

    differences = (
        wide[method_a] - wide[method_b]
    ).dropna().to_numpy(dtype=float)

    n = len(differences)

    if n < 2:
        return {
            "status": "INSUFFICIENT_PARTICIPANTS",
            "n_participants": int(n)
        }

    rng = np.random.default_rng(BOOTSTRAP_SEED)

    bootstrap_means = np.empty(
        BOOTSTRAP_REPS,
        dtype=np.float64
    )

    for i in range(BOOTSTRAP_REPS):
        sampled = rng.integers(0, n, size=n)
        bootstrap_means[i] = np.mean(
            differences[sampled]
        )

    return {
        "status": "COMPLETED",
        "n_participants": int(n),
        "mean_difference_method_a_minus_method_b": float(
            np.mean(differences)
        ),
        "ci95_low": float(
            np.quantile(bootstrap_means, 0.025)
        ),
        "ci95_high": float(
            np.quantile(bootstrap_means, 0.975)
        ),
        "interpretation": (
            "Negative difference favours method_a; "
            "positive difference favours method_b."
        )
    }


def main():

    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True
    )

    run_dir = OUTPUT_ROOT / f"RUN_{timestamp()}"
    run_dir.mkdir(
        parents=True,
        exist_ok=False
    )

    log_path = run_dir / "STAGE08_RUN_LOG.txt"

    try:

        log_message(
            "RASC-MRI STAGE 08 — FROZEN VALIDATION COMPARATOR / ABLATION",
            log_path
        )

        log_message(
            f"Created: {datetime.now().isoformat(timespec='seconds')}",
            log_path
        )

        log_message(
            f"Output: {run_dir}",
            log_path
        )

        log_message(
            "No training, tuning, model selection, or held-out test access.",
            log_path
        )

        if not STAGE6C_RUN.is_dir():
            raise FileNotFoundError(
                f"Stage 6C run not found: {STAGE6C_RUN}"
            )

        module = load_stage6c_module()

        # Reuse Stage 6C's exact data and frozen model loading.
        frame, selection_ids, calibration_ids, untouched_ids = (
            module.load_inputs()
        )

        baseline_model, gate_models = module.load_models()

        device = module.DEVICE

        dataset = module.FullValidationDataset(frame)

        loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=1,
            shuffle=False,
            num_workers=0
        )

        log_message(f"Device: {device}", log_path)
        log_message(
            f"Validation recipes: {len(dataset)}",
            log_path
        )
        log_message(
            f"Validation participants: {frame.participant_id.nunique()}",
            log_path
        )
        log_message(
            "Frozen baseline and all three gate checkpoints loaded.",
            log_path
        )

        methods = [
            "identity",
            "fixed_alpha_025",
            "fixed_alpha_050",
            "fixed_alpha_075",
            "baseline_alpha_100",
            "learned_member_1",
            "learned_member_2",
            "learned_member_3",
            "learned_ensemble_mean_alpha"
        ]

        recipe_rows = []
        member_rows = []

        with torch.inference_mode():

            for index, batch in enumerate(loader, start=1):

                degraded = batch["degraded"].to(device)
                target = batch["target"].to(device)
                mask = batch["mask"].to(device)
                condition = batch["condition"].to(device)

                # Frozen conditioned restoration baseline.
                baseline = baseline_model(
                    degraded,
                    condition
                )

                # -------------------------------------------------
                # IMPORTANT FIX:
                # baseline_alpha_100 is explicitly defined here.
                # -------------------------------------------------

                outputs = {
                    "identity": degraded,
                    "baseline_alpha_100": baseline
                }

                # Fixed-strength restoration comparators.
                for alpha in FIXED_ALPHAS:

                    method_name = (
                        f"fixed_alpha_{int(round(alpha * 100)):03d}"
                    )

                    outputs[method_name] = torch.clamp(
                        degraded
                        + alpha * (baseline - degraded),
                        0.0,
                        1.0
                    )

                learned_alphas = []
                member_alpha_values = []

                participant_id = str(
                    batch["participant_id"][0]
                )

                degradation_type = str(
                    batch["degradation_type"][0]
                )

                severity = batch["severity"][0]

                # Individual frozen ensemble members.
                for member_id, gate_model in zip(
                    module.MEMBER_IDS,
                    gate_models
                ):

                    alpha_tensor = gate_model(
                        degraded,
                        condition
                    ).reshape(1, 1, 1, 1, 1)

                    alpha_value = float(
                        alpha_tensor.item()
                    )

                    learned_alphas.append(alpha_tensor)
                    member_alpha_values.append(alpha_value)

                    member_output = torch.clamp(
                        degraded
                        + alpha_tensor * (baseline - degraded),
                        0.0,
                        1.0
                    )

                    member_method = (
                        f"learned_member_{member_id}"
                    )

                    outputs[member_method] = member_output

                    mae, rmse, psnr = calculate_metrics(
                        member_output,
                        target,
                        mask
                    )

                    member_rows.append({
                        "participant_id": participant_id,
                        "degradation_type": degradation_type,
                        "severity": severity,
                        "member": member_id,
                        "alpha": alpha_value,
                        "mae": mae,
                        "rmse": rmse,
                        "psnr_db": psnr
                    })

                # Mean-alpha ensemble.
                ensemble_alpha = torch.stack(
                    learned_alphas,
                    dim=0
                ).mean(dim=0)

                outputs["learned_ensemble_mean_alpha"] = (
                    torch.clamp(
                        degraded
                        + ensemble_alpha * (baseline - degraded),
                        0.0,
                        1.0
                    )
                )

                # Preserve Stage 6C historical partitions.
                if participant_id in selection_ids:
                    partition = "previous_checkpoint_selection_85"

                elif participant_id in calibration_ids:
                    partition = "previous_calibration_36"

                elif participant_id in untouched_ids:
                    partition = "previously_untouched_validation_43"

                else:
                    raise RuntimeError(
                        "Participant missing from Stage 6C partition "
                        f"history: {participant_id}"
                    )

                # Evaluate all comparator methods.
                for method in methods:

                    if method not in outputs:
                        raise RuntimeError(
                            f"Missing comparator output: {method}"
                        )

                    mae, rmse, psnr = calculate_metrics(
                        outputs[method],
                        target,
                        mask
                    )

                    recipe_rows.append({
                        "participant_id": participant_id,
                        "validation_partition_history": partition,
                        "degradation_type": degradation_type,
                        "severity": severity,
                        "method": method,
                        "mae": mae,
                        "rmse": rmse,
                        "psnr_db": psnr,
                        "ensemble_alpha_mean": float(
                            ensemble_alpha.item()
                        ),
                        "member_alpha_1": member_alpha_values[0],
                        "member_alpha_2": member_alpha_values[1],
                        "member_alpha_3": member_alpha_values[2]
                    })

                if (
                    index % 100 == 0
                    or index == len(dataset)
                ):
                    log_message(
                        f"Evaluated {index}/{len(dataset)} recipes",
                        log_path
                    )

        # ---------------------------------------------------------
        # Integrity checks
        # ---------------------------------------------------------

        recipes = pd.DataFrame(recipe_rows)
        members = pd.DataFrame(member_rows)

        expected_recipe_rows = (
            len(dataset) * len(methods)
        )

        if len(recipes) != expected_recipe_rows:
            raise RuntimeError(
                f"Expected {expected_recipe_rows} comparator rows; "
                f"received {len(recipes)}."
            )

        participant_count = recipes[
            "participant_id"
        ].nunique()

        if participant_count != 164:
            raise RuntimeError(
                f"Expected 164 validation participants; "
                f"received {participant_count}."
            )

        if recipes.isna().any().any():
            raise RuntimeError(
                "Missing values detected in comparator results."
            )

        # ---------------------------------------------------------
        # Save recipe and member-level results
        # ---------------------------------------------------------

        recipes.to_csv(
            run_dir / "STAGE08_RECIPE_COMPARATOR_RESULTS.csv",
            index=False
        )

        members.to_csv(
            run_dir / "STAGE08_MEMBER_ABLATION_RESULTS.csv",
            index=False
        )

        # ---------------------------------------------------------
        # Participant-level results
        # ---------------------------------------------------------

        participant_results = (
            recipes.groupby(
                [
                    "participant_id",
                    "validation_partition_history",
                    "method"
                ],
                as_index=False
            )
            .agg(
                recipes=("mae", "size"),
                mae=("mae", "mean"),
                rmse=("rmse", "mean"),
                psnr_db=("psnr_db", "mean")
            )
        )

        participant_results.to_csv(
            run_dir / "STAGE08_PARTICIPANT_COMPARATOR_RESULTS.csv",
            index=False
        )

        # ---------------------------------------------------------
        # Overall method summary
        # ---------------------------------------------------------

        overall = (
            recipes.groupby(
                "method",
                as_index=False
            )
            .agg(
                recipes=("mae", "size"),
                mae_mean=("mae", "mean"),
                mae_sd=("mae", "std"),
                rmse_mean=("rmse", "mean"),
                psnr_db_mean=("psnr_db", "mean")
            )
            .sort_values("mae_mean")
        )

        overall.to_csv(
            run_dir / "STAGE08_OVERALL_METHOD_SUMMARY.csv",
            index=False
        )

        # ---------------------------------------------------------
        # Historical partition summary
        # ---------------------------------------------------------

        partition_summary = (
            participant_results.groupby(
                [
                    "validation_partition_history",
                    "method"
                ],
                as_index=False
            )
            .agg(
                participants=("participant_id", "nunique"),
                mae_mean=("mae", "mean"),
                rmse_mean=("rmse", "mean"),
                psnr_db_mean=("psnr_db", "mean")
            )
        )

        partition_summary.to_csv(
            run_dir / "STAGE08_PARTITION_METHOD_SUMMARY.csv",
            index=False
        )

        # ---------------------------------------------------------
        # Degradation-specific summary
        # ---------------------------------------------------------

        degradation_summary = (
            recipes.groupby(
                [
                    "degradation_type",
                    "severity",
                    "method"
                ],
                as_index=False
            )
            .agg(
                recipes=("mae", "size"),
                mae_mean=("mae", "mean"),
                rmse_mean=("rmse", "mean"),
                psnr_db_mean=("psnr_db", "mean")
            )
        )

        degradation_summary.to_csv(
            run_dir / "STAGE08_DEGRADATION_METHOD_SUMMARY.csv",
            index=False
        )

        # ---------------------------------------------------------
        # Participant-cluster bootstrap
        # ---------------------------------------------------------

        bootstrap_results = {}

        comparators = [
            "identity",
            "baseline_alpha_100",
            "fixed_alpha_025",
            "fixed_alpha_050",
            "fixed_alpha_075",
            "learned_member_1",
            "learned_member_2",
            "learned_member_3"
        ]

        for comparator in comparators:

            bootstrap_results[
                f"ensemble_vs_{comparator}"
            ] = participant_bootstrap(
                participant_results,
                "learned_ensemble_mean_alpha",
                comparator
            )

        write_json(
            run_dir / "STAGE08_PARTICIPANT_CLUSTER_BOOTSTRAP.json",
            bootstrap_results
        )

        # ---------------------------------------------------------
        # Participant-level win/tie/loss counts
        # ---------------------------------------------------------

        participant_wide = participant_results.pivot(
            index="participant_id",
            columns="method",
            values="mae"
        )

        win_rates = {}

        for comparator in comparators:

            difference = (
                participant_wide["learned_ensemble_mean_alpha"]
                - participant_wide[comparator]
            ).dropna()

            win_rates[comparator] = {
                "ensemble_lower_mae": int(
                    (difference < 0).sum()
                ),
                "tied": int(
                    np.isclose(difference, 0).sum()
                ),
                "comparator_lower_mae": int(
                    (difference > 0).sum()
                ),
                "participants": int(len(difference))
            }

        # ---------------------------------------------------------
        # Summary
        # ---------------------------------------------------------

        overall_mae = {
            str(row["method"]): float(row["mae_mean"])
            for _, row in overall.iterrows()
        }

        summary = {
            "stage": "RASC-MRI Stage 08",
            "status": "COMPLETED",
            "created_local": datetime.now().isoformat(
                timespec="seconds"
            ),
            "output_directory": str(run_dir),
            "input_stage6c_run": str(STAGE6C_RUN),
            "validation_recipes": int(len(dataset)),
            "validation_participants": int(participant_count),
            "methods": methods,
            "overall_mae_by_method": overall_mae,
            "participant_level_win_rates": win_rates,
            "participant_cluster_bootstrap": bootstrap_results,
            "held_out_test_accessed": False,
            "training_performed": False,
            "checkpoint_selection_performed": False,
            "threshold_tuning_performed": False,
            "independent_confirmation": False,
            "inferential_unit": (
                "Participant; recipes averaged within participant."
            ),
            "primary_metric": "Masked patch MAE",
            "limitations": [
                "Exploratory re-analysis of the same 164-person "
                "validation cohort evaluated in Stage 6C.",
                "The 1,804 recipes are repeated measurements, "
                "not independent participants.",
                "One deterministic 32-cubed patch per participant "
                "and recipe; not full-volume evaluation.",
                "Synthetic corruptions; no clean acquired reference "
                "or clinical endpoint.",
                "Stage 4C resolution-proxy clamp is preserved "
                "for comparability.",
                "Fixed-alpha variants are comparators, "
                "not newly trained models.",
                "No anatomical tissue-level ground truth "
                "or formal risk guarantee."
            ]
        }

        write_json(
            run_dir / "STAGE08_SUMMARY.json",
            summary
        )

        # ---------------------------------------------------------
        # Human-readable decision report
        # ---------------------------------------------------------

        report = [
            "RASC-MRI STAGE 08 — DECISION REPORT",
            "",
            "Status: COMPLETED",
            f"Validation recipes: {len(dataset)}",
            f"Validation participants: {participant_count}",
            "",
            "Mean masked MAE by method (lower is better):",
            ""
        ]

        for _, row in overall.iterrows():

            report.append(
                f"{row['method']}: "
                f"{row['mae_mean']:.8f}"
            )

        report += [
            "",
            "Participant-level paired bootstrap:",
            "Negative ensemble-minus-comparator MAE favours ensemble.",
            "See STAGE08_PARTICIPANT_CLUSTER_BOOTSTRAP.json.",
            "",
            "Held-out test accessed: NO",
            "Training performed: NO",
            "Threshold tuning performed: NO",
            "Checkpoint selection performed: NO",
            "",
            "This is exploratory validation analysis,",
            "not independent confirmation."
        ]

        (
            run_dir / "STAGE08_DECISION_REPORT.txt"
        ).write_text(
            "\n".join(report),
            encoding="utf-8"
        )

        log_message(
            "STAGE 08 COMPLETED SUCCESSFULLY.",
            log_path
        )

        log_message(
            f"Results directory: {run_dir}",
            log_path
        )

        log_message(
            "Held-out test accessed: NO",
            log_path
        )

    except Exception as exc:

        failure = {
            "status": "FAILED",
            "created_local": datetime.now().isoformat(
                timespec="seconds"
            ),
            "error": repr(exc),
            "traceback": traceback.format_exc(),
            "held_out_test_accessed": False
        }

        write_json(
            run_dir / "STAGE08_FAILURE.json",
            failure
        )

        print(traceback.format_exc(), flush=True)
        raise


if __name__ == "__main__":
    main()