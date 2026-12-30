#!/usr/bin/env python
"""
RASC-MRI STAGE 09
CALIBRATED SELECTIVE FALLBACK POLICY AUDIT

Input:
  Stage 08 recipe-level comparator results.

Calibration:
  Previous calibration partition (36 participants).

Evaluation:
  Previously untouched validation partition (43 participants).

Policy:
  If ensemble-member alpha disagreement <= threshold:
      use learned ensemble
  Otherwise:
      fall back to frozen baseline.

No training, tuning of model weights, or held-out test access.

This is an internal validation policy audit, not an independent
confirmation or formal statistical risk guarantee.
"""

from __future__ import annotations

import json
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


# ============================================================
# PATHS AND CONFIGURATION
# ============================================================

PROJECT = Path(r"G:\RASC_MRI_TMI")

STAGE08_RUN = (
    PROJECT
    / "25_STAGE08_VALIDATION_COMPARATOR_ABLATION"
    / "RUN_20261230_130600"
)

INPUT_CSV = (
    STAGE08_RUN
    / "STAGE08_RECIPE_COMPARATOR_RESULTS.csv"
)

OUTPUT_ROOT = (
    PROJECT
    / "26_STAGE09_SELECTIVE_FALLBACK_POLICY_AUDIT"
)

QUANTILES = [0.50, 0.75, 0.90, 0.95]

BOOTSTRAP_REPS = 5000
BOOTSTRAP_SEED = 20261230

CALIBRATION_PARTITION = "previous_calibration_36"
EVALUATION_PARTITION = "previously_untouched_validation_43"

BASELINE_METHOD = "baseline_alpha_100"
ENSEMBLE_METHOD = "learned_ensemble_mean_alpha"


# ============================================================
# UTILITIES
# ============================================================

def timestamp():
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def write_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, allow_nan=False)


def log(message, log_path):
    print(message, flush=True)

    with open(log_path, "a", encoding="utf-8") as f:
        f.write(str(message) + "\n")


def bootstrap_difference(a, b, seed):
    """
    Participant-level paired bootstrap.

    Difference = a - b.
    Negative means a has lower MAE.
    """

    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    valid = np.isfinite(a) & np.isfinite(b)

    differences = a[valid] - b[valid]

    n = len(differences)

    if n < 2:
        return {
            "status": "INSUFFICIENT_DATA",
            "n_participants": int(n)
        }

    rng = np.random.default_rng(seed)

    draws = np.empty(
        BOOTSTRAP_REPS,
        dtype=np.float64
    )

    for i in range(BOOTSTRAP_REPS):
        indices = rng.integers(0, n, size=n)

        draws[i] = np.mean(
            differences[indices]
        )

    return {
        "status": "COMPLETED",
        "n_participants": int(n),
        "mean_difference": float(
            np.mean(differences)
        ),
        "ci95_low": float(
            np.quantile(draws, 0.025)
        ),
        "ci95_high": float(
            np.quantile(draws, 0.975)
        )
    }


# ============================================================
# INPUT VALIDATION
# ============================================================

def load_and_validate():

    if not INPUT_CSV.is_file():
        raise FileNotFoundError(
            f"Stage 08 input CSV not found: {INPUT_CSV}"
        )

    df = pd.read_csv(INPUT_CSV)

    required = [
        "participant_id",
        "validation_partition_history",
        "degradation_type",
        "severity",
        "method",
        "mae",
        "member_alpha_1",
        "member_alpha_2",
        "member_alpha_3"
    ]

    missing = [
        c for c in required
        if c not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing Stage 08 columns: {missing}"
        )

    if df[required].isna().any().any():
        raise ValueError(
            "Missing values detected in required input columns."
        )

    df["participant_id"] = (
        df["participant_id"].astype(str)
    )

    df["mae"] = pd.to_numeric(
        df["mae"],
        errors="raise"
    )

    for col in [
        "member_alpha_1",
        "member_alpha_2",
        "member_alpha_3"
    ]:
        df[col] = pd.to_numeric(
            df[col],
            errors="raise"
        )

    return df


# ============================================================
# BUILD ONE ROW PER PARTICIPANT / RECIPE
# ============================================================

def build_recipe_table(df):

    recipe_keys = [
        "participant_id",
        "validation_partition_history",
        "degradation_type",
        "severity"
    ]

    key_methods = [
        BASELINE_METHOD,
        ENSEMBLE_METHOD
    ]

    selected = df[
        df["method"].isin(key_methods)
    ].copy()

    counts = selected.groupby(
        recipe_keys + ["method"]
    ).size()

    if not (counts == 1).all():
        raise ValueError(
            "Duplicate or missing baseline/ensemble recipe records."
        )

    pivot = selected.pivot(
        index=recipe_keys,
        columns="method",
        values="mae"
    ).reset_index()

    pivot.columns.name = None

    if BASELINE_METHOD not in pivot.columns:
        raise ValueError("Baseline method missing.")

    if ENSEMBLE_METHOD not in pivot.columns:
        raise ValueError("Ensemble method missing.")

    # Retrieve alpha values from the ensemble result rows.
    alpha_columns = [
        "member_alpha_1",
        "member_alpha_2",
        "member_alpha_3"
    ]

    alpha_data = (
        df[df["method"] == ENSEMBLE_METHOD]
        [recipe_keys + alpha_columns]
        .copy()
    )

    if alpha_data.duplicated(recipe_keys).any():
        raise ValueError(
            "Duplicate alpha records detected."
        )

    recipes = pivot.merge(
        alpha_data,
        on=recipe_keys,
        how="inner",
        validate="one_to_one"
    )

    recipes["alpha_disagreement"] = recipes[
        alpha_columns
    ].std(axis=1, ddof=0)

    recipes["ensemble_excess_mae"] = (
        recipes[ENSEMBLE_METHOD]
        - recipes[BASELINE_METHOD]
    )

    if not np.isfinite(
        recipes["alpha_disagreement"]
    ).all():
        raise ValueError(
            "Non-finite alpha disagreement values."
        )

    return recipes


# ============================================================
# CALIBRATION
# ============================================================

def calibrate_thresholds(recipes):

    calibration = recipes[
        recipes["validation_partition_history"]
        == CALIBRATION_PARTITION
    ].copy()

    calibration_ids = calibration[
        "participant_id"
    ].nunique()

    if calibration_ids != 36:
        raise ValueError(
            f"Expected 36 calibration participants; "
            f"found {calibration_ids}."
        )

    thresholds = {}

    for q in QUANTILES:

        thresholds[q] = float(
            calibration["alpha_disagreement"].quantile(
                q,
                interpolation="linear"
            )
        )

    return calibration, thresholds


# ============================================================
# POLICY EVALUATION
# ============================================================

def evaluate_policies(evaluation, thresholds):

    rows = []

    for q, threshold in thresholds.items():

        result = evaluation.copy()

        result["threshold_quantile"] = q
        result["disagreement_threshold"] = threshold

        result["ensemble_accepted"] = (
            result["alpha_disagreement"] <= threshold
        )

        result["policy_method"] = np.where(
            result["ensemble_accepted"],
            "learned_ensemble",
            "baseline_fallback"
        )

        result["policy_mae"] = np.where(
            result["ensemble_accepted"],
            result[ENSEMBLE_METHOD],
            result[BASELINE_METHOD]
        )

        result["policy_excess_vs_baseline"] = (
            result["policy_mae"]
            - result[BASELINE_METHOD]
        )

        result["policy_difference_vs_ensemble"] = (
            result["policy_mae"]
            - result[ENSEMBLE_METHOD]
        )

        rows.append(result)

    return pd.concat(
        rows,
        ignore_index=True
    )


# ============================================================
# PARTICIPANT-LEVEL ANALYSIS
# ============================================================

def participant_analysis(policy_results):

    participant = (
        policy_results.groupby(
            [
                "threshold_quantile",
                "disagreement_threshold",
                "participant_id"
            ],
            as_index=False
        )
        .agg(
            recipes=("policy_mae", "size"),
            accepted_recipes=("ensemble_accepted", "sum"),
            policy_mae=("policy_mae", "mean"),
            baseline_mae=(BASELINE_METHOD, "mean"),
            ensemble_mae=(ENSEMBLE_METHOD, "mean"),
            mean_disagreement=("alpha_disagreement", "mean"),
            policy_excess_vs_baseline=(
                "policy_excess_vs_baseline",
                "mean"
            )
        )
    )

    participant["participant_coverage"] = (
        participant["accepted_recipes"]
        / participant["recipes"]
    )

    return participant


# ============================================================
# SUMMARY BY THRESHOLD
# ============================================================

def summarize_thresholds(policy_results, participant):

    summary_rows = []

    for q in QUANTILES:

        recipe_group = policy_results[
            policy_results["threshold_quantile"] == q
        ]

        participant_group = participant[
            participant["threshold_quantile"] == q
        ]

        policy_values = participant_group[
            "policy_mae"
        ].to_numpy()

        baseline_values = participant_group[
            "baseline_mae"
        ].to_numpy()

        ensemble_values = participant_group[
            "ensemble_mae"
        ].to_numpy()

        coverage = float(
            recipe_group["ensemble_accepted"].mean()
        )

        bootstrap_vs_baseline = bootstrap_difference(
            policy_values,
            baseline_values,
            BOOTSTRAP_SEED + int(q * 100)
        )

        bootstrap_vs_ensemble = bootstrap_difference(
            policy_values,
            ensemble_values,
            BOOTSTRAP_SEED + int(q * 1000)
        )

        summary_rows.append({

            "threshold_quantile": q,

            "disagreement_threshold": float(
                recipe_group[
                    "disagreement_threshold"
                ].iloc[0]
            ),

            "evaluation_participants": int(
                participant_group[
                    "participant_id"
                ].nunique()
            ),

            "evaluation_recipes": int(
                len(recipe_group)
            ),

            "ensemble_coverage": coverage,

            "fallback_fraction": 1.0 - coverage,

            "policy_mae": float(
                np.mean(policy_values)
            ),

            "baseline_mae": float(
                np.mean(baseline_values)
            ),

            "ensemble_mae": float(
                np.mean(ensemble_values)
            ),

            "policy_excess_vs_baseline": float(
                np.mean(
                    policy_values - baseline_values
                )
            ),

            "policy_difference_vs_ensemble": float(
                np.mean(
                    policy_values - ensemble_values
                )
            ),

            "bootstrap_vs_baseline": bootstrap_vs_baseline,

            "bootstrap_vs_ensemble": bootstrap_vs_ensemble
        })

    return pd.DataFrame(summary_rows)


# ============================================================
# DEGRADATION ANALYSIS
# ============================================================

def degradation_analysis(policy_results):

    result = (
        policy_results.groupby(
            [
                "threshold_quantile",
                "degradation_type",
                "severity"
            ],
            as_index=False
        )
        .agg(
            recipes=("policy_mae", "size"),
            ensemble_coverage=("ensemble_accepted", "mean"),
            policy_mae=("policy_mae", "mean"),
            baseline_mae=(BASELINE_METHOD, "mean"),
            ensemble_mae=(ENSEMBLE_METHOD, "mean"),
            policy_excess_vs_baseline=(
                "policy_excess_vs_baseline",
                "mean"
            )
        )
    )

    return result


# ============================================================
# DISAGREEMENT DIAGNOSTIC
# ============================================================

def disagreement_diagnostic(recipes):

    evaluation = recipes[
        recipes["validation_partition_history"]
        == EVALUATION_PARTITION
    ].copy()

    rho, p_value = spearmanr(
        evaluation["alpha_disagreement"],
        evaluation["ensemble_excess_mae"]
    )

    return {
        "evaluation_recipes": int(len(evaluation)),
        "evaluation_participants": int(
            evaluation["participant_id"].nunique()
        ),
        "spearman_disagreement_vs_excess_mae": (
            float(rho) if np.isfinite(rho) else None
        ),
        "p_value": (
            float(p_value) if np.isfinite(p_value) else None
        ),
        "interpretation": (
            "Positive association means higher member disagreement "
            "tends to accompany greater ensemble MAE relative to baseline. "
            "This is an exploratory association, not a calibrated risk estimate."
        )
    }


# ============================================================
# OPTIONAL FIGURES
# ============================================================

def create_figures(summary, degradation, output_dir):

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print(
            "Matplotlib unavailable; figures skipped.",
            flush=True
        )
        return

    # Coverage versus excess error relative to baseline.
    fig, ax = plt.subplots(figsize=(7, 5))

    ax.plot(
        summary["ensemble_coverage"],
        summary["policy_excess_vs_baseline"],
        marker="o"
    )

    for _, row in summary.iterrows():
        ax.annotate(
            f"q={row['threshold_quantile']:.2f}",
            (
                row["ensemble_coverage"],
                row["policy_excess_vs_baseline"]
            )
        )

    ax.axhline(0, linestyle="--")
    ax.set_xlabel("Ensemble coverage")
    ax.set_ylabel("Policy MAE minus baseline MAE")
    ax.set_title("Stage 09 selective fallback: coverage-risk proxy")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        output_dir / "STAGE09_COVERAGE_EXCESS_MAE.png",
        dpi=180
    )

    plt.close(fig)

    # Degradation-specific policy performance at each threshold.
    for q in QUANTILES:

        subset = degradation[
            degradation["threshold_quantile"] == q
        ].copy()

        if subset.empty:
            continue

        labels = (
            subset["degradation_type"].astype(str)
            + " / "
            + subset["severity"].astype(str)
        )

        x = np.arange(len(subset))
        width = 0.25

        fig, ax = plt.subplots(
            figsize=(max(9, len(subset) * 0.8), 5)
        )

        ax.bar(
            x - width,
            subset["baseline_mae"],
            width,
            label="Baseline"
        )

        ax.bar(
            x,
            subset["ensemble_mae"],
            width,
            label="Ensemble"
        )

        ax.bar(
            x + width,
            subset["policy_mae"],
            width,
            label="Selective policy"
        )

        ax.set_xticks(x)
        ax.set_xticklabels(
            labels,
            rotation=55,
            ha="right"
        )

        ax.set_ylabel("Mean masked MAE")
        ax.set_title(
            f"Stage 09 degradation comparison — q={q:.2f}"
        )

        ax.legend()
        ax.grid(axis="y", alpha=0.3)

        fig.tight_layout()

        fig.savefig(
            output_dir
            / f"STAGE09_DEGRADATION_COMPARISON_Q{int(q*100)}.png",
            dpi=180
        )

        plt.close(fig)


# ============================================================
# MAIN
# ============================================================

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

    log_path = run_dir / "STAGE09_RUN_LOG.txt"

    try:

        log(
            "RASC-MRI STAGE 09 — SELECTIVE FALLBACK POLICY AUDIT",
            log_path
        )

        log(
            f"Output: {run_dir}",
            log_path
        )

        log(
            "No training, model selection, or held-out test access.",
            log_path
        )

        # Load Stage 08 results.
        df = load_and_validate()

        log(
            f"Stage 08 source rows: {len(df)}",
            log_path
        )

        recipes = build_recipe_table(df)

        log(
            f"Unique validation recipes: {len(recipes)}",
            log_path
        )

        log(
            "Participants: "
            f"{recipes['participant_id'].nunique()}",
            log_path
        )

        # Calibration and evaluation partitions.
        calibration, thresholds = calibrate_thresholds(
            recipes
        )

        evaluation = recipes[
            recipes["validation_partition_history"]
            == EVALUATION_PARTITION
        ].copy()

        calibration_ids = set(
            calibration["participant_id"]
        )

        evaluation_ids = set(
            evaluation["participant_id"]
        )

        if len(evaluation_ids) != 43:
            raise ValueError(
                "Expected 43 previously untouched validation "
                f"participants; found {len(evaluation_ids)}."
            )

        if calibration_ids & evaluation_ids:
            raise RuntimeError(
                "Calibration/evaluation participant overlap detected."
            )

        log(
            f"Calibration participants: {len(calibration_ids)}",
            log_path
        )

        log(
            f"Evaluation participants: {len(evaluation_ids)}",
            log_path
        )

        # Freeze thresholds and evaluate policy.
        policy_results = evaluate_policies(
            evaluation,
            thresholds
        )

        participant = participant_analysis(
            policy_results
        )

        summary = summarize_thresholds(
            policy_results,
            participant
        )

        degradation = degradation_analysis(
            policy_results
        )

        diagnostic = disagreement_diagnostic(
            recipes
        )

        # Save detailed policy output locally.
        policy_results.to_csv(
            run_dir / "STAGE09_RECIPE_POLICY_RESULTS.csv",
            index=False
        )

        participant.to_csv(
            run_dir / "STAGE09_PARTICIPANT_POLICY_RESULTS.csv",
            index=False
        )

        summary.to_csv(
            run_dir / "STAGE09_THRESHOLD_SUMMARY.csv",
            index=False
        )

        degradation.to_csv(
            run_dir / "STAGE09_DEGRADATION_POLICY_SUMMARY.csv",
            index=False
        )

        write_json(
            run_dir / "STAGE09_DISAGREEMENT_DIAGNOSTIC.json",
            diagnostic
        )

        threshold_dict = {
            str(q): {
                "quantile": q,
                "threshold": float(threshold)
            }
            for q, threshold in thresholds.items()
        }

        write_json(
            run_dir / "STAGE09_FROZEN_THRESHOLDS.json",
            threshold_dict
        )

        # Figures.
        create_figures(
            summary,
            degradation,
            run_dir
        )

        # Overall decision.
        best_row = summary.sort_values(
            "policy_excess_vs_baseline"
        ).iloc[0]

        decision = {
            "stage": "RASC-MRI Stage 09",
            "status": "COMPLETED",
            "created_local": datetime.now().isoformat(
                timespec="seconds"
            ),
            "output_directory": str(run_dir),
            "input_stage08_csv": str(INPUT_CSV),
            "calibration_participants": int(
                len(calibration_ids)
            ),
            "evaluation_participants": int(
                len(evaluation_ids)
            ),
            "calibration_recipes": int(len(calibration)),
            "evaluation_recipes": int(len(evaluation)),
            "thresholds": threshold_dict,
            "disagreement_diagnostic": diagnostic,
            "best_observed_policy_threshold": float(
                best_row["threshold_quantile"]
            ),
            "best_observed_policy_excess_vs_baseline": float(
                best_row["policy_excess_vs_baseline"]
            ),
            "held_out_test_accessed": False,
            "training_performed": False,
            "checkpoint_selection_performed": False,
            "independent_confirmation": False,
            "formal_risk_guarantee": False,
            "limitations": [
                "Internal evaluation within the existing validation cohort.",
                "Only 43 previously untouched validation participants "
                "are used for policy evaluation.",
                "Thresholds are calibrated on the existing 36-person "
                "calibration partition.",
                "Synthetic degradation recipes are repeated measurements, "
                "not independent participants.",
                "Alpha disagreement is a proxy, not a calibrated probability "
                "of anatomical harm.",
                "Fallback is the frozen baseline, not a clinically validated "
                "safe output.",
                "No tissue-level anatomical ground truth or clinical endpoint.",
                "No independent external cohort confirmation."
            ]
        }

        write_json(
            run_dir / "STAGE09_SUMMARY.json",
            decision
        )

        # Human-readable report.
        report = []

        report.append(
            "RASC-MRI STAGE 09 — SELECTIVE FALLBACK POLICY AUDIT"
        )

        report.append("")
        report.append("Status: COMPLETED")
        report.append(
            f"Calibration participants: {len(calibration_ids)}"
        )
        report.append(
            f"Evaluation participants: {len(evaluation_ids)}"
        )

        report.append("")
        report.append(
            "THRESHOLD RESULTS — lower MAE is better"
        )

        for _, row in summary.iterrows():

            report.append(
                f"q={row['threshold_quantile']:.2f} | "
                f"threshold={row['disagreement_threshold']:.8f} | "
                f"coverage={row['ensemble_coverage']:.4f} | "
                f"policy MAE={row['policy_mae']:.8f} | "
                f"baseline MAE={row['baseline_mae']:.8f} | "
                f"ensemble MAE={row['ensemble_mae']:.8f} | "
                f"excess vs baseline="
                f"{row['policy_excess_vs_baseline']:.8f}"
            )

        report.append("")
        report.append(
            "Disagreement versus ensemble excess MAE:"
        )

        report.append(
            str(diagnostic)
        )

        report.append("")
        report.append(
            "Held-out test accessed: NO"
        )
        report.append(
            "Training performed: NO"
        )
        report.append(
            "Formal risk guarantee: NO"
        )
        report.append(
            "Independent confirmation: NO"
        )

        report.append("")
        report.append(
            "This is an internal validation policy audit."
        )

        (
            run_dir / "STAGE09_DECISION_REPORT.txt"
        ).write_text(
            "\n".join(report),
            encoding="utf-8"
        )

        log(
            "STAGE 09 COMPLETED SUCCESSFULLY.",
            log_path
        )

        log(
            f"Results: {run_dir}",
            log_path
        )

        log(
            "Held-out test accessed: NO",
            log_path
        )

    except Exception as exc:

        failure = {
            "status": "FAILED",
            "error": repr(exc),
            "traceback": traceback.format_exc(),
            "created_local": datetime.now().isoformat(
                timespec="seconds"
            ),
            "held_out_test_accessed": False
        }

        write_json(
            run_dir / "STAGE09_FAILURE.json",
            failure
        )

        print(
            traceback.format_exc(),
            flush=True
        )

        raise


if __name__ == "__main__":
    main()