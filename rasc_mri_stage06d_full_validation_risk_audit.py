#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
RASC-MRI Stage 6D
Full-validation uncertainty, risk-ranking and selective-coverage audit.

Reads the frozen Stage 6C CSV exports. Does not train models, tune a deployed
threshold, access MRI volumes, or access the locked test split.

Outputs a timestamped audit directory containing:
  STAGE06D_SUMMARY.json
  STAGE06D_DECISION_REPORT.txt
  STAGE06D_RECIPE_DIAGNOSTICS.csv
  STAGE06D_PARTICIPANT_DIAGNOSTICS.csv
  STAGE06D_PARTITION_DIAGNOSTICS.csv
  STAGE06D_DEGRADATION_DIAGNOSTICS.csv
  STAGE06D_SEVERITY_DIAGNOSTICS.csv
  STAGE06D_RISK_COVERAGE_CURVES.csv
  STAGE06D_BOOTSTRAP_CORRELATIONS.csv
  STAGE06D_INTEGRITY_REPORT.json
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, mannwhitneyu
from sklearn.metrics import roc_auc_score, average_precision_score

INPUT_DIR = Path(
    r"G:\RASC_MRI_TMI\21_STAGE06C_FULL_VALIDATION_ENSEMBLE_EVALUATION"
    r"\RUN_20261230_115252"
)
OUTPUT_ROOT = Path(r"G:\RASC_MRI_TMI\22_STAGE06D_FULL_VALIDATION_RISK_AUDIT")
EXPECTED_PARTICIPANTS = 164
EXPECTED_RECIPES = 1804
EXPECTED_MEMBERS = 3
BOOTSTRAP_REPLICATES = 2000
RANDOM_SEED = 20261230

FILES = {
    "members": "STAGE06C_ALL_VALIDATION_MEMBER_PREDICTIONS.csv",
    "participants": "STAGE06C_ALL_VALIDATION_PARTICIPANT_RESULTS.csv",
    "recipes": "STAGE06C_ALL_VALIDATION_RECIPE_RESULTS.csv",
    "partitions": "STAGE06C_PARTITION_SUMMARY.csv",
    "summary": "STAGE06C_SUMMARY.json",
}
RECIPE_KEY = ["participant_id", "degradation_type", "severity"]
NUMERIC_MEMBER = [
    "alpha", "identity_mae", "baseline_mae", "adaptive_mae",
    "excess_mae_vs_baseline",
]
NUMERIC_RECIPE = [
    "alpha_mean", "alpha_std", "adaptive_mae_mean",
    "adaptive_mae_std_members", "identity_mae", "baseline_mae",
    "excess_mae_vs_baseline",
]
NUMERIC_PARTICIPANT = [
    "recipes", "alpha_mean", "alpha_disagreement_mean", "adaptive_mae",
    "baseline_mae", "identity_mae", "excess_mae_vs_baseline",
    "adaptive_better_than_baseline_recipes",
]
PARTITION_COL = "validation_partition_history"


def clean_obj(x):
    if isinstance(x, dict):
        return {str(k): clean_obj(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean_obj(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if x is pd.NA:
        return None
    return x


def require_columns(df, required, name):
    missing = sorted(set(required) - set(df.columns))
    if missing:
        raise ValueError(f"{name}: missing required columns {missing}")


def to_num(df, cols, name):
    for c in cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
        if df[c].isna().any():
            raise ValueError(f"{name}: nonnumeric or missing values in {c}")


def corr(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 4 or np.unique(x[ok]).size < 2 or np.unique(y[ok]).size < 2:
        return {"rho": None, "p_value": None, "n": int(ok.sum())}
    r = spearmanr(x[ok], y[ok])
    return {"rho": float(r.statistic), "p_value": float(r.pvalue), "n": int(ok.sum())}


def binary_ranking(signal, target):
    s = np.asarray(signal, dtype=float)
    y = np.asarray(target, dtype=bool)
    ok = np.isfinite(s)
    s, y = s[ok], y[ok]
    n, positives = len(y), int(y.sum())
    if n < 4 or positives == 0 or positives == n:
        auc = ap = None
    else:
        auc = float(roc_auc_score(y, s))
        ap = float(average_precision_score(y, s))
    k = max(1, int(math.ceil(n * 0.25))) if n else 0
    order = np.argsort(-s) if n else np.array([], dtype=int)
    selected = y[order[:k]] if k else np.array([], dtype=bool)
    prevalence = positives / n if n else None
    precision = float(selected.mean()) if k else None
    lift = (precision / prevalence) if prevalence and precision is not None else None
    return {
        "n": int(n), "positive_n": positives, "positive_prevalence": prevalence,
        "roc_auc": auc, "average_precision": ap,
        "top_quartile_n": int(k), "top_quartile_precision": precision,
        "top_quartile_lift": float(lift) if lift is not None else None,
    }


def risk_coverage(df, signal, outcome, level):
    """Reject highest signal first; report retained-set mean and upper-tail risk."""
    rows = []
    valid = df[[signal, outcome]].replace([np.inf, -np.inf], np.nan).dropna().copy()
    if valid.empty:
        return rows
    # Tie-safe ordering is deterministic; coverage points are exploratory.
    valid = valid.sort_values([signal], ascending=True, kind="mergesort")
    n = len(valid)
    for reject_pct in [0, 5, 10, 15, 20, 25, 30, 40, 50, 60, 70, 75]:
        reject_n = int(math.floor(n * reject_pct / 100.0))
        kept = valid.iloc[: max(0, n - reject_n)]
        vals = kept[outcome].to_numpy(dtype=float)
        rows.append({
            "analysis_level": level, "uncertainty_signal": signal,
            "risk_outcome": outcome, "rejected_high_uncertainty_percent": reject_pct,
            "rejected_n": reject_n, "retained_n": int(len(kept)),
            "coverage": float(len(kept) / n),
            "retained_mean_risk": float(np.mean(vals)) if len(vals) else None,
            "retained_median_risk": float(np.median(vals)) if len(vals) else None,
            "retained_q90_risk": float(np.quantile(vals, .90)) if len(vals) else None,
            "retained_positive_fraction": float(np.mean(vals > 0)) if len(vals) else None,
        })
    return rows


def cluster_bootstrap(df, signal, outcome, participant_col="participant_id",
                      reps=BOOTSTRAP_REPLICATES, seed=RANDOM_SEED):
    """Participant-cluster bootstrap for recipe-level Spearman correlation."""
    rng = np.random.default_rng(seed)
    ids = df[participant_col].dropna().unique()
    vals = []
    groups = {pid: df.loc[df[participant_col] == pid, [signal, outcome]].to_numpy(float)
              for pid in ids}
    for _ in range(reps):
        sampled = rng.choice(ids, size=len(ids), replace=True)
        chunks = [groups[pid] for pid in sampled]
        arr = np.concatenate(chunks, axis=0)
        x, y = arr[:, 0], arr[:, 1]
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() >= 4 and np.unique(x[ok]).size > 1 and np.unique(y[ok]).size > 1:
            vals.append(float(spearmanr(x[ok], y[ok]).statistic))
    if not vals:
        return {"median_rho": None, "ci95_low": None, "ci95_high": None,
                "valid_replicates": 0, "participants": int(len(ids))}
    return {
        "median_rho": float(np.median(vals)),
        "ci95_low": float(np.quantile(vals, .025)),
        "ci95_high": float(np.quantile(vals, .975)),
        "valid_replicates": int(len(vals)),
        "participants": int(len(ids)),
    }


def summarize_groups(df, group_col):
    records = []
    for key, g in df.groupby(group_col, dropna=False, sort=True):
        records.append({
            group_col: key,
            "recipes": int(len(g)),
            "participants": int(g["participant_id"].nunique()),
            "adaptive_mae_mean": float(g["adaptive_mae_mean"].mean()),
            "baseline_mae_mean": float(g["baseline_mae"].mean()),
            "identity_mae_mean": float(g["identity_mae"].mean()),
            "excess_mae_mean": float(g["excess_mae_vs_baseline"].mean()),
            "alpha_mean": float(g["alpha_mean"].mean()),
            "alpha_disagreement_mean": float(g["alpha_std"].mean()),
            "adaptive_better_than_baseline_n": int(g["ensemble_better_than_baseline"].sum()),
            "adaptive_better_than_baseline_fraction": float(g["ensemble_better_than_baseline"].mean()),
            "adaptive_better_than_identity_n": int(g["ensemble_better_than_identity"].sum()),
            "adaptive_better_than_identity_fraction": float(g["ensemble_better_than_identity"].mean()),
        })
    return pd.DataFrame(records)


def main():
    started = time.time()
    stamp = datetime.now().strftime("RUN_%Y%m%d_%H%M%S")
    out = OUTPUT_ROOT / stamp
    out.mkdir(parents=True, exist_ok=False)

    for fn in FILES.values():
        path = INPUT_DIR / fn
        if not path.is_file():
            raise FileNotFoundError(f"Required Stage 6C input missing: {path}")

    members = pd.read_csv(INPUT_DIR / FILES["members"])
    participants = pd.read_csv(INPUT_DIR / FILES["participants"])
    recipes = pd.read_csv(INPUT_DIR / FILES["recipes"])
    partitions = pd.read_csv(INPUT_DIR / FILES["partitions"])
    stage6c_summary = json.loads((INPUT_DIR / FILES["summary"]).read_text(encoding="utf-8"))

    require_columns(members, ["member", *RECIPE_KEY, *NUMERIC_MEMBER,
                              "adaptive_better_than_baseline"], "member predictions")
    require_columns(recipes, [*RECIPE_KEY, PARTITION_COL, *NUMERIC_RECIPE,
                              "ensemble_better_than_baseline",
                              "ensemble_better_than_identity"], "recipe results")
    require_columns(participants, ["participant_id", PARTITION_COL,
                                   *NUMERIC_PARTICIPANT], "participant results")
    require_columns(partitions, [PARTITION_COL, "participants", "recipes",
                                 "adaptive_mae_mean", "baseline_mae_mean",
                                 "excess_mae_mean", "alpha_disagreement_mean"],
                    "partition summary")

    to_num(members, NUMERIC_MEMBER, "member predictions")
    to_num(recipes, NUMERIC_RECIPE, "recipe results")
    to_num(participants, NUMERIC_PARTICIPANT, "participant results")

    for df, col in [(members, "adaptive_better_than_baseline"),
                    (recipes, "ensemble_better_than_baseline"),
                    (recipes, "ensemble_better_than_identity")]:
        if df[col].dtype != bool:
            mapped = df[col].astype(str).str.strip().str.lower().map(
                {"true": True, "false": False, "1": True, "0": False})
            if mapped.isna().any():
                raise ValueError(f"Could not parse Boolean column {col}")
            df[col] = mapped.astype(bool)

    integrity = {
        "input_directory": str(INPUT_DIR),
        "member_rows": int(len(members)),
        "recipe_rows": int(len(recipes)),
        "participant_rows": int(len(participants)),
        "partition_rows": int(len(partitions)),
        "unique_member_labels": sorted(members["member"].astype(str).unique().tolist()),
        "expected_members_per_recipe": EXPECTED_MEMBERS,
        "duplicate_member_keys": int(members.duplicated(["member", *RECIPE_KEY]).sum()),
        "duplicate_recipe_keys": int(recipes.duplicated(RECIPE_KEY).sum()),
        "duplicate_participant_ids": int(participants["participant_id"].duplicated().sum()),
    }
    if len(recipes) != EXPECTED_RECIPES or len(participants) != EXPECTED_PARTICIPANTS:
        raise ValueError(f"Unexpected Stage 6C row counts: {integrity}")
    if integrity["duplicate_member_keys"] or integrity["duplicate_recipe_keys"] or integrity["duplicate_participant_ids"]:
        raise ValueError(f"Duplicate keys found: {integrity}")
    counts = members.groupby(RECIPE_KEY)["member"].nunique()
    if not (counts == EXPECTED_MEMBERS).all() or len(counts) != EXPECTED_RECIPES:
        raise ValueError("Every recipe must have exactly three distinct ensemble members.")
    if set(recipes["participant_id"]) != set(participants["participant_id"]):
        raise ValueError("Recipe and participant participant-ID sets do not match.")
    if set(members["participant_id"]) != set(participants["participant_id"]):
        raise ValueError("Member and participant participant-ID sets do not match.")

    # Reconstruct all recipe metrics from member-level predictions.
    reconstructed = members.groupby(RECIPE_KEY, as_index=False).agg(
        alpha_mean_reconstructed=("alpha", "mean"),
        alpha_std_reconstructed=("alpha", "std"),
        adaptive_mae_reconstructed=("adaptive_mae", "mean"),
        adaptive_mae_std_reconstructed=("adaptive_mae", "std"),
        baseline_mae_member=("baseline_mae", "mean"),
        identity_mae_member=("identity_mae", "mean"),
        excess_mae_member=("excess_mae_vs_baseline", "mean"),
    )
    check = recipes.merge(reconstructed, on=RECIPE_KEY, how="left", validate="one_to_one")
    diffs = {
        "alpha_mean_max_abs_difference": float(np.max(np.abs(check.alpha_mean - check.alpha_mean_reconstructed))),
        "alpha_std_max_abs_difference": float(np.max(np.abs(check.alpha_std - check.alpha_std_reconstructed))),
        "adaptive_mae_max_abs_difference": float(np.max(np.abs(check.adaptive_mae_mean - check.adaptive_mae_reconstructed))),
        "baseline_mae_max_abs_difference": float(np.max(np.abs(check.baseline_mae - check.baseline_mae_member))),
        "identity_mae_max_abs_difference": float(np.max(np.abs(check.identity_mae - check.identity_mae_member))),
        "excess_mae_max_abs_difference": float(np.max(np.abs(check.excess_mae_vs_baseline - check.excess_mae_member))),
    }
    if max(diffs.values()) > 1e-5:
        raise ValueError(f"Member-to-recipe reconciliation failed: {diffs}")
    integrity["reconstruction_max_abs_differences"] = diffs
    integrity["member_count_per_recipe_min"] = int(counts.min())
    integrity["member_count_per_recipe_max"] = int(counts.max())
    integrity["all_validation_participants_only"] = True
    integrity["held_out_test_accessed"] = False

    # Join participant history onto recipes and verify partition membership.
    recipes = recipes.merge(
        participants[["participant_id", PARTITION_COL]],
        on="participant_id", how="left", suffixes=("", "_participant"),
        validate="many_to_one"
    )
    part_col2 = PARTITION_COL + "_participant"
    if (recipes[PARTITION_COL] != recipes[part_col2]).any():
        raise ValueError("Partition labels disagree between recipe and participant files.")
    recipes = recipes.drop(columns=[part_col2])
    recipes["excess_mae_vs_baseline"] = recipes["adaptive_mae_mean"] - recipes["baseline_mae"]
    recipes["member_alpha_sd"] = recipes["alpha_std"]
    recipes["member_adaptive_mae_sd"] = recipes["adaptive_mae_std_members"]
    recipes["high_adaptive_error"] = recipes["adaptive_mae_mean"] >= recipes["adaptive_mae_mean"].quantile(.75)
    recipes["high_excess_error"] = recipes["excess_mae_vs_baseline"] >= recipes["excess_mae_vs_baseline"].quantile(.75)

    # Participant outcomes are retained as supplied, with consistency checks.
    participants["high_adaptive_error"] = participants["adaptive_mae"] >= participants["adaptive_mae"].quantile(.75)
    participants["high_excess_error"] = participants["excess_mae_vs_baseline"] >= participants["excess_mae_vs_baseline"].quantile(.75)

    signals = ["alpha_std", "alpha_mean", "adaptive_mae_std_members"]
    outcomes = ["adaptive_mae_mean", "excess_mae_vs_baseline"]
    correlations = {}
    ranking = {}
    for sig in signals:
        for outc in outcomes:
            correlations[f"recipe_{sig}_vs_{outc}"] = corr(recipes[sig], recipes[outc])
        ranking[f"{sig}_for_high_adaptive_error"] = binary_ranking(
            recipes[sig], recipes["high_adaptive_error"])
        ranking[f"{sig}_for_high_excess_error"] = binary_ranking(
            recipes[sig], recipes["high_excess_error"])

    participant_correlations = {
        "alpha_disagreement_vs_adaptive_mae": corr(
            participants["alpha_disagreement_mean"], participants["adaptive_mae"]),
        "alpha_disagreement_vs_excess_mae": corr(
            participants["alpha_disagreement_mean"], participants["excess_mae_vs_baseline"]),
        "alpha_mean_vs_adaptive_mae": corr(participants["alpha_mean"], participants["adaptive_mae"]),
        "alpha_mean_vs_excess_mae": corr(participants["alpha_mean"], participants["excess_mae_vs_baseline"]),
    }
    participant_ranking = {
        "alpha_disagreement_for_high_adaptive_error": binary_ranking(
            participants["alpha_disagreement_mean"], participants["high_adaptive_error"]),
        "alpha_disagreement_for_high_excess_error": binary_ranking(
            participants["alpha_disagreement_mean"], participants["high_excess_error"]),
    }

    bootstrap = {}
    for i, (sig, outc) in enumerate([
        ("alpha_std", "adaptive_mae_mean"),
        ("alpha_std", "excess_mae_vs_baseline"),
        ("adaptive_mae_std_members", "adaptive_mae_mean"),
        ("adaptive_mae_std_members", "excess_mae_vs_baseline"),
    ]):
        bootstrap[f"{sig}_vs_{outc}"] = cluster_bootstrap(
            recipes, sig, outc, seed=RANDOM_SEED + i)

    # Selective risk/coverage: exploratory ranking, no selected threshold asserted.
    rc_rows = []
    for sig in signals:
        for outc in outcomes:
            rc_rows.extend(risk_coverage(recipes, sig, outc, "recipe"))
    rc_rows.extend(risk_coverage(
        participants.rename(columns={"alpha_disagreement_mean": "alpha_std",
                                     "adaptive_mae": "adaptive_mae_mean",
                                     "excess_mae_vs_baseline": "excess_mae_vs_baseline"}),
        "alpha_std", "adaptive_mae_mean", "participant"))
    rc_rows.extend(risk_coverage(
        participants.rename(columns={"alpha_disagreement_mean": "alpha_std",
                                     "adaptive_mae": "adaptive_mae_mean",
                                     "excess_mae_vs_baseline": "excess_mae_vs_baseline"}),
        "alpha_std", "excess_mae_vs_baseline", "participant"))
    risk_coverage_df = pd.DataFrame(rc_rows)

    partition_diag = summarize_groups(recipes, PARTITION_COL)
    degradation_diag = summarize_groups(recipes, "degradation_type")
    severity_diag = summarize_groups(recipes, "severity")

    # Add within-partition correlations and ranking, with sample sizes explicit.
    partition_correlations = {}
    for label, g in recipes.groupby(PARTITION_COL, sort=True):
        partition_correlations[str(label)] = {
            "participants": int(g["participant_id"].nunique()),
            "recipes": int(len(g)),
            "alpha_disagreement_vs_adaptive_mae": corr(g["alpha_std"], g["adaptive_mae_mean"]),
            "alpha_disagreement_vs_excess_mae": corr(g["alpha_std"], g["excess_mae_vs_baseline"]),
            "ranking_high_excess_error": binary_ranking(g["alpha_std"], g["high_excess_error"]),
        }

    # Participant-level cluster bootstrap is the primary uncertainty interval.
    summary = {
        "stage": "RASC-MRI Stage 6D full-validation uncertainty and risk audit",
        "status": "COMPLETED",
        "created_local": datetime.now().isoformat(timespec="seconds"),
        "input_directory": str(INPUT_DIR),
        "output_directory": str(out),
        "records": {
            "validation_recipes": int(len(recipes)),
            "validation_participants": int(participants["participant_id"].nunique()),
            "member_prediction_rows": int(len(members)),
            "ensemble_members": EXPECTED_MEMBERS,
        },
        "overall_performance": {
            "adaptive_mae_mean": float(recipes["adaptive_mae_mean"].mean()),
            "baseline_mae_mean": float(recipes["baseline_mae"].mean()),
            "identity_mae_mean": float(recipes["identity_mae"].mean()),
            "excess_mae_mean": float(recipes["excess_mae_vs_baseline"].mean()),
            "adaptive_better_than_baseline_n": int(recipes["ensemble_better_than_baseline"].sum()),
            "adaptive_better_than_baseline_fraction": float(recipes["ensemble_better_than_baseline"].mean()),
            "adaptive_better_than_identity_n": int(recipes["ensemble_better_than_identity"].sum()),
            "adaptive_better_than_identity_fraction": float(recipes["ensemble_better_than_identity"].mean()),
            "alpha_mean": float(recipes["alpha_mean"].mean()),
            "alpha_disagreement_mean": float(recipes["alpha_std"].mean()),
        },
        "recipe_correlations": correlations,
        "participant_correlations": participant_correlations,
        "recipe_high_error_ranking": ranking,
        "participant_high_error_ranking": participant_ranking,
        "participant_cluster_bootstrap": bootstrap,
        "partition_correlations": partition_correlations,
        "integrity": integrity,
        "methodology": {
            "bootstrap_unit": "participant; all recipes for sampled participants retained together",
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "high_error_definition": "top quartile of the corresponding outcome in this validation dataset",
            "risk_coverage": "rank by signal, reject highest-signal cases; exploratory only",
            "threshold_tuned": False,
            "models_retrained": False,
            "held_out_test_accessed": False,
        },
        "limitations": [
            "All analyses use the Stage 6C development validation split, not the locked test split.",
            "The 85 checkpoint-selection and 36 calibration participants were previously used in Stage 6A; the 43 previously untouched participants are the only validation subset unused by Stage 6A selection/calibration.",
            "Repeated recipes are clustered by participant for bootstrap inference.",
            "Risk-coverage curves are exploratory and do not establish a calibrated selective-risk guarantee.",
            "The ensemble alpha standard deviation is a disagreement proxy, not calibrated uncertainty.",
            "Evaluation is one deterministic patch per participant and recipe, not full-volume inference.",
            "Synthetic degradation conditions do not establish performance on real unseen artifacts.",
            "No tissue-level anatomical ground truth or clinical endpoint is used.",
            "The Stage 4C resolution proxy clamp remains unchanged.",
        ],
    }

    # Simple transparent decision, deliberately conservative.
    rho_excess = participant_correlations["alpha_disagreement_vs_excess_mae"]["rho"]
    auc_excess = participant_ranking["alpha_disagreement_for_high_excess_error"]["roc_auc"]
    ci = bootstrap["alpha_std_vs_excess_mae_vs_baseline"]
    if rho_excess is not None and auc_excess is not None and rho_excess > 0.20 and auc_excess > 0.65:
        decision = "PROMISING_RELATIVE_EXCESS_ERROR_SIGNAL_REQUIRES_INDEPENDENT_CONFIRMATION"
    elif rho_excess is not None and rho_excess > 0 and auc_excess is not None and auc_excess > 0.55:
        decision = "WEAK_RELATIVE_EXCESS_ERROR_SIGNAL"
    else:
        decision = "UNCERTAINTY_SIGNAL_NOT_SUFFICIENT_FOR_RISK_CONTROL"
    summary["decision"] = decision
    summary["decision_note"] = (
        "This decision is exploratory and does not authorize a risk threshold, "
        "formal guarantee, clinical safety claim, or test-set access."
    )

    # Write complete diagnostic tables.
    recipes.to_csv(out / "STAGE06D_RECIPE_DIAGNOSTICS.csv", index=False)
    participants.to_csv(out / "STAGE06D_PARTICIPANT_DIAGNOSTICS.csv", index=False)
    partition_diag.to_csv(out / "STAGE06D_PARTITION_DIAGNOSTICS.csv", index=False)
    degradation_diag.to_csv(out / "STAGE06D_DEGRADATION_DIAGNOSTICS.csv", index=False)
    severity_diag.to_csv(out / "STAGE06D_SEVERITY_DIAGNOSTICS.csv", index=False)
    risk_coverage_df.to_csv(out / "STAGE06D_RISK_COVERAGE_CURVES.csv", index=False)

    bootstrap_rows = []
    for key, val in bootstrap.items():
        bootstrap_rows.append({"analysis": key, **val})
    pd.DataFrame(bootstrap_rows).to_csv(out / "STAGE06D_BOOTSTRAP_CORRELATIONS.csv", index=False)

    (out / "STAGE06D_INTEGRITY_REPORT.json").write_text(
        json.dumps(clean_obj(integrity), indent=2), encoding="utf-8")
    (out / "STAGE06D_SUMMARY.json").write_text(
        json.dumps(clean_obj(summary), indent=2), encoding="utf-8")

    report = [
        "RASC-MRI STAGE 6D — FULL VALIDATION UNCERTAINTY AND RISK AUDIT",
        "=" * 76,
        f"Created: {summary['created_local']}",
        f"Recipes: {len(recipes)} | Participants: {participants['participant_id'].nunique()} | Member rows: {len(members)}",
        "",
        "OVERALL PERFORMANCE",
        f"Adaptive MAE: {summary['overall_performance']['adaptive_mae_mean']:.8f}",
        f"Baseline MAE: {summary['overall_performance']['baseline_mae_mean']:.8f}",
        f"Excess MAE: {summary['overall_performance']['excess_mae_mean']:.8f}",
        f"Adaptive better than baseline: {summary['overall_performance']['adaptive_better_than_baseline_n']}/{len(recipes)}",
        "",
        "PARTICIPANT-LEVEL SIGNAL",
        f"Alpha disagreement vs adaptive MAE: {participant_correlations['alpha_disagreement_vs_adaptive_mae']}",
        f"Alpha disagreement vs excess MAE: {participant_correlations['alpha_disagreement_vs_excess_mae']}",
        f"High excess-error ranking: {participant_ranking['alpha_disagreement_for_high_excess_error']}",
        f"Cluster bootstrap alpha disagreement vs excess MAE: {bootstrap['alpha_std_vs_excess_mae_vs_baseline']}",
        "",
        f"DECISION: {decision}",
        "",
        "INTERPRETATION: exploratory development-validation analysis only.",
        "No formal risk guarantee, calibrated uncertainty claim, clinical safety claim,",
        "threshold tuning, model retraining, or held-out test access.",
        "",
        f"Output directory: {out}",
    ]
    (out / "STAGE06D_DECISION_REPORT.txt").write_text("\n".join(report), encoding="utf-8")

    print("=" * 76)
    print("RASC-MRI STAGE 6D — COMPLETED")
    print("=" * 76)
    print(f"Recipes: {len(recipes)} / {EXPECTED_RECIPES}")
    print(f"Participants: {participants['participant_id'].nunique()} / {EXPECTED_PARTICIPANTS}")
    print(f"Member predictions: {len(members)}")
    print(f"Decision: {decision}")
    print(f"Output: {out}")
    print(f"Elapsed seconds: {time.time() - started:.1f}")
    print("\nFiles:")
    for f in sorted(out.iterdir()):
        print(f"  {f.name} ({f.stat().st_size:,} bytes)")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("\nSTAGE 6D FAILED:", repr(exc), file=sys.stderr)
        traceback.print_exc()
        sys.exit(1)
