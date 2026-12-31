#!/usr/bin/env python
"""
RASC-MRI Stage 6B: participant-clustered diagnostics for Stage 6A ensemble
uncertainty proxies.

Reads only the Stage 6A calibration CSVs. Does not read MRI volumes, masks,
checkpoints, or the held-out test split. Outputs are participant-level research
diagnostics, not calibrated probabilities or formal risk guarantees.

Keep all participant-level output CSVs private.
"""
from __future__ import annotations

import json
import math
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr

ROOT = Path(r"G:\RASC_MRI_TMI")
INPUT = ROOT / "19_STAGE06A_UNCERTAINTY_ENSEMBLE" / "RUN_20261230_094709"
OUTPUT_ROOT = ROOT / "20_STAGE06B_UNCERTAINTY_DIAGNOSTICS"

CAL_FILE = INPUT / "STAGE06A_CALIBRATION_ENSEMBLE_RESULTS.csv"
MEM_FILE = INPUT / "STAGE06A_MEMBER_PREDICTIONS.csv"
PART_FILE = INPUT / "STAGE06A_PARTICIPANT_SUMMARY.csv"

EXPECTED_CAL = {
    "participant_id", "degradation_type", "severity", "1", "2", "3",
    "alpha_mean", "alpha_std", "ensemble_adaptive_mae_mean", "identity_mae",
    "baseline_mae", "ensemble_better_than_baseline",
    "ensemble_better_than_identity",
}
EXPECTED_MEM = {
    "member", "participant_id", "degradation_type", "severity", "alpha",
    "identity_mae", "baseline_mae", "adaptive_mae", "absolute_error",
    "adaptive_better_than_baseline",
}
EXPECTED_PART = {
    "participant_id", "alpha_mean", "alpha_std_mean", "adaptive_mae",
    "baseline_mae", "identity_mae", "recipes",
}
KEY = ["participant_id", "degradation_type", "severity"]
SEED = 20261230
BOOTSTRAPS = 2000


def clean(x):
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, float):
        return None if not math.isfinite(x) else x
    return x


def require_columns(df, required, label):
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"{label}: missing columns: {missing}")


def rho(x, y):
    x = pd.to_numeric(pd.Series(x), errors="coerce")
    y = pd.to_numeric(pd.Series(y), errors="coerce")
    ok = x.notna() & y.notna() & np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 4 or x[ok].nunique() < 2 or y[ok].nunique() < 2:
        return {"rho": None, "p_value": None, "n": int(ok.sum())}
    r = spearmanr(x[ok], y[ok])
    return {"rho": float(r.statistic), "p_value": float(r.pvalue), "n": int(ok.sum())}


def rank_metrics(score, error):
    d = pd.DataFrame({"score": score, "error": error}).dropna()
    if len(d) < 8 or d["score"].nunique() < 2 or d["error"].nunique() < 2:
        return {"high_error_auc": None, "top_quartile_lift": None,
                "n": int(len(d)), "high_error_n": None, "selected_n": None}
    cutoff = d["error"].quantile(0.75)
    high = d["error"] >= cutoff
    if high.all() or (~high).all():
        auc = None
    else:
        u = mannwhitneyu(d.loc[high, "score"], d.loc[~high, "score"],
                         alternative="greater").statistic
        auc = float(u / (high.sum() * (~high).sum()))
    q = d["score"].quantile(0.75)
    selected = d["score"] >= q
    prevalence = float(high.mean())
    selected_rate = float(high[selected].mean()) if selected.any() else None
    lift = (selected_rate / prevalence) if prevalence > 0 and selected_rate is not None else None
    return {"high_error_auc": auc, "top_quartile_lift": lift,
            "n": int(len(d)), "high_error_n": int(high.sum()),
            "selected_n": int(selected.sum())}


def cluster_bootstrap(frame, score_col, error_col, reps=BOOTSTRAPS):
    """Participant-cluster bootstrap; each sampled participant contributes all recipes."""
    ids = frame["participant_id"].dropna().unique()
    if len(ids) < 8:
        return {"median_rho": None, "ci95_low": None, "ci95_high": None,
                "valid_replicates": 0, "participants": int(len(ids))}
    rng = np.random.default_rng(SEED)
    vals = []
    groups = {pid: frame.loc[frame.participant_id == pid, [score_col, error_col]]
              for pid in ids}
    for _ in range(reps):
        sampled = rng.choice(ids, size=len(ids), replace=True)
        pieces = [groups[pid] for pid in sampled]
        boot = pd.concat(pieces, ignore_index=True)
        r = rho(boot[score_col], boot[error_col])["rho"]
        if r is not None and np.isfinite(r):
            vals.append(r)
    if not vals:
        return {"median_rho": None, "ci95_low": None, "ci95_high": None,
                "valid_replicates": 0, "participants": int(len(ids))}
    return {"median_rho": float(np.median(vals)),
            "ci95_low": float(np.quantile(vals, .025)),
            "ci95_high": float(np.quantile(vals, .975)),
            "valid_replicates": int(len(vals)), "participants": int(len(ids))}


def group_summary(df, column):
    rows = []
    for value, g in df.groupby(column, dropna=False):
        rows.append({
            column: str(value),
            "recipes": int(len(g)),
            "participants": int(g.participant_id.nunique()),
            "alpha_mean": float(g.alpha_mean.mean()),
            "alpha_std_mean": float(g.alpha_std.mean()),
            "adaptive_mae_mean": float(g.adaptive_mae.mean()),
            "baseline_mae_mean": float(g.baseline_mae.mean()),
            "excess_mae_mean": float((g.adaptive_mae - g.baseline_mae).mean()),
            "adaptive_better_than_baseline": int((g.adaptive_mae < g.baseline_mae).sum()),
        })
    return pd.DataFrame(rows)


def main():
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = OUTPUT_ROOT / f"RUN_{stamp}"
    out.mkdir(parents=True, exist_ok=False)

    cal = pd.read_csv(CAL_FILE)
    mem = pd.read_csv(MEM_FILE)
    part = pd.read_csv(PART_FILE)
    require_columns(cal, EXPECTED_CAL, "calibration")
    require_columns(mem, EXPECTED_MEM, "member predictions")
    require_columns(part, EXPECTED_PART, "participant summary")

    for df in (cal, mem, part):
        df["participant_id"] = df["participant_id"].astype(str)
    if cal.duplicated(KEY).any():
        raise ValueError("Duplicate recipe keys in calibration file.")
    if mem.duplicated(KEY + ["member"]).any():
        raise ValueError("Duplicate participant/degradation/severity/member rows.")
    if part.participant_id.duplicated().any():
        raise ValueError("Duplicate participant rows in participant summary.")

    counts = mem.groupby(KEY, dropna=False).size()
    if not (counts == 3).all() or len(counts) != len(cal):
        raise ValueError("Expected exactly three member predictions for each calibration recipe.")
    if set(cal.participant_id) != set(part.participant_id):
        raise ValueError("Participant IDs differ between calibration and participant summary.")

    # Reconstruct ensemble recipe statistics from member-level predictions.
    agg = mem.groupby(KEY, as_index=False).agg(
        alpha_rebuilt=("alpha", "mean"),
        alpha_sd_rebuilt=("alpha", "std"),
        adaptive_rebuilt=("adaptive_mae", "mean"),
        adaptive_sd_members=("adaptive_mae", "std"),
        member_error_sd=("absolute_error", "std"),
    )
    d = cal.merge(agg, on=KEY, how="left", validate="one_to_one")
    if d[["alpha_rebuilt", "adaptive_rebuilt"]].isna().any().any():
        raise ValueError("Failed to reconstruct some calibration recipe statistics.")
    d["alpha_reconstruction_abs_diff"] = (d.alpha_mean - d.alpha_rebuilt).abs()
    d["alpha_sd_reconstruction_abs_diff"] = (d.alpha_std - d.alpha_sd_rebuilt).abs()
    d["adaptive_reconstruction_abs_diff"] = (
        d.ensemble_adaptive_mae_mean - d.adaptive_rebuilt
    ).abs()
    d["adaptive_mae"] = d.adaptive_rebuilt
    d["excess_mae"] = d.adaptive_mae - d.baseline_mae
    d["alpha_disagreement"] = d.alpha_sd_rebuilt

    # Participant-level aggregates, using the recipe-level reconstruction.
    p = d.groupby("participant_id", as_index=False).agg(
        alpha_mean=("alpha_rebuilt", "mean"),
        alpha_disagreement_mean=("alpha_disagreement", "mean"),
        adaptive_mae=("adaptive_mae", "mean"),
        baseline_mae=("baseline_mae", "mean"),
        identity_mae=("identity_mae", "mean"),
        excess_mae=("excess_mae", "mean"),
        recipes=("severity", "size"),
    )
    p = p.merge(part[["participant_id", "alpha_mean", "alpha_std_mean",
                      "adaptive_mae", "baseline_mae", "identity_mae", "recipes"]],
                on="participant_id", suffixes=("_rebuilt", "_source"),
                validate="one_to_one")
    p["alpha_mean_abs_diff"] = (p.alpha_mean_rebuilt - p.alpha_mean_source).abs()
    p["adaptive_mae_abs_diff"] = (p.adaptive_mae_rebuilt - p.adaptive_mae_source).abs()

    metrics = {
        "recipe_alpha_disagreement_vs_adaptive_mae": rho(d.alpha_disagreement, d.adaptive_mae),
        "recipe_alpha_disagreement_vs_excess_mae": rho(d.alpha_disagreement, d.excess_mae),
        "recipe_alpha_mean_vs_adaptive_mae": rho(d.alpha_mean, d.adaptive_mae),
        "recipe_member_alpha_sd_vs_member_error_sd": rho(d.alpha_sd_rebuilt, d.member_error_sd),
        "participant_alpha_disagreement_vs_adaptive_mae": rho(
            p.alpha_disagreement_mean, p.adaptive_mae_rebuilt),
        "participant_alpha_disagreement_vs_excess_mae": rho(
            p.alpha_disagreement_mean, p.excess_mae),
    }
    ranking = {
        "recipe_alpha_disagreement_for_high_adaptive_mae": rank_metrics(
            d.alpha_disagreement, d.adaptive_mae),
        "recipe_alpha_disagreement_for_high_excess_mae": rank_metrics(
            d.alpha_disagreement, d.excess_mae),
        "participant_alpha_disagreement_for_high_adaptive_mae": rank_metrics(
            p.alpha_disagreement_mean, p.adaptive_mae_rebuilt),
        "participant_alpha_disagreement_for_high_excess_mae": rank_metrics(
            p.alpha_disagreement_mean, p.excess_mae),
    }
    boot = {
        "recipe_alpha_disagreement_vs_adaptive_mae": cluster_bootstrap(
            d, "alpha_disagreement", "adaptive_mae"),
        "recipe_alpha_disagreement_vs_excess_mae": cluster_bootstrap(
            d, "alpha_disagreement", "excess_mae"),
    }

    participant_rho = metrics["participant_alpha_disagreement_vs_adaptive_mae"]["rho"]
    participant_auc = ranking[
        "participant_alpha_disagreement_for_high_adaptive_mae"
    ]["high_error_auc"]
    participant_lift = ranking[
        "participant_alpha_disagreement_for_high_adaptive_mae"
    ]["top_quartile_lift"]
    if (participant_rho is not None and participant_auc is not None
            and participant_lift is not None
            and participant_rho > .20 and participant_auc > .60
            and participant_lift > 1.0):
        decision = "PROMISING_PROXY_REQUIRES_INDEPENDENT_VALIDATION"
    elif (participant_rho is not None and participant_auc is not None
          and participant_rho > 0 and participant_auc > .55):
        decision = "WEAK_SIGNAL_NOT_READY_FOR_RISK_CONTROL"
    else:
        decision = "UNCERTAINTY_PROXY_NOT_VALIDATED"

    d.to_csv(out / "STAGE06B_RECIPE_DIAGNOSTICS.csv", index=False)
    p.to_csv(out / "STAGE06B_PARTICIPANT_DIAGNOSTICS.csv", index=False)
    group_summary(d, "degradation_type").to_csv(
        out / "STAGE06B_DEGRADATION_DIAGNOSTICS.csv", index=False)
    group_summary(d, "severity").to_csv(
        out / "STAGE06B_SEVERITY_DIAGNOSTICS.csv", index=False)

    rank_rows = []
    for name, result in ranking.items():
        rank_rows.append({"analysis": name, **result})
    pd.DataFrame(rank_rows).to_csv(out / "STAGE06B_UNCERTAINTY_RANKING.csv", index=False)

    summary = {
        "stage": "6B",
        "created_local": datetime.now().isoformat(timespec="seconds"),
        "input_directory": str(INPUT),
        "output_directory": str(out),
        "calibration_recipes": int(len(cal)),
        "member_prediction_rows": int(len(mem)),
        "participants": int(p.participant_id.nunique()),
        "members_per_recipe": 3,
        "reconstruction_max_abs_differences": {
            "alpha_mean": float(d.alpha_reconstruction_abs_diff.max()),
            "alpha_std": float(d.alpha_sd_reconstruction_abs_diff.max()),
            "adaptive_mae": float(d.adaptive_reconstruction_abs_diff.max()),
        },
        "correlations": metrics,
        "participant_cluster_bootstrap": boot,
        "high_error_ranking": ranking,
        "decision": decision,
        "held_out_test_accessed": False,
        "risk_constraint_implemented": False,
        "uncertainty_is_calibrated_probability": False,
        "formal_risk_guarantee": False,
        "clinical_safety_claim": False,
        "limitations": [
            "Diagnostics reuse the Stage 6A calibration holdout and are not independent validation.",
            "Participant count is small; repeated recipes are clustered by participant.",
            "Ensemble alpha disagreement is only a candidate proxy, not calibrated uncertainty.",
            "Synthetic degradation conditions do not establish performance on real unseen artifacts.",
            "No held-out test participants, MRI volumes, masks, or checkpoints are accessed.",
        ],
    }
    with open(out / "STAGE06B_SUMMARY.json", "w", encoding="utf-8") as f:
        json.dump(clean(summary), f, indent=2, allow_nan=False)

    lines = [
        "RASC-MRI STAGE 6B UNCERTAINTY DIAGNOSTIC",
        "=" * 48,
        f"Recipes: {len(cal)}",
        f"Participants: {p.participant_id.nunique()}",
        f"Decision: {decision}",
        "",
        "Participant-level alpha disagreement vs adaptive MAE:",
        json.dumps(clean(metrics["participant_alpha_disagreement_vs_adaptive_mae"]), indent=2),
        "",
        "Participant-level high-error ranking:",
        json.dumps(clean(ranking["participant_alpha_disagreement_for_high_adaptive_mae"]), indent=2),
        "",
        "Participant-cluster bootstrap (recipe-level):",
        json.dumps(clean(boot), indent=2),
        "",
        "Interpretation: diagnostics only. No calibrated uncertainty, risk constraint,",
        "formal guarantee, anatomical safety, or clinical validity is established.",
        "This is not independent validation because it reuses the Stage 6A calibration holdout.",
    ]
    (out / "STAGE06B_DECISION_REPORT.txt").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(clean(summary), indent=2))
    print(f"\nOUTPUT: {out}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nSTAGE 6B FAILED: {exc}")
        traceback.print_exc()
        raise
