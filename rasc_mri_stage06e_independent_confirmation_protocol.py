#!/usr/bin/env python3
"""
RASC-MRI Stage 6E
Generate a locked independent-confirmation protocol and blank input templates.

This stage DOES NOT train, tune, evaluate, or access the held-out test set.
It prepares the requirements for a genuinely independent cohort evaluation.
"""

from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path

DATA_ROOT = Path(r"G:\RASC_MRI_TMI")
OUTPUT_ROOT = DATA_ROOT / "23_STAGE06E_INDEPENDENT_CONFIRMATION_PROTOCOL"

PREDICTION_COLUMNS = [
    "participant_id",
    "site_id",
    "cohort_id",
    "degradation_type",
    "severity",
    "recipe_id",
    "baseline_mae",
    "adaptive_mae",
    "identity_mae",
    "alpha_mean",
    "alpha_disagreement",
    "member_error_sd",
    "n_ensemble_members",
    "model_checkpoint_id",
    "degradation_seed",
    "evaluation_status",
]

PARTICIPANT_COLUMNS = [
    "participant_id",
    "site_id",
    "cohort_id",
    "acquisition_dataset",
    "independent_of_training",
    "independent_of_model_selection",
    "independent_of_calibration",
    "independent_of_stage06c_stage06d_analysis",
    "eligible_for_confirmation",
    "exclusion_reason",
]

PROTOCOL = {
    "stage": "06E",
    "title": "Independent confirmation protocol for relative excess restoration error",
    "status": "PROTOCOL_TEMPLATE_ONLY_NOT_AN_EVALUATION",
    "primary_endpoint": "participant-level mean excess MAE = adaptive_mae - baseline_mae",
    "primary_signal": "participant-level ensemble alpha disagreement",
    "secondary_signals": [
        "ensemble member error standard deviation",
        "alpha mean",
    ],
    "primary_hypothesis": (
        "Higher ensemble disagreement is positively associated with greater "
        "participant-level excess MAE relative to the frozen baseline."
    ),
    "analysis_unit": "participant",
    "repeated_measures_rule": (
        "Aggregate recipes within participant before primary inferential analysis. "
        "Do not treat degradation recipes as independent participants."
    ),
    "model_rule": (
        "Use the already frozen model and ensemble. No retraining, checkpoint "
        "selection, threshold tuning, or model modification on the confirmation cohort."
    ),
    "cohort_rule": (
        "Confirmation participants must be independent of training, model selection, "
        "calibration, and all Stage 6C/6D exploratory analysis. If a participant "
        "appeared in any prior development/evaluation partition, exclude them from "
        "the primary independent-confirmation analysis."
    ),
    "test_set_rule": (
        "Do not read or use the locked 164-participant held-out test set in Stage 6E."
    ),
    "primary_statistics": [
        "Spearman correlation between participant-level alpha disagreement and excess MAE",
        "Participant-bootstrap 95% confidence interval for that correlation",
    ],
    "secondary_statistics": [
        "Spearman correlation between member error SD and excess MAE",
        "High-excess-error discrimination (ROC AUC and average precision), exploratory only",
        "Risk-coverage curves, exploratory only",
        "Results stratified by degradation type and severity, descriptive only",
    ],
    "interpretation_guardrails": [
        "A positive correlation does not establish calibrated uncertainty.",
        "A risk-coverage curve does not establish a formal risk guarantee.",
        "Synthetic corruption results do not establish clinical safety.",
        "Do not claim independent confirmation unless cohort independence is documented.",
        "Report participant counts and site distribution; recipes are repeated measures.",
    ],
    "required_prediction_columns": PREDICTION_COLUMNS,
    "required_participant_manifest_columns": PARTICIPANT_COLUMNS,
    "minimum_checks_before_analysis": [
        "Unique participant manifest rows",
        "Every prediction participant exists in the manifest",
        "No excluded or non-independent participant enters the primary analysis",
        "At least two valid recipes per participant",
        "All rows use the same frozen model checkpoint and ensemble definition",
        "No missing or non-finite endpoint or signal values",
        "No duplicate participant/degradation/severity/recipe combinations",
        "At least two ensemble members represented for every recipe",
    ],
    "important_limitation": (
        "This script only creates the protocol and blank templates. It does not "
        "create independent data or certify that any future cohort is independent."
    ),
}

def write_csv_template(path: Path, columns: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()

def main() -> None:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = OUTPUT_ROOT / f"RUN_{stamp}"
    out.mkdir(parents=True, exist_ok=False)

    protocol_path = out / "STAGE06E_LOCKED_CONFIRMATION_PROTOCOL.json"
    prediction_path = out / "STAGE06E_INDEPENDENT_PREDICTION_TEMPLATE.csv"
    manifest_path = out / "STAGE06E_PARTICIPANT_INDEPENDENCE_MANIFEST_TEMPLATE.csv"
    readme_path = out / "STAGE06E_README.txt"

    protocol_path.write_text(
        json.dumps(PROTOCOL, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    write_csv_template(prediction_path, PREDICTION_COLUMNS)
    write_csv_template(manifest_path, PARTICIPANT_COLUMNS)

    readme = f"""RASC-MRI STAGE 6E — INDEPENDENT CONFIRMATION PROTOCOL

Created: {datetime.now().isoformat(timespec='seconds')}
Status: TEMPLATE ONLY. NO MODEL EVALUATION WAS PERFORMED.

Files:
1. STAGE06E_LOCKED_CONFIRMATION_PROTOCOL.json
   Frozen endpoint, primary signal, cohort-independence rules, and interpretation limits.

2. STAGE06E_INDEPENDENT_PREDICTION_TEMPLATE.csv
   One row per participant × degradation × severity × recipe.
   Populate only using predictions from the frozen model/ensemble on a genuinely
   independent confirmation cohort.

3. STAGE06E_PARTICIPANT_INDEPENDENCE_MANIFEST_TEMPLATE.csv
   One row per participant. Document independence from training, selection,
   calibration, and Stage 6C/6D analysis.

DO NOT:
- Insert any of the previously evaluated 164 validation participants into the
  primary independent-confirmation cohort.
- Access the locked 164-participant held-out test set.
- Retrain, select checkpoints, tune thresholds, or alter the model using the
  confirmation cohort.
- Treat multiple recipes from one participant as independent subjects.
- Upload participant identifiers, MRI data, masks, or sensitive records to GitHub.

Before analysis, obtain an external/genuinely independent cohort and document
the participant-level independence criteria. A blank template is not evidence
that an independent cohort exists.
"""
    readme_path.write_text(readme, encoding="utf-8")

    print("=" * 76)
    print("RASC-MRI STAGE 6E — PROTOCOL PACK CREATED")
    print("=" * 76)
    print(f"Output: {out}")
    print("Status: TEMPLATE ONLY — no model evaluation performed")
    print("Files:")
    for path in (protocol_path, prediction_path, manifest_path, readme_path):
        print(f"  {path.name} ({path.stat().st_size:,} bytes)")
    print("\nNo MRI data, participant data, model checkpoints, or held-out test data accessed.")

if __name__ == "__main__":
    main()
