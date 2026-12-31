import sys
import re
import ast
import json
import math
import shutil
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import rasc_mri_degradation_ops_v2 as ops

DATA = Path(r"G:\RASC_MRI_TMI")

STAGE04B = (
    DATA / "11_STAGE04B_MULTIDEGRADATION_INDEX"
    / "RUN_20261228_145827"
)

CSV_FILES = [
    STAGE04B / "STAGE04B_BALANCED_VALIDATION_SAMPLE.csv",
    STAGE04B / "STAGE04B_DEGRADATION_RECIPES.csv",
]

STAGE04C = ROOT / "rasc_mri_stage04c_train_conditioned_3d_baseline.py"

BACKUP_ROOT = DATA / "SOURCE_BACKUPS"
OUT_ROOT = DATA / "STAGE10C_CANONICAL_REAUDIT"

stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
BACKUP_ROOT.mkdir(parents=True, exist_ok=True)

backup = BACKUP_ROOT / (
    f"stage04c_before_canonical_correction_{stamp}.py"
)

# ---------------------------------------------------------
# 1. Verify and correct the Stage04C dispatcher
# ---------------------------------------------------------

if not STAGE04C.exists():
    raise FileNotFoundError(STAGE04C)

source = STAGE04C.read_text(encoding="utf-8-sig")

pattern = re.compile(
    r"(?ms)^def apply_degradation"
    r"\(image, degradation_type, params, rng\):"
    r"\n.*?(?=^def |\Z)"
)

matches = list(pattern.finditer(source))

if len(matches) != 1:
    raise RuntimeError(
        "Expected exactly one Stage04C apply_degradation "
        f"dispatcher; found {len(matches)}. No patch applied."
    )

old_function = matches[0].group(0)

if (
    "apply_resolution_proxy" not in old_function
    or "apply_bias_field" not in old_function
):
    raise RuntimeError(
        "Unexpected Stage04C dispatcher. "
        "Refusing automatic modification."
    )

new_function = '''def apply_degradation(image, degradation_type, params, rng):
    """Use the canonical Stage 10A degradation operators."""
    return degradation_ops.apply_degradation(
        image, degradation_type, params, rng
    )


'''

corrected = (
    source[:matches[0].start()]
    + new_function
    + source[matches[0].end():]
)

if "import rasc_mri_degradation_ops_v2 as degradation_ops" not in corrected:
    import_anchor = "import numpy as np"

    if import_anchor not in corrected:
        raise RuntimeError(
            "Could not find safe NumPy import insertion point."
        )

    corrected = corrected.replace(
        import_anchor,
        import_anchor
        + "\nimport rasc_mri_degradation_ops_v2 as degradation_ops",
        1
    )

# Syntax check before changing the original.
ast.parse(corrected, filename=str(STAGE04C))

# Preserve original source.
shutil.copy2(STAGE04C, backup)

STAGE04C.write_text(corrected, encoding="utf-8")

print("[PASS] Stage04C dispatcher now delegates to shared operators.")
print("[BACKUP]", backup)

# ---------------------------------------------------------
# 2. Audit every Stage04B recipe against canonical resolvers
# ---------------------------------------------------------

records = []
source_counts = []

for csv_path in CSV_FILES:

    if not csv_path.exists():
        raise FileNotFoundError(csv_path)

    df = pd.read_csv(csv_path)

    required = {
        "degradation_type",
        "severity",
        "parameters_json",
    }

    missing = required - set(df.columns)

    if missing:
        raise RuntimeError(
            f"{csv_path.name}: missing columns {sorted(missing)}"
        )

    source_counts.append({
        "source_file": csv_path.name,
        "rows": len(df),
    })

    for row_number, row in enumerate(
        df.to_dict("records"), start=2
    ):

        kind = str(row["degradation_type"]).strip().lower()
        status = "PASS"
        finding = ""
        resolved_value = None

        try:
            params = json.loads(str(row["parameters_json"]))

            if not isinstance(params, dict):
                raise ValueError("parameters_json is not an object")

            if kind == "resolution_proxy":

                raw = params.get(
                    "factor",
                    params.get("downsample_factor")
                )

                if raw is None:
                    raise ValueError("Missing resolution factor")

                raw = float(raw)

                expected = 1.0 / raw if raw >= 1.0 else raw

                resolved_value = ops.resolve_downsample_scale(params)

                if not math.isclose(
                    resolved_value,
                    expected,
                    rel_tol=1e-9,
                    abs_tol=1e-9
                ):
                    raise ValueError(
                        "Canonical resolver does not honour factor"
                    )

                if not 0.0 < resolved_value < 1.0:
                    raise ValueError("Invalid effective downsampling scale")

            elif kind == "bias_field":

                raw = params.get(
                    "bias_log_amplitude",
                    params.get(
                        "bias_strength",
                        params.get("strength")
                    )
                )

                if raw is None:
                    raise ValueError("Missing bias amplitude")

                expected = float(raw)
                resolved_value = ops.resolve_bias_log_amplitude(params)

                if not math.isclose(
                    resolved_value,
                    expected,
                    rel_tol=1e-9,
                    abs_tol=1e-9
                ):
                    raise ValueError(
                        "Canonical resolver does not honour bias amplitude"
                    )

                if not math.isfinite(resolved_value) or resolved_value < 0:
                    raise ValueError("Invalid bias amplitude")

            elif kind in ("gaussian_noise", "rician_noise"):

                sigma = float(params["sigma"])

                if not math.isfinite(sigma) or sigma <= 0:
                    raise ValueError("Invalid noise sigma")

                resolved_value = sigma

            elif kind == "gaussian_blur":

                sigma = float(params["sigma_mm"])

                if not math.isfinite(sigma) or sigma <= 0:
                    raise ValueError("Invalid blur sigma")

                resolved_value = sigma

            else:
                raise ValueError(f"Unknown degradation type: {kind}")

        except Exception as exc:
            status = "FAIL"
            finding = repr(exc)

        records.append({
            "source_file": csv_path.name,
            "source_row": row_number,
            "degradation_type": kind,
            "severity": str(row["severity"]),
            "audit_status": status,
            "resolved_parameter_value": resolved_value,
            "finding": finding,
        })

report = pd.DataFrame(records)

expected_rows = 10505

if len(report) != expected_rows:
    raise RuntimeError(
        f"Expected {expected_rows} recipe rows; found {len(report)}"
    )

# ---------------------------------------------------------
# 3. Check shared implementation integration
# ---------------------------------------------------------

stage_files = {
    "STAGE04C_TRAINING":
        "rasc_mri_stage04c_train_conditioned_3d_baseline.py",

    "STAGE05A_ADAPTIVE_GATE":
        "rasc_mri_stage05a_quality_aware_adaptive_gate.py",

    "STAGE06A_ENSEMBLE":
        "rasc_mri_stage06a_bootstrap_ensemble_uncertainty.py",

    "STAGE06C_FULL_VALIDATION":
        "rasc_mri_stage06c_full_validation_ensemble_evaluation.py",
}

integration = []

for stage, filename in stage_files.items():

    path = ROOT / filename

    if not path.exists():
        integration.append({
            "stage": stage,
            "status": "MISSING_SOURCE",
        })
        continue

    content = path.read_text(encoding="utf-8-sig")

    shared_import = (
        "import rasc_mri_degradation_ops_v2 as degradation_ops"
        in content
    )

    shared_call = (
        "degradation_ops.apply_degradation(" in content
    )

    integration.append({
        "stage": stage,
        "status": (
            "SHARED_OPERATOR"
            if shared_import and shared_call
            else "NOT_SHARED"
        ),
    })

# Stage07 is separately implemented in the repository.
integration.append({
    "stage": "STAGE07_INDEPENDENT_CONFIRMATION",
    "status": "SEPARATE_IMPLEMENTATION_REQUIRES_RECONCILIATION",
})

# ---------------------------------------------------------
# 4. Save new evidence without overwriting historical runs
# ---------------------------------------------------------

out = OUT_ROOT / f"RUN_{stamp}"
out.mkdir(parents=True, exist_ok=False)

report.to_csv(
    out / "STAGE10C_CANONICAL_RECIPE_AUDIT.csv",
    index=False
)

integration_df = pd.DataFrame(integration)

integration_df.to_csv(
    out / "DEGRADATION_IMPLEMENTATION_INTEGRATION_AUDIT.csv",
    index=False
)

counts = report["audit_status"].value_counts().to_dict()

training_shared = any(
    item["stage"] == "STAGE04C_TRAINING"
    and item["status"] == "SHARED_OPERATOR"
    for item in integration
)

summary = {
    "stage": "10C_CANONICAL_REAUDIT",
    "recipe_rows_examined": len(report),
    "source_files_examined": len(CSV_FILES),
    "audit_status_counts": counts,
    "source_integration": integration,
    "stage04c_source_corrected": training_shared,
    "existing_stage04c_checkpoint_requires_retraining": True,
    "held_out_test_accessed": False,
    "historical_outputs_overwritten": False,
    "stage08_stage09_authorized": False,
    "decision": (
        "RECIPE_CONTRACT_FAILURE"
        if counts.get("FAIL", 0) > 0
        else "RECIPE_CONTRACT_PASS_RETRAIN_STAGE04C"
    ),
    "output_directory": str(out),
}

(out / "STAGE10C_CANONICAL_REAUDIT_SUMMARY.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

print("\n========== CANONICAL AUDIT SUMMARY ==========")
print(json.dumps(summary, indent=2))
print("\nOutput:", out)

if counts.get("FAIL", 0) > 0:
    raise SystemExit(2)
