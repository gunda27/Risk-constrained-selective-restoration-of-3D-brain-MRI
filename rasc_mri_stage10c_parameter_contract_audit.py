from pathlib import Path
from datetime import datetime
import json
import pandas as pd

PROJECT = Path(r"G:\RASC_MRI_TMI")
STAGE4B = (
    PROJECT
    / "11_STAGE04B_MULTIDEGRADATION_INDEX"
    / "RUN_20261228_145827"
)

OUT = (
    PROJECT
    / "27_STAGE10C_DEGRADATION_PARAMETER_CONTRACT_AUDIT"
    / f"RUN_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
)
OUT.mkdir(parents=True, exist_ok=False)

def parse_params(value):
    if isinstance(value, dict):
        return value
    if value is None:
        return {}
    try:
        if pd.isna(value):
            return {}
    except (TypeError, ValueError):
        pass
    try:
        return json.loads(str(value))
    except Exception:
        return {"_PARSE_ERROR": str(value)}

csv_files = sorted(STAGE4B.rglob("*.csv"))

if not csv_files:
    raise RuntimeError(f"No CSV files found under {STAGE4B}")

records = []
file_summary = []

for csv_path in csv_files:
    try:
        df = pd.read_csv(csv_path)
    except Exception as exc:
        file_summary.append({
            "file": str(csv_path),
            "status": "READ_ERROR",
            "error": str(exc),
        })
        continue

    required = {
        "degradation_type",
        "severity",
        "parameters_json",
    }

    if not required.issubset(df.columns):
        continue

    file_summary.append({
        "file": str(csv_path),
        "status": "READ",
        "rows": len(df),
    })

    for idx, row in df.iterrows():
        params = parse_params(row["parameters_json"])
        kind = str(row["degradation_type"]).strip().lower()
        severity = str(row["severity"]).strip().lower()

        result = {
            "source_file": str(csv_path),
            "source_row": int(idx) + 2,
            "participant_id": row.get("participant_id", ""),
            "degradation_type": kind,
            "severity": severity,
            "parameters_json": json.dumps(
                params, sort_keys=True
            ),
            "audit_status": "PASS",
            "finding": "",
        }

        if kind == "resolution_proxy":
            raw = params.get(
                "factor",
                params.get("downsample_factor", None)
            )

            result["recorded_resolution_factor"] = raw

            if raw is None:
                result["audit_status"] = "MISSING_PARAMETER"
                result["finding"] = "No resolution factor"

            else:
                try:
                    factor = float(raw)
                    effective_old = min(max(factor, 0.2), 0.95)
                    result["old_effective_factor"] = effective_old

                    if factor > 1.0:
                        result["audit_status"] = "INVALID_FACTOR_SEMANTICS"
                        result["finding"] = (
                            "Factor greater than 1 is clamped by "
                            "the existing implementation."
                        )
                    elif factor >= 0.95:
                        result["audit_status"] = "NO_MEANINGFUL_DOWNSAMPLING"
                        result["finding"] = (
                            "Effective factor is at least 0.95."
                        )

                except Exception:
                    result["audit_status"] = "INVALID_PARAMETER"
                    result["finding"] = "Non-numeric resolution factor"

        elif kind == "bias_field":
            amplitude = params.get("bias_log_amplitude")
            old_strength = params.get(
                "strength",
                params.get("bias_strength", 0.25)
            )

            result["recorded_bias_log_amplitude"] = amplitude
            result["old_effective_bias_strength"] = old_strength

            if amplitude is None:
                result["audit_status"] = "MISSING_PARAMETER"
                result["finding"] = (
                    "bias_log_amplitude not present"
                )
            elif "strength" not in params and "bias_strength" not in params:
                result["audit_status"] = "PARAMETER_NAME_MISMATCH"
                result["finding"] = (
                    "Recipe amplitude is ignored; implementation "
                    "uses default strength 0.25."
                )

        records.append(result)

if not records:
    raise RuntimeError(
        "No matching degradation recipe CSVs found. "
        "Inspect the Stage 4B CSV filenames and schemas."
    )

report = pd.DataFrame(records)
report.to_csv(
    OUT / "STAGE10C_RECIPE_PARAMETER_AUDIT.csv",
    index=False
)

files = pd.DataFrame(file_summary)
files.to_csv(
    OUT / "STAGE10C_SOURCE_FILE_AUDIT.csv",
    index=False
)

summary = {
    "stage": "10C",
    "purpose": "Read-only degradation parameter contract audit",
    "recipe_rows_examined": len(report),
    "csv_files_examined": len(files),
    "degradation_counts": (
        report["degradation_type"].value_counts().to_dict()
    ),
    "audit_status_counts": (
        report["audit_status"].value_counts().to_dict()
    ),
    "resolution_rows": int(
        (report["degradation_type"] == "resolution_proxy").sum()
    ),
    "bias_field_rows": int(
        (report["degradation_type"] == "bias_field").sum()
    ),
    "source_files_modified": False,
    "checkpoints_modified": False,
    "held_out_test_accessed": False,
}

(OUT / "STAGE10C_SUMMARY.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

print("\n" + "=" * 72)
print("STAGE 10C PARAMETER CONTRACT AUDIT")
print("=" * 72)
print(json.dumps(summary, indent=2))
print("\nOutput:", OUT)
