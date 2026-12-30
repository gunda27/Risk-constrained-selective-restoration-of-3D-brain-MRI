
from pathlib import Path
import json
import pandas as pd
from datetime import datetime

RUN = Path(
    r"G:\RASC_MRI_TMI\19_STAGE06A_UNCERTAINTY_ENSEMBLE"
    r"\RUN_20261230_094709"
)

FILES = [
    "STAGE06A_CALIBRATION_ENSEMBLE_RESULTS.csv",
    "STAGE06A_MEMBER_PREDICTIONS.csv",
    "STAGE06A_PARTICIPANT_SUMMARY.csv",
]

OUT = (
    Path(r"G:\RASC_MRI_TMI\20_STAGE06B_UNCERTAINTY_DIAGNOSTICS")
    / f"PREFLIGHT_{datetime.now():%Y%m%d_%H%M%S}"
)

OUT.mkdir(parents=True, exist_ok=False)

report = {
    "stage": "Stage 6B uncertainty diagnostic preflight",
    "source_directory": str(RUN),
    "held_out_test_accessed": False,
    "files": [],
}

for filename in FILES:
    path = RUN / filename

    if not path.exists():
        report["files"].append({
            "filename": filename,
            "status": "MISSING",
        })
        continue

    df = pd.read_csv(path, nrows=10)

    full_df = pd.read_csv(path)

    item = {
        "filename": filename,
        "status": "READABLE",
        "row_count": int(sum(1 for _ in open(path, encoding="utf-8")) - 1),
        "columns": list(full_df.columns),
        "dtypes": {
            col: str(dtype)
            for col, dtype in full_df.dtypes.items()
        },
        "missing_values": {
            col: int(full_df[col].isna().sum())
            for col in full_df.columns
        },
        "sample_rows": df.head(3).astype(object).where(
            pd.notna(df.head(3)), None
        ).to_dict(orient="records"),
    }

    report["files"].append(item)

    print("\n" + "=" * 75)
    print(filename)
    print("=" * 75)
    print("Rows:", len(full_df))
    print("Columns:", list(full_df.columns))
    print("Missing values:", item["missing_values"])

report_path = OUT / "STAGE06B_PREFLIGHT_REPORT.json"

with open(report_path, "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2, allow_nan=False)

print("\nPREFLIGHT COMPLETED")
print("Report:", report_path)

if any(x["status"] == "MISSING" for x in report["files"]):
    print("WARNING: One or more required files are missing.")
