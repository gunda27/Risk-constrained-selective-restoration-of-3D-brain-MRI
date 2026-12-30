
from pathlib import Path
from datetime import datetime
import json
import pandas as pd

# ============================================================
# RASC-MRI STAGE 3C — READ-ONLY DECISION CONSISTENCY AUDIT
# ============================================================

STAGE3C_ROOT = Path(
    r"G:\RASC_MRI_TMI\09_STAGE3C_BOUNDARY_REVIEW"
    r"\RUN_20261227_170354"
)

R1_FILENAME = "STAGE03C_REVIEWER_1_DECISIONS_MANUAL_REVIEW.csv"
R2_FILENAME = "STAGE03C_REVIEWER_2_DECISIONS.csv"

CRITERIA = [
    "boundary_contact_explained",
    "brain_tissue_truncated_at_boundary",
    "cerebellum_or_brainstem_incomplete",
    "extracranial_tissue_included",
    "visible_brain_tissue_excluded",
]

ADVERSE_CRITERIA = [
    "brain_tissue_truncated_at_boundary",
    "cerebellum_or_brainstem_incomplete",
    "extracranial_tissue_included",
    "visible_brain_tissue_excluded",
]

DECISION_FIELDS = [
    "overall_visual_decision",
    "anatomical_decision",
]

ID_CANDIDATES = [
    "subject_id",
    "participant_id",
    "participant",
    "participant_key",
    "subject",
]

# ------------------------------------------------------------
# Helpers
# ------------------------------------------------------------

def locate_file(filename):
    matches = list(STAGE3C_ROOT.rglob(filename))
    if not matches:
        raise FileNotFoundError(
            f"Could not locate {filename} under {STAGE3C_ROOT}"
        )

    # Prefer the expected original Stage 3C run directory.
    matches.sort(key=lambda p: (len(p.parts), str(p).lower()))
    return matches[0]


def find_id_column(df):
    for candidate in ID_CANDIDATES:
        if candidate in df.columns:
            return candidate

    raise ValueError(
        "Could not identify participant ID column. "
        f"Available columns: {list(df.columns)}"
    )


def clean(value):
    if pd.isna(value):
        return ""
    return str(value).strip()


def normalized(value):
    return clean(value).upper()


def note_columns(df):
    return [
        c for c in df.columns
        if any(word in c.lower()
               for word in ["note", "comment", "reason", "explanation"])
    ]


def collect_notes(row, columns):
    parts = []
    for col in columns:
        value = clean(row.get(col, ""))
        if value:
            parts.append(f"{col}: {value}")
    return " | ".join(parts)


def yes(value):
    return normalized(value) == "YES"


# ------------------------------------------------------------
# Locate and load original review files
# ------------------------------------------------------------

r1_path = locate_file(R1_FILENAME)
r2_path = locate_file(R2_FILENAME)

r1 = pd.read_csv(r1_path, dtype=str, keep_default_na=False)
r2 = pd.read_csv(r2_path, dtype=str, keep_default_na=False)

r1_id = find_id_column(r1)
r2_id = find_id_column(r2)

r1[r1_id] = r1[r1_id].astype(str).str.strip()
r2[r2_id] = r2[r2_id].astype(str).str.strip()

if r1[r1_id].duplicated().any():
    raise ValueError("Duplicate participant IDs found in R1.")

if r2[r2_id].duplicated().any():
    raise ValueError("Duplicate participant IDs found in R2.")

r1 = r1.set_index(r1_id, drop=False)
r2 = r2.set_index(r2_id, drop=False)

ids1 = set(r1.index)
ids2 = set(r2.index)

common_ids = sorted(ids1 & ids2)
only_r1 = sorted(ids1 - ids2)
only_r2 = sorted(ids2 - ids1)

r1_notes = note_columns(r1)
r2_notes = note_columns(r2)

# ------------------------------------------------------------
# Build participant-level audit
# ------------------------------------------------------------

records = []

for participant_id in common_ids:
    a = r1.loc[participant_id]
    b = r2.loc[participant_id]

    record = {
        "subject_id": participant_id,
        "R1_reviewer_name": clean(a.get("reviewer_name", "")),
        "R2_reviewer_name": clean(b.get("reviewer_name", "")),
        "R1_notes": collect_notes(a, r1_notes),
        "R2_notes": collect_notes(b, r2_notes),
    }

    for field in CRITERIA + DECISION_FIELDS:
        record[f"R1_{field}"] = clean(a.get(field, ""))
        record[f"R2_{field}"] = clean(b.get(field, ""))

    # Record adverse findings separately for each reviewer.
    for reviewer, row in [("R1", a), ("R2", b)]:
        adverse_yes = [
            field for field in ADVERSE_CRITERIA
            if yes(row.get(field, ""))
        ]

        overall = normalized(row.get("overall_visual_decision", ""))
        anatomical = normalized(row.get("anatomical_decision", ""))

        record[f"{reviewer}_adverse_yes_count"] = len(adverse_yes)
        record[f"{reviewer}_adverse_yes_fields"] = ";".join(adverse_yes)

        record[f"{reviewer}_acceptable_with_adverse_findings"] = (
            overall == "ACCEPTABLE" and len(adverse_yes) > 0
        )

        record[f"{reviewer}_acceptable_without_explanation"] = (
            overall == "ACCEPTABLE"
            and len(adverse_yes) > 0
            and not clean(collect_notes(row, r1_notes if reviewer == "R1" else r2_notes))
        )

        record[f"{reviewer}_overall_anatomical_mismatch"] = (
            bool(overall and anatomical and overall != anatomical)
        )

    records.append(record)

audit = pd.DataFrame(records)

# ------------------------------------------------------------
# Flag records requiring human clarification.
# These are flags, NOT automatic errors.
# ------------------------------------------------------------

audit["FLAG_R1_ACCEPTABLE_WITH_ADVERSE_FINDINGS"] = (
    audit["R1_acceptable_with_adverse_findings"]
)

audit["FLAG_R2_ACCEPTABLE_WITH_ADVERSE_FINDINGS"] = (
    audit["R2_acceptable_with_adverse_findings"]
)

audit["FLAG_R1_NO_NOTE_WITH_ADVERSE_FINDINGS"] = (
    audit["R1_acceptable_without_explanation"]
)

audit["FLAG_R2_NO_NOTE_WITH_ADVERSE_FINDINGS"] = (
    audit["R2_acceptable_without_explanation"]
)

audit["FLAG_R1_OVERALL_ANATOMICAL_MISMATCH"] = (
    audit["R1_overall_anatomical_mismatch"]
)

audit["FLAG_R2_OVERALL_ANATOMICAL_MISMATCH"] = (
    audit["R2_overall_anatomical_mismatch"]
)

# ------------------------------------------------------------
# Summary
# ------------------------------------------------------------

output_dir = STAGE3C_ROOT / (
    "STAGE3C_DECISION_CONSISTENCY_AUDIT_"
    + datetime.now().strftime("%Y%m%d_%H%M%S")
)
output_dir.mkdir(parents=True, exist_ok=False)

audit_path = output_dir / "STAGE03C_DECISION_CONSISTENCY_BY_PARTICIPANT.csv"
audit.to_csv(audit_path, index=False, encoding="utf-8-sig")

flag_columns = [
    c for c in audit.columns if c.startswith("FLAG_")
]

flagged = audit[
    audit[flag_columns].any(axis=1)
].copy()

flagged_path = output_dir / "STAGE03C_CASES_REQUIRING_MANUAL_CLARIFICATION.csv"
flagged.to_csv(flagged_path, index=False, encoding="utf-8-sig")

summary = {
    "audit_type": "READ_ONLY_DECISION_CONSISTENCY_AUDIT",
    "source_R1": str(r1_path),
    "source_R2": str(r2_path),
    "R1_rows": len(r1),
    "R2_rows": len(r2),
    "R1_unique_participants": len(ids1),
    "R2_unique_participants": len(ids2),
    "matched_participants": len(common_ids),
    "only_in_R1": only_r1,
    "only_in_R2": only_r2,
    "R1_note_columns": r1_notes,
    "R2_note_columns": r2_notes,
    "flagged_participants": len(flagged),
    "flag_counts": {
        col: int(audit[col].sum()) for col in flag_columns
    },
    "important_interpretation": [
        "Flags identify cases requiring manual clarification.",
        "An adverse YES rating does not automatically prove an overall ACCEPTABLE decision is wrong.",
        "The audit cannot establish whether reviewers inspected images or whether values were preselected.",
        "Reviewer names and role labels do not establish reviewer independence.",
        "No source review file or decision was modified.",
        "No participant was excluded."
    ]
}

summary_json = output_dir / "STAGE03C_DECISION_CONSISTENCY_SUMMARY.json"
summary_txt = output_dir / "STAGE03C_DECISION_CONSISTENCY_SUMMARY.txt"

summary_json.write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

with summary_txt.open("w", encoding="utf-8") as f:
    f.write("RASC-MRI STAGE 3C DECISION CONSISTENCY AUDIT\n")
    f.write("=" * 60 + "\n\n")
    f.write(f"R1 rows: {len(r1)}\n")
    f.write(f"R2 rows: {len(r2)}\n")
    f.write(f"Matched participants: {len(common_ids)}\n")
    f.write(f"Only in R1: {len(only_r1)}\n")
    f.write(f"Only in R2: {len(only_r2)}\n")
    f.write(f"Flagged participants: {len(flagged)}\n\n")

    f.write("FLAG COUNTS\n")
    f.write("-" * 60 + "\n")
    for col, count in summary["flag_counts"].items():
        f.write(f"{col}: {count}\n")

    f.write("\nINTERPRETATION LIMITATIONS\n")
    for item in summary["important_interpretation"]:
        f.write(f"- {item}\n")

    f.write("\nSOURCE FILES\n")
    f.write(f"R1: {r1_path}\n")
    f.write(f"R2: {r2_path}\n")

print("\nSTAGE 3C DECISION CONSISTENCY AUDIT COMPLETED")
print("=" * 60)
print(f"R1 participants: {len(ids1)}")
print(f"R2 participants: {len(ids2)}")
print(f"Matched participants: {len(common_ids)}")
print(f"Only in R1: {len(only_r1)}")
print(f"Only in R2: {len(only_r2)}")
print(f"Flagged participants: {len(flagged)}")

print("\nFLAG COUNTS")
for col, count in summary["flag_counts"].items():
    print(f"{col}: {count}")

print("\nOUTPUT DIRECTORY:")
print(output_dir)

print("\nOriginal review files and decisions were not modified.")
