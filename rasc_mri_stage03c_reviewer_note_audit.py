
from pathlib import Path
from datetime import datetime
from collections import Counter
import json
import re
import pandas as pd

# ============================================================
# STAGE 3C — REVIEWER NOTE SPECIFICITY AND COMPARISON AUDIT
# READ-ONLY: DOES NOT MODIFY REVIEW DECISIONS
# ============================================================

ROOT = Path(
    r"G:\RASC_MRI_TMI\09_STAGE3C_BOUNDARY_REVIEW"
    r"\RUN_20261227_170354"
)

R1_NAME = "STAGE03C_REVIEWER_1_DECISIONS_MANUAL_REVIEW.csv"
R2_NAME = "STAGE03C_REVIEWER_2_DECISIONS.csv"

ID_CANDIDATES = [
    "subject_id", "participant_id", "participant",
    "participant_key", "subject"
]

NOTE_KEYWORDS = ["note", "comment", "reason", "explanation"]

# Phrases treated as potentially generic for inspection.
# These are not automatically considered invalid.
GENERIC_PHRASES = {
    "acceptable",
    "accaptable",
    "observations supporting the decision",
    "observation supporting the decision",
    "no issues",
    "looks good",
    "good",
    "ok",
    "okay",
    "normal",
    "acceptable overall",
}

def locate(filename):
    matches = list(ROOT.rglob(filename))
    if not matches:
        raise FileNotFoundError(f"Missing file: {filename}")
    matches.sort(key=lambda p: (len(p.parts), str(p).lower()))
    return matches[0]

def identify_id_column(df):
    for col in ID_CANDIDATES:
        if col in df.columns:
            return col
    raise ValueError(
        f"No participant ID column found. Columns: {list(df.columns)}"
    )

def identify_note_columns(df):
    return [
        col for col in df.columns
        if any(word in col.lower() for word in NOTE_KEYWORDS)
    ]

def normalize_note(value):
    if pd.isna(value):
        return ""
    value = str(value).strip().lower()
    value = re.sub(r"\s+", " ", value)
    return value

def original_note(value):
    if pd.isna(value):
        return ""
    return str(value).strip()

def extract_notes(row, columns):
    return " | ".join(
        f"{col}={original_note(row[col])}"
        for col in columns
        if original_note(row[col])
    )

def classify_note(note):
    n = normalize_note(note)
    if not n:
        return "EMPTY"

    # Exact or contained generic phrase.
    for phrase in GENERIC_PHRASES:
        if n == phrase or n in phrase or phrase in n:
            return "POTENTIALLY_GENERIC"

    # Very short notes need manual inspection.
    if len(n.split()) <= 3:
        return "SHORT_NOTE_REQUIRES_INSPECTION"

    return "TEXT_PRESENT_REQUIRES_CONTENT_REVIEW"


# ------------------------------------------------------------
# Load reviewer files
# ------------------------------------------------------------

r1_path = locate(R1_NAME)
r2_path = locate(R2_NAME)

r1 = pd.read_csv(r1_path, dtype=str, keep_default_na=False)
r2 = pd.read_csv(r2_path, dtype=str, keep_default_na=False)

r1_id = identify_id_column(r1)
r2_id = identify_id_column(r2)

r1[r1_id] = r1[r1_id].astype(str).str.strip()
r2[r2_id] = r2[r2_id].astype(str).str.strip()

if r1[r1_id].duplicated().any():
    raise ValueError("R1 contains duplicate participant IDs.")

if r2[r2_id].duplicated().any():
    raise ValueError("R2 contains duplicate participant IDs.")

r1 = r1.set_index(r1_id, drop=False)
r2 = r2.set_index(r2_id, drop=False)

r1_note_cols = identify_note_columns(r1)
r2_note_cols = identify_note_columns(r2)

if not r1_note_cols:
    raise ValueError(
        f"No note columns found in R1. Available columns: {list(r1.columns)}"
    )

if not r2_note_cols:
    raise ValueError(
        f"No note columns found in R2. Available columns: {list(r2.columns)}"
    )

ids1 = set(r1.index)
ids2 = set(r2.index)
common = sorted(ids1 & ids2)

# ------------------------------------------------------------
# Extract notes and decisions
# ------------------------------------------------------------

records = []

for sid in common:
    a = r1.loc[sid]
    b = r2.loc[sid]

    n1 = extract_notes(a, r1_note_cols)
    n2 = extract_notes(b, r2_note_cols)

    n1_norm = normalize_note(n1)
    n2_norm = normalize_note(n2)

    rec = {
        "subject_id": sid,
        "R1_note_original": n1,
        "R2_note_original": n2,
        "R1_note_normalized": n1_norm,
        "R2_note_normalized": n2_norm,
        "R1_note_classification": classify_note(n1),
        "R2_note_classification": classify_note(n2),
        "R1_R2_notes_identical_after_normalization": (
            bool(n1_norm) and n1_norm == n2_norm
        ),
        "R1_overall_decision": original_note(
            a.get("overall_visual_decision", "")
        ),
        "R2_overall_decision": original_note(
            b.get("overall_visual_decision", "")
        ),
    }

    # Preserve all criterion values for context.
    for field in [
        "boundary_contact_explained",
        "brain_tissue_truncated_at_boundary",
        "cerebellum_or_brainstem_incomplete",
        "extracranial_tissue_included",
        "visible_brain_tissue_excluded",
    ]:
        rec[f"R1_{field}"] = original_note(a.get(field, ""))
        rec[f"R2_{field}"] = original_note(b.get(field, ""))

    records.append(rec)

out = pd.DataFrame(records)

# ------------------------------------------------------------
# Frequency analysis: exact normalized note patterns
# ------------------------------------------------------------

r1_counter = Counter(out["R1_note_normalized"])
r2_counter = Counter(out["R2_note_normalized"])

r1_frequency = pd.DataFrame(
    [
        {
            "reviewer": "R1",
            "normalized_note": note,
            "participant_count": count,
        }
        for note, count in r1_counter.items()
    ]
)

r2_frequency = pd.DataFrame(
    [
        {
            "reviewer": "R2",
            "normalized_note": note,
            "participant_count": count,
        }
        for note, count in r2_counter.items()
    ]
)

frequency = pd.concat(
    [r1_frequency, r2_frequency],
    ignore_index=True
)

frequency = frequency.sort_values(
    ["reviewer", "participant_count"],
    ascending=[True, False]
)

# ------------------------------------------------------------
# Flag cases for human note review
# ------------------------------------------------------------

out["FLAG_R1_NOTE_REQUIRES_INSPECTION"] = (
    out["R1_note_classification"] !=
    "TEXT_PRESENT_REQUIRES_CONTENT_REVIEW"
)

out["FLAG_R2_NOTE_REQUIRES_INSPECTION"] = (
    out["R2_note_classification"] !=
    "TEXT_PRESENT_REQUIRES_CONTENT_REVIEW"
)

out["FLAG_IDENTICAL_R1_R2_NOTE"] = (
    out["R1_R2_notes_identical_after_normalization"]
)

# Notes repeated for many participants.
r1_repeated = {
    note for note, count in r1_counter.items()
    if note and count >= 5
}
r2_repeated = {
    note for note, count in r2_counter.items()
    if note and count >= 5
}

out["FLAG_R1_NOTE_REPEATED_5_OR_MORE"] = (
    out["R1_note_normalized"].isin(r1_repeated)
)

out["FLAG_R2_NOTE_REPEATED_5_OR_MORE"] = (
    out["R2_note_normalized"].isin(r2_repeated)
)

# ------------------------------------------------------------
# Create output directory and reports
# ------------------------------------------------------------

output = ROOT / (
    "STAGE3C_REVIEWER_NOTE_AUDIT_"
    + datetime.now().strftime("%Y%m%d_%H%M%S")
)
output.mkdir(parents=True, exist_ok=False)

out.to_csv(
    output / "STAGE03C_ALL_PARTICIPANT_REVIEW_NOTES.csv",
    index=False,
    encoding="utf-8-sig"
)

frequency.to_csv(
    output / "STAGE03C_NOTE_FREQUENCY_REPORT.csv",
    index=False,
    encoding="utf-8-sig"
)

flags = [
    c for c in out.columns if c.startswith("FLAG_")
]

flagged = out[out[flags].any(axis=1)].copy()

flagged.to_csv(
    output / "STAGE03C_NOTES_REQUIRING_MANUAL_INSPECTION.csv",
    index=False,
    encoding="utf-8-sig"
)

summary = {
    "audit_type": "READ_ONLY_REVIEWER_NOTE_AUDIT",
    "R1_source": str(r1_path),
    "R2_source": str(r2_path),
    "R1_participants": len(r1),
    "R2_participants": len(r2),
    "matched_participants": len(common),
    "R1_note_columns": r1_note_cols,
    "R2_note_columns": r2_note_cols,
    "R1_distinct_normalized_notes": len(r1_counter),
    "R2_distinct_normalized_notes": len(r2_counter),
    "R1_empty_notes": int((out["R1_note_classification"] == "EMPTY").sum()),
    "R2_empty_notes": int((out["R2_note_classification"] == "EMPTY").sum()),
    "R1_potentially_generic": int(
        (out["R1_note_classification"] == "POTENTIALLY_GENERIC").sum()
    ),
    "R2_potentially_generic": int(
        (out["R2_note_classification"] == "POTENTIALLY_GENERIC").sum()
    ),
    "identical_R1_R2_notes": int(
        out["R1_R2_notes_identical_after_normalization"].sum()
    ),
    "R1_notes_repeated_5_or_more": len(r1_repeated),
    "R2_notes_repeated_5_or_more": len(r2_repeated),
    "participants_flagged": len(flagged),
    "interpretation": [
        "A repeated note is a signal for manual inspection, not proof of copying.",
        "A non-generic-looking note is not proof of adequate anatomical reasoning.",
        "Identical notes do not establish reviewer identity or independence.",
        "The script does not determine anatomical acceptability.",
        "No source review file or decision was modified."
    ]
}

(output / "STAGE03C_NOTE_AUDIT_SUMMARY.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

with (output / "STAGE03C_NOTE_AUDIT_SUMMARY.txt").open(
    "w", encoding="utf-8"
) as f:
    f.write("STAGE 3C REVIEWER NOTE AUDIT\n")
    f.write("=" * 55 + "\n\n")
    for key, value in summary.items():
        f.write(f"{key}: {value}\n")

print("\nSTAGE 3C REVIEWER NOTE AUDIT COMPLETED")
print("=" * 55)
print(f"Matched participants: {len(common)}")
print(f"R1 distinct notes: {len(r1_counter)}")
print(f"R2 distinct notes: {len(r2_counter)}")
print(f"R1 potentially generic notes: {summary['R1_potentially_generic']}")
print(f"R2 potentially generic notes: {summary['R2_potentially_generic']}")
print(f"Identical R1/R2 notes: {summary['identical_R1_R2_notes']}")
print(f"Participants requiring manual note inspection: {len(flagged)}")
print(f"\nOutput directory:\n{output}")
print("\nOriginal review files and decisions were not modified.")
