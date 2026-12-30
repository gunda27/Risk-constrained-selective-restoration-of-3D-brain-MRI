
from pathlib import Path
from datetime import datetime
import pandas as pd
import json

# ============================================================
# RASC-MRI STAGE 3C
# ROBUST INTER-REVIEWER AGREEMENT AUDIT
#
# Automatically locates review files.
# Original decisions are never modified.
# ============================================================

BASE = Path(
    r"G:\RASC_MRI_TMI\09_STAGE3C_BOUNDARY_REVIEW"
    r"\RUN_20261227_170354"
)

if not BASE.exists():
    raise FileNotFoundError(f"Stage 3C folder not found:\n{BASE}")

# ------------------------------------------------------------
# 1. Find input files automatically
# ------------------------------------------------------------

def find_file(filename):
    matches = list(BASE.rglob(filename))
    if not matches:
        return None
    return max(matches, key=lambda p: p.stat().st_mtime)

# Prefer reconciled copies.
R1_FILE = find_file("STAGE03C_R1_RECONCILED_COPY.csv")
R2_FILE = find_file("STAGE03C_R2_RECONCILED_COPY.csv")

SOURCE_MODE = "RECONCILED_COPIES"

# Fall back to original review CSV files.
if R1_FILE is None:
    R1_FILE = find_file(
        "STAGE03C_REVIEWER_1_DECISIONS_MANUAL_REVIEW.csv"
    )

if R2_FILE is None:
    R2_FILE = find_file(
        "STAGE03C_REVIEWER_2_DECISIONS.csv"
    )

    SOURCE_MODE = "ORIGINAL_REVIEW_FILES"

if R1_FILE is None or R2_FILE is None:
    print("\nCSV files found inside Stage 3C folder:")
    for p in BASE.rglob("*.csv"):
        print(p)

    raise FileNotFoundError(
        "\nCould not locate both required reviewer files. "
        "Check the printed CSV file paths."
    )

print("\nINPUT FILES IDENTIFIED")
print("=" * 65)
print(f"R1: {R1_FILE}")
print(f"R2: {R2_FILE}")
print(f"Source mode: {SOURCE_MODE}")

# ------------------------------------------------------------
# 2. Output folder
# ------------------------------------------------------------

OUT = BASE / (
    "STAGE3C_AGREEMENT_AUDIT_"
    + datetime.now().strftime("%Y%m%d_%H%M%S")
)

OUT.mkdir(parents=True, exist_ok=False)

# ------------------------------------------------------------
# 3. Load review data
# ------------------------------------------------------------

r1 = pd.read_csv(R1_FILE, dtype=str, keep_default_na=False)
r2 = pd.read_csv(R2_FILE, dtype=str, keep_default_na=False)

for label, df in [("R1", r1), ("R2", r2)]:

    if "subject_id" not in df.columns:
        raise ValueError(f"{label}: subject_id column missing.")

    if df["subject_id"].duplicated().any():
        duplicates = df.loc[
            df["subject_id"].duplicated(keep=False),
            "subject_id"
        ].tolist()

        raise ValueError(
            f"{label}: duplicate participant IDs: {duplicates}"
        )

ids1 = set(r1["subject_id"])
ids2 = set(r2["subject_id"])

if ids1 != ids2:
    raise ValueError(
        "R1 and R2 participant sets differ. "
        f"Only R1: {sorted(ids1 - ids2)}; "
        f"Only R2: {sorted(ids2 - ids1)}"
    )

if len(ids1) != 53:
    raise ValueError(
        f"Expected 53 matched participants; found {len(ids1)}."
    )

r1 = r1.set_index("subject_id").sort_index()
r2 = r2.set_index("subject_id").sort_index()

# ------------------------------------------------------------
# 4. Criteria
# ------------------------------------------------------------

CRITERIA = [
    "boundary_contact_explained",
    "brain_tissue_truncated_at_boundary",
    "cerebellum_or_brainstem_incomplete",
    "extracranial_tissue_included",
    "visible_brain_tissue_excluded",
    "overall_visual_decision",
]

# ------------------------------------------------------------
# 5. Cohen's kappa and agreement
# ------------------------------------------------------------

def calculate_agreement(values1, values2):

    a = [str(x).strip().upper() for x in values1]
    b = [str(x).strip().upper() for x in values2]

    n = len(a)

    if n == 0:
        return {"status": "NO_DATA"}

    observed = sum(
        x == y for x, y in zip(a, b)
    ) / n

    categories = sorted(set(a) | set(b))

    expected = 0.0

    for category in categories:

        p1 = sum(x == category for x in a) / n
        p2 = sum(y == category for y in b) / n

        expected += p1 * p2

    if abs(1.0 - expected) < 1e-12:

        kappa = None
        status = "UNDEFINED_ZERO_VARIATION"

    else:

        kappa = (observed - expected) / (1.0 - expected)
        status = "CALCULATED"

    return {
        "participants": n,
        "R1_unique_values": sorted(set(a)),
        "R2_unique_values": sorted(set(b)),
        "exact_matches": sum(
            x == y for x, y in zip(a, b)
        ),
        "exact_disagreements": sum(
            x != y for x, y in zip(a, b)
        ),
        "percent_agreement": round(observed * 100, 2),
        "expected_agreement": round(expected, 6),
        "cohens_kappa": (
            round(kappa, 6) if kappa is not None else None
        ),
        "status": status,
    }

# ------------------------------------------------------------
# 6. Calculate agreement
# ------------------------------------------------------------

summary = {}
participant_rows = []
confusion_rows = []

for field in CRITERIA:

    if field not in r1.columns or field not in r2.columns:

        summary[field] = {
            "status": "FIELD_MISSING",
            "message": "Field missing in one or both files."
        }
        continue

    values1 = r1[field].tolist()
    values2 = r2[field].tolist()

    if any(str(x).strip() == "" for x in values1 + values2):

        summary[field] = {
            "status": "MISSING_VALUES",
            "message": "Missing ratings detected."
        }
        continue

    result = calculate_agreement(values1, values2)
    summary[field] = result

    # Participant-level paired ratings.
    for sid in r1.index:

        v1 = str(r1.loc[sid, field]).strip().upper()
        v2 = str(r2.loc[sid, field]).strip().upper()

        participant_rows.append({
            "subject_id": sid,
            "criterion": field,
            "R1_rating": v1,
            "R2_rating": v2,
            "agreement": v1 == v2,
        })

    # Confusion matrix.
    pairs = pd.DataFrame({
        "R1": [str(x).strip().upper() for x in values1],
        "R2": [str(x).strip().upper() for x in values2],
    })

    matrix = pd.crosstab(pairs["R1"], pairs["R2"])

    for r1_value in matrix.index:
        for r2_value in matrix.columns:

            confusion_rows.append({
                "criterion": field,
                "R1_rating": r1_value,
                "R2_rating": r2_value,
                "participant_count": int(
                    matrix.loc[r1_value, r2_value]
                ),
            })

# ------------------------------------------------------------
# 7. Save results
# ------------------------------------------------------------

summary_rows = []

for field, result in summary.items():

    row = {"criterion": field}
    row.update(result)
    summary_rows.append(row)

pd.DataFrame(summary_rows).to_csv(
    OUT / "STAGE03C_AGREEMENT_SUMMARY.csv",
    index=False
)

pd.DataFrame(participant_rows).to_csv(
    OUT / "STAGE03C_PAIRED_PARTICIPANT_RATINGS.csv",
    index=False
)

pd.DataFrame(confusion_rows).to_csv(
    OUT / "STAGE03C_CONFUSION_MATRICES.csv",
    index=False
)

# ------------------------------------------------------------
# 8. Reviewer identity information
# ------------------------------------------------------------

def unique_names(df):

    if "reviewer" not in df.columns:
        return ["REVIEWER NAME FIELD NOT AVAILABLE"]

    return sorted({
        str(x).strip()
        for x in df["reviewer"]
        if str(x).strip()
    })

report = {
    "stage": "Stage 3C inter-reviewer agreement audit",
    "source_mode": SOURCE_MODE,
    "R1_input": str(R1_FILE),
    "R2_input": str(R2_FILE),
    "R1_participants": len(ids1),
    "R2_participants": len(ids2),
    "matched_participants": len(ids1 & ids2),
    "R1_recorded_names": unique_names(r1),
    "R2_recorded_names": unique_names(r2),
    "reviewer_independence_verified": False,
    "original_decisions_modified": False,
    "agreement_results": summary,
    "interpretation": (
        "Agreement statistics describe paired ratings in the two files. "
        "They do not establish reviewer independence. Identical names "
        "do not prove that the same person performed both reviews. "
        "Kappa may be undefined when there is no rating variation."
    )
}

with open(
    OUT / "STAGE03C_AGREEMENT_AUDIT_SUMMARY.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(report, f, indent=2)

# ------------------------------------------------------------
# 9. Human-readable summary
# ------------------------------------------------------------

with open(
    OUT / "STAGE03C_AGREEMENT_AUDIT_SUMMARY.txt",
    "w",
    encoding="utf-8"
) as f:

    f.write("RASC-MRI STAGE 3C AGREEMENT AUDIT\n")
    f.write("=" * 65 + "\n\n")

    f.write(f"Input mode: {SOURCE_MODE}\n")
    f.write(f"R1 input: {R1_FILE}\n")
    f.write(f"R2 input: {R2_FILE}\n\n")

    f.write(f"R1 participants: {len(ids1)}\n")
    f.write(f"R2 participants: {len(ids2)}\n")
    f.write(f"Matched participants: {len(ids1 & ids2)}\n\n")

    f.write(f"R1 recorded names: {unique_names(r1)}\n")
    f.write(f"R2 recorded names: {unique_names(r2)}\n\n")

    f.write("CRITERION-WISE AGREEMENT\n")
    f.write("-" * 65 + "\n")

    for field, result in summary.items():

        f.write(f"\n{field}\n")

        for key, value in result.items():
            f.write(f"  {key}: {value}\n")

    f.write("\nIMPORTANT\n")
    f.write("-" * 65 + "\n")
    f.write(
        "No original review decision was modified. "
        "Reviewer independence has not been inferred from names.\n"
    )

# ------------------------------------------------------------
# 10. Console output
# ------------------------------------------------------------

print("\nSTAGE 3C AGREEMENT AUDIT COMPLETED")
print("=" * 65)

print(f"Source mode: {SOURCE_MODE}")
print(f"R1 participants: {len(ids1)}")
print(f"R2 participants: {len(ids2)}")
print(f"Matched participants: {len(ids1 & ids2)}")

for field, result in summary.items():

    print(f"\n{field}")

    print(
        "  Agreement:",
        result.get("percent_agreement", "Not calculated")
    )

    print(
        "  Cohen's kappa:",
        result.get("cohens_kappa", "Not calculated")
    )

    print(
        "  Status:",
        result.get("status", "Unknown")
    )

print("\nOUTPUT FOLDER:")
print(OUT)

print("\nOriginal review files and decisions were not modified.")
