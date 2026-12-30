
from pathlib import Path
from datetime import datetime
import pandas as pd

# ============================================================
# RASC-MRI STAGE 3C: DECISION DIAGNOSTIC
# READ-ONLY: DOES NOT MODIFY REVIEW CSV FILES
# ============================================================

ROOT = Path(
    r"G:\RASC_MRI_TMI\09_STAGE3C_BOUNDARY_REVIEW"
    r"\RUN_20261227_170354"
)

OUTPUT = ROOT / (
    "STAGE03C_DIAGNOSTIC_"
    + datetime.now().strftime("%Y%m%d_%H%M%S")
)
OUTPUT.mkdir(parents=True, exist_ok=False)

FILES = {
    "R1": ROOT / "STAGE03C_REVIEWER_1_DECISIONS_MANUAL_REVIEW.csv",
    "R2": ROOT / "STAGE03C_REVIEWER_2_DECISIONS.csv",
}

CRITERIA = [
    "boundary_contact_explained",
    "brain_tissue_truncated_at_boundary",
    "cerebellum_or_brainstem_incomplete",
    "extracranial_tissue_included",
    "visible_brain_tissue_excluded",
]

REQUIRED = [
    "subject_id",
    "reviewer",
    "reviewer_code",
    "review_notes",
    "visual_review_status",
    "anatomical_decision",
    "overall_visual_decision",
] + CRITERIA

GENERIC_NOTES = {
    "",
    "good",
    "ok",
    "acceptable",
    "normal",
    "no issue",
    "no issues",
    "observations supporting the decision",
}

# ------------------------------------------------------------
# Load files
# ------------------------------------------------------------

frames = {}
errors = []

for reviewer, path in FILES.items():
    print(f"\nChecking {reviewer}: {path}")

    if not path.is_file():
        errors.append(f"{reviewer} file missing: {path}")
        continue

    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df.columns = df.columns.str.strip()

    missing = [c for c in REQUIRED if c not in df.columns]

    if missing:
        errors.append(f"{reviewer} missing columns: {missing}")
        continue

    for col in REQUIRED:
        df[col] = df[col].astype(str).str.strip()

    df["subject_id"] = df["subject_id"].str.strip()
    frames[reviewer] = df

if errors:
    for error in errors:
        print("ERROR:", error)
    raise SystemExit("Diagnostic stopped because input files are incomplete.")

r1 = frames["R1"].copy()
r2 = frames["R2"].copy()

# ------------------------------------------------------------
# Individual reviewer summaries
# ------------------------------------------------------------

summary_lines = []

def log(message=""):
    print(message)
    summary_lines.append(str(message))

log("=" * 75)
log("RASC-MRI STAGE 3C DECISION DIAGNOSTIC")
log("=" * 75)

for reviewer, df in frames.items():
    log(f"\n{reviewer} SUMMARY")
    log("-" * 50)
    log(f"Rows: {len(df)}")
    log(f"Unique participants: {df['subject_id'].nunique()}")
    log(f"Reviewer identities: {sorted(set(df['reviewer']))}")
    log(f"Reviewer codes: {sorted(set(df['reviewer_code']))}")

    log("\nOverall decision distribution:")
    log(df["overall_visual_decision"].value_counts(
        dropna=False
    ).to_string())

    log("\nAnatomical decision distribution:")
    log(df["anatomical_decision"].value_counts(
        dropna=False
    ).to_string())

    log("\nCriterion distributions:")

    for criterion in CRITERIA:
        values = df[criterion].str.upper()
        counts = values.value_counts(dropna=False).to_dict()

        log(f"\n{criterion}")
        log(str(counts))

        if values.nunique(dropna=False) == 1:
            log("WARNING: SAME VALUE FOR EVERY PARTICIPANT")

    normalized_notes = (
        df["review_notes"].str.strip().str.lower()
    )

    log("\nMost common notes:")
    log(
        normalized_notes.value_counts(dropna=False)
        .head(10).to_string()
    )

    generic_count = normalized_notes.isin(GENERIC_NOTES).sum()
    log(f"\nGeneric/blank note rows: {generic_count}/{len(df)}")

# ------------------------------------------------------------
# Participant-level comparison
# ------------------------------------------------------------

log("\n\nR1 / R2 PARTICIPANT COMPARISON")
log("-" * 50)

if r1["subject_id"].duplicated().any():
    raise SystemExit("R1 contains duplicate subject IDs.")

if r2["subject_id"].duplicated().any():
    raise SystemExit("R2 contains duplicate subject IDs.")

comparison = r1.merge(
    r2,
    on="subject_id",
    how="outer",
    suffixes=("_R1", "_R2"),
    indicator=True,
)

log(f"Comparison rows: {len(comparison)}")
log(f"Matching participants: {(comparison['_merge'] == 'both').sum()}")
log(f"R1-only participants: {(comparison['_merge'] == 'left_only').sum()}")
log(f"R2-only participants: {(comparison['_merge'] == 'right_only').sum()}")

# ------------------------------------------------------------
# Compare decisions
# ------------------------------------------------------------

for criterion in CRITERIA + ["overall_visual_decision",
                             "anatomical_decision"]:

    col1 = criterion + "_R1"
    col2 = criterion + "_R2"

    if col1 in comparison.columns and col2 in comparison.columns:
        comparison[col1] = comparison[col1].str.upper()
        comparison[col2] = comparison[col2].str.upper()

        comparison[criterion + "_MATCH"] = (
            comparison[col1] == comparison[col2]
        )

        matches = comparison[criterion + "_MATCH"].sum()
        total = len(comparison)

        log(
            f"{criterion}: {matches}/{total} matching "
            f"({100 * matches / total if total else 0:.2f}%)"
        )

# ------------------------------------------------------------
# Identify uniform decisions
# ------------------------------------------------------------

uniform_rows = []

for reviewer, df in frames.items():
    for criterion in CRITERIA:
        values = df[criterion].str.upper()
        counts = values.value_counts().to_dict()

        uniform_rows.append({
            "reviewer": reviewer,
            "criterion": criterion,
            "unique_values": values.nunique(),
            "most_common_value": (
                values.mode().iloc[0] if not values.mode().empty else ""
            ),
            "most_common_count": (
                values.value_counts().iloc[0]
                if not values.empty else 0
            ),
            "all_participants_same_value": values.nunique() == 1,
            "distribution": str(counts),
        })

uniform_df = pd.DataFrame(uniform_rows)

uniform_df.to_csv(
    OUTPUT / "CRITERION_UNIFORMITY_REPORT.csv",
    index=False
)

# ------------------------------------------------------------
# Flag possible contradictions
# ------------------------------------------------------------

adverse = [
    "brain_tissue_truncated_at_boundary",
    "cerebellum_or_brainstem_incomplete",
    "extracranial_tissue_included",
    "visible_brain_tissue_excluded",
]

flag_rows = []

for reviewer, df in frames.items():
    for _, row in df.iterrows():

        decision = row["overall_visual_decision"].upper()

        positive_adverse = [
            c for c in adverse
            if row[c].upper() == "YES"
        ]

        if decision == "ACCEPTABLE" and positive_adverse:
            flag_rows.append({
                "reviewer": reviewer,
                "subject_id": row["subject_id"],
                "overall_decision": decision,
                "positive_adverse_criteria": ";".join(positive_adverse),
                "review_notes": row["review_notes"],
                "investigation_required": True,
            })

flags_df = pd.DataFrame(flag_rows)

flags_df.to_csv(
    OUTPUT / "ACCEPTABLE_WITH_ADVERSE_FINDINGS.csv",
    index=False
)

# ------------------------------------------------------------
# Export complete comparison
# ------------------------------------------------------------

comparison.to_csv(
    OUTPUT / "R1_R2_PARTICIPANT_LEVEL_COMPARISON.csv",
    index=False
)

# ------------------------------------------------------------
# Reviewer identity comparison
# ------------------------------------------------------------

identity_r1 = set(r1["reviewer"].str.upper().str.strip())
identity_r2 = set(r2["reviewer"].str.upper().str.strip())

log("\nREVIEWER INDEPENDENCE CHECK")
log("-" * 50)
log(f"R1 identities: {sorted(identity_r1)}")
log(f"R2 identities: {sorted(identity_r2)}")
log(f"Identities distinct: {identity_r1.isdisjoint(identity_r2)}")

# ------------------------------------------------------------
# Final diagnostic interpretation
# ------------------------------------------------------------

log("\nDIAGNOSTIC FLAGS")
log("-" * 50)

log(f"Uniform criterion rows: {int(uniform_df['all_participants_same_value'].sum())}")
log(f"Acceptable with adverse findings: {len(flags_df)}")

if not identity_r1.isdisjoint(identity_r2):
    log("WARNING: Reviewer identities are not independent.")

if len(flags_df) > 0:
    log("WARNING: Anatomical decisions require image-based verification.")

log(
    "\nIMPORTANT: Uniform responses and contradictions are diagnostic "
    "signals, not proof that decisions were automatically prefilled."
)

log(
    "\nNo review decisions were changed. No participants were excluded. "
    "No inter-rater statistics were calculated."
)

# ------------------------------------------------------------
# Save text report
# ------------------------------------------------------------

report_path = OUTPUT / "STAGE03C_DIAGNOSTIC_SUMMARY.txt"

report_path.write_text(
    "\n".join(summary_lines),
    encoding="utf-8"
)

print("\n" + "=" * 75)
print("DIAGNOSTIC COMPLETE")
print("=" * 75)
print(f"Output directory: {OUTPUT}")
print("Generated:")
print("1. STAGE03C_DIAGNOSTIC_SUMMARY.txt")
print("2. CRITERION_UNIFORMITY_REPORT.csv")
print("3. ACCEPTABLE_WITH_ADVERSE_FINDINGS.csv")
print("4. R1_R2_PARTICIPANT_LEVEL_COMPARISON.csv")
print("\nOriginal reviewer files were not modified.")
