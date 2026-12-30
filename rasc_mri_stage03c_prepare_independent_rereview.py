
from pathlib import Path
from datetime import datetime
import pandas as pd
import json

ROOT = Path(
    r"G:\RASC_MRI_TMI\09_STAGE3C_BOUNDARY_REVIEW"
    r"\RUN_20261227_170354"
)

R1_SOURCE = "STAGE03C_REVIEWER_1_DECISIONS_MANUAL_REVIEW.csv"
R2_SOURCE = "STAGE03C_REVIEWER_2_DECISIONS.csv"

ID_CANDIDATES = [
    "subject_id", "participant_id", "participant",
    "participant_key", "subject"
]

# Explicit review fields: these must be blank in the new sheets.
DECISION_FIELDS = [
    "boundary_contact_explained",
    "brain_tissue_truncated_at_boundary",
    "cerebellum_or_brainstem_incomplete",
    "extracranial_tissue_included",
    "visible_brain_tissue_excluded",
    "overall_visual_decision",
    "anatomical_decision",
    "visual_review_status",
]

# Identity/date fields must also be blank for fresh independent reviews.
IDENTITY_FIELDS = [
    "reviewer",
    "reviewer_name",
    "reviewer_id",
    "reviewer_identity",
    "review_date",
    "reviewer_instance_id",
    "reviewer_file_role",
]

def locate(filename):
    found = list(ROOT.rglob(filename))
    if not found:
        raise FileNotFoundError(f"Cannot find {filename}")
    found.sort(key=lambda p: (len(p.parts), str(p).lower()))
    return found[0]

def find_id_column(df):
    for col in ID_CANDIDATES:
        if col in df.columns:
            return col
    raise ValueError(f"No participant ID column found: {list(df.columns)}")

def clear_review_fields(df):
    result = df.copy()

    for col in result.columns:
        low = col.lower()

        # Clear known decision and reviewer fields.
        if col in DECISION_FIELDS or col in IDENTITY_FIELDS:
            result[col] = ""

        # Clear note/comment/reason/explanation fields.
        elif any(word in low for word in [
            "note", "comment", "reason", "explanation"
        ]):
            result[col] = ""

    return result

# ------------------------------------------------------------
# Read the two existing reviewer records.
# They are used only as participant/panel metadata sources.
# ------------------------------------------------------------

r1_path = locate(R1_SOURCE)
r2_path = locate(R2_SOURCE)

r1 = pd.read_csv(r1_path, dtype=str, keep_default_na=False)
r2 = pd.read_csv(r2_path, dtype=str, keep_default_na=False)

id1 = find_id_column(r1)
id2 = find_id_column(r2)

r1[id1] = r1[id1].astype(str).str.strip()
r2[id2] = r2[id2].astype(str).str.strip()

if r1[id1].duplicated().any():
    raise ValueError("R1 source contains duplicate participant IDs.")

if r2[id2].duplicated().any():
    raise ValueError("R2 source contains duplicate participant IDs.")

if set(r1[id1]) != set(r2[id2]):
    raise ValueError(
        "R1 and R2 participant sets differ. "
        "Resolve participant matching before preparing re-review sheets."
    )

# ------------------------------------------------------------
# Create clean independent review templates.
# ------------------------------------------------------------

new_r1 = clear_review_fields(r1)
new_r2 = clear_review_fields(r2)

# Sort both by participant ID for consistent worklist order.
new_r1 = new_r1.sort_values(id1).reset_index(drop=True)
new_r2 = new_r2.sort_values(id2).reset_index(drop=True)

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

output = ROOT / f"STAGE3C_INDEPENDENT_REREVIEW_{timestamp}"
output.mkdir(parents=True, exist_ok=False)

r1_out = output / "STAGE03C_REREVIEW_REVIEWER_1_BLANK.csv"
r2_out = output / "STAGE03C_REREVIEW_REVIEWER_2_BLANK.csv"

new_r1.to_csv(r1_out, index=False, encoding="utf-8-sig")
new_r2.to_csv(r2_out, index=False, encoding="utf-8-sig")

# ------------------------------------------------------------
# Verify blank decision and identity fields.
# ------------------------------------------------------------

def verify_blank(df, label):
    problems = []

    for col in df.columns:
        low = col.lower()

        is_review_field = (
            col in DECISION_FIELDS
            or col in IDENTITY_FIELDS
            or any(word in low for word in [
                "note", "comment", "reason", "explanation"
            ])
        )

        if is_review_field:
            nonblank = df[col].astype(str).str.strip().ne("").sum()
            if nonblank:
                problems.append((col, int(nonblank)))

    if problems:
        raise RuntimeError(
            f"{label} contains nonblank review fields: {problems}"
        )

    return True

verify_blank(new_r1, "R1 template")
verify_blank(new_r2, "R2 template")

# ------------------------------------------------------------
# Identify likely panel path columns and check file existence.
# ------------------------------------------------------------

def panel_path_report(df):
    path_cols = [
        col for col in df.columns
        if any(word in col.lower() for word in [
            "panel_path", "overview_path", "detail_path",
            "image_path", "png_path"
        ])
    ]

    report = {}

    for col in path_cols:
        values = [v.strip() for v in df[col].astype(str) if v.strip()]
        existing = sum(Path(v).is_file() for v in values)

        report[col] = {
            "nonempty_paths": len(values),
            "existing_files": existing,
            "missing_files": len(values) - existing,
        }

    return report

r1_panels = panel_path_report(new_r1)
r2_panels = panel_path_report(new_r2)

summary = {
    "purpose": "Prepare clean independent Stage 3C re-review templates",
    "participants": len(new_r1),
    "R1_source": str(r1_path),
    "R2_source": str(r2_path),
    "R1_output": str(r1_out),
    "R2_output": str(r2_out),
    "R1_panel_path_check": r1_panels,
    "R2_panel_path_check": r2_panels,
    "decision_fields_cleared": DECISION_FIELDS,
    "identity_fields_cleared": IDENTITY_FIELDS,
    "original_files_modified": False,
    "decisions_created_or_inferred": False,
    "reviewer_independence_established": False,
}

(output / "STAGE03C_REREVIEW_PREPARATION_SUMMARY.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

with (output / "STAGE03C_REREVIEW_PREPARATION_SUMMARY.txt").open(
    "w", encoding="utf-8"
) as f:
    f.write("STAGE 3C INDEPENDENT RE-REVIEW PREPARATION\n")
    f.write("=" * 60 + "\n\n")
    f.write(f"Participants: {len(new_r1)}\n")
    f.write(f"R1 output: {r1_out}\n")
    f.write(f"R2 output: {r2_out}\n\n")
    f.write("R1 panel path checks:\n")
    f.write(json.dumps(r1_panels, indent=2))
    f.write("\n\nR2 panel path checks:\n")
    f.write(json.dumps(r2_panels, indent=2))
    f.write("\n\nOriginal files modified: NO\n")
    f.write("Decisions created or inferred: NO\n")
    f.write("Reviewer independence established: NO\n")

print("\nINDEPENDENT RE-REVIEW TEMPLATES PREPARED")
print("=" * 60)
print(f"Participants: {len(new_r1)}")
print(f"R1 blank template: {r1_out}")
print(f"R2 blank template: {r2_out}")
print(f"Output folder: {output}")
print("\nOriginal review files were not modified.")
print("No review decisions were generated or inferred.")
print("\nIMPORTANT: Have two genuinely independent reviewers")
print("complete the two separate sheets after inspecting both panels.")
