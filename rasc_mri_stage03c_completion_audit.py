from pathlib import Path
from datetime import datetime
import json
import sys

import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

REVIEW_DIR = Path(
    r"G:\RASC_MRI_TMI\09_STAGE3C_BOUNDARY_REVIEW"
    r"\RUN_20261227_170354"
)

EXPECTED_ROWS = 53

REQUIRED_COLUMNS = [
    "subject_id",
    "visual_review_status",
    "anatomical_decision",
    "reviewer",
    "review_notes",
    "reviewer_code",
    "boundary_contact_explained",
    "brain_tissue_truncated_at_boundary",
    "cerebellum_or_brainstem_incomplete",
    "extracranial_tissue_included",
    "visible_brain_tissue_excluded",
    "overall_visual_decision",
]

CRITERIA = [
    "boundary_contact_explained",
    "brain_tissue_truncated_at_boundary",
    "cerebellum_or_brainstem_incomplete",
    "extracranial_tissue_included",
    "visible_brain_tissue_excluded",
]

VALID_CRITERIA = {"YES", "NO", "UNCERTAIN"}
VALID_OVERALL = {"ACCEPTABLE", "UNACCEPTABLE", "UNCERTAIN"}

# These four YES responses indicate a possible anatomical concern.
ADVERSE_CRITERIA = [
    "brain_tissue_truncated_at_boundary",
    "cerebellum_or_brainstem_incomplete",
    "extracranial_tissue_included",
    "visible_brain_tissue_excluded",
]


# ============================================================
# FILE DISCOVERY
# ============================================================

def locate_review_file(code):
    candidates = [
        REVIEW_DIR / f"STAGE03C_REVIEWER_{code[-1]}_DECISIONS_MANUAL_REVIEW.csv",
        REVIEW_DIR / f"STAGE03C_REVIEWER_{code[-1]}_DECISIONS.csv",
    ]

    for path in candidates:
        if path.is_file():
            return path

    print(f"\nWARNING: {code} review file was not found.")
    print("Searched these locations:")

    for path in candidates:
        print(f"  {path}")

    print("\nCSV files currently present in the review directory:")

    if REVIEW_DIR.exists():
        csv_files = sorted(REVIEW_DIR.glob("*.csv"))

        if csv_files:
            for path in csv_files:
                print(f"  {path.name}")
        else:
            print("  No CSV files found.")
    else:
        print(f"  Review directory does not exist: {REVIEW_DIR}")

    return None


# ============================================================
# LOAD AND VALIDATE REVIEW
# ============================================================

def load_review(code, path):
    result = {
        "reviewer_code": code,
        "file": str(path),
        "exists": True,
        "rows": 0,
        "unique_participants": 0,
        "reviewer_identities": [],
        "errors": [],
        "warnings": [],
        "completed": False,
        "participant_ids": [],
    }

    try:
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
    except Exception as exc:
        result["errors"].append(f"Could not read CSV: {exc}")
        return result

    result["rows"] = len(df)

    missing_columns = [
        column for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        result["errors"].append(
            f"Missing required columns: {missing_columns}"
        )
        return result

    df = df.fillna("")

    df["subject_id"] = df["subject_id"].str.strip()
    result["participant_ids"] = df["subject_id"].tolist()

    result["unique_participants"] = df["subject_id"].nunique()

    if len(df) != EXPECTED_ROWS:
        result["errors"].append(
            f"Expected {EXPECTED_ROWS} rows; found {len(df)}."
        )

    if df["subject_id"].eq("").any():
        result["errors"].append("Blank subject_id values found.")

    if df["subject_id"].duplicated().any():
        duplicates = df.loc[
            df["subject_id"].duplicated(keep=False),
            "subject_id"
        ].unique().tolist()

        result["errors"].append(
            f"Duplicate participant IDs: {duplicates}"
        )

    # Reviewer code validation
    codes = set(
        df["reviewer_code"].str.strip().str.upper().unique()
    )

    if codes != {code}:
        result["errors"].append(
            f"Expected reviewer_code {code}; found {sorted(codes)}."
        )

    # Reviewer identity validation
    identities = {
        value.strip()
        for value in df["reviewer"].tolist()
        if value.strip()
    }

    result["reviewer_identities"] = sorted(identities)

    if len(identities) == 0:
        result["errors"].append("Reviewer identity is missing.")
    elif len(identities) > 1:
        result["errors"].append(
            f"Multiple reviewer identities found: {sorted(identities)}"
        )

    if any(value.strip() == "" for value in df["reviewer"]):
        result["errors"].append(
            "One or more participant rows have blank reviewer identity."
        )

    # Review status
    statuses = df["visual_review_status"].str.strip().str.upper()

    if not statuses.eq("YES").all():
        result["errors"].append(
            "Not all visual_review_status values are YES. "
            f"Found: {sorted(set(statuses))}"
        )

    # Criteria validation
    for column in CRITERIA:
        values = df[column].str.strip().str.upper()
        invalid = sorted(set(values) - VALID_CRITERIA)

        if invalid:
            result["errors"].append(
                f"{column} contains blank or invalid values: {invalid}"
            )

    # Overall decision validation
    overall = df["overall_visual_decision"].str.strip().str.upper()
    invalid_overall = sorted(set(overall) - VALID_OVERALL)

    if invalid_overall:
        result["errors"].append(
            f"Invalid overall_visual_decision values: {invalid_overall}"
        )

    # Anatomical decision should match overall decision
    anatomical = df["anatomical_decision"].str.strip().str.upper()

    mismatch = anatomical != overall

    if mismatch.any():
        result["errors"].append(
            "anatomical_decision does not match "
            "overall_visual_decision in one or more rows."
        )

    # Notes checks
    notes = df["review_notes"].str.strip()

    if notes.eq("").any():
        result["warnings"].append(
            f"{int(notes.eq('').sum())} participant rows have blank notes."
        )

    generic_notes = {
        "observations supporting the decision",
        "good",
        "ok",
        "acceptable",
        "normal",
        "no issue",
        "no issues",
        "looks good",
    }

    generic_rows = notes.str.lower().isin(generic_notes)

    if generic_rows.any():
        result["warnings"].append(
            f"{int(generic_rows.sum())} rows contain generic notes "
            "rather than participant-specific observations."
        )

    # Flag ACCEPTABLE decisions despite adverse YES findings.
    for index, row in df.iterrows():
        decision = row["overall_visual_decision"].strip().upper()

        if decision == "ACCEPTABLE":
            positive_findings = [
                column
                for column in ADVERSE_CRITERIA
                if row[column].strip().upper() == "YES"
            ]

            if positive_findings:
                result["warnings"].append(
                    f"{row['subject_id']}: ACCEPTABLE despite YES in "
                    f"{positive_findings}."
                )

    result["completed"] = (
        len(result["errors"]) == 0
        and len(result["warnings"]) == 0
    )

    return result


# ============================================================
# MAIN AUDIT
# ============================================================

def main():
    print("=" * 70)
    print("RASC-MRI STAGE 3C COMPLETION AUDIT")
    print("=" * 70)

    print(f"\nReview directory:\n{REVIEW_DIR}")

    if not REVIEW_DIR.is_dir():
        print("\nERROR: Review directory does not exist.")
        sys.exit(1)

    results = {}

    for code in ["R1", "R2"]:
        path = locate_review_file(code)

        if path is None:
            results[code] = {
                "reviewer_code": code,
                "exists": False,
                "completed": False,
                "errors": ["Review CSV file not found."],
                "warnings": [],
                "participant_ids": [],
                "reviewer_identities": [],
            }
            continue

        print(f"\nAuditing {code}: {path.name}")

        results[code] = load_review(code, path)

    # --------------------------------------------------------
    # Compare R1 and R2
    # --------------------------------------------------------

    comparison = {
        "both_files_exist": (
            results["R1"]["exists"]
            and results["R2"]["exists"]
        ),
        "participant_sets_match": False,
        "reviewer_identities_are_distinct": False,
        "errors": [],
    }

    if comparison["both_files_exist"]:
        ids_r1 = set(results["R1"]["participant_ids"])
        ids_r2 = set(results["R2"]["participant_ids"])

        comparison["participant_sets_match"] = ids_r1 == ids_r2

        if not comparison["participant_sets_match"]:
            comparison["errors"].append(
                "R1 and R2 participant sets do not match."
            )

        identities_r1 = set(results["R1"]["reviewer_identities"])
        identities_r2 = set(results["R2"]["reviewer_identities"])

        comparison["reviewer_identities_are_distinct"] = (
            len(identities_r1) == 1
            and len(identities_r2) == 1
            and identities_r1.isdisjoint(identities_r2)
        )

        if not comparison["reviewer_identities_are_distinct"]:
            comparison["errors"].append(
                "R1 and R2 must have exactly one distinct reviewer "
                "identity each for an independent-review audit."
            )

    # --------------------------------------------------------
    # Final readiness
    # --------------------------------------------------------

    ready = (
        comparison["both_files_exist"]
        and results["R1"]["completed"]
        and results["R2"]["completed"]
        and comparison["participant_sets_match"]
        and comparison["reviewer_identities_are_distinct"]
        and not comparison["errors"]
    )

    report = {
        "audit_name": "RASC-MRI Stage 3C Completion Audit",
        "audit_timestamp": datetime.now().isoformat(timespec="seconds"),
        "review_directory": str(REVIEW_DIR),
        "expected_participants_per_reviewer": EXPECTED_ROWS,
        "reviewers": results,
        "comparison": comparison,
        "ready_for_agreement_analysis": ready,
        "important_limitation": (
            "This audit checks CSV completeness and consistency. "
            "It cannot establish whether reviewers genuinely inspected "
            "the original images or whether their anatomical decisions "
            "are scientifically correct."
        ),
    }

    # Remove internal participant ID lists from the JSON report.
    for reviewer in ["R1", "R2"]:
        report["reviewers"][reviewer].pop("participant_ids", None)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    report_path = (
        REVIEW_DIR /
        f"STAGE03C_COMPLETION_AUDIT_{timestamp}.json"
    )

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    # --------------------------------------------------------
    # Print results
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("AUDIT RESULTS")
    print("=" * 70)

    for code in ["R1", "R2"]:
        item = results[code]

        print(f"\n{code}")
        print("-" * 40)
        print(f"File found: {item['exists']}")
        print(f"Rows: {item.get('rows', 0)}")
        print(f"Unique participants: {item.get('unique_participants', 0)}")
        print(f"Reviewer identities: {item['reviewer_identities']}")
        print(f"Completed: {item['completed']}")

        for error in item["errors"]:
            print(f"ERROR: {error}")

        for warning in item["warnings"]:
            print(f"WARNING: {warning}")

    print("\nR1/R2 COMPARISON")
    print("-" * 40)
    print(f"Both files exist: {comparison['both_files_exist']}")
    print(f"Participant sets match: {comparison['participant_sets_match']}")
    print(
        "Reviewer identities distinct: "
        f"{comparison['reviewer_identities_are_distinct']}"
    )

    for error in comparison["errors"]:
        print(f"ERROR: {error}")

    print("\n" + "=" * 70)

    if ready:
        print("RESULT: READY FOR AGREEMENT ANALYSIS")
    else:
        print("RESULT: NOT READY FOR AGREEMENT ANALYSIS")

    print(f"\nAudit report saved:\n{report_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()