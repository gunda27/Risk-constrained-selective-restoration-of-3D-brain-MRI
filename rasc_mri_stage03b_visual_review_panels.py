
from __future__ import annotations

import csv
import json
import traceback
from datetime import datetime
from pathlib import Path

import nibabel as nib
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


# ============================================================
# RASC-MRI STAGE 3B
# Generate anatomical visual-review panels for 53 participants
# READ ONLY: no MRI or mask modifications
# ============================================================

STAGE3A_DIR = Path(
    r"G:\RASC_MRI_TMI\07_BOUNDARY_INVESTIGATION"
    r"\RUN_20261227_162953"
)

STAGE3A_CSV = (
    STAGE3A_DIR / "STAGE03A_BOUNDARY_INVESTIGATION.csv"
)

WARNING_CSV = Path(
    r"G:\RASC_MRI_TMI\06_FULL_COHORT_NIFTI_QC"
    r"\RUN_20261227_160045"
    r"\STAGE02_BOUNDARY_WARNING_PARTICIPANTS.csv"
)

OUTPUT_ROOT = Path(
    r"G:\RASC_MRI_TMI\08_STAGE3B_VISUAL_REVIEW"
)


def read_csv(path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing input CSV: {path}")

    with path.open(
        "r", newline="", encoding="utf-8-sig"
    ) as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        headers = reader.fieldnames or []

    if not rows:
        raise RuntimeError(f"No data rows in {path}")

    return rows, headers


def normalize(value):
    return (
        str(value).strip().lower()
        .replace(" ", "_").replace("-", "_")
    )


def find_column(headers, candidates):
    lookup = {normalize(h): h for h in headers}

    for candidate in candidates:
        if normalize(candidate) in lookup:
            return lookup[normalize(candidate)]

    return None


def get_value(row, headers, candidates):
    column = find_column(headers, candidates)
    if column:
        return str(row.get(column, "") or "").strip()
    return ""


def as_bool(value):
    return str(value).strip().lower() in (
        "true", "1", "yes", "y"
    )


def safe_float(value, default=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def load_volume(path, name):
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(f"{name} missing: {path}")

    image = nib.load(str(path))

    if len(image.shape) != 3:
        raise ValueError(
            f"{name} is not 3D: {image.shape}"
        )

    data = np.asarray(image.dataobj, dtype=np.float32)

    if not np.all(np.isfinite(data)):
        raise ValueError(f"{name} contains non-finite values")

    return image, data


def display_limits(data, mask):
    values = data[mask]

    if values.size < 100:
        values = data.ravel()

    low, high = np.percentile(values, [1, 99])

    if not np.isfinite(low) or not np.isfinite(high):
        low, high = float(np.min(data)), float(np.max(data))

    if high <= low:
        high = low + 1.0

    return float(low), float(high)


def draw_view(ax, image, mask, axis, index, vmin, vmax, title):
    image_slice = np.take(image, index, axis=axis)
    mask_slice = np.take(mask, index, axis=axis)

    image_slice = np.rot90(image_slice)
    mask_slice = np.rot90(mask_slice)

    ax.imshow(
        image_slice,
        cmap="gray",
        vmin=vmin,
        vmax=vmax,
        interpolation="nearest"
    )

    if np.any(mask_slice):
        ax.contour(
            mask_slice.astype(np.uint8),
            levels=[0.5],
            colors=["red"],
            linewidths=0.55
        )

    ax.set_title(title, fontsize=10)
    ax.axis("off")


def canonical_boundary_faces(mask):
    """
    Canonical RAS orientation:
      axis 0: low L, high R
      axis 1: low P, high A
      axis 2: low I, high S
    """

    definitions = [
        (0, "LOW", "L"),
        (0, "HIGH", "R"),
        (1, "LOW", "P"),
        (1, "HIGH", "A"),
        (2, "LOW", "I"),
        (2, "HIGH", "S"),
    ]

    faces = []

    for axis, side, direction in definitions:
        index = 0 if side == "LOW" else mask.shape[axis] - 1
        plane = np.take(mask, index, axis=axis)

        count = int(plane.sum())

        if count > 0:
            faces.append({
                "axis": axis,
                "side": side,
                "direction": direction,
                "index": index,
                "mask_voxels": count,
                "occupancy": float(count / plane.size),
            })

    return faces


def make_panel(subject_id, source_path, mask_path, output_path):
    source_img, source = load_volume(source_path, "Original MRI")
    mask_img, mask_data = load_volume(mask_path, "Brain mask")

    if source.shape != mask_data.shape:
        raise ValueError("MRI/mask shape mismatch")

    if not np.allclose(
        source_img.affine, mask_img.affine, atol=1e-4
    ):
        raise ValueError("MRI/mask affine mismatch")

    if not np.all(np.isin(np.unique(mask_data), [0, 1])):
        raise ValueError("Mask is not binary")

    mask = mask_data.astype(bool)

    if not np.any(mask):
        raise ValueError("Empty brain mask")

    # Reorient both images consistently to canonical RAS.
    source_can = nib.as_closest_canonical(source_img)
    mask_can = nib.as_closest_canonical(mask_img)

    image = np.asarray(source_can.dataobj, dtype=np.float32)
    mask = np.asarray(mask_can.dataobj).astype(bool)

    if image.shape != mask.shape:
        raise ValueError("Canonical MRI/mask shape mismatch")

    faces = canonical_boundary_faces(mask)

    coords = np.where(mask)
    center = [
        int(np.median(axis_values))
        for axis_values in coords
    ]

    vmin, vmax = display_limits(image, mask)

    # Four central views plus two views for every touched face.
    n_boundary_panels = 2 * len(faces)
    total_panels = 4 + n_boundary_panels

    fig, axes = plt.subplots(
        2, 4,
        figsize=(18, 10),
        constrained_layout=True
    )

    axes = axes.ravel()

    draw_view(
        axes[0], image, mask, 0, center[0],
        vmin, vmax, "Central sagittal view"
    )

    draw_view(
        axes[1], image, mask, 1, center[1],
        vmin, vmax, "Central coronal view"
    )

    draw_view(
        axes[2], image, mask, 2, center[2],
        vmin, vmax, "Central axial view"
    )

    # Show the three outer boundary planes with greatest
    # occupancy, if any. Remaining faces are recorded in CSV.
    ordered_faces = sorted(
        faces,
        key=lambda x: x["occupancy"],
        reverse=True
    )

    primary = ordered_faces[:2]

    for face in primary:
        axis = face["axis"]
        side = face["side"]
        index = face["index"]
        direction = face["direction"]

        draw_view(
            axes[3], image, mask, axis, index,
            vmin, vmax,
            f"Boundary plane: {direction} ({side})"
        )

        adjacent_index = (
            min(index + 1, image.shape[axis] - 1)
            if side == "LOW"
            else max(index - 1, 0)
        )

        # Use an additional figure for boundary/adjacent pairs.
        fig2, ax2 = plt.subplots(
            1, 2, figsize=(12, 5),
            constrained_layout=True
        )

        draw_view(
            ax2[0], image, mask, axis, index,
            vmin, vmax,
            f"{direction} outer boundary"
        )

        draw_view(
            ax2[1], image, mask, axis, adjacent_index,
            vmin, vmax,
            f"Adjacent inward slice"
        )

        pair_path = output_path.parent / (
            f"{subject_id}_BOUNDARY_{direction}.png"
        )

        fig2.savefig(pair_path, dpi=150)
        plt.close(fig2)

    # Remaining axes show boundary occupancy details.
    for i in range(4, 8):
        axes[i].axis("off")

    summary_lines = [
        f"Participant: {subject_id}",
        f"Canonical shape: {image.shape}",
        f"Mask voxels: {int(mask.sum())}",
        f"Boundary faces touched: {len(faces)}",
    ]

    for face in faces:
        summary_lines.append(
            f"{face['direction']}: "
            f"{face['mask_voxels']} voxels, "
            f"occupancy={face['occupancy']:.5f}"
        )

    fig.suptitle(
        "RASC-MRI Stage 3B | " + subject_id,
        fontsize=15
    )

    fig.text(
        0.02, 0.015,
        "\n".join(summary_lines),
        fontsize=8,
        family="monospace"
    )

    fig.savefig(output_path, dpi=150)
    plt.close(fig)

    return faces, image.shape, int(mask.sum())


def main():
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = OUTPUT_ROOT / f"RUN_{timestamp}"

    panels_dir = run_dir / "REVIEW_PANELS_53"
    panels_dir.mkdir(parents=True, exist_ok=False)

    stage3a_rows, stage3a_headers = read_csv(STAGE3A_CSV)
    warning_rows, warning_headers = read_csv(WARNING_CSV)

    stage3a_id = find_column(
        stage3a_headers,
        ["subject_id", "participant_id", "participant"]
    )

    warning_id = find_column(
        warning_headers,
        ["subject_id", "participant_id", "participant"]
    )

    if not stage3a_id or not warning_id:
        raise RuntimeError("Participant ID column not identified")

    stage3a_by_id = {
        row[stage3a_id].strip(): row
        for row in stage3a_rows
        if row.get(stage3a_id)
    }

    warning_by_id = {
        row[warning_id].strip(): row
        for row in warning_rows
        if row.get(warning_id)
    }

    ids = sorted(warning_by_id)

    if len(ids) != 53:
        raise RuntimeError(
            f"Expected 53 warning IDs, found {len(ids)}"
        )

    source_col = find_column(
        stage3a_headers,
        ["source_path", "source_image_path"]
    )

    mask_col = find_column(
        stage3a_headers,
        ["mask_path", "brain_mask_path"]
    )

    if not source_col or not mask_col:
        raise RuntimeError(
            "Stage3A CSV must contain source_path and mask_path. "
            f"Found columns: {stage3a_headers}"
        )

    worklist = []
    failures = []

    for number, subject_id in enumerate(ids, start=1):
        print(
            f"[{number:02d}/53] Generating panel for {subject_id}",
            flush=True
        )

        try:
            if subject_id not in stage3a_by_id:
                raise KeyError("Participant absent from Stage3A CSV")

            row = stage3a_by_id[subject_id]
            warning = warning_by_id[subject_id]

            source_path = row[source_col].strip()
            mask_path = row[mask_col].strip()

            panel_path = panels_dir / f"{subject_id}_REVIEW.png"

            faces, shape, voxels = make_panel(
                subject_id,
                source_path,
                mask_path,
                panel_path
            )

            site = get_value(
                warning, warning_headers, ["site", "site_id"]
            )

            diagnosis = get_value(
                warning, warning_headers, ["diagnosis", "dx_group"]
            )

            split = get_value(
                warning, warning_headers, ["split", "existing_split"]
            )

            directions = ";".join(
                face["direction"] for face in faces
            )

            worklist.append({
                "subject_id": subject_id,
                "site": site,
                "diagnosis": diagnosis,
                "split": split,
                "panel_path": str(panel_path),
                "source_path": source_path,
                "mask_path": mask_path,
                "canonical_shape": str(shape),
                "mask_voxels": voxels,
                "boundary_directions": directions,
                "number_of_faces_touched": len(faces),
                "visual_review_status": "PENDING",
                "anatomical_decision": "",
                "reviewer": "",
                "review_notes": "",
            })

        except Exception as exc:
            failures.append({
                "subject_id": subject_id,
                "error": repr(exc),
                "traceback": traceback.format_exc()
            })
            print(f"  ERROR: {exc}")

    worklist_path = run_dir / "STAGE03B_VISUAL_REVIEW_WORKLIST.csv"

    if worklist:
        with worklist_path.open(
            "w", newline="", encoding="utf-8-sig"
        ) as f:
            writer = csv.DictWriter(
                f, fieldnames=list(worklist[0].keys())
            )
            writer.writeheader()
            writer.writerows(worklist)

    failure_path = run_dir / "STAGE03B_FAILURES.json"
    failure_path.write_text(
        json.dumps(failures, indent=2),
        encoding="utf-8"
    )

    summary = {
        "stage": "Stage 3B",
        "expected_participants": 53,
        "panels_generated": len(worklist),
        "failures": len(failures),
        "read_only": True,
        "visual_review_completed": False,
        "anatomical_approval_established": False,
        "output_directory": str(run_dir),
        "panel_directory": str(panels_dir),
        "worklist": str(worklist_path),
        "failure_report": str(failure_path),
    }

    summary_path = run_dir / "STAGE03B_SUMMARY.json"
    summary_path.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )

    print("\n" + "=" * 60)
    print("STAGE 3B COMPLETE")
    print("=" * 60)
    print(f"Expected: 53")
    print(f"Generated: {len(worklist)}")
    print(f"Failures: {len(failures)}")
    print(f"Output: {run_dir}")

    if len(worklist) != 53 or failures:
        raise SystemExit(
            "Stage 3B incomplete. Review failures before proceeding."
        )

    print("All 53 review panels generated successfully.")
    print("Human anatomical review is still pending.")


if __name__ == "__main__":
    main()
