from pathlib import Path
import csv
import numpy as np
import nibabel as nib

MANIFEST = Path(
    r"G:\RASC_MRI_TMI\10_STAGE04_RESTORATION_DATA_MANIFEST"
    r"\RUN_4A2_20261228_140300"
    r"\STAGE04A2_UPDATED_RESTORATION_MANIFEST.csv"
)

OUT = Path(
    r"G:\RASC_MRI_TMI\13_STAGE04D_PREFLIGHT_AUDIT"
    r"\STAGE04A2_BLANK_AFFINE_RECHECK.csv"
)

def main():
    with MANIFEST.open("r", newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    targets = [
        row for row in rows
        if not row.get("same_affine", "").strip()
    ]

    results = []

    for i, row in enumerate(targets, 1):
        sid = row["subject_id"]
        image_path = Path(row["image_path"])
        mask_path = Path(row["mask_path"])

        result = {
            "subject_id": sid,
            "image_exists": image_path.is_file(),
            "mask_exists": mask_path.is_file(),
            "image_shape": "",
            "mask_shape": "",
            "shape_equal": False,
            "affine_equal_exact": False,
            "affine_equal_tolerance": False,
            "image_orientation": "",
            "mask_orientation": "",
            "status": "NOT_CHECKED",
            "error": "",
        }

        try:
            if not image_path.is_file() or not mask_path.is_file():
                raise FileNotFoundError("Image or mask path does not exist")

            img = nib.load(str(image_path))
            msk = nib.load(str(mask_path))

            result["image_shape"] = str(img.shape)
            result["mask_shape"] = str(msk.shape)
            result["shape_equal"] = img.shape == msk.shape

            ia = np.asarray(img.affine, dtype=np.float64)
            ma = np.asarray(msk.affine, dtype=np.float64)

            result["affine_equal_exact"] = bool(np.array_equal(ia, ma))
            result["affine_equal_tolerance"] = bool(
                np.allclose(ia, ma, rtol=0.0, atol=1e-5)
            )

            result["image_orientation"] = "".join(
                nib.aff2axcodes(img.affine)
            )
            result["mask_orientation"] = "".join(
                nib.aff2axcodes(msk.affine)
            )

            result["status"] = (
                "PASS"
                if result["shape_equal"]
                and result["affine_equal_tolerance"]
                else "FAIL"
            )

        except Exception as exc:
            result["status"] = "ERROR"
            result["error"] = repr(exc)

        results.append(result)

        print(
            f"[{i:02d}/{len(targets)}] {sid}: "
            f"{result['status']} | "
            f"shape={result['shape_equal']} | "
            f"affine={result['affine_equal_tolerance']}"
        )

    OUT.parent.mkdir(parents=True, exist_ok=True)

    with OUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    print("\n========== RECHECK SUMMARY ==========")
    print(f"Rows checked: {len(results)}")
    for status in ("PASS", "FAIL", "ERROR"):
        print(f"{status}: {sum(r['status'] == status for r in results)}")
    print(f"Report: {OUT}")


if __name__ == "__main__":
    main()