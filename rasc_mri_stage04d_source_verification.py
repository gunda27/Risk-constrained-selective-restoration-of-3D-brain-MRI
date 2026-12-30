
from pathlib import Path
import json

PROJECT_ROOT = Path(
    r"D:\Risk-constrained-selective-restoration-of-3D-brain-MRI"
)

OUTPUT_ROOT = Path(
    r"G:\RASC_MRI_TMI\13_STAGE04D_PREFLIGHT_AUDIT"
)

OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = (
    OUTPUT_ROOT / "STAGE04D_STAGE04C_SOURCE_VERIFICATION.txt"
)

KEYWORDS = [
    "class Residual",
    "class Condition",
    "class ",
    "def forward",
    "def apply_degradation",
    "def degrade",
    "resolution_proxy",
    "gaussian_noise",
    "rician_noise",
    "gaussian_blur",
    "bias_field",
    "condition_vector",
    "condition_types",
    "stable_seed",
    "validation",
    "patch_size",
    "context_size",
    "output_conv",
]

MAX_LINES_PER_FILE = 1200

def main():

    print("=" * 75)
    print("RASC-MRI STAGE 4D-B SOURCE VERIFICATION")
    print("=" * 75)

    if not PROJECT_ROOT.exists():
        raise FileNotFoundError(PROJECT_ROOT)

    python_files = list(PROJECT_ROOT.rglob("*.py"))

    candidates = []

    for path in python_files:

        if any(
            part.lower() in {
                ".git", "__pycache__", ".venv", "venv"
            }
            for part in path.parts
        ):
            continue

        try:
            source = path.read_text(
                encoding="utf-8",
                errors="replace"
            )
        except Exception:
            continue

        score = sum(
            keyword.lower() in source.lower()
            for keyword in KEYWORDS
        )

        if score >= 5:
            candidates.append((score, path, source))

    candidates.sort(
        key=lambda item: item[0],
        reverse=True
    )

    with open(
        OUTPUT_FILE, "w", encoding="utf-8"
    ) as report:

        report.write(
            "RASC-MRI STAGE 4C SOURCE VERIFICATION\n"
        )
        report.write("=" * 75 + "\n\n")

        report.write(
            f"Python files scanned: {len(python_files)}\n"
        )

        report.write(
            f"Candidate files: {len(candidates)}\n\n"
        )

        for score, path, source in candidates:

            lines = source.splitlines()

            report.write("\n" + "=" * 75 + "\n")
            report.write(f"FILE: {path}\n")
            report.write(f"KEYWORD SCORE: {score}\n")
            report.write("=" * 75 + "\n")

            for number, line in enumerate(
                lines[:MAX_LINES_PER_FILE], start=1
            ):
                report.write(
                    f"{number:05d}: {line}\n"
                )

            if len(lines) > MAX_LINES_PER_FILE:
                report.write(
                    "\n[FILE TRUNCATED AT MAX_LINES_PER_FILE]\n"
                )

    print("Python files scanned:", len(python_files))
    print("Candidate source files:", len(candidates))

    for score, path, source in candidates[:15]:
        print(f"\nScore: {score}")
        print("File:", path)

    print("\nReport saved:")
    print(OUTPUT_FILE)

    print("\nSOURCE VERIFICATION COMPLETED")


if __name__ == "__main__":
    main()
