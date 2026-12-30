
from pathlib import Path

SOURCE = Path(
    r"D:\Risk-constrained-selective-restoration-of-3D-brain-MRI"
    r"\rasc_mri_stage04c_train_conditioned_3d_baseline.py"
)

OUTPUT = Path(
    r"G:\RASC_MRI_TMI\13_STAGE04D_PREFLIGHT_AUDIT"
    r"\STAGE04D_ORIGINAL_STAGE04C_SOURCE.txt"
)

if not SOURCE.exists():
    raise FileNotFoundError(SOURCE)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

lines = SOURCE.read_text(
    encoding="utf-8",
    errors="replace"
).splitlines()

with OUTPUT.open("w", encoding="utf-8") as f:
    f.write("ORIGINAL RASC-MRI STAGE 4C TRAINING SOURCE\n")
    f.write(f"Source: {SOURCE}\n")
    f.write(f"Total lines: {len(lines)}\n")
    f.write("=" * 80 + "\n\n")

    for number, line in enumerate(lines, start=1):
        f.write(f"{number:05d}: {line}\n")

print("=" * 75)
print("STAGE 4C SOURCE EXTRACTION COMPLETED")
print("=" * 75)
print("Source lines:", len(lines))
print("Output:", OUTPUT)
print("Source modified: NO")
