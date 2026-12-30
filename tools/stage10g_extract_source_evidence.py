import csv
import sys
from pathlib import Path

repo = Path(sys.argv[1])
inventory_path = Path(sys.argv[2])
out_dir = Path(sys.argv[3])

out_dir.mkdir(parents=True, exist_ok=True)

with inventory_path.open("r", encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))

targets = [
    row for row in rows
    if row["status"] == "REVIEW_FOR_INTEGRATION"
]

output = []
output.append("STAGE 10G — DOWNSTREAM INTEGRATION SOURCE REVIEW")
output.append("=" * 72)
output.append(f"Repository: {repo}")
output.append(f"Files selected: {len(targets)}")
output.append("Read-only extraction. No project source files modified.")
output.append("")

for index, row in enumerate(targets, 1):
    relative = row["file"]
    path = repo / relative

    output.append("")
    output.append("=" * 72)
    output.append(f"FILE {index}: {relative}")
    output.append("=" * 72)
    output.append(f"Status: {row['status']}")
    output.append(f"Definitions: {row['operator_definitions']}")
    output.append(f"References: {row['operator_references']}")
    output.append(f"Reported lines: {row['line_numbers']}")
    output.append("")

    if not path.is_file():
        output.append("[FILE NOT FOUND]")
        continue

    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except Exception as exc:
        output.append(f"[READ ERROR: {exc}]")
        continue

    selected = set()
    for value in row["line_numbers"].split(";"):
        value = value.strip()
        if not value.isdigit():
            continue
        number = int(value)
        start = max(1, number - 30)
        end = min(len(lines), number + 30)
        selected.update(range(start, end + 1))

    if not selected:
        selected.update(range(1, min(len(lines), 250) + 1))

    # Merge adjacent ranges into readable sections.
    ordered = sorted(selected)
    sections = []
    start = previous = ordered[0]

    for number in ordered[1:]:
        if number > previous + 1:
            sections.append((start, previous))
            start = number
        previous = number

    sections.append((start, previous))

    for start, end in sections:
        output.append(f"--- SOURCE LINES {start}-{end} ---")
        for number in range(start, end + 1):
            output.append(f"{number:5d}: {lines[number - 1]}")
        output.append("")

    output.append(f"Total source lines: {len(lines)}")

bundle = out_dir / "STAGE10G_DOWNSTREAM_SOURCE_EVIDENCE.txt"
bundle.write_text("\n".join(output), encoding="utf-8")

manifest = out_dir / "STAGE10G_EXTRACTION_MANIFEST.txt"
manifest.write_text(
    "\n".join([
        "Stage 10G extraction completed.",
        f"Files selected: {len(targets)}",
        f"Source evidence: {bundle}",
        "Project source files modified: 0",
    ]),
    encoding="utf-8"
)

print(f"Files selected: {len(targets)}")
print(f"Evidence bundle: {bundle}")
print(f"Manifest: {manifest}")
print("Project source files modified: 0")
