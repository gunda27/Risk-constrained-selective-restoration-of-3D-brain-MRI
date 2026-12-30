
from pathlib import Path
import csv
import tkinter as tk
from tkinter import ttk, messagebox, simpledialog
from PIL import Image, ImageTk

# ------------------------------------------------------------
# RASC-MRI STAGE 3C — MANUAL IMAGE-BASED ANATOMICAL REVIEW
# ------------------------------------------------------------

RUN_DIR = Path(
    r"G:\RASC_MRI_TMI\09_STAGE3C_BOUNDARY_REVIEW"
    r"\RUN_20261227_170354"
)

REVIEW_FILES = [
    ("R1", RUN_DIR / "STAGE03C_REVIEWER_1_DECISIONS.csv"),
    ("R2", RUN_DIR / "STAGE03C_REVIEWER_2_DECISIONS.csv"),
]

OUTPUT_SUFFIX = "_MANUAL_REVIEW"

CRITERIA = [
    ("boundary_contact_explained",
     "Is the boundary contact plausibly explained by anatomy or field of view?"),

    ("brain_tissue_truncated_at_boundary",
     "Is visible brain tissue cut off at the image boundary?"),

    ("cerebellum_or_brainstem_incomplete",
     "Does the cerebellum or brainstem appear incomplete?"),

    ("extracranial_tissue_included",
     "Is unwanted extracranial tissue included in the brain mask?"),

    ("visible_brain_tissue_excluded",
     "Does the mask exclude visible brain tissue?"),
]

OPTIONS = ["YES", "NO", "UNCERTAIN"]
OVERALL_OPTIONS = ["ACCEPTABLE", "UNACCEPTABLE", "UNCERTAIN"]

# ------------------------------------------------------------
# CSV HELPERS
# ------------------------------------------------------------

def read_csv(path):
    if not path.exists():
        raise FileNotFoundError(f"CSV not found:\n{path}")

    with path.open("r", newline="", encoding="utf-8-sig") as f:
        sample = f.read(4096)
        f.seek(0)

        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",\t;")
        except csv.Error:
            dialect = csv.excel

        reader = csv.DictReader(f, dialect=dialect)
        rows = list(reader)
        fields = list(reader.fieldnames or [])

    if not rows:
        raise ValueError(f"No participant rows in:\n{path}")

    required = [
        "subject_id", "panel_path", "visual_review_status",
        "anatomical_decision", "reviewer", "review_notes",
        "reviewer_code", "overall_visual_decision",
    ] + [c[0] for c in CRITERIA]

    missing = [x for x in required if x not in fields]
    if missing:
        raise ValueError(
            f"Missing columns in {path.name}:\n{missing}"
        )

    return fields, rows


def write_csv(path, fields, rows):
    temp = path.with_name(path.stem + ".tmp.csv")

    with temp.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f, fieldnames=fields, extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(rows)

    temp.replace(path)


def create_clean_output(source_path, fields, source_rows):
    """
    Make a separate review copy. Existing review decisions are NOT
    carried forward, so each displayed image requires fresh decisions.
    """
    output_path = source_path.with_name(
        source_path.stem + OUTPUT_SUFFIX + ".csv"
    )

    if output_path.exists():
        raise FileExistsError(
            f"Output already exists:\n{output_path}\n\n"
            "Rename or move it before starting another fresh review."
        )

    rows = []

    for original in source_rows:
        row = dict(original)

        row["visual_review_status"] = "PENDING"
        row["anatomical_decision"] = ""
        row["reviewer"] = ""
        row["review_notes"] = ""
        row["reviewer_code"] = ""

        for field, _ in CRITERIA:
            row[field] = ""

        row["overall_visual_decision"] = ""
        rows.append(row)

    write_csv(output_path, fields, rows)
    return output_path, rows


# ------------------------------------------------------------
# REVIEW APPLICATION
# ------------------------------------------------------------

class ReviewApplication:

    def __init__(self, root):
        self.root = root
        self.root.title("RASC-MRI Stage 3C — Anatomical Visual Review")
        self.root.geometry("1500x1000")
        self.root.minsize(1100, 750)

        self.review_index = 0
        self.row_index = 0
        self.fields = []
        self.rows = []
        self.output_path = None
        self.reviewer_code = None
        self.reviewer_name = None
        self.completed_reviewers = {}

        self.criterion_vars = {}
        self.overall_var = tk.StringVar(value="")
        self.notes_text = None
        self.image_label = None
        self.image_reference = None

        self.build_interface()
        self.load_next_reviewer()

    def build_interface(self):
        header = ttk.Frame(self.root, padding=10)
        header.pack(fill="x")

        self.title_label = ttk.Label(
            header,
            text="RASC-MRI Stage 3C",
            font=("Arial", 17, "bold")
        )
        self.title_label.pack(side="left")

        self.progress_label = ttk.Label(
            header, text="", font=("Arial", 11)
        )
        self.progress_label.pack(side="right")

        self.main = ttk.PanedWindow(
            self.root, orient="horizontal"
        )
        self.main.pack(fill="both", expand=True, padx=10, pady=5)

        self.image_frame = ttk.LabelFrame(
            self.main, text="Inspect the participant review panel",
            padding=5
        )
        self.decision_frame = ttk.LabelFrame(
            self.main, text="Enter decisions after visual inspection",
            padding=10
        )

        self.main.add(self.image_frame, weight=3)
        self.main.add(self.decision_frame, weight=2)

        self.image_label = ttk.Label(
            self.image_frame, anchor="center"
        )
        self.image_label.pack(fill="both", expand=True)

        self.participant_label = ttk.Label(
            self.decision_frame,
            text="",
            font=("Arial", 12, "bold"),
            wraplength=480
        )
        self.participant_label.pack(fill="x", pady=(0, 10))

        self.identity_label = ttk.Label(
            self.decision_frame, text=""
        )
        self.identity_label.pack(anchor="w", pady=3)

        ttk.Separator(
            self.decision_frame, orient="horizontal"
        ).pack(fill="x", pady=8)

        for field, question in CRITERIA:
            group = ttk.LabelFrame(
                self.decision_frame,
                text=field,
                padding=6
            )
            group.pack(fill="x", pady=4)

            ttk.Label(
                group, text=question,
                wraplength=470
            ).pack(anchor="w")

            var = tk.StringVar(value="")
            self.criterion_vars[field] = var

            buttons = ttk.Frame(group)
            buttons.pack(anchor="w", pady=3)

            for option in OPTIONS:
                ttk.Radiobutton(
                    buttons,
                    text=option,
                    value=option,
                    variable=var
                ).pack(side="left", padx=7)

        overall_group = ttk.LabelFrame(
            self.decision_frame,
            text="Overall visual decision",
            padding=6
        )
        overall_group.pack(fill="x", pady=6)

        for option in OVERALL_OPTIONS:
            ttk.Radiobutton(
                overall_group,
                text=option,
                value=option,
                variable=self.overall_var
            ).pack(side="left", padx=5)

        ttk.Label(
            self.decision_frame,
            text="Participant-specific observations / review notes:"
        ).pack(anchor="w", pady=(8, 2))

        self.notes_text = tk.Text(
            self.decision_frame,
            height=5,
            wrap="word",
            font=("Arial", 10)
        )
        self.notes_text.pack(fill="x", pady=3)

        nav = ttk.Frame(self.root, padding=10)
        nav.pack(fill="x")

        ttk.Button(
            nav, text="Previous participant",
            command=self.previous_participant
        ).pack(side="left", padx=5)

        ttk.Button(
            nav, text="Save current decision",
            command=self.save_current
        ).pack(side="left", padx=5)

        ttk.Button(
            nav, text="Save and next participant",
            command=self.save_and_next
        ).pack(side="left", padx=5)

        ttk.Button(
            nav, text="Finish this reviewer",
            command=self.finish_reviewer
        ).pack(side="right", padx=5)

        ttk.Label(
            self.root,
            text=(
                "YES / NO refer to the question as written. "
                "UNCERTAIN means the image does not permit a reliable decision."
            ),
            foreground="navy"
        ).pack(pady=(0, 8))

    def load_next_reviewer(self):
        if self.review_index >= len(REVIEW_FILES):
            messagebox.showinfo(
                "Review complete",
                "Both reviewer worklists have been processed.\n\n"
                "Check the two MANUAL_REVIEW CSV files."
            )
            self.root.destroy()
            return

        code, source_path = REVIEW_FILES[self.review_index]

        try:
            fields, source_rows = read_csv(source_path)

            output_path, rows = create_clean_output(
                source_path, fields, source_rows
            )

        except Exception as e:
            messagebox.showerror("Cannot start review", str(e))
            self.root.destroy()
            return

        self.reviewer_code = code
        self.fields = fields
        self.rows = rows
        self.output_path = output_path
        self.row_index = 0

        name = simpledialog.askstring(
            f"Reviewer {code}",
            f"Enter the actual reviewer identity for {code}:",
            parent=self.root
        )

        if not name or not name.strip():
            messagebox.showerror(
                "Reviewer identity required",
                "A real reviewer identity is required."
            )
            self.root.destroy()
            return

        self.reviewer_name = name.strip()

        for previous_code, previous_name in self.completed_reviewers.items():
            if previous_name.casefold() == self.reviewer_name.casefold():
                messagebox.showerror(
                    "Independent reviewer requirement",
                    "The same reviewer identity cannot be used for both "
                    "R1 and R2 as independent reviews.\n\n"
                    "Use the actual identity of a different reviewer."
                )
                self.root.destroy()
                return

        self.show_participant()

    def clear_form(self):
        for var in self.criterion_vars.values():
            var.set("")

        self.overall_var.set("")
        self.notes_text.delete("1.0", "end")

    def show_participant(self):
        if not self.rows:
            return

        row = self.rows[self.row_index]
        subject = row["subject_id"]

        self.clear_form()

        self.participant_label.config(
            text=f"Participant: {subject}"
        )
        self.identity_label.config(
            text=f"Reviewer: {self.reviewer_name} ({self.reviewer_code})"
        )

        self.progress_label.config(
            text=(
                f"{self.reviewer_code}: "
                f"{self.row_index + 1}/{len(self.rows)}"
            )
        )

        panel_path = Path(row["panel_path"])

        if not panel_path.exists():
            self.image_label.config(
                image="",
                text=f"IMAGE NOT FOUND:\n{panel_path}",
                foreground="red"
            )
            self.image_reference = None
            return

        try:
            img = Image.open(panel_path).convert("RGB")

            max_width = 1050
            max_height = 780
            img.thumbnail((max_width, max_height))

            self.image_reference = ImageTk.PhotoImage(img)

            self.image_label.config(
                image=self.image_reference,
                text=""
            )

        except Exception as e:
            self.image_label.config(
                image="",
                text=f"Could not open image:\n{e}",
                foreground="red"
            )
            self.image_reference = None

    def validate_current(self):
        row = self.rows[self.row_index]

        if self.image_reference is None:
            messagebox.showerror(
                "Image unavailable",
                "This participant's review panel is not displayed. "
                "Do not enter an anatomical decision."
            )
            return False

        missing = [
            field for field, _ in CRITERIA
            if self.criterion_vars[field].get() not in OPTIONS
        ]

        if missing:
            messagebox.showwarning(
                "Incomplete criteria",
                "Select YES, NO, or UNCERTAIN for every criterion:\n\n"
                + "\n".join(missing)
            )
            return False

        overall = self.overall_var.get()
        if overall not in OVERALL_OPTIONS:
            messagebox.showwarning(
                "Overall decision required",
                "Select an overall visual decision."
            )
            return False

        notes = self.notes_text.get("1.0", "end").strip()

        has_concern = (
            overall != "ACCEPTABLE"
            or any(
                self.criterion_vars[field].get() == "YES"
                for field, _ in CRITERIA[1:]
            )
            or any(
                self.criterion_vars[field].get() == "UNCERTAIN"
                for field, _ in CRITERIA
            )
        )

        if has_concern and len(notes) < 10:
            messagebox.showwarning(
                "More specific notes required",
                "Please document the participant-specific observation "
                "supporting the concern or uncertainty."
            )
            return False

        return True

    def save_current(self):
        if not self.validate_current():
            return False

        row = self.rows[self.row_index]

        for field, _ in CRITERIA:
            row[field] = self.criterion_vars[field].get()

        overall = self.overall_var.get()

        row["overall_visual_decision"] = overall
        row["anatomical_decision"] = overall
        row["visual_review_status"] = "YES"
        row["reviewer"] = self.reviewer_name
        row["reviewer_code"] = self.reviewer_code
        row["review_notes"] = self.notes_text.get(
            "1.0", "end"
        ).strip()

        try:
            write_csv(self.output_path, self.fields, self.rows)
        except Exception as e:
            messagebox.showerror("Save failed", str(e))
            return False

        return True

    def save_and_next(self):
        if not self.save_current():
            return

        if self.row_index < len(self.rows) - 1:
            self.row_index += 1
            self.show_participant()
        else:
            messagebox.showinfo(
                "Last participant",
                "This is the last participant in this reviewer worklist. "
                "Select Finish this reviewer."
            )

    def previous_participant(self):
        if self.row_index > 0:
            self.row_index -= 1
            self.show_participant()

    def finish_reviewer(self):
        incomplete = [
            row["subject_id"]
            for row in self.rows
            if row.get("visual_review_status") != "YES"
        ]

        if incomplete:
            messagebox.showwarning(
                "Review incomplete",
                f"{len(incomplete)} participants remain incomplete.\n"
                "Complete all participants before finishing."
            )
            return

        self.completed_reviewers[self.reviewer_code] = (
            self.reviewer_name
        )

        messagebox.showinfo(
            "Reviewer saved",
            f"{self.reviewer_code} review saved:\n\n"
            f"{self.output_path}\n\n"
            f"Participants: {len(self.rows)}"
        )

        self.review_index += 1
        self.load_next_reviewer()


# ------------------------------------------------------------
# START
# ------------------------------------------------------------

if __name__ == "__main__":
    root = tk.Tk()
    app = ReviewApplication(root)
    root.mainloop()
