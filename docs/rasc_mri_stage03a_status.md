# Stage 3A — Full Investigation of Mask-Boundary Warnings

## Purpose

Stage 3A performs a read-only investigation of the 53 participants
flagged by the Stage 2 full-cohort NIfTI quality-control audit for
brain-mask contact with a volume boundary.

The investigation examines image and mask geometry, mask validity,
orientation, voxel-face contact, face occupancy, source-image
intensity characteristics, and mask bounding-box margins.

## Input data

The script reads:

- Stage 2 participant-level NIfTI QC results.
- Stage 2 boundary-warning participant list.
- Full-cohort SynthStrip processing results.
- Source MRI and corresponding brain-mask images.

Input and output roots are supplied through environment variables.

Required environment variables:

- `RASC_MRI_DATA_ROOT`
- `RASC_MRI_OUTPUT_ROOT`

Optional environment variable:

- `RASC_MRI_STAGE2_RUN`

The Stage 2 run defaults to `RUN_20261227_160045` if the optional
variable is not supplied.

## Aggregate investigation results

The completed investigation reported:

| Measure | Result |
|---|---:|
| Expected boundary-warning participants | 53 |
| Successfully investigated | 53 |
| Investigation errors | 0 |
| Stripped-image geometry checks passed | 53 |
| Participants touching multiple volume faces | 0 |

The dominant boundary contact was on the inferior face:
40 participants had inferior-face contact.

Other face-contact observations:

- Superior face: 7 participants.
- Posterior face: 2 participants.
- Left face: 3 participants.
- Right face: 1 participant.
- Anterior face: 0 participants.

Face counts describe the observed mask-volume boundary contact.
They do not establish anatomical acceptability or failure.

## Interpretation and limitations

Stage 3A is a technical boundary investigation. It does not
independently establish anatomical correctness, brain-tissue
preservation, or clinical suitability.

Boundary contact is treated as an investigation flag, not an
automatic exclusion criterion.

The results must be interpreted together with the subsequent
visual-review process.

## Reproducibility and data protection

The script is read-only with respect to MRI and brain-mask inputs.
It writes investigation outputs to a timestamped directory under
the configured output root.

Participant-level data, MRI images, masks, and generated review
materials are not included in this repository documentation.

## Completion status

The original Stage 3A investigation completed for all 53 flagged
participants with zero investigation errors.

The source script has been configured to use environment variables
rather than machine-specific absolute paths.

No new Stage 3A investigation is performed by preparing this
repository documentation.