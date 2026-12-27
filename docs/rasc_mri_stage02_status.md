# Stage 2 — Full-Cohort NIfTI and SynthStrip Mask Technical QC

## Purpose

Stage 2 performs technical quality control of the full ABIDE-I
structural MRI cohort and corresponding SynthStrip brain masks.

The audit checks image and mask readability, dimensions, geometry,
finite voxel values, mask validity, connected components, mask
volume and fraction, and boundary contact.

The script is read-only with respect to the original MRI images,
brain masks, and participant split manifest.

## Inputs

The script reads:

- The existing participant split manifest.
- Full-cohort SynthStrip processing results.
- Source RAS 1 mm structural MRI images.
- SynthStrip brain-extracted images and brain masks.

Input and output roots are configured through environment variables.

Required variables:

- `RASC_MRI_DATA_ROOT`
- `RASC_MRI_OUTPUT_ROOT`

## Aggregate results

The completed full-cohort audit reported:

| Measure | Result |
|---|---:|
| Participants audited | 1,099 |
| Technical pass | 1,046 |
| Technical pass with warnings | 53 |
| Investigation failures | 0 |
| Boundary-contact warnings | 53 |
| Other warning types | 0 |

All 53 warnings concerned brain-mask contact with a volume boundary.

A boundary-contact warning is an investigation flag. It is not
automatically a technical failure or evidence of anatomical error.

## Technical interpretation

The technical pass classification is based on successful NIfTI
reading, valid three-dimensional image data, compatible image and
mask geometry, finite values, and a nonempty binary mask.

The script also records exploratory indicators such as mask
fraction, estimated brain volume, connected-component statistics,
and boundary contact.

Exploratory thresholds are not anatomical acceptance criteria.

## Important limitations

This audit does not establish:

- Anatomical correctness of every brain mask.
- Complete preservation of cerebral, cerebellar, or brainstem tissue.
- Absence of unwanted extracranial tissue.
- Clinical suitability of the processed images.

The 53 boundary warnings were therefore carried forward for
dedicated investigation rather than automatically excluded.

## Reproducibility

Each execution creates a timestamped output directory under:

`06_FULL_COHORT_NIFTI_QC`

The script checks participant uniqueness and consistency between
the manifest and SynthStrip processing results.

The script uses environment variables instead of machine-specific
absolute paths.

## Data protection

Participant-level QC records, MRI files, brain masks, and
intermediate experimental outputs are not included in this
repository documentation.

## Completion status

The original full-cohort Stage 2 audit completed for 1,099
participants, with 1,046 technical passes and 53 boundary-contact
warnings. No investigation failures were reported.

Preparing this repository documentation does not rerun Stage 2
or modify the original experimental outputs.