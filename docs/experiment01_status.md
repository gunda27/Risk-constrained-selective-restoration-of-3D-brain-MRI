# Experiment 01: 3D Gaussian Denoising Baseline

Date: 2026-12-27

Status: Completed pilot experiment.

## Dataset and split

- Total participants: 40
- Training: 28
- Validation: 6
- Held-out test: 6

## Experimental setup

- 3D residual CNN
- Patch size: 32 x 32 x 32
- Training epochs: 20
- Synthetic Gaussian noise
- Test noise sigma: 0.06
- Best validation epoch: 18

## Held-out test results

| Metric | Input | Restored |
|---|---:|---:|
| PSNR (dB) | 24.657383 | 28.137379 |
| NRMSE | 0.059043 | 0.039758 |

PSNR improvement: 3.479996 dB.

Relative NRMSE reduction: approximately 32.67%.

## Limitations

- Small pilot cohort.
- Synthetic Gaussian degradation only.
- No selective restoration.
- No anatomical risk constraint.
- No uncertainty-based abstention.
- No independent dataset validation.
- No clinical validation.

These results are preliminary and do not establish
anatomical safety, clinical benefit, or methodological novelty.

## Local experiment output

Local experiment output (excluded from this repository)

Participant-level files and model checkpoints remain local.

