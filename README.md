# RASC-MRI
## Risk-Aware Selective Restoration of 3D Brain MRI

Research code for risk-aware selective restoration of three-dimensional brain MRI.

### Research objective

Investigate restoration that improves degraded MRI while avoiding unnecessary changes, limiting anatomical harm, and abstaining when restoration is unreliable.

### Experiment 01: Gaussian denoising baseline

Preliminary pilot using 40 participants (28 training, 6 validation, 6 held-out test), 32-cubed patches, and 20 epochs.

| Metric | Result |
|---|---:|
| Input PSNR | 24.6574 dB |
| Restored PSNR | 28.1374 dB |
| PSNR improvement | 3.4800 dB |
| Input NRMSE | 0.05904 |
| Restored NRMSE | 0.03976 |

These are preliminary held-out patch-level results, not evidence of anatomical safety or independent-dataset generalization.

### Planned research components

1. Image-quality estimation
2. Restoration proposal network
3. Adaptive correction strength
4. Anatomical-change risk assessment
5. Uncertainty estimation and abstention

### Limitations

Selective correction, anatomical-risk constraints, uncertainty-based abstention, independent-dataset validation, and clinical validation have not yet been established.

### Data privacy

Do not upload MRI volumes, brain masks, participant-level records, clinical information, review worksheets, or model checkpoints.

### Research status

PRELIMINARY BASELINE PILOT. No clinical validation or anatomical safety guarantee is claimed.
