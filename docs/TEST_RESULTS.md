# Pre-release implementation checks

The following checks were run using fictional synthetic data, Python 3.12, PyTorch 2.2.2 CPU, NumPy 1.26.4, Cornucopia 0.5.1, and the pinned core scientific dependencies. No manuscript cohort or actual published checkpoint was available for testing.

| Check | Result |
|---|---|
| Python compilation | Passed |
| Seven core unit tests | Passed |
| Virtual padding / block means and label majority | Passed |
| Coverage of every voxel for all eight overlapping-grid shifts | Passed |
| Node ID and parent-child coordinate consistency | Passed |
| Supervised/CPS/scale/error-diversity loss gradient and empty-mask behavior | Passed |
| Cached inference versus full forward pass | Passed |
| Original peer architecture state-dict key and tensor-shape comparison (518, 398, 330 tensors) | Passed |
| Strict loading of simulated original-format peer state dictionaries | Passed |
| Cornucopia elastic/noise/scaling smoke test | Passed |
| Supplied-partial-label preprocessing on fictional training/validation volumes | Passed |
| Retardance-GMM partial-label preprocessing on fictional volumes | Passed |
| Scattering GMM baseline on fictional volume | Passed |
| One 32³ CPU training epoch, including validation and checkpoint writing | Passed |
| Prediction from generated checkpoint with one sliding grid, on CPU | Passed |
| Native-grid NIfTI output shape/affine preserved; output IDs in 0/1/2 | Passed |

Not verified: A100 CUDA AMP/128³ full-size training, actual historical weights, eight-grid full-volume neural inference at research resolution, or reported cohort metrics. Geometry tests covered eight-grid overlap; the CLI smoke test used a single grid for speed. The small synthetic validation Dice is not an estimate of real segmentation accuracy.

See [MANUSCRIPT_ALIGNMENT.md](MANUSCRIPT_ALIGNMENT.md) for scientific differences and recommended release checks.
