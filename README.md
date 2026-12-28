# MUS-OCT

**Multi-resolution U-Nets Semi-supervised for OCT data**

Companion implementation for *Automatic segmentation of gray matter and white matter in optical coherence tomography through semi-supervised learning*.

Xiangrui Zeng, Mackenzie Hyman, Christopher Clickner, Allison McKenzie, Etienne Chollet, Caroline Magnain, Juan Eugenio Iglesias, Bruce Fischl, and Hui Wang.

MUS-OCT segments gray matter (GM) and white matter (WM) in 3D ex vivo brain OCT scattering-coefficient volumes. During training, registered, depth-resolved PS-OCT retardance maps are used to generate partial annotations automatically. During inference, **only the scattering-coefficient volume is required**; retardance is not a model input.

<p align="center">
  <img src="docs/assets/workflow.png" alt="MUS-OCT workflow: retardance-derived partial annotations and semi-supervised scattering-based segmentation" width="850">
</p>

## Method

The model uses five cascaded 3D U-Net stages (downsampling factors 16, 8, 4, 2, and 1; 128³ patches by default). Coarse feature maps are cropped to the spatially corresponding child octant and passed to finer stages. Three independently initialized peer networks learn from the labeled regions, exchange pseudo-labels on unlabeled voxels, and use multi-resolution consistency and error-diversity regularization.

<p align="center">
  <img src="docs/assets/architecture.png" alt="Multi-resolution U-Net hierarchy and cross-pseudo supervision" width="850">
</p>

The figure illustrates the two-peer formulation; the implementation uses three peers with the original, heterogeneous U-Net configurations.

**Cross-system evaluation:** the manuscript trains on MGH depth-resolved PS-OCT and tests on an independent BU OCT cohort. BU has one en face retardance map per physical tissue section, rather than a depth-resolved retardance volume. Consequently, reversing the training/testing datasets would not reproduce the same automatic volumetric partial-label generation procedure.

The supplied bioRxiv draft reports the following results (mean ± standard deviation). These are manuscript results, **not** new measurements obtained with this cleaned implementation.

| Method | GM Dice | WM Dice | Pial distance (mm) | WM distance (mm) |
|:--|--:|--:|--:|--:|
| GMM | 0.701 ± 0.281 | 0.900 ± 0.104 | 1.503 ± 0.445 | 1.207 ± 0.458 |
| nnU-Net | 0.881 ± 0.047 | 0.914 ± 0.046 | 0.636 ± 0.171 | 0.574 ± 0.434 |
| MUS-OCT | **0.935 ± 0.018** | **0.933 ± 0.019** | **0.490 ± 0.173** | **0.481 ± 0.170** |

<p align="center">
  <img src="docs/assets/results.png" alt="Manuscript comparison of segmentation performance" width="760">
</p>

See [manuscript alignment and reproducibility notes](docs/MANUSCRIPT_ALIGNMENT.md) and [test results](docs/TEST_RESULTS.md) before comparing a new training run to the manuscript.

## Installation

Use Linux, Python 3.10 or 3.11 (3.12 also tested for the CPU smoke test), and a CUDA-capable GPU for full-size training. The manuscript used an NVIDIA A100. GPU memory requirements depend on the patch size, batch size and optimizer; use batch size 1 initially. CPU execution is supported for small tests only.

Clone your published repository, or extract this source archive and enter its root directory:

```bash
cd MUS-OCT
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip

# CUDA 12.1 wheel for PyTorch 2.2.2, subject to driver compatibility:
python -m pip install torch==2.2.2 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt

python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Choose the appropriate wheel for your hardware/driver using the [PyTorch previous versions guide](https://pytorch.org/get-started/previous-versions/). On CPU only, use `--index-url https://download.pytorch.org/whl/cpu` instead. The CUDA wheel bundles its own CUDA runtime; a compatible NVIDIA driver is still required.

## Data and label convention

Input maps must be **already reconstructed, physically registered 3D** volumes in NIfTI (`.nii`, `.nii.gz`) or FreeSurfer MGH/MGZ format, with correct physical affines. OCT acquisition, tile stitching, scattering coefficient reconstruction, and PS-OCT retardance reconstruction are upstream steps and are not included.

| Value | Meaning |
|---:|---|
| 0 | Background |
| 1 | Gray matter (GM) |
| 2 | White matter (WM) |
| 255 | Unlabeled / uncertain voxel (training labels only) |

Make a private CSV manifest based on [examples/cases.example.csv](examples/cases.example.csv). Use one row per 3D volume; use the same subject ID for any volumes from the same donor. Paths can be absolute or relative to the CSV. Training and validation must be disjoint by donor and both come from training-site data, not the external evaluation cohort.

```csv
id,subject,split,scattering,retardance,labels
case_001,donor_001,train,scat_001.nii.gz,ret_001.nii.gz,
case_002,donor_002,train,scat_002.nii.gz,,partial_002.nii.gz
case_003,donor_003,val,scat_003.nii.gz,ret_003.nii.gz,
```

Supply **exactly one** of `retardance` or `labels` for each case. The supplied label option permits using your previously generated, quality-controlled partial annotations rather than regenerating them. Do not use manual labels from the BU test cohort for training or validation.

## 1. Prepare data

```bash
python data_prepare.py \
  --manifest /path/to/private/cases.csv \
  --output-dir /path/to/prepared \
  --patch-size 128 \
  --erosion 3 \
  --save-partial-labels
```

The script:

1. Reorients volumes to canonical RAS and verifies alignment.
2. Generates partial labels, if requested, by fitting a full-covariance three-component GMM to retardance plus normalized Cartesian coordinates; orders clusters by their intensity (default ascending BG, GM, WM).
3. Erodes each cluster and retains its largest connected component. Other voxels remain unlabeled (`255`).
4. Normalizes scattering coefficients and generates five nested resolutions, using virtual padding rather than a dense 2048³ padded volume.
5. Saves one HDF5 file per case with the image/label patches, octant offsets, hierarchy indices, and known-voxel fractions.

`--save-partial-labels` exports intermediate NIfTI masks under the output directory. Visually inspect generated masks for correct class identity, erosion amount, and anatomical coverage before training. Adjust `--erosion` (in input voxels) or `--retardance-order` if a particular acquisition requires it; to apply different settings by case, save and quality-control each case separately or supply existing labels in the manifest.

Additional preprocessing options:

- `--crop-z 20`: remove 20 voxels at both ends of the canonical axial axis (the legacy preprocessing often did this). Default: no implicit cropping.
- `--allow-resample`: resample **already registered** volumes if their voxel grids differ. This does not perform image registration. Never use this option to create artificial depth-resolved retardance from en face data.
- `--unknown-label 3`: convert a legacy unknown label value of 3 to 255.
- `--fit-voxels 300000`: number of voxels sampled for GMM fitting.
- `--overwrite`: replace previously prepared HDF5 cases.

The HDF5 files can be large. Allocate local scratch storage and keep them out of Git.

## 2. Train

```bash
python train.py \
  --train-dir /path/to/prepared/train \
  --val-dir /path/to/prepared/val \
  --output-dir /path/to/runs/musoct \
  --epochs 200 \
  --patience 20 \
  --lr 0.0002 \
  --batch-size 1 \
  --sample-fraction 0.2 \
  --device cuda:0
```

The three peers are trained jointly with AdamW, mixed precision, and online Cornucopia augmentation (elastic deformation, Gaussian noise, intensity scaling). Unknown voxels do not contribute to the supervised Dice loss. Cross-pseudo supervision uses them with the epoch-dependent weight described in the manuscript:

```text
L = L_supervised + alpha * (L_CPS + 0.1 * L_consistency + 0.1 * L_error_diversity)
alpha = exp(-5 * (1 - epoch / total_epochs))
```

Validation uses the ensemble prediction at the finest scale and measures GM/WM Dice on known validation voxels. Early stopping uses the mean foreground Dice.

Outputs:
- `best.pth`: inference-only weights from the best validation epoch.
- `latest.pth`: complete checkpoint for continuing training.
- `metrics.csv`: epoch-level losses and validation Dice.
- `config.json`: run settings (without private input paths).

Resume with the same total epoch count and split:
```bash
python train.py \
  --train-dir /path/to/prepared/train --val-dir /path/to/prepared/val \
  --output-dir /path/to/runs/musoct --epochs 200 \
  --resume /path/to/runs/musoct/latest.pth --device cuda:0
```

Original checkpoints with `dns0`, `dns1`, and `dns2` state dictionaries can be loaded as initialization using `--init-weights`. The public implementation uses a new optimizer and training objective; old optimizer state is intentionally not resumed. Original preprocessed HDF5 files use a different schema and must be regenerated using the new preparation script.

If GPU memory is limited, try `--gradient-checkpointing`. If a DataLoader shared-memory error occurs, try `--workers 0`. For numerical debugging, use `--no-amp` and/or `--no-augment`. A smaller patch size is intended for smoke tests, not comparable to manuscript experiments.

## 3. Predict a segmentation

```bash
python prediction.py \
  --input /path/to/scattering.nii.gz \
  --checkpoint /path/to/runs/musoct/best.pth \
  --output /path/to/predictions/segmentation.nii.gz \
  --device cuda:0 \
  --work-dir /path/to/scratch
```

No retardance or labels are required. The script averages the three peers' softmax maps and combines overlapping windows with Gaussian weights before assigning labels 0/1/2. Default output is on the original input grid (shape and affine); use `--output-grid model` for the resampled/model grid.

For anisotropic section data, use the affine and training voxel spacing to select an appropriate model grid. For example, if the canonical input spacing is 0.012 × 0.012 × 0.15 mm and you explicitly want to preserve the in-plane resolution while sampling axially at 0.02 mm:

```bash
python prediction.py \
  --input /path/to/anisotropic_scattering.nii.gz \
  --checkpoint /path/to/runs/musoct/best.pth \
  --output /path/to/predictions/segmentation.nii.gz \
  --target-spacing 0.012 0.012 0.02 \
  --device cuda:0 --work-dir /path/to/scratch
```

Choose spacing based on the actual acquisition and training images, not merely this example. Interpolation cannot recover unmeasured optical depth information. Overlap uses eight grids shifted by half a patch. Inference accumulation uses approximately 12 bytes per model-grid voxel on scratch disk, in addition to image/label RAM.

## Optional scattering-only GMM baseline

```bash
python baseline.py --input /path/to/scattering.nii.gz \
  --output /path/to/predictions/gmm.nii.gz --sigma 0.5
```

This baseline uses the manuscript's intensity/coordinate clustering, largest connected components, and nearest-region filling. Unlike the retardance partial labels, it produces complete labels. `--class-order` adjusts the ascending intensity mapping if necessary. nnU-Net is a separate third-party baseline; its experiment configuration is not included here.

## Quick synthetic smoke test

The following generates fictional 32³ volumes, prepares the data, runs one training epoch, and predicts a segmentation. It does **not** reproduce research results.

```bash
python examples/make_demo_data.py --output-dir demo_data
python data_prepare.py --manifest demo_data/cases.csv --output-dir demo_data/prepared --patch-size 32
python train.py --train-dir demo_data/prepared/train --val-dir demo_data/prepared/val \
  --output-dir demo_data/run --epochs 1 --sample-fraction 0.1 --workers 0 --device cpu --no-amp
python prediction.py --input demo_data/demo_1_scattering.nii.gz \
  --checkpoint demo_data/run/best.pth --output demo_data/prediction.nii.gz \
  --device cpu --no-amp --no-overlap

python -m pip install -r requirements-dev.txt
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m pytest -q
```

## Repository layout

```text
MUS-OCT/
├── data_prepare.py        # Partially labeled multiresolution preprocessing
├── train.py               # Three-peer semi-supervised training
├── prediction.py          # Scattering-only inference
├── baseline.py            # Optional GMM baseline
├── musoct/
│   ├── networks.py        # Original cascaded U-Net architectures
│   ├── model.py           # Peer ensemble and checkpoint utilities
│   ├── losses.py          # Manuscript training objective
│   ├── augment.py         # Online Cornucopia augmentation
│   ├── dataset.py         # Lazy HDF5 dataset and sampling
│   ├── pyramid.py         # Aligned multiresolution patch geometry
│   ├── gmm.py             # Partial labels and GMM baseline
│   └── volume.py          # Image I/O and normalization
├── examples/              # Manifest template and synthetic data generator
├── tests/                 # Core unit/geometry tests
├── docs/                  # Manuscript alignment, publishing instructions, figures
├── requirements.txt
├── requirements-dev.txt
├── CITATION.cff
└── README.md
```

## Data, model weights, and citation

No raw or volumetric human tissue imaging data, manual-annotation files, real subject split files, or pretrained weights are included in this repository. The illustrative manuscript figures contain example sections. Availability of the research data and model weights depends on the relevant institutional approvals and data-use conditions.

If you use this work, please cite:

> Zeng X, Hyman M, Clickner C, McKenzie A, Chollet E, Magnain C, Iglesias JE, Fischl B, Wang H. *Automatic segmentation of gray matter and white matter in optical coherence tomography through semi-supervised learning.* Manuscript in preparation.

See [CITATION.cff](CITATION.cff). Update the citation with the preprint DOI once posted.

## License and use

This is a research implementation, not validated for clinical diagnosis. The release license must be confirmed by the rights holders before public distribution. See [GitHub setup and release checklist](docs/GITHUB_SETUP.md).
