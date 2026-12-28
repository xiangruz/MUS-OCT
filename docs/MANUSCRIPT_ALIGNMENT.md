# Alignment with the supplied bioRxiv manuscript

The reference for the public implementation is the author's supplied `biorxiv.tex`, particularly Methods, Implementation details, Baseline methods and Evaluation. The source archive was an experimental working directory containing duplicated scripts, inactive training branches, and institution-specific paths. The following table separates original behavior, the cleaned implementation, and decisions that still require author verification.

**Important:** The revised training code matches the written objective more closely, but it is not a verified reproduction of the exact run that generated the manuscript tables. Archive the exact old code/checkpoint/environment if available; rerun the new pipeline on the original permitted data and reconcile discrepancies before asserting reproduction.

| Item | Working code | Public implementation |
|---|---|---|
| Inputs | Case-specific hardcoded paths, various label sources/masks, inconsistent preprocessing blocks | Explicit donor-level CSV manifest; scattering + depth-resolved retardance **or** supplied partial labels; physical grid checks |
| Partial labels | Repetitive data-specific scripts and externally prepared masks; a separate experimental GMM script used a two-component fit in places | Full-covariance 3-component GMM with retardance + normalized Cartesian coordinates; all classes eroded, largest connected components, unknown retained; separate saved labels for QC |
| Class mapping | 0 background, 1 GM, 2 WM; intermediate unknown 3, converted to 255 | Identical output labels, 255 unknown; defaults to ascending retardance BG/GM/WM |
| Scattering normalization | Robust clipping, removal of constant planes, bounding/corner-based reference; repeated code, hardcoded trims | One shared, guarded normalization for train and inference; deterministic subsampling for robust statistics; retained informative planes; optional explicit axial crop, not case-specific trimming |
| Pyramid | Five 128³ levels, root 2048³, mean reductions, coarse subsampling; dense padded arrays; some train/predict reductions differed | Same 5-stage hierarchy, same default patch size, original train coarse reduction (stride 4/2 before block mean) used for both; virtual padding; label majority with unknown winning ties, no intensity-zero-to-background relabeling |
| Networks | Three peers: widths 4/8/12; first two use learned upsampling, third crops into second encoder level; attention at different stages | Same peers and state-dictionary keys, independent seed initialization; equivalent scaled-dot-product attention instead of materialized attention matrices; dynamic crop sizes; fixed instance-normalization metadata |
| Optimizer | NAdam at default 1e-4, weight decay 1e-6 | AdamW, default 2e-4, weight decay 1e-6 (legacy value, manuscript does not specify weight decay) |
| Training length | 501 epochs, forced start at epoch 401/checkpoint | 200 epochs maximum, fresh start or explicit resume, best validation checkpoint, early stopping |
| Precision | Mixed-precision imports but active path lacked AMP | CUDA autocast and gradient scaling by default |
| Supervised loss | Active branch included border loss and sample-level gates | Manuscript squared-denominator soft Dice, known voxels only; border loss removed |
| CPS | Active branch selected the most agreeing pair, included some supervised targets | All six ordered peer pairs, detach hard teacher labels, restrict CPS to unknown voxels |
| Multi-resolution consistency | Not active in the inspected training branch | All ordered pairs at adjacent scales: crop coarse parent map to matching octant, compare to downsampled fine hard labels, weight 0.1 |
| Error diversity | Available conditionally / inactive in inspected path | Negative soft Dice on jointly misclassified known voxels for each unordered pair; weight 0.1 |
| Loss schedule | Exponential sampling/loss variants in experimental code | Exact exponential alpha schedule `exp(-5*(1-epoch/epochs))` and total objective from manuscript |
| Augmentation | Cornucopia elastic and fields plus MONAI noise/blur/sharpen; approximate inverse warping for some peers | Cornucopia shared elastic field propagated to child levels; independent peer noise and global scaling; shared spatial frame avoids approximate inverse-warp mismatch; no unrelated blur/sharpen |
| Training sample selection | Randomly reassigned patch index, hardcoded case list, preloaded selected data | Lazy HDF5, epoch-weighted known/unknown sampling, defaults to 20% per epoch, correct matching labels and offsets |
| Validation | No active held-out evaluation in training script | Required donor-disjoint validation, ensemble finest-scale GM/WM Dice on known labels, early stopping |
| Prediction | Duplicated script, hardcoded volumes and axial zoom, GPU assumptions, old path handling | Input/output/checkpoint paths; optional physical voxel-spacing resampling, model/native grid output; eight half-patch shifts, Gaussian weighting, three-peer probability mean, argmax |
| GMM baseline | Smoothed and clipped values, explicit spatial weight, foreground-only fit option, GM/WM hierarchy reversed relative to latest description, tissue erosion, LCC, fill | Full-covariance fit without feature weight or foreground exclusion; 3D Gaussian smoothing, largest components and nearest filling; default increasing BG/GM/WM in line with draft's stated higher WM scattering. Override `--class-order 0 2 1` for legacy intensity convention when appropriate. |
| External validation | Hardcoded annotation/test filenames and analysis-specific evaluation scripts | Independent test data never read by training; paper's evaluation and historical generated metrics are not included as runnable reproduction scripts |

## Explicit implementation choices to verify

- The manuscript uses the two-peer formulation for illustration and three networks for actual training. The original architecture widths and attention configurations differ; the figure caption describes identical networks in the illustration. If necessary, clarify that the architecture figure is conceptual and the actual implementation used three architectural variants.
- All levels are averaged equally in each loss term. The manuscript does not specify scale-level weights. Coarse pseudo-labels are generated with 2³ majority pooling of fine hard labels; ties use the lowest class ID.
- Early-stopping patience defaults to 20 (not specified in the draft). Validation is performed on a separate set of training-site donors; document the actual historic split and patience if available. The script does not select validation donors automatically.
- The original per-volume GMM label fit used dataset-specific masks and label files, and the manuscript describes an automated method plus QC. Verify the retardance GMM cluster mapping and erosion parameters for each acquisition; the new default erosion of 3 is a configurable starting point, not a claim that all original cases used 3.
- Feature normalization is for conditioning, not explicit spatial weighting. Ideal full-covariance GMM is invariant to invertible affine feature scaling (up to the optimization and model transformation); fixed numerical covariance regularization, initialization, and finite sampled data can affect the fit. Thus explicit coordinate weights are not needed, but numerical results need not be identical under every scaling.
- The original code used case-dependent trimming and different intensity handling. The cleaned normalization and inference resampling are not guaranteed to exactly reproduce the old checkpoint's inputs.
- The augmentation defaults are elastic displacement up to 0.001 of the root field of view, peak fine-scale noise sigma 0.1 in normalized intensity units (reduced at coarser scales), and global scaling in [0.8, 1.2]. These are implementation choices; the draft does not specify the exact augmentation amplitudes.
- Gaussian weights use sigma = 0.25 × patch edge. Original code had a similar Gaussian weighting scheme. Argmax of weighted sums equals argmax after positive weight normalization.
- Training and prediction support original peer checkpoint key names; strict loading catches architecture mismatch. New training checkpoints are not backward-compatible with the old NAdam resume procedure. The public script cannot resume raw legacy training exactly.
- The independent BU evaluation was not reversed because it lacks a depth-resolved retardance map per OCT slab. Interpolating a per-section 2D retardance map is not equivalent to supplying volumetric PS-OCT supervision.
- Review **evaluation** before release: the source `validation_Hausdorff .py` masked voxels where either prediction or truth was background in its Dice calculation and computed a directed mean nearest-neighbor boundary distance. Those are not automatically equivalent to standard unmasked class-wise Dice and symmetric average surface distance. Do not silently substitute metrics or claim exact reproduction of the table until the historical evaluation conventions, spacing, subject inclusion/exclusion and masks are confirmed.
- The supplied archive did not include a complete nnU-Net training configuration or pretrained weights. No claim is made that its reported results can be regenerated with this repository alone.
- The repository includes draft manuscript figures and numerical results by permission of the uploading author for preparation; review public distribution rights with co-authors before publishing.

## Recommended pre-release verification

1. Run the synthetic test in the README and the unit tests.
2. Recreate the original donor-level train/validation split from authorized records; preserve the external BU cohort as test-only.
3. Check automatic partial labels visually and record class mappings and erosion settings.
4. Train the manuscript-aligned version with the actual 128³ patches on the original GPU setup. Save config, dependencies, seed, checkpoint and metrics.
5. Compare predictions, then recompute results using the verified historical evaluation procedure or explicitly revise the manuscript metrics if the evaluation protocol changes.
6. Only then tag a reproducibility release and add an approved model weight link if appropriate.
