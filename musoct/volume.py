"""Shared I/O, intensity normalization, and native-grid handling."""
from pathlib import Path
import numpy as np

LABELS = (0, 1, 2, 255)  # background, gray matter, white matter, unknown
FACTORS = (16, 8, 4, 2, 1)

def load_image(path):
    import nibabel as nib
    image = nib.load(str(path))
    if len(image.shape) != 3:
        raise ValueError(f"Expected a 3D NIfTI/MGH volume: {path}, {image.shape}")
    if not np.isfinite(image.affine).all() or abs(np.linalg.det(image.affine[:3,:3])) < 1e-10:
        raise ValueError(f"Invalid image affine: {path}")
    return image

def read_float(image):
    data = image.get_fdata(dtype=np.float32)
    if not np.isfinite(data).all():
        raise ValueError("Volume contains NaN or infinity. Correct invalid voxels before processing.")
    return data

def canonical(image):
    import nibabel as nib
    return nib.as_closest_canonical(image)

def same_grid(reference, other):
    return reference.shape == other.shape and np.allclose(reference.affine, other.affine, atol=1e-4, rtol=0)

def aligned(reference, other, order):
    """Resample a physically registered image onto the scattering grid."""
    from nibabel.processing import resample_from_to
    if same_grid(reference, other):
        return other
    # Alignment is NOT registration: caller must ensure physical correspondence.
    if order == 0:
        return resample_from_to(other, (reference.shape, reference.affine), order=0,
                                mode="constant", cval=255)
    return resample_from_to(other, (reference.shape, reference.affine), order=order,
                            mode="constant", cval=0)

def save_labels(labels, reference, path):
    import nibabel as nib
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    labels = np.asarray(labels, dtype=np.uint8)
    if str(path).lower().endswith((".mgz", ".mgh")):
        img = nib.MGHImage(labels, reference.affine)
    elif str(path).lower().endswith((".nii", ".nii.gz")):
        img = nib.Nifti1Image(labels, reference.affine)
        img.set_data_dtype(np.uint8)
    else:
        raise ValueError(f"Use .nii, .nii.gz, .mgh or .mgz: {path}")
    nib.save(img, str(path))

def normalize(data):
    """Robust legacy-style clipping and background-referenced scaling.

    Estimate percentiles and MAD from a deterministic subsample; exclude
    nearly constant planes (scanner padding) from the scale estimate.
    Preserve informative planes rather than implicitly cropping the brain.
    """
    x = np.asarray(data, dtype=np.float32).copy()
    if not np.isfinite(x).all():
        raise ValueError("Non-finite intensities")
    flat = x.ravel()
    sample = flat[::max(1, (flat.size + 999_999)//1_000_000)]
    median = np.median(sample)
    mad = np.median(np.abs(sample - median))
    lo, hi = np.percentile(sample, (0.1, 99.9))
    lo, hi = min(lo, median-10*mad), max(hi, median+10*mad)
    np.clip(x, lo, hi, out=x)
    std = float(x.std(dtype=np.float64))
    if std < 1e-8:
        raise ValueError("Constant scattering volume; check input")
    x -= float(x.mean(dtype=np.float64))
    x /= std
    valid = []
    for axis in range(3):
        reduce_axes = tuple(i for i in range(3) if i != axis)
        valid.append(np.ptp(x, axis=reduce_axes) >= 0.1)
    # Use a representative corner for the background reference, as in the
    # original preprocessing; avoid empty/all-constant plane selections.
    indices = [np.flatnonzero(a) for a in valid]
    if any(not len(a) for a in indices):
        return x - float(x.min())
    first, last = [int(a[0]) for a in indices], [int(a[-1]+1) for a in indices]
    from itertools import product
    corners=[]
    for choice in product((0,1), repeat=3):
        sl=tuple(slice(first[i], min(first[i]+10, last[i])) if c==0
                 else slice(max(last[i]-10, first[i]),last[i]) for i,c in enumerate(choice))
        corners.append(float(x[sl].min()))
    bg = min(corners)
    # Calculate scale on nonconstant planes only using the valid bounding box.
    roi=x[tuple(slice(a,b) for a,b in zip(first,last))]
    scale=max(float(roi.std(dtype=np.float64)), 1e-8)
    x -= bg
    x /= scale
    for i, mask in enumerate(valid):
        sl=[slice(None)]*3
        sl[i]=~mask
        x[tuple(sl)] = 0
    return x

def validate_labels(labels):
    values = np.unique(labels)
    if not np.isin(values, LABELS).all():
        raise ValueError(f"Unexpected labels: {values}; expected 0=BG,1=GM,2=WM,255=unknown")
    return labels.astype(np.uint8)
