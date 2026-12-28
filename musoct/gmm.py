"""Full-covariance GMM in intensity + normalized XYZ feature space."""
import numpy as np
from scipy import ndimage as ndi
from sklearn.mixture import GaussianMixture

def largest_component(mask, connectivity=1):
    components, count=ndi.label(mask, structure=ndi.generate_binary_structure(3,connectivity))
    if not count:
        return np.zeros_like(mask,dtype=bool)
    sizes=np.bincount(components.ravel())
    sizes[0]=0
    return components==sizes.argmax()

def fit_classes(volume, class_order, *, sigma=0., fit_voxels=300_000,
                chunk=250_000, seed=0):
    """Sorted intensity clusters -> class IDs; no explicit spatial weighting."""
    if volume.ndim!=3 or min(volume.shape)<2 or not np.isfinite(volume).all():
        raise ValueError("A finite depth-resolved 3D volume is required")
    if sorted(class_order)!=[0,1,2] or sigma<0 or fit_voxels<3 or chunk<1:
        raise ValueError("Invalid GMM configuration")
    v=volume.astype(np.float32,copy=False)
    if sigma:
        v=ndi.gaussian_filter(v,sigma=sigma)
    flat=v.ravel()
    rng=np.random.default_rng(seed)
    ids=rng.choice(flat.size,size=min(fit_voxels,flat.size),replace=False)
    lo,hi=np.percentile(flat[ids],(0.1,99.9))
    if hi<=lo:
        raise ValueError("Insufficient intensity variation for 3-component GMM")
    # Affine scale for conditioning, not a learned or manually tuned weight.
    def features(indices):
        xyz=np.stack(np.unravel_index(indices,v.shape),axis=1)
        f=np.empty((len(indices),4),dtype=np.float64)
        f[:,0]=(flat[indices]-lo)/(hi-lo)
        f[:,1:]=xyz/np.maximum(np.asarray(v.shape)-1,1)
        return f
    gmm=GaussianMixture(n_components=3,covariance_type="full",max_iter=200,
                        reg_covar=1e-6,random_state=seed,n_init=1)
    gmm.fit(features(ids))
    if not gmm.converged_:
        raise RuntimeError("GMM did not converge; inspect the volume or increase fit sample")
    raw=np.empty(flat.size,np.uint8)
    counts=np.zeros(3,np.int64)
    sums=np.zeros(3,np.float64)
    for start in range(0,flat.size,chunk):
        end=min(start+chunk,flat.size)
        comp=gmm.predict(features(np.arange(start,end)))
        raw[start:end]=comp
        counts+=np.bincount(comp,minlength=3)
        sums+=np.bincount(comp,weights=flat[start:end],minlength=3)
    if np.any(counts==0):
        raise RuntimeError("GMM produced an empty component; inspect the input")
    mapping=np.empty(3,np.uint8)
    mapping[np.argsort(sums/counts)]=class_order
    return mapping[raw].reshape(v.shape)

def cleanup(labels, *, erosion=0, connectivity=1, fill=False, spacing=None):
    """Erode clusters, keep largest components, optionally fill unlabeled voxels."""
    if erosion<0 or connectivity not in (1,2,3):
        raise ValueError("Invalid erosion / connectivity")
    structure=ndi.generate_binary_structure(3,connectivity)
    clean=np.full(labels.shape,255,np.uint8)
    for k in range(3):
        mask=labels==k
        if erosion:
            mask=ndi.binary_erosion(mask,structure=structure,iterations=erosion)
        mask=largest_component(mask,connectivity)
        if not np.any(mask):
            raise ValueError(f"Class {k} disappeared after cleanup; review GMM or reduce erosion")
        clean[mask]=k
    if fill:
        unknown=clean==255
        # Physical distance if anisotropic voxel sizes are provided.
        nearest=ndi.distance_transform_edt(unknown,sampling=spacing,
                                           return_distances=False,return_indices=True)
        clean[unknown]=clean[tuple(nearest[:,unknown])]
    return clean

def partial_labels(retardance, *, erosion=3, class_order=(0,1,2), **kwargs):
    """Retardance: expected ascending intensity BG, GM, WM. Retain unknowns."""
    return cleanup(fit_classes(retardance,class_order,**kwargs),erosion=erosion)
