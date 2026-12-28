"""Five-level aligned patch hierarchy, without materializing a 2048^3 cube."""
from itertools import product
import numpy as np
from .volume import FACTORS

# Preserve the original np.meshgrid(x,y,z) (xy indexing) octant ordering.
OCTANTS = np.stack(np.meshgrid([0,1],[0,1],[0,1]),axis=-1).reshape(-1,3)

def check_patch_size(size):
    if size < 32 or size % 16:
        raise ValueError("Patch size must be >=32 and divisible by 16 (paper: 128)")

def centered_origin(shape, patch):
    root = 16*patch
    return -((np.ceil(np.asarray(shape)/root).astype(int)*root - np.asarray(shape))//2)

def patch_starts(shape, patch, origin):
    """All patch locations intersecting the image on one shifted grid."""
    axes=[range(int(o)+((-int(o))//patch)*patch, int(n), patch) for n,o in zip(shape,origin)]
    yield from product(*axes)

def hierarchy(start, origin, patch):
    """Return native-grid starts and parent crop offsets for one fine patch."""
    start, origin = np.asarray(start), np.asarray(origin)
    starts = [tuple((origin + ((start-origin)//(patch*f))*(patch*f)).tolist()) for f in FACTORS]
    coords = np.array([(np.asarray(starts[i+1])-starts[i])//FACTORS[i] for i in range(4)], dtype=np.int64)
    if not np.isin(coords, (0,patch//2)).all():
        raise ValueError("Fine patch is not on the hierarchy grid")
    return starts, coords

def intersection(start, patch, shape):
    dest, src=[],[]
    for s,n in zip(start,shape):
        a,b=max(0,s), min(n,s+patch)
        if b <= a:
            return None
        dest.append(slice(a,b)); src.append(slice(a-s,b-s))
    return tuple(dest),tuple(src)

def read_patch(volume, start, patch, factor, *, labels=False):
    """Aligned block means / majority labels; coarse strides retain original recipe.

    For factors 16 and 8 retain legacy stride 4 / 2 followed by 4^3 averaging.
    The virtual padded intensity is zero and label padding is unknown (255).
    """
    stride=max(1, factor//4)
    width=patch*factor//stride
    group=factor//stride
    pad=255 if labels else 0
    # Process one coarse output slice at a time: peak workspace scales with
    # patch^2, not with the full root volume.
    out=np.empty((patch,patch,patch), dtype=np.uint8 if labels else np.float32)
    ranges=[]
    for s,n in zip(start,volume.shape):
        # positions in the strided virtual block that lie inside the image
        a=max(0, (-s+stride-1)//stride)
        b=min(width, (n-s+stride-1)//stride)
        ranges.append((a,max(a,b)))
    (a0,b0),(a1,b1),(a2,b2)=ranges
    if min(b0-a0,b1-a1,b2-a2)<=0:
        out.fill(pad); return out
    for i in range(patch):
        a,b=max(a0,i*group),min(b0,(i+1)*group)
        block=np.full((group,width,width),pad,dtype=out.dtype)
        if b>a:
            sl=(slice(start[0]+a*stride,start[0]+b*stride,stride),
                slice(start[1]+a1*stride,start[1]+b1*stride,stride),
                slice(start[2]+a2*stride,start[2]+b2*stride,stride))
            block[a-i*group:b-i*group,a1:b1,a2:b2]=volume[sl]
        block=block.reshape(group,patch,group,patch,group)
        if labels:
            # Unknown wins ties, thereby not introducing ambiguous labels.
            counts=np.stack([(block==k).sum(axis=(0,2,4)) for k in (255,0,1,2)])
            out[i]=np.array([255,0,1,2],np.uint8)[counts.argmax(axis=0)]
        else:
            out[i]=block.mean(axis=(0,2,4),dtype=np.float32)
    return out

def node_ids(start, origin, patch, shape):
    """Integer node identifiers with child id = parent id * 8 + octant."""
    starts, coords = hierarchy(start,origin,patch)
    root_counts=np.ceil((np.asarray(shape)-np.asarray(origin))/(patch*16)).astype(int)
    root_index=(np.asarray(starts[0])-origin)//(patch*16)
    root=int(np.ravel_multi_index(tuple(root_index),tuple(root_counts)))
    ids=[root]
    for c in coords:
        octant=np.flatnonzero((OCTANTS==c//(patch//2)).all(axis=1))[0]
        ids.append(ids[-1]*8+int(octant))
    return starts,ids

def gaussian_weights(patch, sigma_fraction=0.25):
    t=(np.arange(patch,dtype=np.float32)-(patch-1)/2)/(patch*sigma_fraction)
    a=np.exp(-0.5*t*t)
    w=a[:,None,None]*a[None,:,None]*a[None,None,:]
    return w/w.max()
