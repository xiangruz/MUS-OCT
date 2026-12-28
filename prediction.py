#!/usr/bin/env python3
"""Scattering-only volumetric segmentation with Gaussian-weighted sliding windows."""
import argparse
from itertools import product
from pathlib import Path
import tempfile
import numpy as np
from musoct.volume import load_image, canonical, read_float, normalize, save_labels, FACTORS
from musoct.pyramid import (centered_origin, patch_starts, hierarchy, intersection,
                            read_patch, gaussian_weights, check_patch_size)

def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,required=True,help="3D scattering coefficient NIfTI/MGH")
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--device",default="cuda")
    p.add_argument("--amp",action=argparse.BooleanOptionalAction,default=True)
    p.add_argument("--patch-size",type=int,default=None,help="Defaults to checkpoint size or 128 for legacy weights")
    p.add_argument("--target-spacing",type=float,nargs=3,metavar=("X","Y","Z"),
                   help="Optional target spacing in mm on canonical RAS axes; inspect input affine first")
    p.add_argument("--output-grid",choices=("native","model"),default="native")
    p.add_argument("--work-dir",type=Path,default=None,help="Scratch directory for disk-backed accumulators")
    p.add_argument("--overlap",action=argparse.BooleanOptionalAction,default=True,
                   help="Eight half-patch shifted grids (default); disable only for debugging")
    return p

class CachedPredictor:
    """Cache the most recent ancestor at each level/peer, preserving the original
    network computation exactly and avoiding repeated coarse convolutions.
    """
    def __init__(self,model,image,patch,device,amp):
        self.model=model; self.image=image; self.patch=patch
        self.device=device; self.amp=amp
        self.cache=[{} for _ in model.peers]
        self.inputs={}
    def __call__(self,start,origin):
        import torch
        starts,coords=hierarchy(start,origin,self.patch)
        images=[]
        for lev,(s,f) in enumerate(zip(starts,FACTORS)):
            prev=self.inputs.get(lev)
            if prev is None or prev[0]!=s:
                v=torch.from_numpy(read_patch(self.image,s,self.patch,f)[None,None]).to(self.device)
                self.inputs[lev]=(s,v)
            images.append(self.inputs[lev][1])
        ensemble=None
        with torch.cuda.amp.autocast(enabled=self.amp):
            for peer,cache in zip(self.model.peers,self.cache):
                parent=None
                for lev,(s,im) in enumerate(zip(starts,images)):
                    item=cache.get(lev)
                    if lev<4 and item is not None and item[0]==s:
                        dec=item[1]
                    elif lev==0:
                        dec=peer.unet0(im)
                    else:
                        a,b,c=coords[lev-1]
                        h=self.patch//2
                        feature=parent[:,:,a:a+h,b:b+h,c:c+h]
                        up=getattr(peer,f"upsample{lev}",None)
                        if up is not None:
                            feature=up(feature)
                        dec=getattr(peer,f"unet{lev}")(im,feature)
                    if lev<4:
                        cache[lev]=(s,dec)
                    parent=dec
                p=torch.softmax(peer.conv4(parent).float(),dim=1)[0]
                ensemble=p if ensemble is None else ensemble+p
        return (ensemble/3).cpu().numpy()

def segment_volume(model,image,patch,device,amp,work_dir=None,overlap=True):
    import torch
    from tqdm import tqdm
    if work_dir is not None:
        work_dir.mkdir(parents=True,exist_ok=True)
    base=centered_origin(image.shape,patch)
    shifts=list(product((0,patch//2),repeat=3)) if overlap else [(0,0,0)]
    w=gaussian_weights(patch)
    # 12 bytes per native voxel on disk, avoiding three full-volume RAM copies.
    with tempfile.TemporaryDirectory(prefix="musoct-",dir=work_dir) as tmp:
        accum=np.memmap(Path(tmp)/"probabilities.bin",mode="w+",shape=(3,*image.shape),dtype="f4")
        accum[:]=0
        with torch.inference_mode():
            for i,shift in enumerate(shifts,1):
                origin=base-np.asarray(shift)
                predictor=CachedPredictor(model,image,patch,device,amp)
                starts=list(patch_starts(image.shape,patch,origin))
                for start in tqdm(starts,desc=f"Sliding grid {i}/{len(shifts)}",leave=False):
                    dest,src=intersection(start,patch,image.shape)
                    prob=predictor(start,origin)
                    accum[(slice(None),*dest)]+=prob[(slice(None),*src)]*w[src]
                del predictor
        # For argmax, division by the summed positive Gaussian weight does not
        # change the class. Avoid allocating another full-volume weight array.
        result=np.empty(image.shape,dtype=np.uint8)
        for i in range(image.shape[0]):
            result[i]=np.argmax(accum[:,i],axis=0)
        accum.flush()
        del accum
    return result

def main():
    a=parser().parse_args()
    import torch
    import nibabel as nib
    from nibabel.processing import resample_to_output,resample_from_to
    from musoct.model import MUSOCT,read_checkpoint
    if a.input.resolve()==a.output.resolve():
        raise ValueError("Output must not overwrite the input scattering volume")
    device=torch.device(a.device)
    if device.type=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; use --device cpu only for debugging")
    ck=read_checkpoint(a.checkpoint)
    patch=a.patch_size or int(ck.get("patch_size",128))
    check_patch_size(patch)
    if "patch_size" in ck and patch!=ck["patch_size"]:
        raise ValueError("Patch size differs from checkpoint training size")
    model=MUSOCT()
    model.load_peer_weights(ck)
    del ck
    model.to(device).eval()
    native=load_image(a.input); reference=canonical(native)
    if a.target_spacing:
        if min(a.target_spacing)<=0:
            raise ValueError("Target spacing must be positive")
        # Use the affine to resample physically, rather than hardcoded axial zoom.
        reference=resample_to_output(reference,voxel_sizes=a.target_spacing,order=1)
    x=normalize(read_float(reference))
    result=segment_volume(model,x,patch,device,a.amp and device.type=="cuda",a.work_dir,a.overlap)
    if a.output_grid=="native":
        seg=nib.Nifti1Image(result,reference.affine)
        if seg.shape!=native.shape or not np.allclose(seg.affine,native.affine):
            seg=resample_from_to(seg,(native.shape,native.affine),order=0,cval=0)
        result=np.asarray(seg.dataobj,dtype=np.uint8)
        reference=native
    save_labels(result,reference,a.output)
    print(f"Saved segmentation: {a.output} ({result.shape})")
if __name__=="__main__":
    main()
