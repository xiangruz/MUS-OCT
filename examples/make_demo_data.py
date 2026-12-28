#!/usr/bin/env python3
"""Create tiny fictional volumes for a pipeline smoke test, not scientific validation."""
import argparse
import csv
from pathlib import Path
import numpy as np
import nibabel as nib

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--size",type=int,default=32)
    a=p.parse_args()
    a.output_dir.mkdir(parents=True,exist_ok=True)
    n=a.size
    if n<24:
        raise ValueError("Demo size must be at least 24")
    aff=np.diag([.02,.02,.02,1.])
    coords=np.indices((n,n,n),dtype=np.float32)
    rows=[]
    for i,split in enumerate(("train","val")):
        rng=np.random.default_rng(i)
        r=np.sqrt(np.sum((coords-(n-1)/2)**2,axis=0))
        seg=np.zeros((n,n,n),np.uint8)
        seg[r<n*.4]=1
        seg[r<n*.21]=2
        partial=seg.copy()
        partial[np.abs(r-n*.4)<1.5]=255
        partial[np.abs(r-n*.21)<1.5]=255
        x=np.array([0.,1.5,.9],np.float32)[seg]+rng.normal(0,.07,seg.shape).astype("f4")
        ret=np.array([0.,.6,1.7],np.float32)[seg]+rng.normal(0,.025,seg.shape).astype("f4")
        cid=f"demo_{i}"
        for name,data in (("scattering",x),("retardance",ret),("partial",partial),("truth",seg)):
            nib.save(nib.Nifti1Image(data,aff),a.output_dir/f"{cid}_{name}.nii.gz")
        # Demo defaults to explicit partial labels; alternative GMM inputs
        # are also generated for separate testing.
        rows.append(dict(id=cid,subject=cid,split=split,scattering=f"{cid}_scattering.nii.gz",
                         retardance="",labels=f"{cid}_partial.nii.gz"))
    with (a.output_dir/"cases.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    print(a.output_dir/"cases.csv")
if __name__=="__main__":
    main()
