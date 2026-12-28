#!/usr/bin/env python3
"""Prepare multiresolution HDF5 patches from a private case manifest."""
import argparse
import csv
import json
import re
from pathlib import Path
import numpy as np
from musoct.volume import (load_image, canonical, aligned, same_grid, read_float,
                            normalize, validate_labels, save_labels, FACTORS)
from musoct.pyramid import (check_patch_size, centered_origin, patch_starts,
                            node_ids, read_patch, OCTANTS)

def load_manifest(path):
    path=Path(path).resolve()
    with path.open(newline="") as f:
        rows=list(csv.DictReader(f))
    if not rows:
        raise ValueError("Manifest is empty")
    ids=set()
    groups={}
    for row in rows:
        cid=row.get("id","")
        subject=row.get("subject","")
        split=row.get("split","")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*",cid) or cid in ids:
            raise ValueError(f"Invalid or duplicate case id: {cid}")
        if not subject or split not in ("train","val"):
            raise ValueError(f"{cid}: explicit subject and train/val split required")
        if subject in groups and groups[subject]!=split:
            raise ValueError(f"Subject {subject} appears in both training and validation")
        groups[subject]=split; ids.add(cid)
        for key in ("scattering","retardance","labels"):
            if row.get(key):
                p=Path(row[key]).expanduser()
                row[key]=p if p.is_absolute() else path.parent/p
            else:
                row[key]=None
        if row["scattering"] is None or bool(row["retardance"])==bool(row["labels"]):
            raise ValueError(f"{cid}: specify scattering and exactly one of retardance or labels")
    return rows

def prepare_case(row,args):
    import h5py
    from musoct.gmm import partial_labels
    cid=row["id"]
    ref=canonical(load_image(row["scattering"]))
    x=read_float(ref)
    other=canonical(load_image(row["labels"] or row["retardance"]))
    if row["retardance"] and min(other.shape)<2:
        raise ValueError(f"{cid}: a 2D en-face map cannot generate volumetric partial labels")
    if not same_grid(ref,other):
        if not args.allow_resample:
            raise ValueError(f"{cid}: grids differ. Register first; use --allow-resample only for registered volumes.")
        other=aligned(ref,other,order=0 if row["labels"] else 1)
    if row["labels"]:
        y=read_float(other)
        y[y==args.unknown_label]=255
        y=validate_labels(y)
    else:
        y=partial_labels(read_float(other),erosion=args.erosion,
                         class_order=args.retardance_order,sigma=args.retardance_sigma,
                         fit_voxels=args.fit_voxels, seed=args.seed)
    del other
    if args.save_partial_labels:
        save_labels(y,ref,args.output_dir/"partial_labels"/f"{cid}.nii.gz")
    if args.crop_z:
        if 2*args.crop_z>=x.shape[2]:
            raise ValueError(f"{cid}: crop removes the entire volume")
        x=x[:,:,args.crop_z:-args.crop_z]
        y=y[:,:,args.crop_z:-args.crop_z]
    if not np.any(y==1) or not np.any(y==2):
        raise ValueError(f"{cid}: partial labels lack GM or WM; inspect annotation")
    x=normalize(x)
    p=args.patch_size
    origin=centered_origin(x.shape,p)
    target=args.output_dir/row["split"]/f"{cid}.h5"
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists() and not args.overwrite:
        raise FileExistsError(f"{target} already exists (use --overwrite)")
    tmp=target.with_suffix(".h5.tmp")
    # Append each unique patch exactly once per level; only patches that
    # intersect the native volume are used. No full padded volume allocation.
    known=[]; seen=[set() for _ in FACTORS]
    try:
        with h5py.File(tmp,"w") as f:
            f.attrs.update(format_version=1,subject=row["subject"],case_id=cid,
                           patch_size=p,split=row["split"],source_shape=x.shape,
                           origin=origin, factors=FACTORS)
            f.create_dataset("coords1",data=OCTANTS*(p//2))
            sets=[]
            for level in range(5):
                g=f.create_group(f"level_{level}")
                v=g.create_dataset("image",shape=(0,p,p,p),maxshape=(None,p,p,p),
                                   dtype="f4",chunks=(1,p,p,p),compression="lzf")
                l=g.create_dataset("label",shape=(0,p,p,p),maxshape=(None,p,p,p),
                                   dtype="u1",chunks=(1,p,p,p),compression="lzf")
                idx=g.create_dataset("index",shape=(0,),maxshape=(None,),dtype="i8")
                sets.append((v,l,idx))
            for start in patch_starts(x.shape,p,origin):
                starts,ids=node_ids(start,origin,p,x.shape)
                for lev,(s,i,factor) in enumerate(zip(starts,ids,FACTORS)):
                    if i in seen[lev]:
                        continue
                    vp=read_patch(x,s,p,factor)
                    yp=read_patch(y,s,p,factor,labels=True)
                    v,l,idx=sets[lev]
                    n=len(idx)
                    for ds in (v,l,idx):
                        ds.resize(n+1,axis=0)
                    v[n]=vp; l[n]=yp; idx[n]=i
                    seen[lev].add(i)
                    if lev==4:
                        known.append(float(np.mean(yp!=255)))
            f.create_dataset("known_fraction",data=np.array(known,np.float32))
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)
    print(f"{cid}: {len(known)} finest patches -> {target}; known={np.mean(known):.3f}",flush=True)

def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--patch-size",type=int,default=128)
    p.add_argument("--crop-z",type=int,default=0,help="Optional symmetric crop in canonical axial voxels; legacy script often used 20")
    p.add_argument("--erosion",type=int,default=3)
    p.add_argument("--retardance-order",type=int,nargs=3,default=(0,1,2),metavar=("LOW","MID","HIGH"))
    p.add_argument("--retardance-sigma",type=float,default=0.)
    p.add_argument("--fit-voxels",type=int,default=300_000)
    p.add_argument("--unknown-label",type=int,default=255,help="Unknown value in supplied label maps (e.g. 3)")
    p.add_argument("--seed",type=int,default=0)
    p.add_argument("--allow-resample",action="store_true",help="Only for previously registered, genuinely volumetric data")
    p.add_argument("--save-partial-labels",action="store_true",help="For local quality control; never commit private data")
    p.add_argument("--overwrite",action="store_true")
    return p

def main():
    args=parser().parse_args()
    check_patch_size(args.patch_size)
    if args.crop_z<0 or args.unknown_label in (0,1,2):
        raise ValueError("Invalid crop or unknown-label value")
    rows=load_manifest(args.manifest)
    for row in rows:
        prepare_case(row,args)
    # Store settings without recording input paths or donor identifiers.
    args.output_dir.mkdir(parents=True,exist_ok=True)
    settings={k:v for k,v in vars(args).items() if k not in ("manifest","output_dir")}
    (args.output_dir/"preprocessing.json").write_text(json.dumps(settings,indent=2)+"\n")

if __name__=="__main__":
    main()
