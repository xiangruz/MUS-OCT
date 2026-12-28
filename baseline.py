#!/usr/bin/env python3
"""Optional classical scattering-only GMM baseline (not used in MUS-OCT inference)."""
import argparse
from musoct.gmm import fit_classes, cleanup
from musoct.volume import load_image, read_float, save_labels

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",required=True)
    p.add_argument("--output",required=True)
    p.add_argument("--sigma",type=float,default=.5)
    p.add_argument("--fit-voxels",type=int,default=300_000)
    p.add_argument("--class-order",type=int,nargs=3,default=(0,1,2),
                   help="Ascending scattering intensity: BG, GM, WM (manuscript); override if needed")
    p.add_argument("--seed",type=int,default=0)
    a=p.parse_args()
    image=load_image(a.input)
    raw=fit_classes(read_float(image),a.class_order,sigma=a.sigma,
                    fit_voxels=a.fit_voxels,seed=a.seed)
    # The manuscript baseline keeps largest components and fills, no erosion.
    labels=cleanup(raw,fill=True,spacing=image.header.get_zooms()[:3])
    save_labels(labels,image,a.output)
if __name__=="__main__":
    main()
