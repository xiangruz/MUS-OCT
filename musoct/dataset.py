"""Lazy per-case HDF5 loading and epoch-aware patch sampling."""
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset, Sampler
import h5py

class PatchDataset(Dataset):
    def __init__(self,directory):
        self.files=sorted(Path(directory).glob("*.h5"))
        if not self.files:
            raise ValueError(f"No prepared case .h5 files in {directory}")
        self.cases=[]; self.subjects=set(); self.case_ids=set()
        self.refs=[]; self.known=[]
        self.patch_size=None
        for path in self.files:
            with h5py.File(path,"r") as f:
                if f.attrs.get("format_version")!=1:
                    raise ValueError(f"{path}: unsupported schema, run data_prepare.py")
                p=int(f.attrs["patch_size"])
                if self.patch_size is not None and p!=self.patch_size:
                    raise ValueError("Mixed patch sizes")
                self.patch_size=p
                self.subjects.add(str(f.attrs["subject"]))
                cid=str(f.attrs["case_id"])
                if cid in self.case_ids:
                    raise ValueError(f"Duplicate case ID: {cid}")
                self.case_ids.add(cid)
                indexes=[f[f"level_{l}/index"][:] for l in range(5)]
                lookup=[{int(i):j for j,i in enumerate(ix)} for ix in indexes]
                coords=f["coords1"][:]
                self.cases.append((path,lookup,coords))
                case=len(self.cases)-1
                self.refs.extend((case,int(i)) for i in indexes[4])
                self.known.extend(f["known_fraction"][:].tolist())
        self.known=np.asarray(self.known,dtype=np.float32)
        if not len(self.refs) or len(self.known)!=len(self.refs):
            raise ValueError("Empty or invalid prepared data")

    def __len__(self):
        return len(self.refs)

    def __getitem__(self,index):
        case,i=self.refs[index]
        path,lookup,coords=self.cases[case]
        ids=[i//8**(4-l) for l in range(5)]
        x=[]; y=[]
        # Each worker opens its own handle; safe with multiprocess DataLoader.
        with h5py.File(path,"r") as f:
            for lev,node in enumerate(ids):
                pos=lookup[lev][node]
                x.append(torch.from_numpy(f[f"level_{lev}/image"][pos][None].astype(np.float32,copy=False)))
                y.append(torch.from_numpy(f[f"level_{lev}/label"][pos].astype(np.int64)))
        offsets=torch.from_numpy(np.asarray([coords[j%8] for j in ids[1:]],dtype=np.int64))
        return x,y,offsets

class EpochSampler(Sampler):
    """Weighted sampling: focus on known regions early, then admit unlabeled patches."""
    def __init__(self,dataset,fraction,seed):
        if not 0 < fraction <= 1:
            raise ValueError("sample fraction must be in (0,1]")
        self.data=dataset
        self.n=max(1,int(np.ceil(len(dataset)*fraction)))
        self.seed=seed
        self.epoch=0
        self.alpha=0.
        self.last_count=self.n
    def set_epoch(self,epoch,alpha):
        self.epoch=epoch; self.alpha=alpha
    def __iter__(self):
        rng=np.random.default_rng(self.seed+self.epoch)
        weights=self.data.known+(1-self.data.known)*self.alpha
        if weights.sum()<=0:
            weights=np.ones_like(weights)
        # alpha is strictly positive in the defined schedule.
        weights=np.maximum(weights,1e-12).astype(np.float64)
        return iter(rng.choice(len(weights),size=self.n,replace=False,p=weights/weights.sum()).tolist())
    def __len__(self):
        return self.n
