#!/usr/bin/env python3
"""Train a three-peer MUS-OCT ensemble on partially annotated MGH-style data."""
import argparse
import csv
import json
import random
from pathlib import Path
import numpy as np

def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-dir",type=Path,required=True)
    p.add_argument("--val-dir",type=Path,required=True)
    p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--epochs",type=int,default=200)
    p.add_argument("--patience",type=int,default=20)
    p.add_argument("--lr",type=float,default=2e-4)
    p.add_argument("--weight-decay",type=float,default=1e-6)
    p.add_argument("--batch-size",type=int,default=1)
    p.add_argument("--sample-fraction",type=float,default=.2)
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--seed",type=int,default=0)
    p.add_argument("--device",default="cuda")
    p.add_argument("--amp",action=argparse.BooleanOptionalAction,default=True)
    p.add_argument("--augment",action=argparse.BooleanOptionalAction,default=True)
    p.add_argument("--elastic",type=float,default=.001)
    p.add_argument("--noise",type=float,default=.1)
    p.add_argument("--gradient-checkpointing",action=argparse.BooleanOptionalAction,default=False)
    resume=p.add_mutually_exclusive_group()
    resume.add_argument("--resume",type=Path,help="Resume a checkpoint created by this implementation")
    resume.add_argument("--init-weights",type=Path,help="Load peer weights only (including original dns0/1/2 checkpoints)")
    return p

def seed_all(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def validate(model,loader,device,amp):
    import torch
    model.eval()
    conf=torch.zeros((3,3),dtype=torch.int64,device=device)
    with torch.inference_mode():
        for x,y,c in loader:
            x=[a.to(device,non_blocking=True) for a in x]
            labels=y[-1].to(device,non_blocking=True)
            with torch.cuda.amp.autocast(enabled=amp):
                seg=model.ensemble(x,c).argmax(1)
            valid=labels!=255
            conf+=torch.bincount(3*labels[valid]+seg[valid],minlength=9).reshape(3,3)
    conf=conf.cpu().numpy()
    denom=conf.sum(0)+conf.sum(1)
    dice=np.divide(2*conf.diagonal(),denom,out=np.full(3,np.nan),where=denom>0)
    if np.any(conf.sum(1)[1:]==0) or not np.all(np.isfinite(dice[1:])):
        raise RuntimeError("Validation requires known GM and WM voxels")
    return float(dice[1:].mean()),dice

def main():
    a=parser().parse_args()
    import torch
    from torch.utils.data import DataLoader
    from musoct.dataset import PatchDataset,EpochSampler
    from musoct.model import MUSOCT,read_checkpoint
    from musoct.losses import objective,alpha_schedule
    from musoct.augment import Augmenter
    if a.epochs<1 or a.patience<1 or a.batch_size<1 or a.workers<0 or a.lr<=0:
        raise ValueError("Invalid training parameters")
    device=torch.device(a.device)
    if device.type=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Use --device cpu for a small smoke test only.")
    amp=a.amp and device.type=="cuda"
    seed_all(a.seed)
    train=PatchDataset(a.train_dir); val=PatchDataset(a.val_dir)
    if train.subjects & val.subjects or train.case_ids & val.case_ids:
        raise ValueError("Training/validation subject or case overlap")
    if train.patch_size!=val.patch_size:
        raise ValueError("Train and validation patch sizes differ")
    sampler=EpochSampler(train,a.sample_fraction,a.seed)
    loader=DataLoader(train,batch_size=a.batch_size,sampler=sampler,
                      num_workers=a.workers,pin_memory=device.type=="cuda")
    vloader=DataLoader(val,batch_size=1,shuffle=False,num_workers=a.workers,
                       pin_memory=device.type=="cuda")
    model=MUSOCT(a.seed).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=a.weight_decay)
    scaler=torch.cuda.amp.GradScaler(enabled=amp)
    augment=Augmenter(a.elastic,a.noise) if a.augment else None
    start=1; best=-float("inf"); stale=0
    if a.init_weights:
        model.load_peer_weights(read_checkpoint(a.init_weights))
    if a.resume:
        ck=read_checkpoint(a.resume)
        if ck.get("format_version")!=1:
            raise ValueError("Legacy checkpoints can be loaded using --init-weights, not --resume")
        if ck["patch_size"]!=train.patch_size or ck["epochs"]!=a.epochs:
            raise ValueError("Resume requires the same patch size and total epoch schedule")
        model.load_peer_weights(ck); optimizer.load_state_dict(ck["optimizer"])
        scaler.load_state_dict(ck["scaler"])
        start=ck["epoch"]+1; best=ck["best_val"]; stale=ck["stale"]
    a.output_dir.mkdir(parents=True,exist_ok=True)
    log=a.output_dir/"metrics.csv"
    if log.exists() and not a.resume:
        raise FileExistsError(f"{log} exists; use a new output directory or --resume")
    if a.resume and not log.exists():
        print("Resuming in a new output directory. Preserve the previous best.pth separately.")
    config={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()
            if k not in ("train_dir","val_dir","output_dir","resume","init_weights")}
    config.update(patch_size=train.patch_size)
    (a.output_dir/"config.json").write_text(json.dumps(config,indent=2)+"\n")
    fields=["epoch","alpha","loss","supervised","cps","consistency","error_diversity",
            "val_dice","val_bg","val_gm","val_wm"]
    print(f"Training patches: {len(train)}, validation patches: {len(val)}, patch: {train.patch_size}, device: {device}")
    for epoch in range(start,a.epochs+1):
        seed_all(a.seed+epoch)
        alpha=alpha_schedule(epoch,a.epochs)
        sampler.set_epoch(epoch,alpha)
        model.train()
        sums={k:0. for k in fields[2:7]}
        batches=0
        from tqdm import tqdm
        bar=tqdm(loader,desc=f"Epoch {epoch}/{a.epochs}",leave=False)
        for x,y,c in bar:
            x=[v.to(device,non_blocking=True) for v in x]
            y=[v.to(device,non_blocking=True) for v in y]
            if augment:
                x,y=augment.geometry(x,y,c)
            optimizer.zero_grad(set_to_none=True)
            predictions=[]
            with torch.cuda.amp.autocast(enabled=amp):
                for peer in model.peers:
                    images=augment.appearance(x) if augment else x
                    predictions.append(model.peer_forward(peer,images,c,a.gradient_checkpointing))
                # All loss reductions are explicitly float32.
                loss,terms=objective(predictions,y,c,alpha)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training objective")
            scaler.scale(loss).backward()
            scaler.step(optimizer); scaler.update()
            batches+=1
            sums["loss"]+=float(loss.detach())
            for k,v in terms.items():
                sums[k]+=float(v.detach())
            bar.set_postfix(loss=f"{sums['loss']/batches:.4f}")
            del predictions,loss,terms
        score,dice=validate(model,vloader,device,amp)
        improved=score>best
        if improved:
            best=score; stale=0
        else:
            stale+=1
        row={"epoch":epoch,"alpha":alpha,**{k:v/batches for k,v in sums.items()},
             "val_dice":score,"val_bg":dice[0],"val_gm":dice[1],"val_wm":dice[2]}
        exists=log.exists()
        with log.open("a",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=fields)
            if not exists: writer.writeheader()
            writer.writerow(row)
        state={"format_version":1,"model":model.state_dict(),"optimizer":optimizer.state_dict(),
               "scaler":scaler.state_dict(),"epoch":epoch,"best_val":best,"stale":stale,
               "patch_size":train.patch_size,"epochs":a.epochs,"config":config}
        tmp=a.output_dir/"latest.pth.tmp"
        torch.save(state,tmp); tmp.replace(a.output_dir/"latest.pth")
        if improved:
            # Inference only needs weights, not the large optimizer state.
            torch.save({"format_version":1,"model":model.state_dict(),"patch_size":train.patch_size,
                        "epoch":epoch,"val_dice":score},a.output_dir/"best.pth")
        print(f"epoch={epoch} loss={row['loss']:.5f} val_gm={dice[1]:.4f} val_wm={dice[2]:.4f} best={best:.4f}",flush=True)
        if stale>=a.patience:
            print(f"Early stopping after {epoch} epochs.")
            break
if __name__=="__main__":
    main()
