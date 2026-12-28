"""Masked soft Dice and the four-term manuscript objective."""
import math
from itertools import permutations,combinations
import torch
import torch.nn.functional as F
from .model import crop_parent

def alpha_schedule(epoch,total):
    if total<1:
        raise ValueError("Total epochs must be positive")
    return math.exp(-5*(1-min(max(epoch,0),total)/total))

def one_hot(labels,classes=3):
    return F.one_hot(labels.clamp(0,classes-1).long(),classes).movedim(-1,1).float()

def soft_dice(a,b,mask=None,eps=1e-8):
    """The manuscript's squared-denominator Dice; empty masks contribute zero."""
    a,b=a.float(),b.float()
    if mask is not None:
        mask=mask.unsqueeze(1).to(a.dtype)
        a=a*mask; b=b*mask
    numerator=2*(a*b).sum()
    denominator=a.square().sum()+b.square().sum()
    return torch.where(denominator>0,1-numerator/denominator.clamp_min(eps),denominator*0)

def objective(predictions,labels,coords,alpha):
    """Mean supervised/CPS/scale/error terms over peers, pairs and levels.

    predictions: 3 peers x 5 scales, each [B,3,P,P,P].
    labels: list of 5 [B,P,P,P], 255 = unknown. coords [B,4,3] (CPU).
    """
    n=len(predictions)
    ordered=list(permutations(range(n),2))
    pairs=list(combinations(range(n),2))
    supervised=[]; cps=[]; consistency=[]; diversity=[]
    for lev,y in enumerate(labels):
        known=y!=255
        target=one_hot(y)
        p=[peer[lev] for peer in predictions]
        hard=[a.detach().argmax(1) for a in p]
        pseudo=[one_hot(a) for a in hard]
        supervised.append(torch.stack([soft_dice(a,target,known) for a in p]).mean())
        cps.append(torch.stack([soft_dice(p[i],pseudo[j],~known) for i,j in ordered]).mean())
        err=[]
        for i,j in pairs:
            wrong=known & (hard[i]!=y) & (hard[j]!=y)
            err.append(-soft_dice(p[i],p[j],wrong))
        diversity.append(torch.stack(err).mean())
        if lev>0:
            down=[one_hot(F.avg_pool3d(t,2,2).argmax(1)) for t in pseudo]
            coarse=[crop_parent(peer[lev-1],coords[:,lev-1]) for peer in predictions]
            consistency.append(torch.stack([soft_dice(coarse[i],down[j]) for i,j in ordered]).mean())
    terms={"supervised":torch.stack(supervised).mean(),
           "cps":torch.stack(cps).mean(),
           "consistency":torch.stack(consistency).mean(),
           "error_diversity":torch.stack(diversity).mean()}
    total=terms["supervised"]+alpha*(terms["cps"]+0.1*terms["consistency"]+0.1*terms["error_diversity"])
    return total,terms
