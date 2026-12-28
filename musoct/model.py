"""Three independently initialized original peer networks."""
import torch
from torch import nn
from .networks import Multiresolution_Unet, Multiresolution_Unet_Upsample

class MUSOCT(nn.Module):
    def __init__(self,seed=0):
        super().__init__()
        # Preserve the original architecture and checkpoint field names.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.dns0=Multiresolution_Unet_Upsample(1,3,4,True,True,True)
            torch.manual_seed(seed+1)
            self.dns1=Multiresolution_Unet_Upsample(1,3,8,False,True,False)
            torch.manual_seed(seed+2)
            self.dns2=Multiresolution_Unet(1,3,12,False,False,False)
    @property
    def peers(self):
        return (self.dns0,self.dns1,self.dns2)
    def peer_forward(self,peer,images,coords,checkpoint=False):
        # The original forwards use Python slicing with per-case offsets.
        offsets=tuple(coords[:,i].cpu() for i in range(4))
        if checkpoint:
            from torch.utils.checkpoint import checkpoint as cp
            return cp(peer,*images,*offsets,use_reentrant=False)
        return peer(*images,*offsets)
    def ensemble(self,images,coords):
        probabilities=None
        for peer in self.peers:
            pred=self.peer_forward(peer,images,coords)[-1].float()
            probabilities=pred if probabilities is None else probabilities+pred
        return probabilities/3
    def load_peer_weights(self,checkpoint):
        if "model" in checkpoint:
            self.load_state_dict(checkpoint["model"],strict=True)
        elif all(k in checkpoint for k in ("dns0","dns1","dns2")):
            for name in ("dns0","dns1","dns2"):
                state=checkpoint[name]
                state={k.removeprefix("module."):v for k,v in state.items()}
                getattr(self,name).load_state_dict(state,strict=True)
        else:
            raise ValueError("Expected MUS-OCT checkpoint (model or dns0/dns1/dns2)")

def read_checkpoint(path):
    # Only load checkpoints you trust. This also avoids loading arbitrary
    # Python objects in modern PyTorch versions.
    return torch.load(path,map_location="cpu",weights_only=True)

def crop_parent(tensor,coords):
    half=tensor.shape[-1]//2
    return torch.cat([tensor[i:i+1,:,int(a):int(a)+half,int(b):int(b)+half,int(c):int(c)+half]
                      for i,(a,b,c) in enumerate(coords.tolist())],dim=0)
