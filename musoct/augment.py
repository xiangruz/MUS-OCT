"""Spatially aligned online Cornucopia augmentation."""
import torch
import torch.nn.functional as F
from .model import crop_parent

class Augmenter:
    """A shared elastic field preserves correspondence across peers and scales.
    Independent Gaussian noise and intensity scaling diversify peer inputs.
    """
    def __init__(self,elastic=0.001,noise=0.1):
        import cornucopia as cc
        self.cc=cc
        self.elastic=elastic
        self.noise=noise
        self.elastic_transform=cc.RandomElasticTransform(dmax=elastic,shape=8,
                                    unit="fov",returns=["flow"])
        self.scaling=cc.RandomMulTransform(value=(0.8,1.2))
    @torch.no_grad()
    def geometry(self,x,y,coords):
        if self.elastic<=0:
            return x,y
        flows=[]
        for sample in x[0]:
            flow=self.elastic_transform(sample)[0]
            # Cornucopia returns [C,D,*spatial] or [D,*spatial],
            # with axis order matching the image, in voxel units.
            if flow.ndim==5 and flow.shape[0]==1:
                flow=flow[0]
            if flow.shape!=(3,*sample.shape[1:]):
                raise RuntimeError(f"Unexpected Cornucopia flow shape {tuple(flow.shape)}")
            flows.append(flow)
        flow=torch.stack(flows).float()
        p=x[0].shape[-1]
        u=(torch.arange(p,device=x[0].device,dtype=torch.float32)+0.5)*2/p-1
        a,b,c=torch.meshgrid(u,u,u,indexing="ij")
        grid=torch.stack((c,b,a),dim=-1)[None]
        xx=[]; yy=[]
        for level,(image,label) in enumerate(zip(x,y)):
            if level:
                flow=F.interpolate(crop_parent(flow,coords[:,level-1]),scale_factor=2,
                                   mode="trilinear",align_corners=False)*2
            # PyTorch grid_sample takes x,y,z in normalized coordinates.
            sample_grid=grid+flow.flip(1).movedim(1,-1)*(2/p)
            xx.append(F.grid_sample(image,sample_grid,mode="bilinear",padding_mode="border",align_corners=False))
            yy.append(F.grid_sample(label[:,None].float(),sample_grid,mode="nearest",
                                    padding_mode="border",align_corners=False)[:,0].long())
        return xx,yy
    @torch.no_grad()
    def appearance(self,x):
        out=[[] for _ in x]
        for i in range(x[0].shape[0]):
            # The same scale multiplier is shared across resolutions by applying
            # one random transform to a scalar; noise differs per scale.
            multiplier=self.scaling(torch.ones((1,1,1,1),device=x[0].device))
            for level,image in enumerate(x):
                v=image[i]*multiplier
                sigma=self.noise/(2**(3*(4-level)))**0.5
                if sigma>0:
                    v=self.cc.RandomGaussianNoiseTransform(sigma=sigma)(v)
                out[level].append(v)
        return [torch.stack(v) for v in out]
