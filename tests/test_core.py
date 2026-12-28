from itertools import product
import numpy as np
import pytest
from musoct.pyramid import (centered_origin,patch_starts,hierarchy,intersection,
                            node_ids,read_patch,gaussian_weights,OCTANTS)
from musoct.gmm import cleanup
from musoct.volume import normalize,validate_labels

def test_octants_cover_volume():
    shape=(37,43,11)
    p=32
    base=centered_origin(shape,p)
    for offset in product((0,p//2),repeat=3):
        origin=base-np.array(offset)
        count=np.zeros(shape,np.int32)
        for start in patch_starts(shape,p,origin):
            starts,c=hierarchy(start,origin,p)
            assert starts[-1]==start
            assert np.isin(c,[0,p//2]).all()
            dst,_=intersection(start,p,shape)
            count[dst]+=1
        assert np.all(count==1)
    assert len(np.unique(OCTANTS,axis=0))==8

def test_read_patch_virtual_padding():
    a=np.arange(13*11*15,dtype=np.float32).reshape(13,11,15)
    start=(-3,2,-5); p=8
    for f in (1,2,4,8,16):
        stride=max(1,f//4)
        n=p*f//stride
        grid=np.full((n,n,n),0.,np.float32)
        for i,j,k in np.ndindex(grid.shape):
            q=np.asarray(start)+stride*np.asarray([i,j,k])
            if np.all(q>=0) and np.all(q<a.shape):
                grid[i,j,k]=a[tuple(q)]
        g=f//stride
        expected=grid.reshape(p,g,p,g,p,g).mean(axis=(1,3,5))
        np.testing.assert_allclose(read_patch(a,start,p,f),expected)
    labels=np.ones((3,3,3),np.uint8)
    patch=read_patch(labels,(-2,-2,-2),8,2,labels=True)
    assert patch[0,0,0]==255 and patch[1,1,1]==1
    assert gaussian_weights(32).min()>0

def test_node_identifiers():
    shape=(54,90,111); p=32; origin=centered_origin(shape,p)
    ids=[]
    for start in patch_starts(shape,p,origin):
        starts,path=node_ids(start,origin,p,shape)
        assert all(path[i+1]//8==path[i] for i in range(4))
        ids.append(path[-1])
    assert len(set(ids))==len(ids)

def test_gmm_cleanup():
    raw=np.zeros((20,20,20),np.uint8)
    raw[3:9,3:9,3:9]=1
    raw[12:17,12:17,12:17]=2
    raw[18,1,1]=1
    partial=cleanup(raw,erosion=1)
    assert partial[18,1,1]==255
    assert set(np.unique(partial))=={0,1,2,255}
    filled=cleanup(raw,fill=True)
    assert set(np.unique(filled))=={0,1,2}

def test_labels_and_normalization():
    x=np.random.default_rng(0).normal(size=(8,10,12)).astype("f4")
    assert np.isfinite(normalize(x)).all()
    with pytest.raises(ValueError):
        validate_labels(np.array([0,1,2,3]))
    with pytest.raises(ValueError):
        normalize(np.ones((8,8,8)))

def test_loss_masking_and_gradient():
    torch=pytest.importorskip("torch")
    from musoct.losses import soft_dice,one_hot,objective,alpha_schedule
    pred=torch.tensor([[[[[1.]]],[[[0.]]],[[[0.]]]]])
    target=one_hot(torch.zeros((1,1,1,1),dtype=torch.long))
    assert soft_dice(pred,target).item()==0
    assert soft_dice(pred,target,torch.zeros((1,1,1,1),dtype=torch.bool)).item()==0
    logits=[[torch.randn(2,3,4,4,4,requires_grad=True) for _ in range(5)] for _ in range(3)]
    probs=[[p.softmax(1) for p in peer] for peer in logits]
    labels=[torch.randint(0,3,(2,4,4,4)) for _ in range(5)]
    labels[0][:]=255
    c=torch.tensor([[[0,0,0]]*4,[[2,0,2]]*4])
    loss,terms=objective(probs,labels,c,0.3)
    assert torch.isfinite(loss)
    assert terms["error_diversity"]<=0
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for peer in logits for p in peer)
    assert alpha_schedule(0,200)<.007 and alpha_schedule(200,200)==1

def test_cached_prediction_matches_full_forward():
    torch=pytest.importorskip("torch")
    from musoct.model import MUSOCT
    from prediction import CachedPredictor
    p=32; x=np.random.default_rng(42).normal(size=(32,32,32)).astype("f4")
    origin=centered_origin(x.shape,p)
    starts=list(patch_starts(x.shape,p,origin))
    model=MUSOCT(0).eval()
    device=torch.device("cpu")
    predictor=CachedPredictor(model,x,p,device,False)
    from musoct.volume import FACTORS
    with torch.inference_mode():
        for start in starts[:2]:
            pp,c=hierarchy(start,origin,p)
            volumes=[torch.from_numpy(read_patch(x,s,p,f)[None,None]) for s,f in zip(pp,FACTORS)]
            expected=model.ensemble(volumes,torch.from_numpy(c[None]))[0].numpy()
            np.testing.assert_allclose(predictor(start,origin),expected,atol=1e-6,rtol=1e-5)
