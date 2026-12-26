"""Amazon prefix views. Label access lives in the evaluator, separate from policy inputs."""
from pathlib import Path
import numpy as np
from amazon_data import ROOT, CACHE
from loop_policy import RUN, OUT as POLICY

OUT = RUN.parent/'ttt_study'
OUT.mkdir(exist_ok=True)
AUX = OUT/'cache'
AUX.mkdir(exist_ok=True)
CATALOG = 63001
NUSER = 192403
SPLIT = 120293

def split_masks():
    x = np.load(RUN/'validation_trajectories.npz')['users']
    uid,counts=np.unique(x,return_counts=True)
    valid=uid[counts==2]
    perm=np.random.default_rng(SPLIT).permutation(valid)
    mid=len(perm)*2//3
    return np.isin(x,perm[:mid]),np.isin(x,perm[mid:])

def get(split='validation',seed=42):
    splitfile = 'train' if split=='validation' else 'test'
    base=np.load(RUN/f'{split}_trajectories.npz')
    feats=np.load(CACHE/f'{splitfile}_features.npy',mmap_mode='r')
    hist=np.load(CACHE/f'{splitfile}_hist.npy',mmap_mode='r')
    idx=base['index']
    u,i,c,n=feats[idx[:,None],[0,1,2,4]].T.astype(np.int32)
    assert np.array_equal(u,base['users']) and np.array_equal(i,base['items'])
    if seed==42:
        z=base['logits'].astype(float)
        h=np.load(POLICY/f'{split}_prefix.npy',mmap_mode='r')
    else:
        z=np.load(AUX/f'z{seed}_{split}.npy').astype(float)
        h=np.load(AUX/f'h{seed}_{split}.npy',mmap_mode='r')
    assert z.shape==(len(i),4) and h.shape==(len(i),448)
    return dict(u=u,i=i,c=c,n=n,z=z,h=h,history=hist[idx],idx=idx)

def labels(split):
    return np.load(RUN/f'{split}_trajectories.npz')['labels'].astype(int)

def train_sequences():
    """One chronological positive-only sequence per train user, after validation exclusion."""
    x=np.load(CACHE/'train_features.npy',mmap_mode='r')
    h=np.load(CACHE/'train_hist.npy',mmap_mode='r')
    use=np.ones(len(x),bool)
    use[np.load(CACHE/'valid_idx.npy')]=False
    neg_count=np.bincount(x[use & (x[:,3]==0),1],minlength=CATALOG+1)
    indices=np.flatnonzero(use & (x[:,3]==1))
    u=x[indices,0]
    n=x[indices,4]
    width=np.zeros(NUSER+1,int)
    np.maximum.at(width,u,n)
    assert width[1:].min()>0
    last=np.zeros(NUSER+1,int)
    np.maximum.at(last,u,indices*(n==width[u]))
    ids=np.arange(1,NUSER+1)
    assert np.array_equal(x[last[1:],0],ids)
    seq=np.zeros((NUSER+1,101),dtype=np.int32)
    seq[1:,:100]=h[last[1:],0,:]
    # At the 100-token cap the true last item and order of ties are ambiguous.
    short=ids[width[1:]<100]
    seq[short,width[short]]=x[last[short],1]
    cats=np.zeros(CATALOG+1,dtype=int)
    cats[x[use,1]]=x[use,2]
    assert np.all(cats[1:]>0)
    return seq,cats,neg_count
