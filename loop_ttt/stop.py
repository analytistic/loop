"""Causal exit rules and two deliberately noncausal-in-compute diagnostics."""
import numpy as np
from scipy.special import expit
from loop_policy import fast_auc,select,walk

def full(z,a):
    return (np.logaddexp(0,z)-expit(a[:,None])*z).argmin(1)

def rollout(z, a, predictions, mode='sq', correction=0., tax=0., shrink=1.):
    # 'predictions' is regressed from the entry/zero features only.
    # 'a' is an auxiliary logit or an N-by-3 array of prefix-dependent references.
    n=len(z)
    chosen=np.full(n,3,dtype=np.int8)
    ids=np.arange(n)
    for t in range(3):
        ref=a[ids] if a.ndim==1 else a[ids,t]
        now=z[ids,t]
        remaining=predictions[ids,t:].copy()
        if t:
            error=(z[ids,t]-z[ids,t-1])-predictions[ids,t-1]
            remaining+=correction*error[:,None]*(.55**np.arange(remaining.shape[1]))
        move=remaining.cumsum(1)*shrink
        if mode=='sq':
            gain=(ref-now)[:,None]*move-.5*move**2
        elif mode=='sign':
            gain=(ref-now)[:,None]*move
        elif mode=='bce':
            gain=expit(ref[:,None])*move-np.logaddexp(0,move+now[:,None])+np.logaddexp(0,now[:,None])
        elif mode=='last':
            gain=((ref-now)*move[:,-1])[:,None]
        else:
            raise ValueError(mode)
        stop=(gain-tax*np.arange(1,gain.shape[1]+1)).max(1)<=0
        chosen[ids[stop]]=t
        ids=ids[~stop]
    return chosen

def show(z,y,a,predictions,verbose=False):
    ac=lambda v:float(fast_auc(y,v))
    base=max(ac(t) for t in z.T)
    upper=ac(np.where(y,z.max(1),z.min(1)))
    def stat(d):
        return round(100*(ac(select(z,d))-base)/(upper-base),2),round(d.mean(),3)
    res=dict(direct=round(ac(a),6),full=stat(full(z,a)),strict=stat(walk(z,a)[0]),back=stat(walk(z,a,True)[0]))
    for mode in ['sign','sq']+(['last','bce'] if verbose else []):
        for correction in [0.,.55]+([.25,.8] if verbose else []):
            d=rollout(z,a,predictions,mode,correction)
            res[f'{mode}{correction}']=stat(d)
    return res
