"""Post-training study of causal loop allocation for the Amazon LoopCTR checkpoint."""
import json
import numpy as np
from pathlib import Path
from scipy.special import expit
from scipy.stats import rankdata
from scipy.optimize import minimize
from amazon_data import Amazon,CACHE

ROOT=Path(__file__).resolve().parent
RUN=ROOT/'results'/'amazon_masked_seed42'
OUT=ROOT/'results'/'loop_policy'


def data(split):
    source=np.load(RUN/f'{split}_trajectories.npz')
    return {k:source[k] for k in ('users','logits','probabilities','items','index','lengths')}


def peers(x):
    # No row parity, candidate order, or label enters the policy. Only equal
    # user IDs with two candidates and a matching serialized history qualify.
    u=x['users']
    ids,g,n=np.unique(u,return_inverse=True,return_counts=True)
    g=g.ravel()
    take=np.flatnonzero(n[g]==2)
    ix=take[np.argsort(u[take],kind='stable')].reshape(-1,2)
    peer=np.full(len(u),-1,dtype=int)
    peer[ix[:,0]],peer[ix[:,1]]=ix[:,1],ix[:,0]
    return peer


def meta(split,x):
    # All historical statistics computed solely on the model fitting split.
    a=Amazon()
    fit=np.ones(len(a.x),bool)
    fit[np.load(CACHE/'valid_idx.npy')]=False
    xx=a.x[fit]
    source=a if split=='validation' else Amazon('test')
    idx=x['index']
    items=x['items']
    cats=source.x[idx,2]
    counts=[]
    for j in (1,2):
        for click in (1,0):
            counts.append(np.bincount(xx[xx[:,3]==click,j],minlength=(63002 if j==1 else 802)))
    pos,neg,cp,cn=counts
    hist=source.h[idx,1]
    peer=peers(x)
    take=np.flatnonzero(peer>=0)
    for j in range(0,len(take),16384):
        sub=take[j:j+16384]
        assert np.array_equal(source.h[idx[sub]],source.h[idx[peer[sub]]])
    length=x['lengths']
    matches=(hist==cats[:,None]).sum(1)
    # Centering constant is the population mean for real item IDs, excluding padding.
    r=np.log((neg[items]+1)/(1+neg[1:].mean()))
    f=np.column_stack([r,np.log1p(pos[items]),np.log1p(cp[cats]),np.log1p(cn[cats]),
                       np.log1p(length),np.log1p(matches),matches/length,(matches>0).astype(float)])
    return f


def split_users(x):
    users=np.unique(x['users'])
    train=np.random.default_rng(339).permutation(users)[:len(users)*2//3]
    keep=np.isin(x['users'],train)
    return keep,~keep


def fit_drift(X,y,lam):
    mu=X.mean(0,dtype=np.float64)
    sd=X.std(0,dtype=np.float64).clip(.00001)
    A=(X-mu)/sd
    center=y.mean(0)
    C=A.T@A
    C.flat[::len(C)+1]+=lam*len(X)
    w=np.linalg.solve(C,A.T@(y-center))/sd[:,None]
    return w,center-mu@w


def sigmoid_fit(X,y,lam=0.001):
    mu=X.mean(0)
    sd=X.std(0).clip(1e-6)
    A=(X-mu)/sd
    A=np.c_[A,np.ones(len(A))]
    def f(w):
        z=A@w
        loss=(np.logaddexp(0,z)-y*z).mean()+lam*(w[:-1]@w[:-1])/2
        g=A.T@(expit(z)-y)/len(y)
        g[:-1]+=lam*w[:-1]
        return loss,g
    r=minimize(f,np.zeros(A.shape[1]),method='L-BFGS-B',jac=True,options={'maxiter':300})
    assert r.success, r.message
    w=r.x[:-1]/sd
    return w,r.x[-1]-mu@w


def apply(X,params):
    return X@params[0]+params[1]


def fast_auc(y,z):
    n=int(y.sum())
    return (rankdata(z)[y==1].sum()-n*(n+1)/2)/(n*(len(y)-n))


def causal_stop(z,desired,first=1,horizon=3,mode='sign'):
    # First disagreement between most recent direction and current correction.
    depth=np.full(len(z),horizon,int)
    for t in range(first,horizon):
        change=z[:,t]-z[:,t-1]
        gain=change*(desired-z[:,t])
        if mode=='bce':
            a=z[:,t]
            gain=expit(desired)*change-np.logaddexp(0,a+change)+np.logaddexp(0,a)
        depth[(depth==horizon)&(gain<=0)]=t
    return depth


def select(z,d):
    return z[np.arange(len(z)),d]


def walk(z,anchor,rollback=False):
    """One-step continuation based on the sign of the last soft-target BCE gain.

    anchor is a projection computed by depth 0 only. Terminate on the first
    failure, optionally returning the cached previous exit. Charge all probes.
    """
    q=expit(anchor)
    depth=np.zeros(len(z),np.int8)
    consumed=depth.copy()
    alive=np.arange(len(z))
    for t in (1,2,3):
        now,prev=z[alive,t],z[alive,t-1]
        gain=q[alive]*(now-prev)-np.logaddexp(0,now)+np.logaddexp(0,prev)
        ok=gain>0
        consumed[alive]=t
        depth[alive]=t
        if rollback:
            depth[alive[~ok]]=t-1
        alive=alive[ok]
    return depth,consumed


def make_anchors(z0,hidden,metadata,peer,params):
    # A single-candidate estimate and a conditional two-candidate estimate are
    # logically separate. The latter assumes exactly one positive among two.
    noise=metadata[:,0]
    x=np.column_stack([z0,metadata])
    yield 'shrink',.93*z0
    yield 'sampling',z0+noise
    yield 'meta',apply(x,params['meta'])
    yield 'linear',apply(np.column_stack([z0,hidden]),params['linear'])
    yield 'rich',apply(np.column_stack([x,hidden]),params['rich'])
    if np.all(peer>=0):
        yield 'pair',z0-z0[peer]
        yield 'shuffled',z0-np.random.default_rng(492).permutation(z0[peer])


def config_fit(subset):
    x=data('validation')
    h=np.load(OUT/'validation_prefix.npy',mmap_mode='r')
    z=x['logits'][subset].astype(float)
    f=meta('validation',x)[subset]
    y=np.load(RUN/'validation_trajectories.npz')['labels'][subset]
    Z=np.column_stack([z[:,0],f])
    return {'meta':sigmoid_fit(Z,y,1e-4),
            'linear':sigmoid_fit(np.column_stack([z[:,0],h[subset]]),y,.003),
            'rich':sigmoid_fit(np.column_stack([Z,h[subset]]),y,.003),
            'drift':fit_drift(h[subset],np.diff(z,axis=1),.001)}


def choices(z,anchor):
    n=len(z)
    # All policies use actual logits from the original model as their output.
    # The returned tuple is (depth used for prediction, depth actually computed).
    strict,cost=walk(z,anchor)
    rb,rb_cost=walk(z,anchor,True)
    assert np.array_equal(cost,rb_cost)
    yield 'strict',strict,cost
    yield 'backtrack',rb,cost
    # Stop at 1 or commit to 3. Never inspect depth 2 before making this decision.
    towards=(z[:,1]-z[:,0])*(anchor-z[:,1])>0
    one_three=np.where(towards,3,1)
    yield 'one_three',one_three,one_three
    yield 'one_three_back',np.where(towards,3,0),one_three
    # Non-adaptive in compute: full-scan best under the proxy.
    q=expit(anchor)
    best=(np.logaddexp(0,z)-q[:,None]*z).argmin(1)
    yield 'fullscan',best,np.full(n,3)
