"""Per-request fast weights. One gradient on a history reconstruction objective,
plus an optional residual update on subsequent passes. Computed in dual form."""
from functools import lru_cache
import numpy as np
from scipy import sparse
from .data import AUX,CATALOG,ROOT

@lru_cache(maxsize=1)
def cache():
    m=dict(np.load(AUX/'memory.npz'))
    for name in ('item','ci','cat','adj'):
        m[name]=sparse.load_npz(AUX/f'{name}.npz')
    m['cat']=m['cat'].toarray()
    m['ci']=m['ci'].toarray()
    return m

def access(a,i,j):
    return np.asarray(a[i,j]).reshape(-1).astype(float)

@lru_cache(maxsize=3)
def item_emb(seed):
    import torch
    weights=torch.load(ROOT/f'results/amazon_masked_seed{seed}/best.pt',map_location='cpu',weights_only=True)['model']
    emb=weights['embedding.tokenizer.feat_emb.sparse_embeddings.target_item_id.weight'].numpy().copy()
    emb-=emb[1:].mean(0)
    emb/=np.linalg.norm(emb,axis=1,keepdims=True).clip(1e-5)
    return emb

def segment_sum(v,idx,n):
    return np.bincount(idx,weights=v,minlength=n)

def info(i,c,history,length,seed,temporal=True):
    m=cache()
    count=m['count']
    cats=m['cat_n']
    N=len(i)
    u,t=np.nonzero(history[:,0])
    h=history[u,0,t].astype(int)
    g=history[u,1,t].astype(int)
    p=i[u]
    pc=c[u]
    age=length[u]-1-t
    def agg(x):
        return segment_sum(x,u,N)
    total=count.sum()
    def prior(a):
        return np.log((a[i]+.5)/(a[1:].mean()+.5))
    f={'pop':prior(count),'late':prior(m['late']),'last':prior(m['last']),
       'end':prior(m['end']),'early':prior(m['early']),'neg':prior(m['neg']),
       'logn':np.log(length),'nmatch':np.log1p(agg(g==pc)),
       'catpop':np.log((cats[c]+1)/(cats[1:].mean()+1))}
    # With phi_i being normalized item incidence across prior users,
    # G(h,i) = <phi_h,phi_i>; only the query column of G is read.
    # Cross-view versions use history keys and target values with the same user axes.
    ni=count[p]+.75
    nh=count[h]+.75
    item=access(m['item'],h,p)*total/(nh*ni)
    cat=m['cat'][g,pc]*total/((cats[g]+1.)*(cats[pc]+1.))
    ci=access(m['ci'],g,p)*total/((cats[g]+1.)*ni)
    ic=access(m['ci'],pc,h)*total/((cats[pc]+1.)*nh)
    adjacent=access(m['adj'],h,p)*total/(nh*ni)
    emb=item_emb(seed)
    sim=np.empty(len(h))
    for a in range(0,len(h),32768):
        sl=slice(a,a+32768)
        sim[sl]=np.einsum('ij,ij->i',emb[h[sl]],emb[p[sl]])
    # Predict observed sequence features by a fresh linear state starting from 0.
    # An SSE target of 1 and step size 1 give a weighted mean of key vectors.
    # The log transform is applied only after reading the updated state.
    for suffix,a in [('',np.ones(len(age))),('R',.45**age)]:
        w=a/agg(a)[u]
        for name,v in [('item',item),('cat',cat),('ci',ci),('ic',ic),('adj',adjacent)]:
            f[name+suffix]=np.log1p(agg(w*v))
        f['sim'+suffix]=agg(w*sim)
        f['exp'+suffix]=np.log(agg(w*np.exp(4*sim)))
    f['itemhits']=np.log1p(agg(item>0))
    f['catdiff']=agg(np.log1p(cat))/length
    return {name:np.asarray(a,dtype=np.float64) for name,a in f.items()}

def make(x,seed,idx=None,permutation=None):
    if idx is None: idx=np.arange(len(x['i']))
    support=idx if permutation is None else permutation
    out={}
    for j in range(0,len(idx),8192):
        pick=idx[j:j+8192]
        prev=support[j:j+8192]
        res=info(x['i'][pick],x['c'][pick],x['history'][prev],x['n'][prev],seed)
        for k,v in res.items(): out.setdefault(k,[]).append(v)
    return {k:np.concatenate(v) for k,v in out.items()}
