"""Per-request adaptation using only the observed prefix. No candidate clicks."""
from functools import lru_cache
import numpy as np
from .data import train_sequences,AUX,get
from .fast import cache,access

@lru_cache(maxsize=1)
def support_data():
    seq,c,_=train_sequences()
    width=(seq>0).sum(1).astype(int)
    return seq,width,c

def build_keys(m, h, cat, u, n, item, category, use='item'):
    """Leave this user's fitted history out of the co-occurrence kernel.
    Last at most 12 valid positions, in order from newest to oldest.
    """
    seq,sz,lookup=support_data()
    k=min(12,int(n.max()))
    row=np.arange(len(n))
    age=np.arange(k)[None,:]
    valid=age<n[:,None]
    end=n[:,None]-1-age
    old=np.where(valid,h[row[:,None],end.clip(0)],0).astype(int)
    cats=lookup[old]
    q=seq[u,:max(1,int(sz[u].max()))]
    fit_c=lookup[q]
    cnt=m['count']
    total=cnt.sum()-sz[u]
    norm=1/np.maximum(sz[u]-1,1)
    def feats(view):
        if view=='item':
            keys=old;bank=q; freq=cnt;target=item
        else:
            keys=cats;bank=fit_c;freq=m['cat_n'];target=category
        local=(keys[:,:,None]==bank[:,None,:]).sum(2)*valid
        tc=(bank==target[:,None]).sum(1)
        f=freq[keys]-local+.75
        g=freq[target]-tc+.75
        return keys,local,f,target,tc,g
    hist,local,f,_,_,_=feats(use)
    r,a,b=np.nonzero(valid[:,:,None]&valid[:,None,:])
    def kernel(left,right,lv,rv):
        if lv==rv:
            return access(m[lv],left,right)
        if lv=='item':
            return access(m['ci'],right,left)
        return access(m['ci'],left,right)
    raw=kernel(hist[r,a],hist[r,b],use,use)
    gram=np.zeros((len(u),k,k))
    gram[r,a,b]=(raw-local[r,a]*local[r,b]*norm[r]).clip(0)*total[r]/(f[r,a]*f[r,b])
    r,a=np.nonzero(valid)
    queries={}
    for target_view in ('item','cat'):
        _,_,_,target,tc,g=feats(target_view)
        v=kernel(hist[r,a],target[r],use,target_view)
        sim=np.zeros_like(f)
        sim[r,a]=(v-local[r,a]*tc[r]*norm[r]).clip(0)*total[r]/(f[r,a]*g[r])
        queries[use[0]+target_view[0]]=sim
    return gram,queries,valid

def fit_fast(gram,prior,steps):
    """Exact gradient descent on squared hinge reconstruction in the dual.
    Loss = sum_j prior_j * relu(1-<phi_j,w>)^2/2. The step size is
    1 / trace(sum_j prior_j phi_j phi_j^T), safe for a PSD Gram matrix.
    """
    diag=gram.diagonal(axis1=1,axis2=2)
    rate=1/np.maximum((prior*diag).sum(1,keepdims=True),1e-8)
    alpha=np.zeros_like(prior)
    output={}
    for step in range(1,max(steps)+1):
        left=np.maximum(0.,1.-np.einsum('bij,bj->bi',gram,alpha))
        alpha+=rate*prior*left
        if step in steps:
            weights=alpha/alpha.sum(1,keepdims=True)
            err=np.maximum(0.,1.-np.einsum('bij,bj->bi',gram,alpha))
            output[step]=(weights,(prior*err**2).sum(1))
    return output

def block(x,idx,sup):
    m=cache()
    n=x['n'][sup]
    hist=x['history'][sup]
    out={}
    for name in ['item','cat']:
        gram,q,valid=build_keys(m,hist[:,0],hist[:,1],x['u'][sup],n,x['i'][idx],x['c'][idx],name)
        age=np.arange(valid.shape[1])
        for a,tag in [(1.,'U'),(.6,'R')]:
            prior=a**age*valid
            prior=prior/prior.sum(1,keepdims=True)
            states=fit_fast(gram,prior,(1,4,16))
            for step,(w,l) in states.items():
                out[name+'loss'+tag+str(step)]=l
                for cross,b in q.items():
                    out[cross+tag+str(step)]=np.log1p((b*w).sum(1))
            assert np.max(states[16][1]-states[1][1]) < 1.e-5
    return out

def adapt(x,indices=None,perm=None):
    if indices is None: indices=np.arange(len(x['u']))
    sup=indices if perm is None else perm
    lengths=x['n'][sup]
    order=np.argsort(lengths,kind='stable')
    out={}
    for j in range(0,len(order),2048):
        p=order[j:j+2048]
        a=block(x,indices[p],sup[p])
        for k,v in a.items():
            if k not in out: out[k]=np.empty(len(order))
            out[k][p]=v
    return out

if __name__=='__main__':
    x=get()
    a=adapt(x)
    print('inner loss by step',[(k,round(v.mean(),5)) for k,v in a.items() if 'lossU' in k])
    np.savez(AUX/'inner_validation.npz',**a)
