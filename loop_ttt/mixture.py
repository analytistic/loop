"""Episode-wise adaptation by predicting previous actions with a mixture of kernels.

The kernel indexed by views a,b predicts the b-view of a new event given the
a-view of an earlier event. Category probability is split across items using
the item background distribution. No current candidate enters the inner loss.
"""
from functools import lru_cache
import numpy as np
from .fast import cache,access
from .inner import support_data
from .data import AUX,get,CATALOG

@lru_cache(maxsize=1)
def tables():
    seq,width,lookup=support_data()
    m=cache()
    u,t=np.nonzero(seq)
    item=seq[u,t]
    # Remove the event itself from each within-history co-occurrence matrix.
    diag=np.bincount(item,weights=1/np.maximum(width[u]-1,1),minlength=CATALOG+1)
    dc=np.bincount(lookup,weights=diag,minlength=802)
    prior=np.bincount(lookup[1:],minlength=802)*.75
    return m,seq,width,lookup,diag,dc,prior

def adapt_weights(K,valid,prior,steps=(0,1,4,16),strength=1.):
    """MAP-EM for a simplex. Maximize sum log(K_j @ w)+strength*prior@log(w)."""
    n=valid.sum(1,keepdims=True)
    w=np.broadcast_to(prior,(len(K),len(prior))).copy()
    all_steps={}
    last=None
    for j in range(max(steps)+1):
        prob=np.einsum('btk,bk->bt',K,w).clip(1.e-15)
        if j in steps:
            reconstruction=(np.log(prob)*valid).sum(1)
            objective=reconstruction+strength*(np.log(w)@prior)
            if last is not None:
                assert np.min(objective-last)>-1e-7
            all_steps[j]=(w,reconstruction/n[:,0].clip(1),objective)
            last=objective
        if j!=max(steps):
            resp=w*np.einsum('btk,bt->bk',K,valid/prob)
            w=(resp+strength*prior)/(n+strength)
    return all_steps

def histories(x,idx,perm=None,max_hist=12,decay=.6):
    m,seq,width,lookup,diag,dc,prior=tables()
    sup=idx if perm is None else perm
    n=x['n'][sup]
    user=x['u'][sup]
    h=x['history'][sup,0].astype(int)
    B=len(n)
    k=min(max_hist,int(n.max()))
    pos=np.arange(k)
    keep=n[:,None].clip(max=k)>pos[None,:]
    hist=np.where(keep,h[np.arange(B)[:,None],(n-k).clip(0)[:,None]+pos],0)
    all_items=np.column_stack([hist,x['i'][idx]])
    all_cats=lookup[all_items]
    assert np.array_equal(all_cats[:,-1],x['c'][idx])
    user_len=width[user]
    own=seq[user,:int(user_len.max())]
    loan=1/np.maximum(user_len-1,1)
    owncat=lookup[own]
    fit_i=(all_items[:,:,None]==own[:,None,:]).sum(2)*(all_items>0)
    fit_c=(all_cats[:,:,None]==owncat[:,None,:]).sum(2)*(all_items>0)
    total=m['count'].sum()+.75*CATALOG-user_len
    count_i=m['count'][all_items]-fit_i
    count_c=m['cat_n'][all_cats]-fit_c
    # Pair an earlier key with a later prefix action or with the unseen item at k.
    valid=np.column_stack([keep,np.ones(B,bool)])
    active=valid[:,None,:] & keep[:,:,None] & (np.arange(k+1)[None,:]>pos[:,None])
    r,a,b=np.nonzero(active)
    src,dst=all_items[r,a],all_items[r,b]
    sc,tc=all_cats[r,a],all_cats[r,b]
    p_i=(count_i[r,b]+.75)/total[r]
    p_c=(count_c[r,b]+prior[tc])/total[r]
    # C is the sum of ordered distinct-event transitions divided by (user length - 1).
    # Remove all transitions from the requesting user to avoid self-reconstruction.
    def value(raw,same,self_mass,src_n,tgt_n,repeat,den,prob,shrink):
        co=raw-same*self_mass-(src_n*tgt_n-same*repeat)*loan[r]
        co=co.clip(0)
        return (co/prob+shrink)/(den+shrink)
    ii=value(access(m['item'],src,dst),src==dst,diag[src],fit_i[r,a],fit_i[r,b],
             fit_i[r,a],count_i[r,a],p_i,3.)
    ic=value(access(m['ci'],tc,src),sc==tc,diag[src],fit_i[r,a],fit_c[r,b],
             fit_i[r,a],count_i[r,a],p_c,3.)
    ci=value(access(m['ci'],sc,dst),sc==tc,diag[dst],fit_c[r,a],fit_i[r,b],
             fit_i[r,b],count_c[r,a],p_i,30.)
    cc=value(m['cat'][sc,tc],sc==tc,dc[sc],fit_c[r,a],fit_c[r,b],
             fit_c[r,a],count_c[r,a],p_c,30.)
    flat=r*(k+1)+b
    time=np.where(b==k,np.minimum(n[r],k),b)-a-1
    weights=decay**time
    def pool(v):
        return np.bincount(flat,weights=v,minlength=B*(k+1)).reshape(B,k+1)
    mass=pool(weights)
    out=[np.ones_like(mass)]
    for v in [ii,ic,ci,cc]:
        out.append(pool(weights*v)/mass.clip(1.e-12))
    kernels=np.stack(out,axis=-1)
    eligible=mass[:,:-1]>0
    return kernels[:,:-1],eligible,kernels[:,-1]

def block(x,idx,perm=None):
    past,valid,candidate=histories(x,idx,perm)
    prior=np.array([.20,.15,.20,.20,.25])
    results=adapt_weights(past,valid,prior)
    out={}
    for j,(w,ll,objective) in results.items():
        out[f'gain{j}']=np.log((w*candidate).sum(1))
        out[f'loss{j}']=-ll
        out[f'objective{j}']=objective
        out[f'mix{j}']=w
    for j,k in enumerate(['ii','ic','ci','cc'],1):
        out[k]=np.log1p(candidate[:,j])
    return out

def adapt(x,indices=None,perm=None):
    if indices is None: indices=np.arange(len(x['u']))
    sup=indices if perm is None else perm
    order=np.argsort(x['n'][sup],kind='stable')
    out={}
    for j in range(0,len(order),2048):
        p=order[j:j+2048]
        a=block(x,indices[p],sup[p])
        for k,v in a.items():
            if k not in out: out[k]=np.empty((len(order),)+v.shape[1:])
            out[k][p]=v
    return out

if __name__=='__main__':
    x=get()
    a=adapt(x)
    for j in (0,1,4,16):
        print('updates',j,'inner NLL relative to background',a[f'loss{j}'].mean(),'mean weights',a[f'mix{j}'].mean(0))
    np.savez(AUX/'mix_validation.npz',**a)
