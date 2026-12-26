"""Optional two-step diffusion through the historical item graph, no raw-ID magnitude."""
from functools import lru_cache
import numpy as np
from scipy import sparse
from .data import get,AUX
from .fast import cache
from .inner import support_data

@lru_cache(maxsize=1)
def matrix():
    m=cache()
    edges=m['item'].astype('f').copy()
    edges.setdiag(0)
    edges.eliminate_zeros()
    edges.sort_indices()
    freq=m['count']
    # Direct ratio row times sqrt(background frequency): an intermediate item
    # drawn from a co-user, after length normalization and frequency smoothing.
    inv=(1/(freq+.75)).astype('f')
    edges.data*=np.sqrt(freq.sum()*inv[edges.indices]).astype('f')
    edges.data*=np.repeat(inv,np.diff(edges.indptr))
    return edges

def block(a,b,graph,chunk=4096):
    scores=np.empty(len(a),float)
    for j in range(0,len(a),chunk):
        sl=slice(j,j+chunk)
        left=graph[a[sl]]
        right=graph[b[sl]]
        scores[sl]=np.asarray(left.multiply(right).sum(1)).ravel()
    return scores

def adapt(x,indices=None,perm=None):
    if indices is None: indices=np.arange(len(x['i']))
    sup=indices if perm is None else perm
    graph=matrix()
    n=x['n'][sup]
    targets=x['i'][indices]
    u,t=np.nonzero(x['history'][sup,0])
    h=x['history'][sup[u],0,t].astype(int)
    p=targets[u]
    age=n[u]-t-1
    q=block(h,p,graph)
    out={}
    for key,scale in [('U',1.),('R',.6)]:
        w=scale**age
        w=w/np.bincount(u,weights=w)[u]
        out['diff'+key]=np.log1p(np.bincount(u,weights=w*q))
        out['gdiff'+key]=np.bincount(u,weights=w*np.log1p(q))
    return out

if __name__=='__main__':
    import time
    start=time.monotonic()
    d=adapt(get())
    np.savez(AUX/'diff_validation.npz',**d)
    print('time',time.monotonic()-start,flush=True)
    from .devcore import calibrated,card,z,f,s,a,x,h
    from .refs import anchor_parts,prior_matrix
    f['zero']=z[:,0]
    b,c,m=anchor_parts(f,s,a)
    for k,v in d.items():
        print(k,np.percentile(v,[5,25,50,75,95]))
        card(b+c+m-.7+.4*(v-.7),'manual add')
        card(b+c+.7*m-.45+.4*(v-.7),'manual subst')
    card(calibrated(np.c_[prior_matrix(x,f,s,a),*d.values()]),'fit')
