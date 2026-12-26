"""Inductive catalog kernels, built from training histories only. No user-ID order feature."""
import numpy as np
from scipy import sparse
from .data import AUX, CATALOG, NUSER, train_sequences

def build():
    seq,cats,neg=train_sequences()
    u,pos=np.nonzero(seq)
    ids=seq[u,pos]
    size=np.bincount(u,minlength=NUSER+1)
    count=np.bincount(ids,minlength=CATALOG+1).astype(float)
    end=np.bincount(ids,weights=(pos+1)/size[u],minlength=CATALOG+1)
    last=np.bincount(ids,weights=pos==size[u]-1,minlength=CATALOG+1)
    late=np.bincount(ids,weights=(pos+1)/size[u]>.65,minlength=CATALOG+1)
    early=np.bincount(ids,weights=pos==0,minlength=CATALOG+1)
    cat_n=np.bincount(cats[ids],minlength=802)
    def incidence(val,num):
        return sparse.csr_matrix((np.ones(len(u),dtype='f'),(u,val)),shape=(NUSER+1,num))
    x=incidence(ids,CATALOG+1)
    ca=incidence(cats[ids],802)
    inv=1/np.maximum(size-1,1).astype('f')
    print('incidences',x.shape,x.nnz,'repeats',len(ids)-x.nnz,flush=True)
    for tag,left,right in [('item',x,x),('cat',ca,ca),('ci',ca,x)]:
        product=(left.T @ right.multiply(inv[:,None])).tocsr()
        product.sort_indices()
        print(tag,product.shape,product.nnz,flush=True)
        sparse.save_npz(AUX/f'{tag}.npz',product,compressed=False)
        del product
    # Directed predictive features for history reconstruction, no candidate labels.
    follows=pos+1<size[u]
    left=ids[follows]
    right=seq[u[follows],pos[follows]+1]
    adj=sparse.csr_matrix((np.ones(len(left),dtype='f'),(left,right)),shape=(CATALOG+1,CATALOG+1))
    adj.sort_indices()
    sparse.save_npz(AUX/'adj.npz',adj,compressed=False)
    np.savez(AUX/'memory.npz',count=count,end=end,last=last,late=late,early=early,cat_n=cat_n,
             cats=cats,neg=neg)

if __name__=='__main__':
    build()
