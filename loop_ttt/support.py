"""Explicit, user-local test-time updates to a copy of the final readout.

Build synthetic tasks from recent observed events, hiding the event and all
newer events. The query candidate and its outcome never enter the support.
"""
import time
import numpy as np
import torch
from .data import get,labels,AUX,OUT,RUN,CATALOG
from .fast import cache
from amazon_mps import VOCAB,amazon_config,DatasetFeatureConfig,build_model
from online_policy import inputs

@torch.inference_mode()
def make_support(x,split,k=3):
    u,idx=np.unique(x['u'],return_index=True)
    n=x['n'][idx]
    assert n.min()>=k+1
    h=x['history'][idx]
    cols=cache()['cats']
    history=h[:,0]
    assert np.all(cols[history]==h[:,1])
    rng=np.random.default_rng(718)
    l=n[:,None]-1-np.arange(k)
    observed=history[np.arange(len(l))[:,None],l].astype(int)
    negative=rng.integers(1,CATALOG+1,size=l.shape)
    while True:
        bad=np.zeros_like(negative,dtype=bool)
        for j in range(k):
            bad[:,j]=(history==negative[:,j,None]).any(1)
        if not bad.any():break
        negative[bad]=rng.integers(1,CATALOG+1,size=bad.sum())
    items=np.stack([observed,negative],axis=2).ravel()
    length=np.repeat(l.ravel(),2)
    order=np.argsort(length,kind='stable')
    m=build_model('loopctr',DatasetFeatureConfig.from_dataset('amazon',VOCAB),amazon_config().model)
    m.load_state_dict(torch.load(RUN/'best.pt',map_location='cpu',weights_only=True)['model'])
    m.eval()
    out=np.empty((len(order),64),dtype='f')
    prob=np.empty(len(order),dtype='f')
    start=time.monotonic()
    for j in range(0,len(order),1024):
        part=order[j:j+1024]
        who=part//(2*k)
        L=length[part]
        prefix=h[who,:,:L.max()].astype('int64')
        prefix*=np.arange(L.max())[None,None,:]<L[:,None,None]
        ids=items[part]
        sparse=np.column_stack([u[who],ids,cols[ids]]).astype('int64')
        batch={'sparse':torch.from_numpy(sparse),'user_ids':torch.from_numpy(sparse[:,0]),
               'seq_values_0':torch.from_numpy(prefix),'seq_lengths_0':torch.from_numpy(L[:,None].repeat(2,1).astype('int64'))}
        _,_,_,z,last=inputs(m,batch)
        act=m.output_layer[:-1](last)
        out[part]=act.numpy()
        prob[part]=z.numpy()
        if j%131072==0:
            print(split,j,'of',len(order),round(time.monotonic()-start,1),flush=True)
    print('support ready',split,round(time.monotonic()-start,1),flush=True)
    ids,back=np.unique(x['u'],return_inverse=True)
    assert np.array_equal(ids,u)
    qry=np.empty((len(back),64),dtype='f')
    errors=[]
    for j in range(0,len(x['u']),8192):
        sl=slice(j,j+8192)
        last=torch.from_numpy(x['h'][sl,-192:].copy())
        act=m.output_layer[:-1](last)
        qry[sl]=act.numpy()
        errors.append(np.abs(m.output_layer[-1](act).numpy().ravel()-x['z'][sl,0]).max())
    print('query prediction parity',max(errors),flush=True)
    assert max(errors)<.0001
    np.savez(AUX/f'support_{split}.npz',users=u,h=out.reshape(len(u),2*k,64),
             z=prob.reshape(len(u),2*k),qry=qry)

if __name__=='__main__':
    torch.set_num_threads(2)
    make_support(get('validation'),'validation',2)
    make_support(get('test'),'test',3)
