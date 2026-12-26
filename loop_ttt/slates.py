"""Synthetic-context stress test. Outcomes and evaluation stay on the original pair.

Additional random candidates have no labels and serve only as context. A fixed
subset is selected without labels; the tested scorer is symmetric in peer order.
"""
import json
import torch
import numpy as np
from scipy.special import logsumexp
from .data import get,labels,AUX,OUT,CACHE,RUN,CATALOG
from .benchmark import history_term,loadmodels
from .fast import cache
from .stop import rollout
from online_policy import inputs
from loop_policy import peers,select,fast_auc

@torch.inference_mode()
def prepare(n=16384):
    seed=42
    rng=np.random.default_rng(7428)
    x=get('test')
    uids,idx=np.unique(x['u'],return_index=True)
    aug=np.load(AUX/'trainfore.npz')['index']
    seen=np.r_[np.load(CACHE/'train_features.npy',mmap_mode='r')[aug,0],
               np.load(RUN/'validation_trajectories.npz')['users']]
    first=rng.choice(idx[~np.isin(uids,seen)],n,replace=False)
    first=first[np.argsort(x['n'][first])]
    mate=peers(dict(users=x['u']))
    q=np.column_stack((first,mate[first]))
    assert np.array_equal(x['history'][q[:,0]],x['history'][q[:,1]])
    extras=14
    history=x['history'][first]
    cand=rng.integers(1,CATALOG+1,size=(n,extras))
    used=np.column_stack([x['i'][q],history[:,0]])
    for j in range(extras):
        while True:
            bad=(used==cand[:,j:j+1]).any(1)
            if not bad.any(): break
            cand[bad,j]=rng.integers(1,CATALOG+1,bad.sum())
        used=np.column_stack([used,cand[:,j]])
    tag=cache()['cats']
    m,_=loadmodels('cpu',42,'large')
    torch.set_num_threads(1)
    z=np.empty(n*extras)
    tt=np.empty_like(z)
    for j in range(0,len(z),1024):
        t=np.arange(j,min(len(z),j+1024))
        src=first[t//extras]
        count=x['n'][src]
        hist=x['history'][src]
        user=x['u'][src]
        item=cand.ravel()[t]
        group=tag[item]
        sparse=np.column_stack([user,item,group]).astype('int64')
        batch={'sparse':torch.from_numpy(sparse),'user_ids':torch.from_numpy(sparse[:,0]),
               'seq_lengths_0':torch.from_numpy(np.repeat(count[:,None],2,1).astype('int64')),
               'seq_values_0':torch.from_numpy(hist[:,:,:count.max()].astype('int64'))}
        _,_,_,logits,_=inputs(m,batch)
        v=dict(u=user,n=count,i=item,c=group,history=hist)
        z[t]=logits.numpy()
        tt[t]=.6*z[t]+history_term(v,np.arange(len(t)))
        if j%65536==0:print('scored',j,'of',len(z),flush=True)
    np.savez(AUX/'synthetic_context.npz',q=q,z=z.reshape(n,extras),tt=tt.reshape(n,extras))

def run():
    ctx=np.load(AUX/'synthetic_context.npz')
    q=ctx['q']
    z=get('test')['z'][q.ravel()]
    pred=np.load(AUX/'forecast42_large.npy')[q.ravel()]
    anchors=np.load(AUX/'anchors42.npz')
    plans={}
    for tag,aux,extra in [('raw',z[:,0],ctx['z']),('ttt',anchors['em1'][q.ravel()],ctx['tt'])]:
        matrix=np.column_stack([aux.reshape(-1,2),extra])
        for k in [1,2,4,8,15,16]:
            if k==1:
                ref=aux
            else:
                other=np.column_stack([(logsumexp(np.delete(matrix[:,:k],j,axis=1),axis=1)-np.log(k-1)) for j in range(2)])
                ref=aux-other.ravel()
            plans[(tag,k)]=rollout(z,ref,pred,'sign',.55)
            if k>1:
                # Replace the true peer by one more random candidate. For k=16
                # use 14 extra items (15 total) and compare against a paired 15.
                size=min(k-1,extra.shape[1])
                random_only=logsumexp(extra[:,:size],axis=1)-np.log(size)
                ctrl=aux-np.repeat(random_only,2)
                plans[(tag+'Control',size+1)]=rollout(z,ctrl,pred,'sign',.55)
            if k in (1,2):
                saved={'raw':'pair0','ttt':'pairT'} if k==2 else {'ttt':'em1'}
                if tag in saved:
                    assert np.array_equal(plans[(tag,k)],np.load(AUX/'decisions42_large.npz')[saved[tag]][q.ravel(),0])
    # Only original outcomes enter evaluation. No added item is assigned a label.
    y=labels('test')[q.ravel()]
    assert np.all(y.reshape(-1,2).sum(1)==1)
    ac=lambda s:float(fast_auc(y,s))
    def g(s):return float((.5+.5*np.sign(s[y==1]-s[y==0])).mean())
    b=int(np.argmax([ac(t) for t in z.T]))
    base=ac(z[:,b]);oracle=ac(np.where(y,z.max(1),z.min(1)))
    out=dict(users=len(q),fixed=b,baseline=base,oracle=oracle,base_gauc=g(z[:,b]),policies={})
    for (name,n),d in plans.items():
        v=select(z,d)
        out['policies'][name+str(n)]=dict(auc=ac(v),recovery=(ac(v)-base)/(oracle-base),
            gauc=g(v),gauc_delta=g(v)-g(z[:,b]),loops=float(d.mean()))
    (OUT/'context42.json').write_text(json.dumps(out,indent=2)+'\n')
    for key,row in out['policies'].items():print(key,round(row['recovery'],4),round(row['gauc_delta'],6))
if __name__=='__main__':
    prepare()
    run()
