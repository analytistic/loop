"""Secondary controls for fitting data, readout sharing and depth-specific information."""
import argparse
from pathlib import Path
import numpy as np
import torch
from readout_probe import (Amazon, CACHE, accelerator, apply, directory, digest, evaluate,
                           LAM, model_for, peers, placements, sigmoid_fit, split, write_json)

def previous_rows(ds,fit):
    # Earlier training pairs, same people, each prefix one event shorter.
    u,n=ds.x[:,0],ds.x[:,4]
    length=np.zeros(u.max()+1,np.int32)
    length[u[fit]]=n[fit]
    prev=np.flatnonzero((length[u]>0)&(n==length[u]-1))
    assert not len(np.intersect1d(prev,np.load(CACHE/'valid_idx.npy')))
    for label in (0,1):
        def users(ids):return np.sort(u[ids[ds.x[ids,3]==label]])
        np.testing.assert_array_equal(users(fit),users(prev))
    return prev

@torch.inference_mode()
def blocks(m,ds,ids,device,bs):
    order=np.argsort(ds.lengths[ids],kind='stable')
    full=np.empty((len(ids),m.loop_count+1,257),'f')
    entry=np.empty((len(ids),256),'f')
    masks=[];entries=[];exits=[];last=[]
    hooks=[m.embedding.register_forward_hook(lambda _,args,o:masks.append(o[2][0])),
           m.entry_block.register_forward_hook(lambda _,args,o:entries.append(o)),
           m.output_layer.register_forward_pre_hook(lambda _,args:exits.append(args[0])),
           m.output_layer[-1].register_forward_pre_hook(lambda _,args:last.append(args[0]))]
    try:
        for j in range(0,len(order),bs):
            ix=order[j:j+bs]
            b=ds.batch(ids[ix],device=device)
            del b['labels']
            masks.clear(); entries.clear(); exits.clear(); last.clear()
            z=torch.stack(m.predict_all_loops(b),dim=1)
            assert len(exits)==len(last)==m.loop_count+1 and len(entries)==2
            seq,glob=entries
            keep=masks[0]
            avg=(seq.sum(-2)*keep.unsqueeze(-1)).sum(1)/keep.sum(1,keepdim=True)
            entry[ix]=torch.cat([glob.sum(-2).flatten(1),avg],dim=1).cpu().numpy()
            full[ix]=torch.cat([z[:,:,None],torch.stack(exits,1),torch.stack(last,1)],2).cpu().numpy()
    finally:
        for h in hooks:h.remove()
    assert np.isfinite(full).all() and np.isfinite(entry).all()
    return entry,full

def fit_heads(entry,b,y):
    out={}
    def fit(key,x,label=y):
        out[key]=sigmoid_fit(x.astype(float),label,LAM)
    fit('all449',np.column_stack([b[:,0,0],entry,b[:,0,1:193]]))
    for k,col in [('last64',slice(193,None)),('exit192',slice(1,193))]:
        feats=b[:,:,col]
        fit(k+'_pooled',feats.reshape(-1,feats.shape[2]),np.repeat(y,b.shape[1]))
        for t in range(b.shape[1]):
            fit(k+'_'+str(t),feats[:,t])
    return out

def loss(y,z):return np.logaddexp(0,z)-y*z

def summarize_heads(par,entry,b,y,u,fresh,pos,neg):
    def score(x,k):
        return np.concatenate([apply(x[i:i+8192].astype(float),par[k]) for i in range(0,len(x),8192)])
    def ci(v):
        p=float(v.mean())
        m=1.96*float(v.std(ddof=1))/np.sqrt(len(v))
        return dict(diff=p,ci=[p-m,p+m])
    def compare(a,c):
        diff=placements(a,pos,neg)-placements(c,pos,neg)
        auc=ci(diff-diff.mean()/2)
        err=loss(y,c)-loss(y,a)
        return dict(auc_gain=auc,bce_reduction=ci((err[pos]+err[neg])/2))
    raw=b[:,0,0].astype(float)
    scores={'raw':raw,'all449':score(np.column_stack([b[:,0,0],entry,b[:,0,1:193]]),'all449')}
    gaps={}
    for k,col in [('last64',slice(193,None)),('exit192',slice(1,193))]:
        penalties=[]
        for t in range(b.shape[1]):
            f=b[:,t,col]
            sh=score(f,k+'_pooled')
            sep=score(f,k+'_'+str(t))
            penalties.append(loss(y,sh)-loss(y,sep))
            if not t:
                scores[k+'_pooled']=sh
                scores[k]=sep
                gaps[k]=dict(dedicated_vs_pooled_at_zero=compare(sep,sh),
                             pooled_vs_original_at_zero=compare(sh,raw))
        diff=np.mean(penalties,axis=0)
        gaps[k]['pooled_minus_dedicated_mean_bce']=ci((diff[pos]+diff[neg])/2)
    return dict(metrics={k:evaluate(y,u,v,fresh) for k,v in scores.items()},effects=gaps)

def run(seed,L,ckpt,device,bs):
    torch.set_num_threads(2)
    path=directory(seed,L)
    path.mkdir(exist_ok=True,parents=True)
    model=model_for(seed,L,device,ckpt)
    train=Amazon()
    val,all_val_users=split(train)
    prev=previous_rows(train,val)
    params={}
    for name,rows in [('previous_train',prev),('heldout',val)]:
        entry,b=blocks(model,train,rows,device,bs)
        params[name]=fit_heads(entry,b,train.x[rows,3])
        print(name,len(rows),'heads fitted',flush=True)
    ds=Amazon('test')
    entry,b=blocks(model,ds,np.arange(len(ds.x)),device,bs)
    u,y=ds.x[:,0],ds.x[:,3]
    pos=np.flatnonzero(y==1)
    neg=peers({'users':u})[pos]
    fresh=~np.isin(u,all_val_users)
    results=dict(seed=seed,train_depth=L,checkpoint=digest(ckpt),epoch=2,rows_per_fit=len(prev),
                 test_users=len(pos),lambda_l2=LAM)
    for name,heads in params.items():
        results[name]=summarize_heads(heads,entry,b,y,u,fresh,pos,neg)
        print(name,{k:round(v['auc'],7) for k,v in results[name]['metrics'].items()},flush=True)
    write_json(path/'control2.json',results)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--loops',type=int,default=3,choices=range(4))
    p.add_argument('--device',default=accelerator())
    p.add_argument('--batch-size',type=int,default=1024)
    p.add_argument('--checkpoint',type=Path)
    a=p.parse_args()
    run(a.seed,a.loops,a.checkpoint or directory(a.seed,a.loops)/'epoch2.pt',a.device,a.batch_size)
