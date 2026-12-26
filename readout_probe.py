"""Controlled zero-loop probes. Train each backbone from scratch, probe at a fixed epoch."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from amazon_data import Amazon, CACHE, ROOT, accelerator
from loop_policy import sigmoid_fit, apply, fast_auc, peers

OUT=ROOT/'runs'/'readout'
PROTOCOL='amazon-linear-v1'
LAM=.001

def directory(seed,loops): return OUT/f'L{loops}_seed{seed}'

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def write_json(path,report):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(report,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
    tmp.replace(path)

def model_for(seed,loops,device,path=None,epoch=2):
    import torch
    from amazon_mps import amazon_config,build_model,DatasetFeatureConfig,VOCAB,set_seed
    cfg=amazon_config()
    cfg.seed=seed
    cfg.model.loop_count=loops
    set_seed(seed,cfg.deterministic)
    m=build_model('loopctr',DatasetFeatureConfig.from_dataset('amazon',VOCAB),cfg.model)
    if path is not None:
        state=torch.load(path,weights_only=True,map_location='cpu')
        assert state['epoch']==epoch and state['config']==cfg.to_dict(), 'checkpoint config mismatch'
        m.load_state_dict(state['model'])
    assert m.loop_count==loops
    return m.to(device).eval()

def extract(m,ds,ids,device,batch_size,smoke=False):
    import torch
    from extract_prefix import features
    order=np.argsort(ds.lengths[ids],kind='stable')
    a=np.empty((len(ids),513),'f')
    m.eval()
    prev=m.loop_count
    m.loop_count=0
    with torch.inference_mode():
        for j in range(0,len(order),batch_size):
            part=order[j:j+batch_size]
            b=ds.batch(ids[part],device)
            del b['labels']
            z,h=features(m,b)
            last=m.output_layer[:-1](h[:,-192:])
            if j==0 or smoke:
                torch.testing.assert_close(z,m(b),atol=5.e-5,rtol=1.e-4)
                torch.testing.assert_close(z,m.output_layer[-1](last).squeeze(-1),atol=5.e-5,rtol=1.e-4)
            a[part]=torch.cat([z[:,None],h,last],dim=1).cpu().numpy()
    m.loop_count=prev
    assert np.isfinite(a).all()
    return a

def heads(a):
    # z0, pre-exit global and history (256), Exit (192), penultimate MLP (64).
    return {'z_only':a[:,:1],'last64':a[:,449:],'exit192':a[:,257:449],
            'entry256':a[:,1:257],'all448':a[:,1:449],'all449':a[:,:449]}

def split(train):
    ids=np.load(CACHE/'valid_idx.npy')
    users,n=np.unique(train.x[ids,0],return_counts=True)
    ok=users[n==2]
    uid=np.random.default_rng(120293).permutation(ok)[:len(ok)*2//3]
    rows=ids[np.isin(train.x[ids,0],uid)]
    assert len(rows)==43644 and len(uid)==21822
    return rows,users

def evaluate(y,users,score,fresh):
    pos=np.flatnonzero(y==1)
    neg=peers({'users':users})[pos]
    assert (neg>=0).all() and (y[neg]==0).all() and len(pos)*2==len(y)
    return dict(auc=float(fast_auc(y,score)),gauc=float((1+np.sign(score[pos]-score[neg])).mean()/2),
                bce=float(np.mean(np.logaddexp(0,score)-y*score)),
                auc_excluding_validation_users=float(fast_auc(y[fresh],score[fresh])))

def smoke(seed,loops,device):
    import torch
    from train_amazon import update,Trainer,amazon_config
    cfg=amazon_config()
    cfg.seed=seed
    cfg.model.loop_count=loops
    m=model_for(seed,loops,device)
    train=Amazon()
    ids,_=split(train)
    batch=np.arange(128)
    batch=batch[~np.isin(batch,np.load(CACHE/'valid_idx.npy'))][:32]
    opt=torch.optim.AdamW(Trainer._build_param_groups(m,cfg.training),lr=cfg.training.lr)
    loss,_=update(m,opt,train,batch,cfg)
    assert loss.shape==(loops+2,)
    a=extract(m,train,ids[:128],device,64,True)
    assert a.shape==(128,513)
    assert [v.shape[1] for v in heads(a).values()]==[1,64,192,256,448,449]
    print('smoke passed',device,loops,seed,loss.tolist())

def run(seed,loops,device,epoch,checkpoint=None,batch_size=1024):
    import torch
    path=directory(seed,loops)
    path.mkdir(parents=True,exist_ok=True)
    pt=checkpoint or path/f'epoch{epoch}.pt'
    report=path/f'probe{epoch}.json'
    cache=path/f'pred{epoch}.npz'
    identity=dict(protocol=PROTOCOL,seed=seed,loops=loops,epoch=epoch,
                  checkpoint=digest(pt),split=digest(CACHE/'valid_idx.npy'),regularization=LAM)
    if report.exists() and cache.exists() and json.loads(report.read_text())['identity']==identity:
        print('already scored',report)
        return
    m=model_for(seed,loops,device,pt,epoch)
    train=Amazon()
    ids,valid_users=split(train)
    a=extract(m,train,ids,device,batch_size)
    yfit=train.x[ids,3]
    weights={k:sigmoid_fit(v.astype(float),yfit,LAM) for k,v in heads(a).items()}
    np.savez(path/f'heads{epoch}.npz',**{k:np.r_[w,b] for k,(w,b) in weights.items()})
    print('fitted heads before test',len(ids),flush=True)
    ds=Amazon('test')
    inputs=extract(m,ds,np.arange(len(ds.x)),device,batch_size)
    values={'raw':inputs[:,0].astype(float)}
    for k,x in heads(inputs).items():
        values[k]=np.concatenate([apply(x[i:i+8192].astype(float),weights[k]) for i in range(0,len(x),8192)])
    assert all(np.isfinite(v).all() for v in values.values())
    tmp=path/f'pred{epoch}.tmp.npz'
    np.savez(tmp,**values)
    tmp.replace(cache)
    y,u=ds.x[:,3],ds.x[:,0]
    fresh=~np.isin(u,valid_users)
    metrics={k:evaluate(y,u,v,fresh) for k,v in values.items()}
    assert weights['z_only'][0][0]>0
    assert abs(metrics['raw']['auc']-metrics['z_only']['auc'])<1.e-10
    info=dict(identity=identity,device=device,torch=str(torch.__version__),fit_rows=len(ids),test_rows=len(y),
              excluded_subset_users=int(fresh.sum()//2),metrics=metrics)
    write_json(report,info)
    print(report,{k:round(v['auc'],7) for k,v in metrics.items()})

def placements(score,pos,neg):
    def cdf(x,y):
        s=np.sort(y)
        return (np.searchsorted(s,x,'left')+np.searchsorted(s,x,'right'))/(2*len(y))
    return cdf(score[pos],score[neg])+1-cdf(score[neg],score[pos])

def summarize(epoch=2):
    OUT.mkdir(exist_ok=True,parents=True)
    results={}
    rows=[]
    for f in sorted(OUT.glob(f'L*_seed*/probe{epoch}.json')):
        r=json.loads(f.read_text())
        i=r['identity']
        assert i['protocol']==PROTOCOL and i['split']==digest(CACHE/'valid_idx.npy')
        seed,L=i['seed'],i['loops']
        assert f.parent==directory(seed,L)
        results[seed,L]=r
        for k,m in r['metrics'].items():
            rows.append(dict(seed=seed,train_loops=L,epoch=epoch,head=k,**m))
    if not rows: return set()
    dest=OUT/f'summary_epoch{epoch}.csv'
    with dest.open('w',newline='') as fp:
        writer=csv.DictWriter(fp,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    ds=Amazon('test')
    y,u=ds.x[:,3],ds.x[:,0]
    pos=np.flatnonzero(y==1)
    neg=peers({'users':u})[pos]
    comparisons={}
    for seed,L in results:
        if L==0 or (seed,0) not in results:continue
        def read(l):
            with np.load(directory(seed,l)/f'pred{epoch}.npz') as data:
                return {k:placements(data[k],pos,neg) for k in data.files}
        base=read(0)
        cur=read(L)
        def interval(v):
            delta=float(v.mean()/2)
            radius=float(1.96*v.std(ddof=1)/np.sqrt(len(v)))
            return dict(delta=delta,ci95=[delta-radius,delta+radius])
        raw=cur['raw']-base['raw']
        detail={}
        for name in cur:
            diff=cur[name]-base[name]
            detail[name]=dict(same_head=interval(diff),extra_readout_gain=interval(diff-raw),
                              gain_over_native=interval(cur[name]-cur['raw']))
            expect=results[seed,L]['metrics'][name]['auc']-results[seed,0]['metrics'][name]['auc']
            assert abs(expect-detail[name]['same_head']['delta'])<1.e-9
        comparisons[f'seed{seed}_L{L}_vs_L0']=detail
        print(seed,L,'vs 0, all449',detail['all449'],flush=True)
    write_json(OUT/f'contrasts_epoch{epoch}.json',comparisons)
    print(dest,flush=True)
    return set(results)

if __name__=='__main__':
    import torch
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--loops',type=int,required=True,choices=range(4))
    p.add_argument('--epoch',type=int,default=2)
    p.add_argument('--batch-size',type=int,default=1024)
    p.add_argument('--device',default=accelerator())
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    torch.set_num_threads(2)
    if a.smoke: smoke(a.seed,a.loops,a.device)
    else: run(a.seed,a.loops,a.device,a.epoch,a.checkpoint,a.batch_size)
