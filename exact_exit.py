"""Audit actual stopping at a label-oracle depth and evaluate causal alternatives.

No new click supervision. Offline dynamics on one partition of the validation
users, stopping table on the other. Test labels are loaded after decisions.
"""
from pathlib import Path
import json
import numpy as np
from scipy.special import expit
from loop_policy import RUN,OUT as POLICY,split_users,data,fit_drift,fast_auc,select

OUT=RUN.parent/'exact_exit'
OUT.mkdir(exist_ok=True)


def fit():
    x=data('validation')
    z=x['logits'].astype(float)
    h=np.load(POLICY/'validation_prefix.npy',mmap_mode='r')
    fit_idx,table_idx=split_users(x)
    params={}
    for t in range(3):
        X=np.c_[h[fit_idx],z[fit_idx,:t+1]]
        Y=z[fit_idx,t+1:]-z[fit_idx,t:t+1]
        w,b=fit_drift(X,Y,.001)
        params[f'w{t}']=w
        params[f'b{t}']=b
    # Use the frozen model's probability as a soft label for validation
    # trajectories. No true label enters this auxiliary objective.
    z=z[table_idx]
    h=h[table_idx]
    q=expit(z[:,3])
    idx=np.arange(4)[None,:]
    reward=(z.argmax(1)[:,None]==idx)*q[:,None]+(z.argmin(1)[:,None]==idx)*(1-q[:,None])
    for mode in ('scores','drift'):
        stop=np.full(len(z),3,dtype=int)
        for t in (2,1,0):
            groups=cell(z[:,:t+1],h,params,mode)
            # Compare stopping now with running the downstream policy.
            advantage=reward[:,t]-select(reward,stop)
            counts=np.bincount(groups,minlength=1024)
            summed=np.bincount(groups,weights=advantage,minlength=1024)
            table=(summed>0)&(counts>=15)
            params[f'{mode}{t}']=table
            stop[table[groups]]=t
        print('validation estimated hit',mode,select(reward,stop).mean(),'steps',stop.mean())
    np.savez(OUT/'rule.npz',**params)
    return params,dict(dynamics_users=len(np.unique(x['users'][fit_idx])),table_users=len(np.unique(x['users'][table_idx])))


def forecast(prefix,h,params):
    t=prefix.shape[1]-1
    return np.c_[h,prefix]@params[f'w{t}']+params[f'b{t}']


def cell(prefix,h,params,mode):
    t=prefix.shape[1]-1
    current=prefix[:,t]
    sign=np.where(current>=0,1,-1)
    conf=np.searchsorted([.5,1.5,3],np.abs(current))
    if t==0:
        edge=np.zeros(len(current),int)
    else:
        margin=sign[:,None]*(current[:,None]-prefix[:,:t])
        edge=np.where(margin.min(1)>0,1,np.where(margin.max(1)<0,2,0))
    if mode=='drift':
        f=forecast(prefix,h,params)
        feature=sign*(f[:,0]+f[:,-1])/2
    else:
        feature=sign*(current-prefix[:,max(t-1,0)])
    bucket=np.searchsorted([-.10,-.04,-.015,0,.015,.04,.10],feature)
    return (conf*3+edge)*8+bucket


def execute(z,h,params,mode):
    n=len(z)
    stop=np.full(n,3,dtype=np.int8)
    active=np.arange(n)
    for t in range(3):
        if len(active)==0:
            break
        prefix=z[active,:t+1]
        chunk=h[active] if mode!='scores' else None
        if mode=='endpoints':
            should_stop=prefix[:,0]*forecast(prefix,chunk,params)[:,-1]<=0
            stop[active[should_stop]]=0
            break
        groups=cell(prefix,chunk,params,mode)
        should_stop=params[f'{mode}{t}'][groups]
        stop[active[should_stop]]=t
        active=active[~should_stop]
    return stop


def decisions(params):
    x=data('test')
    z=x['logits'].astype(float)
    h=np.load(POLICY/'test_prefix.npy',mmap_mode='r')
    routes={}
    for mode in ('scores','endpoints','drift'):
        d=execute(z,h,params,mode)
        alternate=z.copy()
        alternate[np.arange(4)[None,:]>d[:,None]]=999.
        assert np.array_equal(execute(alternate,h,params,mode),d)
        routes[mode]=d
    np.savez(OUT/'stopping_depth.npz',**routes)
    return routes,x


def evaluate(routes,x,partitions):
    p=x['probabilities']
    y=np.load(RUN/'test_trajectories.npz')['labels']
    c=np.clip(p,1e-7,1-1e-7)
    loss=-np.where(y[:,None],np.log(c),np.log(1-c))
    oracle=loss.argmin(1)
    vusers=np.unique(data('validation')['users'])
    fresh=~np.isin(x['users'],vusers)
    n=len(oracle)
    base=(oracle==0)
    assert (x['users'][::2]==x['users'][1::2]).all()
    assert len(np.unique(x['users']))==n//2
    result={}
    def compare(name,d,t):
        assert ((d>=0)&(d<=t)&(t<=3)).all()
        on_time=t==oracle
        right=d==oracle
        success=on_time&right
        gap=success.astype(float)-base
        # Cluster the two outcomes of the same user.
        se=gap.reshape(-1,2).mean(1).std(ddof=1)/np.sqrt(n//2)
        hist=np.bincount(4*oracle+t,minlength=16).reshape(4,4)
        regret=select(loss,d)-loss.min(1)
        out=dict(returned_correct=float(right.mean()),stopped_correct=float(on_time.mean()),
                 exact=float(success.mean()),early=float((t<oracle).mean()),late=float((t>oracle).mean()),
                 mean_loops=float(t.mean()),mean_regret=float(np.mean(regret,dtype=float)),
                 auc=float(fast_auc(y,select(p,d).astype(float))),disjoint_exact=float(success[fresh].mean()),
                 improvement_ci_vs_zero=[float(gap.mean()+s*1.96*se) for s in (-1,1)],
                 near_equal=float((regret<.001).mean()),oracle_by_stop=hist.tolist(),
                 output_depth_counts=np.bincount(d,minlength=4).tolist())
        result[name]=out
        print(name, 'exact %.4f stop %.4f returned %.4f time %.3f auc %.7f regret %.6f'%(out['exact'],out['stopped_correct'],out['returned_correct'],out['mean_loops'],out['auc'],out['mean_regret']))
    for t in range(4):
        d=np.full(n,t)
        compare('fixed'+str(t),d,d)
    old=np.load(POLICY/'decisions.npz')
    for name in ['rich_strict','rich_backtrack','rich_gate_strict','rich_gate_backtrack','pair_strict','pair_backtrack','sampling_strict']:
        d,t=old[name].T
        compare(name,d,t)
    for name,d in routes.items():
        compare(name,d,d)
    report=dict(n=n,partitions=partitions,disjoint_n=int(fresh.sum()),oracle_counts=np.bincount(oracle).tolist(),
                oracle_ties=int(((loss==loss.min(1,keepdims=True)).sum(1)>1).sum()),results=result)
    (OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    params,partitions=fit()
    evaluate(*decisions(params),partitions)
