"""Select an exit once at entry. Calibrate a loop price using unlabeled development traffic."""
import json,sys
import numpy as np
from scipy.special import expit
from loop_policy import fast_auc,select,peers
from .data import get,labels,OUT,AUX,split_masks
from . import forecast

BUDGETS=(.1,.25,.5,1.)

def gains(zero,ref,deltas):
    """Forecast reduction in cross-entropy against the reference for every depth."""
    move=np.cumsum(deltas,axis=1)
    value=expit(ref[:,None])*move-np.log1p(expit(zero[:,None])*np.expm1(move))
    return np.column_stack([np.zeros(len(zero)),value])

def choose(value,price):
    return np.argmax(value-price*np.arange(value.shape[1]),axis=1)

def calibrate(value,budget):
    # The shallowest maximizer receives the tie. Expected cost decreases with price.
    if choose(value,0.).mean()<=budget: return 0.
    lo,hi=0.,float(value.max())+1.e-10
    for _ in range(40):
        mid=.5*(lo+hi)
        if choose(value,mid).mean()>budget:lo=mid
        else:hi=mid
    return hi

def anchors(x,split,seed):
    # Load only the same ingredients used at entry in the main study.
    f=np.load(AUX/(('vfeat' if split=='validation' else 'tfeat')+str(seed)+'.npz'))
    s=np.load(AUX/f'season_{split}.npz')
    r=np.load(AUX/f'mix_{split}.npz')
    par=np.load(AUX/f'params{seed}.npz')
    base=.6*x['z'][:,0]+.2*(f['pop']+f['last'])+.35*f['neg']+.4*s['regular']+1.4*s['regularctx']
    clk=-s['regularerrabs']-1.7*s['regularearly']+.05*s['regularnll']
    return dict(em1=base+clk+.65*r['gain1'],clock=base+clk+.65*par['gain_mean'])

def main(seed):
    v=get('validation',seed)
    _,dev=split_masks()
    pred=forecast.predict(v,seed,'large')
    policy={}
    for k,a in anchors(v,'validation',seed).items():
        value=gains(v['z'][dev,0],a[dev],pred[dev])
        for cap in (1,3):
            g=value[:,:cap+1]
            for budget in [x for x in BUDGETS if x<cap]+[None]:
                price=calibrate(g,budget) if budget else 0.
                d=choose(g,price)
                name=f'{k}_{cap}_{budget or "free"}'
                policy[name]=dict(reference=k,cap=cap,budget=budget,price=price,dev_loops=float(d.mean()))
    np.savez(AUX/f'prices{seed}.npz',**{k:r['price'] for k,r in policy.items()})
    x=get('test',seed)
    pred=forecast.predict(x,seed,'large')
    entry=anchors(x,'test',seed)
    saved=np.load(AUX/f'anchors{seed}.npz')
    plans={}
    for tag,a in entry.items():
        np.testing.assert_allclose(a,saved[tag],atol=1.e-10,rtol=1.e-10)
        value=gains(x['z'][:,0],a,pred)
        for key,r in policy.items():
            if r['reference']==tag:
                plans[key]=choose(value[:,:r['cap']+1],r['price'])
    np.savez(AUX/f'plans{seed}.npz',**plans)
    y=labels('test')
    z=x['z']
    pos=np.flatnonzero(y==1)
    neg=peers(dict(users=x['u']))[pos]
    def auc(s):return float(fast_auc(y,s))
    def gauc(s):return float(.5*(1+np.sign(s[pos]-s[neg]).mean()))
    def placement(s):
        def cdf(a,b):
            b=np.sort(b)
            return (np.searchsorted(b,a,'left')+np.searchsorted(b,a,'right'))/(2*len(b))
        return cdf(s[pos],s[neg])+1-cdf(s[neg],s[pos])
    best=int(np.argmax([auc(col) for col in z.T]))
    base=auc(z[:,best])
    control=placement(z[:,best])
    gap=auc(np.where(y,z.max(1),z.min(1)))-base
    rng=np.random.default_rng(321)
    for tag,r in policy.items():
        d=plans[tag]
        s=select(z,d)
        rand=np.mean([auc(select(z,rng.permutation(d))) for _ in range(4)])
        margin=1.96*float((placement(s)-control).std(ddof=1))/np.sqrt(len(pos))
        delta=auc(s)-base
        r.update(loops=float(d.mean()),frac=(np.bincount(d,minlength=4)/len(y)).tolist(),
            auc=auc(s),recovery=(auc(s)-base)/gap,random_auc=float(rand),
            delta=delta,delta_ci=[delta-margin,delta+margin],
            delta_vs_zero=auc(s)-auc(z[:,0]),gauc=gauc(s),gauc_delta=gauc(s)-gauc(z[:,best]))
        print(tag,'price %.6f loops %.3f auc %.6f rec %.2f%% GAUC %+f'%
              (r['price'],r['loops'],r['auc'],100*r['recovery'],r['gauc_delta']))
    report=dict(seed=seed,baseline_depth=best,baseline_auc=base,gap=gap,users=len(pos),
                development_users=int(dev.sum()//2),policies=policy)
    (OUT/f'budget_{seed}.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main(int(sys.argv[1]) if len(sys.argv)>1 else 42)
