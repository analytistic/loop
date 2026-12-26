"""Follow-up exploratory control with a stronger shallow head. New scores,
so we compare with its own no-loop and one-loop baselines, never the old Oracle.
"""
from loop_policy import *


def zero_inputs(split):
    x=data(split)
    h=np.load(OUT/f'{split}_prefix.npy',mmap_mode='r')
    f=meta(split,x)
    return x,h,f


def heads(split):
    x,h,f=zero_inputs(split)
    params=np.load(OUT/'readout_parameters.npz')
    a=np.empty(len(h),float)
    b=np.empty_like(a)
    for start in range(0,len(h),16384):
        k=slice(start,start+16384)
        x0=np.c_[x['logits'][k,0],f[k],h[k]]
        a[k]=x0@params['rich0_w']+params['rich0_b']
        b[k]=x0@params['increments1_w'][:-1]+params['increments1_b']
    return x,h,a,b,float(params['increments1_w'][-1])


def freeze():
    x,h,a,b,w=heads('validation')
    dz=np.diff(x['logits'][:,:2].astype(float),axis=1)[:,0]
    # Train a linear predictor of the score update using no click label.
    weights=np.load(OUT/'projections.npz')
    expected=b-a+w*(h@weights['drift_w'][:,0]+weights['drift_b'][0])
    d=b-a+w*dz
    p=expit(a)
    # Estimate the second moment by conditioning on two quantities observable
    # at depth 0. No extra click labels are used to fit the gate.
    qb=np.quantile(np.abs(a),np.arange(1,11)/11)
    eb=np.quantile(np.abs(expected),np.arange(1,8)/8)
    cell=np.searchsorted(qb,np.abs(a))*8+np.searchsorted(eb,np.abs(expected))
    count=np.bincount(cell,minlength=88)
    m2=(np.bincount(cell,weights=d*d,minlength=88)+50*np.mean(d*d))/(count+50)
    signal=p*(1-p)*m2[cell]/2
    cfg=dict(qb=qb.tolist(),eb=eb.tolist(),m2=m2.tolist(),weight=w)
    cfg['policies']={}
    for rate in [.25,.5,.75]:
        cfg['policies'][str(rate)]=dict(unc=float(np.quantile(p*(1-p),1-rate)),
                                         voi=float(np.quantile(signal,1-rate)))
    (OUT/'incremental_frozen.json').write_text(json.dumps(cfg,indent=2)+'\n')
    return cfg


def routes(cfg):
    x,h,a,b,w=heads('test')
    weights=np.load(OUT/'projections.npz')
    expected=b-a+w*(h@weights['drift_w'][:,0]+weights['drift_b'][0])
    cell=np.searchsorted(cfg['qb'],np.abs(a))*8+np.searchsorted(cfg['eb'],np.abs(expected))
    p=expit(a)
    signal=p*(1-p)*np.array(cfg['m2'])[cell]/2
    masks={}
    for rate,opt in cfg['policies'].items():
        masks['unc_'+rate]=p*(1-p)>opt['unc']
        masks['voi_'+rate]=signal>opt['voi']
    np.savez(OUT/'incremental_decisions.npz',**masks)
    # Apply a fixed action mask to stored scores only after all decisions are made.
    updated=b+w*(x['logits'][:,1].astype(float)-x['logits'][:,0])
    pred=np.load(OUT/'readout_logits.npz')
    np.testing.assert_allclose(a,pred['rich0'],atol=1e-5)
    np.testing.assert_allclose(updated,pred['increments1'],atol=1e-5)
    return x,expit(a),expit(updated),masks


def measure(x,a,b,masks):
    y=np.load(RUN/'test_trajectories.npz')['labels']
    pos=y==1
    neg=peers(x)[pos]
    n=pos.sum()
    def gauc(s):
        return float(.5+.5*np.sign(s[pos]-s[neg]).mean())
    def effect(s):
        def f(t,v):
            w=np.sort(v)
            return (np.searchsorted(w,t,'left')+np.searchsorted(w,t,'right'))/(2*n)
        return f(s[pos],s[neg])+1-f(s[neg],s[pos])
    base=fast_auc(y,a)
    gain=fast_auc(y,b)-base
    ia,ib=effect(a),effect(b)
    def interval(s,d):
        r=1.96*s.std(ddof=1)/np.sqrt(n)
        return [float(d-r),float(d+r)]
    out={}
    for name,d in masks.items():
        s=np.where(d,b,a)
        delta=fast_auc(y,s)-base
        rng=np.random.default_rng(42)
        auc=[]
        for _ in range(10):
            shift=rng.permutation(d)
            auc.append(fast_auc(y,np.where(shift,b,a)))
        diff=effect(s)-ia
        assert abs(diff.mean()/2-delta)<1e-10
        ratio=delta/gain
        out[name]=dict(auc=float(base+delta),gauc=gauc(s),mean_loops=float(d.mean()),
                       delta=float(delta),delta_ci95=interval(diff,delta),
                       retained=float(ratio),retained_ci95=interval((diff-ratio*(ib-ia))/gain,ratio),
                       shuffled=float(np.mean(auc)),gain_over_random=float(delta+base-np.mean(auc)))
        print(name,out[name])
    result=dict(zero=float(base),one=float(base+gain),zero_gauc=gauc(a),one_gauc=gauc(b),results=out)
    (OUT/'incremental_results.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    measure(*routes(freeze()))
