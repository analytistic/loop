"""Frozen experiment. Finish routing before reading any test labels."""
import hashlib
from loop_policy import *

def routes():
    spec=json.loads((OUT/'frozen.json').read_text())
    for key,path in [('projections',OUT/'projections.npz'),('checkpoint',RUN/'best.pt'),('source',ROOT/'loop_policy.py')]:
        assert hashlib.sha256(path.read_bytes()).hexdigest()==spec[key]
    params=np.load(OUT/'projections.npz')
    params={k:(params[k+'_w'],params[k+'_b']) for k in ['drift','meta','linear','rich']}
    x=data('test')
    z=x['logits'].astype(np.float64)
    p=x['probabilities'].astype(np.float64)
    f=meta('test',x)
    h=np.load(OUT/'test_prefix.npy',mmap_mode='r')
    peer=peers(x)
    assert (peer>=0).all()
    # Compact linear maps can be evaluated in chunks on a streaming batch.
    drift=apply(h,params['drift'])
    probs={}
    depth={}
    anchors={}
    diag={}
    for name,anchor in make_anchors(z[:,0],h,f,peer,params):
        assert name in spec['controls']
        probs[name+'_direct']=expit(anchor)
        ref=expit(anchor)
        signal=ref[:,None]*z-np.logaddexp(0,z)
        inc=np.diff(signal,axis=1)>0
        signs=(np.diff(z,axis=1) * (anchor[:,None]-z[:,:-1]))>0
        diag[name]=dict(first_step_towards=float(signs[:,0].mean()),
                        first_step_improved=float(inc[:,0].mean()),
                        single_peak=float((~((~inc[:,:-1]) & inc[:,1:]).any(1)).mean()))
        anchors[name]=anchor
        for variant,d,k in choices(z,anchor):
            assert variant in spec['modes'] and np.all(d<=k)
            tag=name+'_'+variant
            probs[tag]=select(p,d)
            depth[tag]=(d.astype(np.int8),k.astype(np.int8))
            if name in spec['gate'] and variant in ['strict','backtrack']:
                gate=(anchor-z[:,0])*drift[:,0]>0
                tag=name+'_gate_'+variant
                depth[tag]=(d*gate,k*gate)
                probs[tag]=select(p,d*gate)
            if variant=='backtrack':
                diag[name]['agrees_with_proxy_fullscan']=float((d==signal.argmax(1)).mean())
                diag[name]['mean_rollback']=float((d<k).mean())
    assert all(t in depth for t in spec['focal'])
    np.savez(OUT/'decisions.npz',**{tag:np.column_stack(v).astype('i1') for tag,v in depth.items()})
    return spec,probs,depth,x,diag,drift,anchors,f


def metrics(spec,probs,depth,x,diag,drift,anchors,meta):
    # Only the evaluator reads the test outcomes.
    y=np.load(RUN/'test_trajectories.npz')['labels'].astype(int)
    z=x['logits'].astype(np.float64)
    p=x['probabilities'].astype(np.float64)
    u=x['users']
    mate=peers(x)
    assert np.all(y[mate]+y==1)
    vals=data('validation')
    fresh=~np.isin(u,vals['users'])
    assert np.all(fresh==fresh[mate])
    pos=y==1
    neg=mate[pos]
    n=int(pos.sum())
    def win(s):
        return (1.+np.sign(s[pos]-s[neg]))*.5
    def influence(s):
        # Cluster the positive and negative contributions at the user level.
        a,b=s[pos],s[neg]
        def f(t,v):
            w=np.sort(v)
            return (np.searchsorted(w,t,side='left')+np.searchsorted(w,t,side='right'))/(2*n)
        return f(a,b)+1-f(b,a)
    def interval(d,point):
        r=1.96*float(d.std(ddof=1))/np.sqrt(n)
        return [float(point-r),float(point+r)]
    def bce(s):
        v=np.clip(s.astype(float),1e-7,1-1e-7)
        return float(-.5*(np.log(v[pos]).mean()+np.log1p(-v[neg]).mean()))
    oracle=np.where(y==1,p.max(1),p.min(1))
    ref=spec['reference_depth']
    base=p[:,ref]
    base_auc=fast_auc(y,base)
    high_auc=fast_auc(y,oracle)
    headroom=high_auc-base_auc
    gbase=win(base).mean()
    gmax=win(oracle).mean()
    ibase=influence(base)
    ihigh=influence(oracle)
    sub_y=y[fresh]
    def sub_auc(s):
        return float(fast_auc(sub_y,s[fresh]))
    sub_base=sub_auc(base)
    sub_gain=sub_auc(oracle)-sub_base
    baselines={f'fixed{t}':p[:,t] for t in range(4)}
    baselines['oracle']=oracle
    result={}
    for name,s in {**baselines,**probs}.items():
        auc=float(fast_auc(y,s))
        gauc=float(win(s).mean())
        gap=auc-base_auc
        ratio=gap/headroom
        row=dict(auc=auc,gauc=gauc,bce=bce(s),delta=float(gap),gauc_delta=float(gauc-gbase),
                 disjoint_auc=sub_auc(s))
        if not name.endswith('_direct'):
            row.update(recovery=float(ratio),gauc_recovery=float((gauc-gbase)/(gmax-gbase)),
                       disjoint_recovery=float((row['disjoint_auc']-sub_base)/sub_gain))
        if name in depth:
            d,k=depth[name]
            row.update(mean_compute=float(k.mean()),mean_returned=float(d.mean()),
                       cost_histogram=np.bincount(k,minlength=4).tolist(),
                       return_histogram=np.bincount(d,minlength=4).tolist())
        if name in spec['focal'] or name.endswith('_direct') or name in ['rich_fullscan','pair_fullscan']:
            diff=influence(s)-ibase
            assert abs(diff.mean()/2-gap)<1e-10
            row['delta_ci95']=interval(diff,gap)
            row['gauc_delta_ci95']=interval(win(s)-win(base),gauc-gbase)
            if name in depth:
                row['recovery_ci95']=interval((diff-ratio*(ihigh-ibase))/headroom,ratio)
                rng=np.random.default_rng(156)
                random=[float(fast_auc(y,select(p,rng.permutation(d)))) for _ in range(spec['random_permutations'])]
                row.update(shuffled_auc=float(np.mean(random)),gain_over_shuffled=float(auc-np.mean(random)))
        result[name]=row
    dz=np.diff(z,axis=1)
    loss=np.logaddexp(0,z)-y[:,None]*z
    # Does a *proxy* improvement at the first step predict actual held-out
    # improvement from depth 1 to 3? No future scores enter the split.
    for name,a in anchors.items():
        risk=np.logaddexp(0,z)-expit(a)[:,None]*z
        go=risk[:,1]<risk[:,0]
        for title,sel in [('go',go),('stop',~go)]:
            dg=loss[sel,1]-loss[sel,3]
            diag[name][title]=dict(n=int(sel.sum()),future_bce_gain=float(dg.mean()),
                                   fraction_better=float((dg>0).mean()),
                                   last_bce_gain=float((loss[sel,0]-loss[sel,1]).mean()))
    info=dict(results=result,n=len(y),disjoint_n=int(fresh.sum()),users=n,
              primary_depth=ref,diagnostic=diag,mean_delta=float(dz.mean()),
              positive_next_step_alignment=(dz[:,:-1]*dz[:,1:]>0).mean(0).tolist(),
              absolute_direction_agreement=float((np.sign(dz[:,0])==np.sign(drift[:,0])).mean()),
              step_corr=np.corrcoef(dz.T).tolist(),
              mae_predicted_delta=float(np.mean(np.abs(dz[:,0]-drift[:,0]))))
    return info


def export_table(res):
    import csv
    keys=['auc','gauc','bce','mean_compute','mean_returned','delta','recovery','gauc_delta',
          'shuffled_auc','gain_over_shuffled','disjoint_auc','disjoint_recovery']
    with (OUT/'policy_table.csv').open('w') as file:
        writer=csv.writer(file)
        writer.writerow(['policy',*keys,'recovery_ci95_low','recovery_ci95_high'])
        for name,r in res['results'].items():
            vals=[r.get(k,'') for k in keys]
            if name.startswith('fixed'):
                vals[3:5]=[int(name[-1])]*2
            if name.endswith('_direct'):
                vals[3]=0
            writer.writerow([name,*vals,*r.get('recovery_ci95',['',''])])
            print(f"{name:28s} auc {r['auc']:.7f} gauc {r['gauc']:.7f} gain {r['delta']:+.7f}")


if __name__=='__main__':
    bundle=routes()
    print('All policy outputs fixed. Scoring.')
    res=metrics(*bundle)
    (OUT/'metrics.json').write_text(json.dumps(res,indent=2,allow_nan=False)+'\n')
    export_table(res)
