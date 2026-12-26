"""Held-out evaluation of frozen runs. Labels enter only here after saving choices."""
import json,sys
import numpy as np
from scipy.special import expit
from .data import get,labels,OUT,AUX,RUN
from loop_policy import fast_auc,peers,select

def evaluate(seed,variant):
    key=f'{seed}_{variant}'
    pfile=AUX/f'decisions{key}.npz'
    assert pfile.exists()
    routes=dict(np.load(pfile))
    refs=dict(np.load(AUX/f'anchors{seed}.npz'))
    predicted=np.load(AUX/f'forecast{key}.npy')
    x=get('test',seed)
    z=x['z']
    y=labels('test')
    mate=peers(dict(users=x['u']))
    assert (mate>=0).all() and np.all(y[mate]+y==1)
    assert np.all(x['history']==x['history'][mate])
    fresh=~np.isin(x['u'],np.load(RUN/'validation_trajectories.npz')['users'])
    pos=np.flatnonzero(y==1)
    neg=mate[pos]
    n=len(pos)
    auc=lambda s:float(fast_auc(y,s))
    sub=lambda s:float(fast_auc(y[fresh],s[fresh]))
    win=lambda s:(1+np.sign(s[pos]-s[neg]))/2
    bce=lambda s:np.logaddexp(0,s)-y*s
    fixed=[auc(s) for s in z.T]
    ref=int(np.argmax(fixed))
    b=z[:,ref]
    best=np.where(y==1,z.argmax(1),z.argmin(1))
    o=select(z,best)
    worst=np.where(y==1,z.min(1),z.max(1))
    wo=auc(worst)
    baseline=auc(b); oracle=auc(o)
    gap=oracle-baseline
    withheld=max(sub(s) for s in z.T)
    withheld_gap=sub(o)-withheld
    def influence(s):
        # A paired AUC influence per user. Half credit for ties.
        def cdf(t,v):
            u=np.sort(v)
            return .5*(np.searchsorted(u,t,'left')+np.searchsorted(u,t,'right'))/n
        r=s[pos];v=s[neg]
        return cdf(r,v)+1-cdf(v,r)
    def ci(point,values):
        err=1.96*np.std(values,ddof=1)/np.sqrt(n)
        return [float(point-err),float(point+err)]
    ib=influence(b)
    io=influence(o)
    gb=win(b)
    def record(s):
        ar=auc(s)
        gu=win(s)
        d=ar-baseline
        v=gu-gb
        inf=influence(s)
        return dict(auc=ar,delta=d,ci=ci(d,inf-ib),gauc=float(gu.mean()),
                    gauc_delta=float(v.mean()),gauc_delta_ci=ci(v.mean(),v),
                    bce=float(bce(s).mean()),withheld_auc=sub(s))
    results={};direct={}
    for j in range(4):
        routes['fixed'+str(j)]=np.full((len(y),2),j,dtype=int)
    routes['oracle']=np.column_stack([best,np.full(len(y),3)])
    # Direction known only after computing all depths: for diagnostic purposes only.
    pred3=predicted.sum(1)
    true3=z[:,3]-z[:,0]
    # This diagnostic uses y; it is not an inference policy.
    from .stop import rollout
    forced=rollout(z,100*(y-.5),predicted,'sign',.55)
    routes['label_plus_forecast']=np.column_stack([forced,forced])
    effects={}
    for tag,dc in routes.items():
        depth,consumed=dc.T
        assert (depth<=consumed).all()
        s=select(z,depth)
        row=record(s)
        frac=row['delta']/gap
        i=influence(s)
        row.update(recovery=frac, recovery_ci=ci(frac,(i-ib-frac*(io-ib))/gap),
                   withheld_recovery=(row['withheld_auc']-withheld)/withheld_gap,
                   hit=float((depth==best).mean()),loops=float(consumed.mean()),
                   switch_accuracy=(row['auc']-wo)/(oracle-wo),
                   fractions=(np.bincount(depth,minlength=4)/len(y)).tolist())
        results[tag]=row
        effects[tag]=i
    contrasts={}
    for t,l in [('em1','prior'),('em1','clock'),('em1','em0'),('em1','em4'),('em1','em16'),
                ('em1','wrong'),('em1','noclock'),('em1','em1_wait'),('em1','em1_coarse'),
                ('em1_all','em0_all'),('kernel1','kernel16'),('diffusion','kernel1'),
                ('supervised','staticfit'),('pairT','pair0'),('pairT','em1')]:
        point=results[t]['auc']-results[l]['auc']
        contrasts[t+'_minus_'+l]=dict(delta=point,ci=ci(point,effects[t]-effects[l]))
    for tag in ['em0','em1','em4','em16','prior','pure','lean','clock','wrong','kernel1','kernel16',
                'diffusion','staticfit','supervised','pair0','pairT','pairS']:
        direct[tag]=record(refs[tag])
    rng=np.random.default_rng(3352)
    for tag in ['em1','supervised','diffusion','pairT']:
        values=[]
        for _ in range(10):
            d=rng.permutation(routes[tag][:,0])
            values.append(auc(select(z,d)))
        results[tag].update(shuffled_mean=float(np.mean(values)),shuffled_sd=float(np.std(values,ddof=1)))
    groups={}
    for tag in ['prior','em0','em1','em16','wrong','supervised','pairT']:
        q=expit(refs[tag])
        groups[tag]={}
        for t in (0,1,2):
            delta=predicted[:,t:].copy()
            if t:
                residual=(z[:,t]-z[:,t-1])-predicted[:,t-1]
                delta+=.55*residual[:,None]*(.55**np.arange(delta.shape[1]))
            proxy=(q-expit(z[:,t]))*delta.sum(1)
            real=bce(z[:,t])-bce(z[:,3])
            angle=(q-expit(z[:,t]))*(z[:,3]-z[:,t])
            def detail(gg):
                return dict(n=int(gg.sum()),mean_bce_gain=float(real[gg].mean()),positive=float((real[gg]>0).mean()))
            groups[tag][t]=dict(positive=detail(proxy>0),negative=detail(proxy<=0),
                                retrospective_positive=detail(angle>0),retrospective_negative=detail(angle<=0))
    mix=np.load(AUX/'mix_test.npz')
    inn=np.load(AUX/'inner_test.npz')
    recon={k:float(mix[k].mean()) for k in mix.files if k.startswith('loss')}
    recon.update({k:float(inn[k].mean()) for k in inn.files if 'loss' in k})
    refsignal={}
    for tag in ['em0','em1','em4','em16','wrong','supervised','prior']:
        refsignal[tag]={'reference_bce':float(bce(refs[tag]).mean()),
            'weight_move':float(np.mean(np.abs(mix['mix'+tag[2:]]-mix['mix0']).sum(1))) if tag.startswith('em') else None}
    detail=dict(seed=seed,variant=variant,users=n,rows=len(y),heldout_users=int(fresh.sum()//2),
        fixed=fixed,baseline_depth=ref,baseline_auc=baseline,oracle=oracle,reverse=wo,gap=gap,
        withheld_base=withheld,withheld_gap=withheld_gap,
        forecast_r2=1-((true3-pred3)**2).sum()/((true3-true3.mean())**2).sum(),
        forecast_sign_accuracy=float((true3*pred3>0).mean()),
        reconstruction=recon,refsignal=refsignal,policies=results,contrasts=contrasts,direct=direct,groups=groups)
    (OUT/f'measure_{key}.json').write_text(json.dumps(detail,indent=2,allow_nan=False)+'\n')
    print('seed',seed,'fixed',fixed,'oracle',oracle,'sign',detail['forecast_sign_accuracy'],flush=True)
    for t in ('prior','clock','pure','em0','em1','em4','em16','wrong','kernel1','diffusion','em1_wait','em1_back','em1_all',
              'staticfit','supervised','supervised_all','pair0','pairT','pairT_all','pairS','fakepair','label_plus_forecast'):
        row=results[t]
        print(t,*(round(row[k],6) for k in ['auc','recovery','withheld_recovery','gauc_delta','hit','loops']))
    return detail

if __name__=='__main__':
    evaluate(int(sys.argv[1]),sys.argv[2])
