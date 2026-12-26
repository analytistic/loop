"""Post-hoc matched controls for the explicit EM update and temporal trend."""
import numpy as np
import json
from .data import get,labels,AUX,OUT
from loop_policy import select,peers,fast_auc
from .stop import rollout,full

def main(seed=42):
    x=get('test',seed); z=x['z']
    prior=np.load(AUX/f'anchors{seed}.npz')
    s=np.load(AUX/'season_test.npz')
    mix=np.load(AUX/'mix_test.npz')
    # Keep all the historical values, and only replace the fitted slope by zero.
    loc=s['regular']
    avg=s['regularavg']
    a=np.load(AUX/'season.npz')['regular']
    u,j=np.nonzero(x['history'][:,0])
    err=a[x['history'][u,0,j]]-avg[u]
    std=np.sqrt((np.bincount(u,weights=err*err)+.05)/(x['n']+1))
    gap=loc-avg
    new=-np.abs(gap)-1.7*np.maximum(-gap,0)+.05*(-np.log(std)-.5*(gap/std)**2)
    old=-s['regularerrabs']-1.7*s['regularearly']+.05*s['regularnll']
    base=prior['em0']
    signals={'mean_fixed':base+new-old,'slope_fixed':base,'mean_em':prior['em1']+new-old,'slope_em':prior['em1']}
    # Remove user-specific slope, while preserving the average slope by length.
    # Residual scales use only unordered history dispersion for this control.
    from .data import train_sequences
    hist,_,_=train_sequences()
    row,col=np.nonzero(hist)
    lengths=np.bincount(row,minlength=len(hist)).clip(1)
    mid=(col+.5)/lengths[row]-.5
    slopes=np.bincount(row,weights=a[hist[row,col]]*mid,minlength=len(hist))/(np.bincount(row,weights=mid**2,minlength=len(hist))+.25)
    def bins(n):return np.minimum(n,25)
    group=bins(lengths[1:])
    expected=np.bincount(group,weights=slopes[1:])/np.bincount(group).clip(1)
    gl=expected[bins(x['n'])]
    rng=np.random.default_rng(6172)
    assigned=np.empty_like(avg)
    users,first,g=np.unique(x['u'],return_index=True,return_inverse=True)
    for length in np.unique(bins(x['n'])):
        ids=np.flatnonzero(bins(x['n'][first])==length)
        random=rng.permutation(ids)
        assigned[first[ids]]=s['regularbeta'][first[random]]
    random=assigned[first[g.ravel()]]
    for name,beta in [('population',gl),('swapped',random),('user_same_noise',s['regularbeta'])]:
        offset=gap-(.5+.5/x['n'])*beta
        term=-np.abs(offset)-1.7*np.maximum(-gap,0)+.05*(-np.log(std)-.5*(offset/std)**2)
        signals[name]=prior['em1']+term-old
        if name=='population':
            signals['population_fixed']=prior['em0']+term-old
    pred=np.load(AUX/f'forecast{seed}_large.npy')
    depth={k:rollout(z,v,pred,'sign',.55) for k,v in signals.items()}
    assert np.array_equal(depth['slope_em'],np.load(AUX/f'decisions{seed}_large.npz')['em1'][:,0])
    y=labels('test')
    pos=np.flatnonzero(y==1)
    neg=peers(dict(users=x['u']))[pos]
    base_auc=max(fast_auc(y,t) for t in z.T)
    headroom=fast_auc(y,np.where(y,z.max(1),z.min(1)))-base_auc
    report={}
    def inf(v):
        def rank(p,q):
            b=np.sort(q)
            return (np.searchsorted(b,p,side='left')+np.searchsorted(b,p,side='right'))/(2*len(q))
        a,b=v[pos],v[neg]
        return rank(a,b)+1-rank(b,a)
    ref=select(z,depth['slope_em'])
    a_ref=fast_auc(y,ref)
    b_ref=inf(ref)
    for k,v in signals.items():
        score=select(z,depth[k])
        diff=a_ref-fast_auc(y,score)
        err=1.96*(b_ref-inf(score)).std(ddof=1)/np.sqrt(len(pos))
        report[k]=dict(auc=float(fast_auc(y,score)),recovery=float((fast_auc(y,score)-base_auc)/headroom),
            primary_minus_control=float(diff),ci=[float(diff-err),float(diff+err)],
            depth_diff=float(np.mean(depth[k]!=depth['slope_em'])),direct=float(fast_auc(y,v)))
    (OUT/f'update_effect_{seed}.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=1))
if __name__=='__main__':
    import sys
    main(int(sys.argv[1]) if len(sys.argv)>1 else 42)
