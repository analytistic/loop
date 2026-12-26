"""Verify prefix causality and the one-dimensional projection claim."""
from loop_policy import *

def main():
    decisions=np.load(OUT/'decisions.npz')
    x=data('test')
    peer=peers(x)
    z=x['logits'].astype(float)
    h=np.load(OUT/'test_prefix.npy',mmap_mode='r')
    params=np.load(OUT/'projections.npz')
    f0=meta('test',x)
    par={name:(params[name+'_w'],params[name+'_b']) for name in ('rich','meta','linear')}
    y=np.load(RUN/'test_trajectories.npz')['labels']
    assert (peer==(np.arange(len(z))^1)).all()
    loss=np.logaddexp(0,z)-y[:,None]*z
    checks={}
    for name,anchor in make_anchors(z[:,0],h,f0,peer,par):
        d,c=walk(z,anchor,True)
        assert np.array_equal(decisions[name+'_backtrack'],np.c_[d,c])
        altered=z.copy()
        for j in (2,3):
            altered[c<j,j]=1000
        dd,cc=walk(altered,anchor,True)
        assert np.array_equal(c,cc) and np.array_equal(d,dd)
        r=expit(anchor)[:,None]*z-np.logaddexp(0,z)
        mono=(np.diff(z,axis=1)>0).all(1)|(np.diff(z,axis=1)<0).all(1)
        assert (r[mono].argmax(1)==d[mono]).all()
        checks[name]={'unseen_suffix_unchanged':True,'monotone_paths':int(mono.sum()),'agreement_on_monotone':True}
        for j in (1,2):
            go=r[:,j]>r[:,j-1]
            future=loss[:,j]-loss[:,3]
            def se(sel):
                v=np.where(sel,(future-future[sel].mean())/sel.sum(),0)
                return np.linalg.norm(v.reshape(-1,2).sum(1))
            checks[name][f'from_{j}']={k:dict(mean=float(future[sel].mean()),se=float(se(sel))) for k,sel in [('go',go),('stop',~go)]}
    (OUT/'checks.json').write_text(json.dumps(checks,indent=2)+'\n')

if __name__=='__main__':
    main()
