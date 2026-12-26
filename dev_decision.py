from loop_policy import *

x=data('validation')
fit,dev=split_users(x)
params=config_fit(fit)
dev&=peers(x)>=0
v={k:a[dev] for k,a in x.items()}
peer=peers(v)
z=v['logits'].astype(float)
q0=z[:,0]
f=meta('validation',x)[dev]
h=np.load(OUT/'validation_prefix.npy',mmap_mode='r')[dev]
y=np.load(RUN/'validation_trajectories.npz')['labels'][dev]
base=max(fast_auc(y,a) for a in z.T)
oracle=fast_auc(y,np.where(y,z.max(1),z.min(1)))
m=apply(h,params['drift'])
def score(d,k):
    pred=select(z,d)
    return [round(100*(fast_auc(y,pred)-base)/(oracle-base),1), round(float(np.mean(k)),2)]
out={}
print('dev fixed,oracle',base,oracle)
for name,a in make_anchors(q0,h,f,peer,params):
    r={}
    r['direct_auc']=float(fast_auc(y,a))
    for mode,d,k in choices(z,a):
        r[mode]=score(d,k)
        if mode in ('strict','backtrack'):
            mask=(a-q0)*m[:,0]>0
            r['gate_'+mode]=score(d*mask,k*mask)
    out[name]=r
    print(name,r)
(OUT/'dev_decisions.json').write_text(json.dumps(dict(best=base,oracle=oracle,results=out),indent=2)+'\n')
