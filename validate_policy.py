from loop_policy import *

x=data('validation')
X=np.load(OUT/'validation_prefix.npy')
f=meta('validation',x)
z=x['logits'].astype(float)
y=np.load(RUN/'validation_trajectories.npz')['labels']
fit,dev=split_users(x)
peer=peers(x)
dev=dev&(peer>=0)
i=np.arange(len(y))
def run(s,score,d=None):
    print(f'{s:32s}',round(fast_auc(y[dev],score[dev]),7), round(float(np.mean(d[dev])),2) if d is not None else '-')
for j in range(4): run(f'fixed{j}',z[:,j])
run('oracle',np.where(y,z.max(1),z.min(1)))
print('fit/dev',fit.sum(),dev.sum())
for reg in [1,.1,.01,.001,.0001,.00001]:
    w=fit_drift(X[fit],np.diff(z,axis=1)[fit],reg)
    m=apply(X,w)
    print('reg',reg,'corr',np.round([np.corrcoef(np.diff(z[dev],axis=1)[:,t],m[dev,t])[0,1] for t in range(3)],3),'sign',np.mean(np.sign(m[dev,0])==np.sign(z[dev,1]-z[dev,0])))
w=fit_drift(X[fit],np.diff(z,axis=1)[fit],.001)
m=apply(X,w)
for name,q in [('delta',-z[:,0]),('shrink',.93*z[:,0]),('noise',z[:,0]+f[:,0]),('pair',z[:,0]-z[peer,0]),('meta0',None),('meta1',None),('h0',None)]:
    if q is None:
        D={'meta0':np.c_[z[:,0],f],'meta1':np.c_[z[:,:2],f],'h0':np.c_[z[:,0],f,X]}[name]
        params=sigmoid_fit(D[fit],y[fit],.003 if name=='h0' else .0001)
        q=apply(D,params)
        print('w',np.round(params[0][:9],4))
    run(name+' direct',q)
    for mode in ['sign','bce']:
        d=causal_stop(z,q,mode=mode)
        run(name+' '+mode,select(z,d),d)
        if name!='meta1':
            dd=np.where(m[:,0]*(q-z[:,0])>0,d,0)
            run(name+' filter '+mode,select(z,dd),dd)
    if name!='meta1':
        d=np.where((q-z[:,0])*m.sum(1)>0,3,0)
        run(name+' predicted 0 or 3',select(z,d),d)
    k=np.abs(z-q[:,None]).argmin(1)
    run(name+' hindsight',select(z,k))
    # Use first movement to decide 1/3. Accept a single rollback on first probe as second option.
    d=np.where((z[:,1]-z[:,0])*(q-z[:,1])>0,3,1)
    run(name+' 1or3',select(z,d),d)
    rb=np.where((z[:,1]-z[:,0])*(q-z[:,1])>0,3,0)
    run(name+' 1or3 backtrack',select(z,rb),d)
