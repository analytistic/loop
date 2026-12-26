import torch
import numpy as np
from .data import AUX,get,split_masks,labels
from .forecast import predict
from .stop import show,full,rollout
from loop_policy import sigmoid_fit,apply,peers,fast_auc,select
torch.set_num_threads(2)

x=get()
train,dev=split_masks()
z=x['z']
y=labels('validation')
f=dict(np.load(AUX/'vfeat42.npz'))
s=dict(np.load(AUX/'season_validation.npz'))
a=dict(np.load(AUX/'inner_validation.npz'))
h=x['h']
pred=predict(x,variant='large')[dev]
def calibrated(m,coef=False,lam=.001):
    w,b=sigmoid_fit(m[train],y[train],lam)
    if coef: print('w:',np.round(w,3),'b',round(b,3))
    return apply(m,(w,b))
def card(ref,name=''):
    r=show(z[dev],y[dev],ref[dev],pred)
    print(name,' '.join(k+'='+str(r[k] if k=='direct' else r[k][0]) for k in ['direct','full','back','sign0.55']),flush=True)

if __name__=='__main__':
    for fields in [('pop','last','late','neg'),('pop','last','neg'),('pop',)]:
        for step in [1,4,16]:
            cols=[z[:,0],*[f[k] for k in fields],s['regular'],s['regularctx'],s['regularerrabs'],s['regularearly'],s['regularnll'],s['regularerr']]
            sim=[a[v+'R'+str(step)] for v in ['ii','ic','ci','cc']]
            c=np.column_stack(cols+sim)
            ref=calibrated(c,step==1)
            card(ref,str(fields)+' '+str(step))
    for k in ['regular','loose']:
        ss=s[k]
        print(k,np.round(np.percentile(ss,[5,25,50,75,95]),3))
