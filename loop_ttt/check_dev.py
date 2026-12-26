from .data import AUX,get,split_masks,labels
from .forecast import predict
from .stop import show
from loop_policy import sigmoid_fit,apply,peers
import numpy as np
import torch
torch.set_num_threads(2)
x=get()
t,d=split_masks()
z=x['z']
y=labels('validation')
f=dict(np.load(AUX/'vfeat42.npz'))
feat=np.column_stack(list(f.values()))
def calibrated(m):
    return apply(m,sigmoid_fit(m[t],y[t],.001))
h=x['h']
pair=peers(dict(users=x['u']))
pred=predict(x,variant='large')[d]
a0=calibrated(np.c_[z[:,0],h,feat])
ps={'rich':a0,'richpair':a0-a0[pair],'pair':z[:,0]-z[pair,0],
    'simple':calibrated(np.c_[z[:,0],feat]),
    'regular':calibrated(np.c_[z[:,0],h]),
    'y':(y-.5)*100}
for k,a in ps.items():
    print(k,show(z[d],y[d],a[d],pred))
