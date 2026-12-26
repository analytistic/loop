"""Development diagnostics. This script never evaluates the original test split."""
import numpy as np
from loop_policy import fast_auc,select
from .data import get,split_masks,labels,AUX
from .fast import make
from scipy.special import expit

def card(z,y,score):
    Z=z.astype(float)
    base=max(fast_auc(y,t) for t in Z.T)
    opt=fast_auc(y,np.where(y,Z.max(1),Z.min(1)))
    all4=(np.logaddexp(0,Z)-Z*expit(score)[:,None]).argmin(1)
    stop=np.where((z[:,1]-z[:,0])*(score-z[:,1])>0,3,1)
    return [fast_auc(y,score),100*(fast_auc(y,select(Z,all4))-base)/(opt-base),
            100*(fast_auc(y,select(Z,stop))-base)/(opt-base)]

if __name__=='__main__':
    x=get()
    train,dev=split_masks()
    names=make(x,42)
    np.savez(AUX/'vfeat42.npz',**names)
    z=x['z'][dev]
    y=labels('validation')[dev]
    f={k:v[dev] for k,v in names.items()}
    print('n',len(y),'fixed and oracle',[fast_auc(y,t) for t in z.T],fast_auc(y,np.where(y,z.max(1),z.min(1))))
    print('name pcts AUC direct, added to z at +/-0.2 std [direct recovery(full) recovery(strict13)]')
    for k,v in f.items():
        s=(v-v.mean())/max(v.std(),1e-6)
        print(k,np.round(np.percentile(v,[1,50,99]),3),round(fast_auc(y,v),4),
              np.round(card(z,y,z[:,0]+.2*s),4),np.round(card(z,y,z[:,0]-.2*s),4),flush=True)
