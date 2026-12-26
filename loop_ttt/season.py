"""Use only within-user order. Fit a latent item time and a global position curve."""
from .data import train_sequences,AUX,CATALOG,NUSER,get
import numpy as np

def fit():
    seq,cats,_=train_sequences()
    u,t=np.nonzero(seq)
    i=seq[u,t]
    length=np.bincount(u,minlength=NUSER+1).clip(1)
    n=np.bincount(i,minlength=CATALOG+1)
    q=(t+.5)/length[u]-.5
    data=dict()
    # Fit a_i ~ b_user + relative_position. Penalize item locations and user
    # effects to anchor scale even for disconnected users or sparse items.
    for tag,lam in [('regular',2.),('loose',.2)]:
        a=np.zeros(CATALOG+1)
        for _ in range(40):
            b=np.bincount(u,weights=a[i]-q,minlength=NUSER+1)/(length+.05)
            a=np.bincount(i,weights=q+b[u],minlength=CATALOG+1)/(n+lam)
        data[tag]=a
    early=t/(length[u]-1)
    data['early']=np.bincount(i,weights=early-.5,minlength=CATALOG+1)/(n+3)
    for k in ('regular','loose'):
        a=data[k]
        v=np.bincount(u,weights=a[i],minlength=NUSER+1)/length
        rel=np.bincount(i,weights=(a[i]-v[u]-q)**2,minlength=CATALOG+1)
        data[k+'err']=np.sqrt((rel+2*rel.sum()/n.sum())/(n+2))
        data[k+'ctx']=np.bincount(i,weights=v[u],minlength=CATALOG+1)/(n+2)
        end=t+1==length[u]
        data[k+'end']=np.bincount(i[end],weights=v[u[end]],minlength=CATALOG+1)/(np.bincount(i[end],minlength=CATALOG+1)+2)
    np.savez(AUX/'season.npz',**data)

def adapt(x,cohort=None):
    # Online ridge regression on this history's item coordinates. Solve 2x2 equations.
    age=dict(np.load(AUX/'season.npz'))
    i=x['i']
    support=cohort if cohort is not None else np.arange(len(i))
    n=x['n'][support]
    h=x['history'][support,0]
    u,t=np.nonzero(h)
    ids=h[u,t]
    pos=(t+.5)/n[u]-.5
    var=np.bincount(u,weights=pos**2)
    out={}
    for key in ['regular','loose','early','regularctx']:
        a=age[key]
        y=a[ids]
        avg=np.bincount(u,weights=y)/n
        beta=np.bincount(u,weights=pos*y)/(var+.25)
        # LOO target: recover the entry's item coordinate from its relative position.
        err=y-avg[u]-beta[u]*pos
        s=np.sqrt((np.bincount(u,weights=err**2)+.05)/(n+1))
        pred=avg+(.5+.5/n)*beta
        cur=a[i]
        out[key]=cur
        out[key+'avg']=avg
        out[key+'beta']=beta
        out[key+'last']=a[h[np.arange(len(i)),n-1]]
        out[key+'s']=s
        out[key+'errabs']=np.abs(cur-pred)
        out[key+'early']=np.maximum(0,avg-cur)
        out[key+'nll']=-np.log(s)-.5*((cur-pred)/s)**2
        out[key+'late']=np.maximum(0,cur-pred-.2)
        out[key+'same']=np.bincount(u,weights=np.exp(-.5*((cur[u]-y)/.18)**2))/n
    for key in ['regularerr','regularend','looseerr','looseend','loosectx']:
        out[key]=age[key][i]
    return out

if __name__=='__main__':
    fit()
    f=adapt(get())
    np.savez(AUX/'season_validation.npz',**f)
