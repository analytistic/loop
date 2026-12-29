"""Cluster-paired test comparisons. Keep ineligible GAUC users in AUC and BCE."""
import numpy as np
from scipy.special import expit


class Panel:
    def __init__(self,y,users):
        self.y = np.asarray(y)
        self.pos = self.y==1
        assert self.pos.any() and (~self.pos).any() and np.isin(y,[0,1]).all()
        keys,group,count = np.unique(users,return_inverse=True,return_counts=True)
        self.group,self.count = group.reshape(-1),count
        self.npos = np.bincount(self.group,weights=self.pos)
        self.nneg = count-self.npos
        self.eligible = (self.npos>0)&(self.nneg>0)
        self.weight = count*self.eligible
        if not self.weight.sum():
            raise ValueError('GAUC undefined: no users with both labels')
        self.info = dict(rows=len(y),positive=int(self.pos.sum()),users=len(keys),
                         gauc_users=int(self.eligible.sum()),gauc_rows=int(self.weight.sum()))

    def compute(self,z):
        assert np.isfinite(z).all() and z.shape==self.y.shape
        p = expit(z)
        pos,group = self.pos,self.group
        # Global positive-vs-negative rankings including ties.
        def place(a,b):
            ref = np.sort(b)
            return (np.searchsorted(ref,a,'left')+np.searchsorted(ref,a,'right'))/(2*len(b))
        vp,vn = place(p[pos],p[~pos]),1-place(p[~pos],p[pos])
        auc = float(vp.mean())
        inf = np.empty(len(z),float)
        inf[pos] = (vp-auc)/len(vp)
        inf[~pos] = (vn-auc)/len(vn)
        ia = np.bincount(group,weights=inf)
        # Midrank inside each user. Only GAUC drops single-class users.
        order = np.lexsort((p,group))
        bounds = np.r_[0,np.flatnonzero((np.diff(group[order])!=0)|(np.diff(p[order])!=0))+1,len(z)]
        rank = np.empty(len(z),float)
        rank[order] = np.repeat((bounds[:-1]+bounds[1:]+1)/2,np.diff(bounds))
        rank -= (np.cumsum(self.count)-self.count)[group]
        wins = np.bincount(group,weights=rank*pos)-self.npos*(self.npos+1)/2
        per = wins/np.maximum(self.npos*self.nneg,1)
        gauc = float(np.average(per,weights=self.weight))
        ig = (per-gauc)*self.weight/self.weight.sum()
        loss = np.logaddexp(0.,(1.-2.*self.y)*z.astype(float))
        bce = float(loss.mean())
        ib = np.bincount(group,weights=(loss-bce)/len(z))
        return dict(auc=auc,gauc=gauc,bce=bce),dict(auc=ia,gauc=ig,bce=ib)


def contrast(a,b):
    result = {}
    for k in ('auc','gauc','bce'):
        d = a[0][k]-b[0][k]
        x = a[1][k]-b[1][k]
        r = 1.96*float(np.linalg.norm(x))*np.sqrt(len(x)/(len(x)-1))
        result[k] = dict(delta=d,ci95_user=[d-r,d+r])
    return result
