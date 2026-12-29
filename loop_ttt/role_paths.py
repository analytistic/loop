"""Train-time User-ID stop and exact per-field, fixed-weight inference interventions."""
import numpy as np
import torch
import torch.nn.functional as F

import train_amazon as tr
from loop_ttt.token_depth import Path
from loop_ttt.role_data import feature_names

ARMS = ('33','22','U3','U2','21','11','31','13','12','32','23')


def dims(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    return (int(arm[1]),)*2 if arm.startswith('U') else tuple(map(int,arm))


class StopUser:
    """Restore the first User-ID state without detaching. Retain dense MoE statistics."""
    def __init__(self, depth, fields, stop=1):
        assert 1 <= stop < depth
        self.path,self.fields,self.stop = Path(depth,depth),fields,stop

    def forward(self, model, batch, balance_mode=None):
        i = -self.fields
        step = 0
        def replace(module, args, out):
            nonlocal step
            step += 1
            if step > self.stop:
                return torch.cat([out[:,:i],args[0][:,i:i+1],out[:,i+1:]],1)
        handle = model.loop_block.register_forward_hook(replace)
        try:
            result = self.path.forward(model,batch,balance_mode)
            assert step == model.loop_count
            return result
        finally:
            handle.remove()


def schedule(arm,fc):
    s,g = dims(arm)
    return StopUser(s,len(feature_names(fc))) if arm.startswith('U') else Path(s,g)


def masks(fc, width, device):
    names = feature_names(fc)
    idx = torch.arange(width,device=device) - (width-len(names))
    assert width>len(names)
    # The user ID alone is the prespecified test. Keep each other field separate.
    return {'sequence':idx<0,'global':idx>=0,**{
        ('user' if i==0 else name):idx==i for i,name in enumerate(names)}}


@torch.inference_mode()
def variants(model, batch, arm, fc):
    """Reuse the unchanged prefix. After the first altered output, recompute downstream steps."""
    assert not model.training and 'labels' not in batch
    path = schedule(arm,fc)
    if arm not in ('22','33'):
        out = {'native':path.forward(model,batch)}
        if arm.startswith('U'):
            out['restore'] = Path(*dims(arm)).forward(model,batch)
        return out
    states = []
    def observe(module,args,kw,result):
        states.append((result,kw))
    hook = model.loop_block.register_forward_hook(observe,with_kwargs=True)
    try:
        out = {'native': path.forward(model,batch)}
    finally:
        hook.remove()
    k = len(states)
    assert k == model.loop_count
    kw = states[0][1]
    pad = kw['key_padding_mask']
    n = len(feature_names(fc))
    for role,stop in masks(fc,pad.shape[1],pad.device).items():
        mask = stop[None,:,None,None]
        for d in range(1,k):
            hold = states[d-1][0]
            h = torch.where(mask,hold,states[d][0])
            for _ in range(d+1,k):
                h = torch.where(mask,hold,model.loop_block(h,**kw))
            out[f'{role}@{d}'] = model._exit_and_predict(h,~pad,pad,n)
    return out


def sample_pairs(data,fc,limit=50000):
    """One deterministic random positive-negative pair per eligible user, distinct items."""
    rng = np.random.default_rng(1807)
    order = rng.permutation(len(data.y))
    def one(label):
        rows = order[data.y[order]==label]
        users,loc = np.unique(data.users[rows],return_index=True)
        return users,rows[loc]
    up,p = one(1)
    un,n = one(0)
    _,i,j = np.intersect1d(up,un,assume_unique=True,return_indices=True)
    rows = np.stack([p[i],n[j]],axis=1)
    col = feature_names(fc).index(fc.target_feature_names[0])
    item = (data.x if hasattr(data,'x') else data.sparse)[rows,col]
    rows = rows[item[:,0]!=item[:,1]]
    rows = rows[rng.permutation(len(rows))[:limit]]
    return rows[np.argsort(data.lengths[rows].max(1),kind='stable')]


@torch.inference_mode()
def geometry(model,data,fc,pairs,logits):
    """User-ID cosine distance on native trajectories, stratified by exact prefix and flips."""
    if not len(pairs):
        return {'pairs':0}
    all_dist, same = [],[]
    n = len(feature_names(fc))
    for start in range(0,len(pairs),128):
        rows = pairs[start:start+128]
        x,y = rows.T
        same.append((data.h[x]==data.h[y]).all((1,2)))
        b = data.batch(rows.ravel(),tr.DEVICE)
        del b['labels']
        dist = []
        def tap(module,args,out):
            for h in ([args[0],out] if not dist else [out]):
                v = h[:,-n].sum(1)
                dist.append(1.-F.cosine_similarity(v[::2],v[1::2]))
        handle = model.loop_block.register_forward_hook(tap)
        try:
            Path(model.loop_count,model.loop_count).forward(model,b)
        finally:
            handle.remove()
        all_dist.append(torch.stack(dist,1).cpu().numpy())
    same = np.concatenate(same)
    dist = np.concatenate(all_dist)
    def correct(key):
        from scipy.special import expit
        p = expit(logits[key][pairs])
        return np.sign(p[:,0]-p[:,1])
    gain = correct('user@1')-correct('native')
    result = {'pairs':len(pairs)}
    for group,mask in [('same_history',same),('different_history',~same)]:
        result[group] = {}
        for label,which in [('all',mask),('stop_helps',mask&(gain>0)),
                            ('stop_hurts',mask&(gain<0)),('unchanged',mask&(gain==0))]:
            result[group][label] = dict(n=int(which.sum()),mean_cosine_distance=
                dist[which].astype(float).mean(0).tolist() if which.any() else None)
    return result
