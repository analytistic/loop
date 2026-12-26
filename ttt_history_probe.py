"""One-step history adaptation of temporary depth weights. Offline, no backbone updates."""
import json
import numpy as np
from loop_policy import RUN,peers,fast_auc,select
from amazon_data import Amazon

OUT=RUN.parent/'ttt_history'
OUT.mkdir(exist_ok=True)
v=np.load(RUN/'validation_trajectories.npz')
t=np.load(RUN/'test_trajectories.npz')
tr,ts=Amazon(),Amazon('test')
vu,first,num=np.unique(v['users'],return_index=True,return_counts=True)
use=first[num==2]
prev=np.stack([use,peers(v)[use]],1)
tu,j0,count=np.unique(t['users'],return_index=True,return_counts=True)
assert (count==2).all()
now=j0[np.searchsorted(tu,v['users'][use])]
all_peers=peers(t)
assert (all_peers>=0).all()
query=np.stack([now,all_peers[now]],1)
assert np.array_equal(v['users'][prev],t['users'][query])
h=ts.h[t['index'][now]].copy()
assert np.array_equal(h,ts.h[t['index'][query[:,1]]])
assert np.array_equal(t['lengths'][now],v['lengths'][use]+1)
ix=np.arange(len(h))
last=h[ix,0,t['lengths'][now]-1]
h[ix,:,t['lengths'][now]-1]=0
for j in range(2):
    assert np.array_equal(tr.h[v['index'][prev[:,j]]],h)
# Reconstruct the support target from the existing history only. The other
# candidate is supplied by the dataset as a sampled contrast, not a real nonclick.
in_history=(v['items'][prev]==last[:,None])
assert (in_history.sum(1)==1).all()
support_z=v['logits'][prev].astype(float)
support_bce=(np.logaddexp(0,support_z)-support_z*in_history[:,:,None]).mean(axis=1)
# J = sum_t softmax(w)_t L_t. At w=0, grad J = (L-mean(L))/4.
# Reinitialize on every history. With unit step and hard selection, any
# positive step size picks the same depth as minimizing support loss.
grad=(support_bce-support_bce.mean(1,keepdims=True))/4.
adapted=-grad
d=adapted.argmax(1)
assert np.array_equal(d,support_bce.argmin(1))
np.savez(OUT/'adapted.npz',users=v['users'][use],support_idx=v['index'][prev],
         query_idx=t['index'][query],depth=d,grad=grad)
# Outcomes are used below for evaluation only.
q=query.reshape(-1)
y=t['labels'][q].astype(int)
p=t['probabilities'][q]
def losses(probs,labels):
    c=np.clip(probs,1.e-7,1-1.e-7)
    return -np.where(labels[:,None]==1,np.log(c),np.log(1.-c))

loss=losses(p,y)
oracle=loss.argmin(1)
assert (y.reshape(-1,2).sum(1)==1).all()
qloss=loss.astype(float).reshape(len(d),2,4).mean(1)
qgrad=(qloss-qloss.mean(1,keepdims=True))/4.
dot=np.sum(grad*qgrad,axis=1)
def mean_ci(values):
    values=np.array(values)
    m=values.mean()
    halfwidth=1.96*values.std(ddof=1)/np.sqrt(len(values))
    return [float(m),float(m-halfwidth),float(m+halfwidth)]

def measure(pred):
    pred=pred.repeat(2)
    scores=select(p,pred).astype(float)
    pos=scores[y==1];neg=scores[y==0]
    return dict(accuracy=float(np.mean(pred==oracle)),loops=float(pred.mean()),
                bce=float(np.mean(select(loss,pred),dtype=float)),auc=float(fast_auc(y,scores)),
                gauc=float(np.mean((1+np.sign(pos-neg))/2)))

def histogram(a):
    return np.bincount(a,minlength=4)/len(a)

fixed={t0:measure(np.full(len(d),t0)) for t0 in range(4)}
test=measure(d)
rng=np.random.default_rng(2026)
controls=[measure(rng.permutation(d)) for _ in range(30)]
shuffled={k:float(np.mean([b[k] for b in controls])) for k in test}
# For accuracy and mean BCE, the expectations over all permutations are analytic.
freq=histogram(d)
shuffled['accuracy']=float(freq@histogram(oracle))
shuffled['bce']=float(freq@qloss.mean(0))
match=oracle.reshape(-1,2)
a=(match==d[:,None]).mean(1)-freq[match].mean(1)
delta=qloss[ix,d]-qloss@freq
# Include variation in the two empirical marginals in user-level standard errors.
a+=shuffled['accuracy']-histogram(oracle)[d]
delta+=shuffled['bce']-qloss.mean(0)[d]
assert np.isclose(a.mean(), test['accuracy']-shuffled['accuracy'])
assert np.isclose(delta.mean(), test['bce']-shuffled['bce'])
all_y=t['labels'].astype(int)
assert (all_y[all_peers]+all_y==1).all()
all_best=losses(t['probabilities'],all_y).argmin(1)
full_same=float((all_best==all_best[all_peers]).mean())
out=dict(users=len(d),rows=len(q),current_optimal_hist=histogram(oracle).tolist(),
         history_depth_hist=freq.tolist(),adapted=test,fixed=fixed,shuffled=shuffled,
         same_optimal_depth=float((match[:,0]==match[:,1]).mean()),
         shared_oracle_hit_bound=float((1+(match[:,0]==match[:,1]).mean())/2),
         matched_minus_shuffled_accuracy=mean_ci(a),matched_minus_shuffled_bce=mean_ci(delta),
         positive_gradient_alignment=float((dot>0).mean()),mean_dot=mean_ci(dot),
         mean_dot_independent=float(grad.mean(0)@qgrad.mean(0)),
         full_test_same_depth=full_same,full_test_shared_bound=(1+full_same)/2)
(OUT/'metrics.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
