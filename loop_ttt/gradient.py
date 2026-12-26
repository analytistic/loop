"""Direct gradient test-time-training control, local last-layer residual."""
import json
import numpy as np
from scipy.special import expit
from .data import get,labels,AUX,OUT,split_masks
from .stop import rollout,full
from loop_policy import select,fast_auc,peers

def residuals(support,query,steps=(0,1,4,16),rate=1.,unit=True):
    # ||v||=1 bounds the Hessian of the unregularized support logistic risk by 1/4.
    # A normalized input defines a residual adapter; the original readout is retained.
    def features(h):
        z=np.concatenate((h,np.ones((*h.shape[:-1],1),'f')),axis=-1)
        return z/np.linalg.norm(z,axis=-1,keepdims=True) if unit else z
    u,inverse=np.unique(query['u'],return_inverse=True)
    assert np.array_equal(u,support['users'])
    inv=inverse.ravel()
    h=features(support['h'])
    z=support['z']
    y=np.tile(np.array([1.,0.],dtype='f'),z.shape[1]//2)
    q=features(support['qry'])
    adapter=np.zeros((len(u),h.shape[-1]),dtype='f')
    outputs={}
    prev=np.inf
    for step in range(max(steps)+1):
        score=z+np.einsum('btd,bd->bt',h,adapter)
        loss=np.mean(np.logaddexp(0,score)-y*score,dtype='float64')
        assert loss<=prev+1e-7
        prev=loss
        if step in steps:
            delta=np.einsum('bd,bd->b',q,adapter[inv])
            outputs[step]=dict(shift=delta,loss=loss)
        grad=np.einsum('bt,btd->bd',expit(score)-y,h)/h.shape[1]
        adapter-=rate*grad
    return outputs

def run():
    x=get('test')
    z=x['z']
    inputs=np.load(AUX/'support_test.npz')
    base=np.load(AUX/'anchors42.npz')['em1']
    pred=np.load(AUX/'forecast42_large.npy')
    outputs=residuals(inputs,x)
    allchoices={}
    for k,res in outputs.items():
        delta=res['shift']
        for kind,v in [('z0',z[:,0]),('hybrid',base)]:
            ref=v+delta
            allchoices[f'{kind}_{k}']=(ref,rollout(z,ref,pred,'sign',.55),full(z,ref))
    # Check transfer against a gradient from a different user, and the opposite direction.
    u,inv=np.unique(x['u'],return_inverse=True)
    inv=inv.ravel()
    other=np.random.default_rng(341).permutation(len(u))
    h=inputs['h'];zsup=inputs['z'];cur=inputs['qry']
    def normalize(h):
        v=np.concatenate([h,np.ones((*h.shape[:-1],1),'f')],axis=-1)
        return v/np.linalg.norm(v,axis=-1,keepdims=True)
    w=np.einsum('btd,bt->bd',normalize(h),np.tile(np.array([1.,0.]),3)-expit(zsup))/6
    donor=np.einsum('bd,bd->b',normalize(cur),w[other[inv]])
    np.testing.assert_allclose(outputs[1]['shift'],np.einsum('bd,bd->b',normalize(cur),w[inv]),atol=1.e-6)
    for tag,delta in [('permuted',donor),('reverse',-outputs[1]['shift'])]:
        ref=z[:,0]+delta
        allchoices[tag]=(ref,rollout(z,ref,pred,'sign',.55),full(z,ref))
    out=dict(support_loss={k:float(res['loss']) for k,res in outputs.items()},policies={})
    y=labels('test')
    masks={'all':np.ones(len(y),bool),'heldout_prior':np.isin(x['u'],np.load(AUX/'support_validation.npz')['users'])&(x['n']<100)}
    for key,mask in masks.items():
        auc=lambda s:float(fast_auc(y[mask],s[mask]))
        b=max(auc(t) for t in z.T)
        gap=auc(np.where(y,z.max(1),z.min(1)))-b
        pre=z[:,0]
        bce=lambda s:np.logaddexp(0,s[mask])-y[mask]*s[mask]
        out['policies'][key]={}
        for name,(r,p,all4) in allchoices.items():
            pscore=select(z,p)
            out['policies'][key][name]=dict(n=int(mask.sum()),direct_auc=auc(r),
                direct_bce=float(bce(r).mean()),routed_auc=auc(pscore),loops=float(p[mask].mean()),
                strict_recovery=(auc(pscore)-b)/gap,full_recovery=(auc(select(z,all4))-b)/gap)
        # Positive means the inner gradient points downhill on actual query BCE.
        g=y[mask]-expit(pre[mask])
        out[key+'_gradient']={name:dict(dot=float(np.mean(g*delta[mask])),
            positive=float(np.mean(g*delta[mask]>0))) for name,delta in [('current',outputs[1]['shift']),('permuted',donor)]}
    (OUT/'gradient42.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out['support_loss'])
    print(out['all_gradient'])
    for k,r in out['policies']['all'].items():
        print(k,np.round([r['direct_auc'],r['direct_bce'],r['strict_recovery'],r['full_recovery']],6))
if __name__=='__main__':run()
