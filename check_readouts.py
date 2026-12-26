"""Matched readout capacity at every depth. All calibration labels are validation only."""
from loop_policy import *
import torch
from train_amazon import new_model,amazon_config

@torch.no_grad()
def layers(m,ds,ix,batch=2048):
    """Yield the same 448 coordinates at each step, in the exact eval order."""
    order=np.argsort(ds.lengths[ix],kind='stable')
    seq,gv,heads=[],[],[]
    def record(block,args,kwargs,out):
        def stash(s):
            pooled=s.sum(-2)
            valid=(~kwargs['key_padding_mask'])[:,:-3]
            gv.append(pooled[:,-3:].flatten(1))
            seq.append((pooled[:,:-3]*valid.unsqueeze(-1)).sum(1)/valid.sum(1,keepdim=True))
        if not gv: stash(args[0])
        stash(out)
    def readout(block,args):
        heads.append(args[0])
    a=m.loop_block.register_forward_hook(record,with_kwargs=True)
    b=m.output_layer.register_forward_pre_hook(readout)
    try:
        for start in range(0,len(ix),batch):
            sub=order[start:start+batch]
            seq.clear();gv.clear();heads.clear()
            batch_data=ds.batch(ix[sub])
            del batch_data['labels']
            za=m.predict_all_loops(batch_data)
            assert len(seq)==len(heads)==len(za)==4
            h=torch.stack([torch.cat(parts,1) for parts in zip(gv,seq,heads)])
            yield sub,torch.stack(za,1).cpu().numpy(),h.cpu().numpy()
    finally:
        a.remove()
        b.remove()


def fit(m):
    x=data('validation')
    y=np.load(RUN/'validation_trajectories.npz')['labels']
    z=x['logits'].astype(float)
    f=meta('validation',x)
    h=np.empty((4,len(z),448),np.float32)
    for sub,zt,hsub in layers(m,Amazon(),x['index']):
        np.testing.assert_allclose(zt,z[sub],rtol=1e-4,atol=5e-5)
        h[:,sub]=hsub
    np.testing.assert_allclose(h[0],np.load(OUT/'validation_prefix.npy'),rtol=1e-4,atol=5e-5)
    coeff={}
    frozen=np.load(OUT/'projections.npz')
    for t in range(4):
        for key,D in [('linear',np.c_[z[:,t],h[t]]),('rich',np.c_[z[:,t],f,h[t]])]:
            w,b=sigmoid_fit(D,y,.003)
            if t==0:
                np.testing.assert_allclose(w,frozen[key+'_w'],atol=1e-5)
            coeff[f'{key}{t}']=(w,b)
        print('readout fit',t)
    # Control whether adding only the score increments helps over the zero readout.
    for t in (1,2,3):
        coeff[f'increments{t}']=sigmoid_fit(np.c_[z[:,0],f,h[0],np.diff(z[:,:t+1],axis=1)],y,.003)
    export={}
    for key,(w,b) in coeff.items():
        export[key+'_w']=w
        export[key+'_b']=b
    np.savez(OUT/'readout_parameters.npz',**export)
    return coeff


def test(m,params):
    x=data('test')
    z=x['logits'].astype(float)
    f=meta('test',x)
    scores={key:np.empty(len(z),float) for key in params}
    for sub,zt,h in layers(m,Amazon('test'),x['index']):
        np.testing.assert_allclose(zt,z[sub],rtol=1e-4,atol=5e-5)
        for t in range(4):
            for key,D in [('linear',np.c_[z[sub,t],h[t]]),('rich',np.c_[z[sub,t],f[sub],h[t]])]:
                name=f'{key}{t}'
                scores[name][sub]=apply(D,params[name])
            if t>0:
                key=f'increments{t}'
                scores[key][sub]=apply(np.c_[zt[:,0],f[sub],h[0],np.diff(zt[:,:t+1].astype(float),axis=1)],params[key])
    np.savez(OUT/'readout_logits.npz',**scores)
    return x,scores


def summarize(x,scores):
    y=np.load(RUN/'test_trajectories.npz')['labels']
    pos=y==1
    neg=peers(x)[pos]
    n=int(pos.sum())
    def placements(s):
        a,b=s[pos],s[neg]
        def cdf(t,v):
            w=np.sort(v)
            return (np.searchsorted(w,t,side='left')+np.searchsorted(w,t,side='right'))/(2*n)
        return cdf(a,b)+1-cdf(b,a)
    def win(s):
        return (np.sign(s[pos]-s[neg])+1.)/2
    out={}
    for name,s in scores.items():
        base=scores['linear0' if name.startswith('linear') else 'rich0']
        diff=placements(s)-placements(base)
        delta=fast_auc(y,s)-fast_auc(y,base)
        assert abs(delta-diff.mean()/2)<1e-10
        r=1.96*diff.std(ddof=1)/np.sqrt(n)
        out[name]=dict(auc=float(fast_auc(y,s)),gauc=float(win(s).mean()),
                       bce=float((np.logaddexp(0,s)-y*s).mean()),delta=float(delta),ci95=[float(delta-r),float(delta+r)])
        print(name,out[name])
    (OUT/'readouts.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__':
    m=new_model(amazon_config())
    m.load_state_dict(torch.load(RUN/'best.pt',weights_only=True,map_location='cpu')['model'])
    m.eval()
    summarize(*test(m,fit(m)))
