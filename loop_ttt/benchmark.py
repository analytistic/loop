"""Execute strict single-candidate early exit. Measure real compaction and CPU history work."""
import argparse, json, time
from functools import lru_cache
import numpy as np
import torch
from .data import get, RUN, AUX,OUT
from . import mixture,fast,forecast
from online_policy import inputs
from amazon_data import Amazon,accelerator
from amazon_mps import DatasetFeatureConfig,amazon_config,VOCAB,build_model

@lru_cache(maxsize=1)
def age_table():
    vals=np.load(AUX/'season.npz')
    return vals['regular'],vals['regularctx']

def history_term(x,idx):
    """All terms independent of the zero-loop logit. No scores or embeddings read."""
    m=fast.cache()
    loc,ctx=age_table()
    i=x['i'][idx]
    n=x['n'][idx]
    def prior(a):
        return np.log((a[i]+.5)/(a[1:].mean()+.5))
    static=.2*(prior(m['count'])+prior(m['last']))+.35*prior(m['neg'])+.4*loc[i]+1.4*ctx[i]
    h=x['history'][idx,0]
    r,j=np.nonzero(h)
    t=(j+.5)/n[r]-.5
    val=loc[h[r,j]]
    center=np.bincount(r,weights=val)/n
    slope=np.bincount(r,weights=val*t)/(.25+np.bincount(r,weights=t*t))
    residual=val-center[r]-slope[r]*t
    noise=np.sqrt((np.bincount(r,weights=residual**2)+.05)/(n+1))
    pred=center+slope*(.5+.5/n)
    err=loc[i]-pred
    clk=-abs(err)-1.7*np.maximum(0,center-loc[i])+.05*(-np.log(noise)-.5*(err/noise)**2)
    past,valid,candidate=mixture.histories(x,idx)
    w=mixture.adapt_weights(past,valid,np.array([.2,.15,.2,.2,.25]),steps=(1,))[1][0]
    gain=np.log((w*candidate).sum(1))
    return (static+clk+.65*gain).astype('f')

def loadmodels(device,seed,variant):
    torch.set_num_threads(2)
    m=build_model('loopctr',DatasetFeatureConfig.from_dataset('amazon',VOCAB),amazon_config().model)
    state=torch.load(RUN.parent/f'amazon_masked_seed{seed}'/'best.pt',map_location='cpu',weights_only=True)
    m.load_state_dict(state['model'])
    m.eval().to(device)
    net,p=forecast.load(seed,variant)
    net=net.to(device)
    return m,(net,p['mu'].to(device),p['sd'].to(device),p['ts'].to(device))

@torch.inference_mode()
def infer(m,b,forecaster,part,direct=False,price=None):
    net,mu,sd,ts=forecaster
    seq,glob,mask,z,h=inputs(m,b)
    target=.6*z+part
    if direct: return target,None
    ledger=torch.zeros(len(z),dtype=torch.long,device=z.device)
    dense=glob.sum(-2).flatten(1)
    valid=mask[:,:-3]
    pooled=(seq.sum(-2)*valid.unsqueeze(-1)).sum(1)/valid.sum(1,keepdim=True)
    data=torch.cat((dense,pooled,h,z[:,None]),dim=1)
    delta=net((data-mu)/sd)*ts
    state=torch.cat((seq,glob),1)
    L=state.shape[1]
    structure=torch.zeros(L,L,dtype=torch.bool,device=z.device)
    structure[:-3,-3:]=True
    if price is not None:
        # One dispatch. Samples with longer scheduled paths come first.
        moves=delta.cumsum(1)
        gains=target.sigmoid()[:,None]*moves-torch.log1p(z.sigmoid()[:,None]*torch.expm1(moves))
        gains-=price*torch.arange(1,4,dtype=z.dtype,device=z.device)
        depth=torch.cat([torch.zeros_like(z[:,None]),gains],dim=1).argmax(1)
        host=depth.cpu().numpy()
        active=np.cumsum(np.bincount(host,minlength=4)[::-1])[2::-1]
        if not active[0]:return z,depth
        ids=torch.from_numpy(np.argsort(-host)[:active[0]]).to(z.device)
        mask=mask.index_select(0,ids)
        state=state.index_select(0,ids)
        chunks=[]
        for j,size in enumerate(active.tolist()):
            if not size:break
            state=m.loop_block(state[:size],key_padding_mask=~mask[:size],attn_mask=structure)
            next_size=int(active[j+1]) if j<2 else 0
            if size>next_size:chunks.append(state[next_size:])
        hidden=torch.cat(chunks[::-1],dim=0)
        new=m._exit_and_predict(hidden,mask,~mask,3)
        return z.index_copy(0,ids,new),depth
    ids=torch.arange(len(z),device=z.device)
    out=z.clone()
    err=None
    for t in range(3):
        changes=delta[:,t:].clone()
        if t:
            changes[:,0]+=.55*err
            if t==1: changes[:,1]+= .55*.55*err
        gain=(target-z)[:,None]*changes.cumsum(1)
        keep=torch.nonzero(gain.amax(dim=1)>0,as_tuple=True)[0]
        if not keep.numel(): break
        ids=ids.index_select(0,keep)
        state=state.index_select(0,keep)
        mask=mask.index_select(0,keep)
        delta=delta.index_select(0,keep)
        target=target.index_select(0,keep)
        prev=z.index_select(0,keep)
        state=m.loop_block(state,key_padding_mask=~mask,attn_mask=structure)
        z=m._exit_and_predict(state,mask,~mask,3)
        err=z-prev-delta[:,t]
        out.index_copy_(0,ids,z)
        ledger.index_fill_(0,ids,t+1)
    return out,ledger

@torch.inference_mode()
def run(device,seed,variant,batches=26,warmup=5,bs=512):
    def sync():
        if device!='cpu': getattr(torch,device).synchronize()
    x=get('test',seed)
    ds=Amazon('test')
    ref=np.load(AUX/f'anchors{seed}.npz')['em1']
    decision=np.load(AUX/f'decisions{seed}_{variant}.npz')['em1'][:,0]
    m,forecaster=loadmodels(device,seed,variant)
    order=np.random.default_rng(713).permutation(len(ref))[:batches*bs].reshape(batches,bs)
    modes=['fixed0','fixed1','fixed2','fixed3','direct','strict_cached','strict']
    prices={}
    deep={}
    if (AUX/f'plans{seed}.npz').exists():
        plans=np.load(AUX/f'plans{seed}.npz')
        grid=np.load(AUX/f'prices{seed}.npz')
        for budget in (.1,.25,.5,1.):
            tag=f'plan_{budget}'
            key=f'em1_3_{budget}'
            prices[tag]=float(grid[key])
            deep[tag]=plans[key]
            modes.append(tag)
    validation={key:dict(mismatch=0,max_error=0.,loops=0) for key in prices}
    samples={tag:[] for tag in modes+['host_history_ms']}
    errors=[];loops=[];mismatch=0
    for j,ix in enumerate(order):
        batch=ds.batch(x['idx'][ix],device=device)
        del batch['labels']
        sync()
        start=time.perf_counter()
        prior=history_term(x,ix)
        elapsed=1000*(time.perf_counter()-start)
        if j>=warmup:samples['host_history_ms'].append(elapsed)
        np.testing.assert_allclose(prior+.6*x['z'][ix,0],ref[ix],rtol=1.e-6,atol=1.e-6)
        cached=torch.from_numpy(prior).to(device)
        for tag in modes[j%len(modes):]+modes[:j%len(modes)]:
            sync()
            start=time.perf_counter()
            if tag.startswith('fixed'):
                prev=m.loop_count
                m.loop_count=int(tag[-1])
                try: result=m(batch)
                finally:m.loop_count=prev
            else:
                delta=cached if tag=='strict_cached' else torch.from_numpy(history_term(x,ix)).to(device)
                result,d=infer(m,batch,forecaster,delta,tag=='direct',prices.get(tag))
            sync()
            elapsed=1000*(time.perf_counter()-start)
            if j>=warmup:samples[tag].append(elapsed)
            if tag=='strict':
                dp=d.cpu().numpy()
                mismatch+=int((dp!=decision[ix]).sum())
                errors.append(np.abs(result.cpu().numpy()-x['z'][ix,dp]).max())
                loops.append(dp.mean())
            if tag=='direct':
                np.testing.assert_allclose(result.cpu().numpy(),ref[ix],atol=.025,rtol=.01)
            if tag in validation:
                v=validation[tag]
                dp=d.cpu().numpy()
                v['mismatch']+=int((dp!=deep[tag][ix]).sum())
                v['max_error']=max(v['max_error'],float(np.abs(result.cpu().numpy()-x['z'][ix,dp]).max()))
                v['loops']+=int(dp.sum())
    for v in validation.values():v['loops']/=int(order.size)
    report=dict(device=device,seed=seed,batches=batches,warmup=warmup,batch_size=bs,rows=int(order.size),
                depth_mismatches=mismatch,max_error_at_selected_depth=float(max(errors)),
                mean_loops=float(np.mean(loops)),plan_checks=validation,ms={key:dict(mean=float(np.mean(v)),median=float(np.median(v)),
                p95=float(np.percentile(v,95)),values=v) for key,v in samples.items()})
    (OUT/f'timing_{device}{seed}.json').write_text(json.dumps(report,indent=2)+'\n')
    print('mismatch',mismatch,'max error',max(errors),'mean loops',report['mean_loops'])
    print({k:round(np.mean(v),2) for k,v in samples.items()})

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--device',default=accelerator())
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--batches',type=int,default=26)
    p.add_argument('--warmup',type=int,default=5)
    p.add_argument('--bs',type=int,default=512)
    arg=p.parse_args()
    run(arg.device,arg.seed,'large',arg.batches,arg.warmup,arg.bs)
