"""Actual MPS stopping with per-step compaction. All scores from the checkpoint.
Measure on paired test users. The static item statistics and pairing are provided
with the inputs. Same-user grouping is independent of candidate order and labels.
"""
import time
import numpy as np
import torch
import torch.nn.functional as F
from train_amazon import new_model,amazon_config
from loop_policy import OUT, RUN, data, Amazon, peers, meta, apply


def inputs(m,b):
    emb,groups,masks = m.embedding(b)
    def expand(x):
        return x.unsqueeze(-2).expand(-1,-1,m.n_streams,-1).clone()
    seq=m.entry_block(expand(groups[0]),key_padding_mask=~masks[0])
    glob=m.entry_block(expand(emb))
    mask=torch.cat([masks[0],torch.ones(emb.shape[:2],dtype=torch.bool,device=emb.device)],1)
    a=glob.sum(-2)
    v=seq.sum(-2)
    h=m.exit_block(a,v,kv_padding_mask=~masks[0]).flatten(1)
    z=m.output_layer(h).squeeze(-1)
    return seq,glob,mask,z,h


@torch.no_grad()
def route(m,b,extra,mate,weights,mode):
    seq,glob,mask,z,h=inputs(m,b)
    first=z.clone()
    if mode.startswith('rich'):
        valid=mask[:,:-3]
        pooled=(seq.sum(-2)*valid.unsqueeze(-1)).sum(1)/valid.sum(1,keepdim=True)
        prefix=torch.cat([glob.sum(-2).flatten(1),pooled,h],1)
        x=torch.cat([z[:,None],extra,prefix],1)
        a=x@weights['rich_w']+weights['rich_b']
        if mode=='rich_direct':
            return a,0
    elif mode=='pair_backtrack':
        a=z-z.index_select(0,mate)
    elif mode=='sampling_strict':
        a=z+extra[:,0]
    else:
        raise ValueError(mode)
    q=a.sigmoid()
    H=torch.cat([seq,glob],dim=1)
    final=first.clone()
    if mode=='rich_gate_backtrack':
        dz=prefix@weights['drift_w'][:,0]+weights['drift_b'][0]
        idx=torch.nonzero((a-z)*dz>0,as_tuple=True)[0]
        H=H.index_select(0,idx)
        z=z.index_select(0,idx)
        mask=mask.index_select(0,idx)
        q=q.index_select(0,idx)
    else:
        idx=torch.arange(len(z),device=z.device)
    L=H.shape[1]
    structure=torch.zeros((L,L),dtype=torch.bool,device=z.device)
    structure[:-3,-3:]=True
    cost=0
    for t in (1,2,3):
        if not idx.numel():
            break
        cost+=idx.numel()
        H=m.loop_block(H,key_padding_mask=~mask,attn_mask=structure)
        new=m._exit_and_predict(H,mask,~mask,3)
        # Stable difference of softplus, avoiding cancellation for small steps.
        diff=new-z
        gain=q*diff-torch.log1p(z.sigmoid()*torch.expm1(diff))
        good=gain>0
        chosen=new if mode.endswith('_strict') else torch.where(good,new,z)
        final.index_copy_(0,idx,chosen)
        if t==3:
            break
        keep=torch.nonzero(good,as_tuple=True)[0]
        H=H.index_select(0,keep)
        idx=idx.index_select(0,keep)
        mask=mask.index_select(0,keep)
        q=q.index_select(0,keep)
        z=new.index_select(0,keep)
    return final,cost


@torch.no_grad()
def run(bs=512,steps=26):
    import json
    x=data('test')
    pairs=peers(x)
    idx=np.arange(len(pairs))
    base=idx[idx<pairs]
    rng=np.random.default_rng(317)
    a=rng.permutation(base)[:steps*bs//2]
    order=np.column_stack([a,pairs[a]])
    # A random swap per user makes original CSV order unavailable.
    swaps=rng.random(len(order))<.5
    order[swaps]=order[swaps,::-1]
    order=order.reshape(-1,bs)
    stat=meta('test',x).astype('f')
    dec=dict(np.load(OUT/'decisions.npz'))
    par=dict(np.load(OUT/'projections.npz'))
    prefix=np.load(OUT/'test_prefix.npy',mmap_mode='r')
    weights={k:torch.tensor(v,device='mps',dtype=torch.float32) for k,v in par.items()}
    m=new_model(amazon_config())
    m.load_state_dict(torch.load(RUN/'best.pt',map_location='cpu',weights_only=True)['model'])
    m.eval()
    ds=Amazon('test')
    modes=['fixed0','fixed2','rich_direct','sampling_strict','rich_backtrack','rich_gate_backtrack','pair_backtrack']
    times={k:[] for k in modes}
    cost={k:[] for k in modes}
    err={k:[] for k in modes}
    deltas={k:[] for k in modes}
    z=x['logits']
    for j,ix in enumerate(order):
        b=ds.batch(ix)
        del b['labels']
        extra=torch.from_numpy(stat[ix]).to('mps')
        mate=torch.from_numpy(np.arange(bs)^1).to('mps')
        torch.mps.synchronize()
        for mode in modes[j%len(modes):]+modes[:j%len(modes)]:
            if mode.startswith('fixed'):
                t=int(mode[-1])
                m.loop_count=t
                expected=z[ix,t]
                expected_cost=t*len(ix)
            elif mode=='rich_direct':
                expected=apply(np.c_[z[ix,0],stat[ix],prefix[ix]],(par['rich_w'],par['rich_b']))
                expected_cost=0
            else:
                expected=z[ix,dec[mode][ix,0]]
                expected_cost=int(dec[mode][ix,1].sum())
            tic=time.perf_counter()
            if mode.startswith('fixed'):
                pred=m(b)
                calls=expected_cost
            else:
                pred,calls=route(m,b,extra,mate,weights,mode)
            torch.mps.synchronize()
            ms=(time.perf_counter()-tic)*1000
            err[mode].extend(np.abs(pred.cpu().numpy()-expected).tolist())
            deltas[mode].append(calls-expected_cost)
            if j>=5:
                times[mode].append(ms)
                cost[mode].append(calls/bs)
    res={}
    for mode in modes:
        t=times[mode]
        res[mode]=dict(mean_ms=float(np.mean(t)),median_ms=float(np.median(t)),p90_ms=float(np.quantile(t,.9)),
                       mean_loops=float(np.mean(cost[mode])),ms=t,max_abs_err=float(np.max(err[mode])),
                       deviations_above_1e_4=int(np.sum(np.array(err[mode])>1e-4)),
                       net_loop_difference=sum(deltas[mode]))
        print(mode,{k:v for k,v in res[mode].items() if k!='ms'})
    (OUT/'mps.json').write_text(json.dumps(dict(batch=bs,steps=steps,warmup=5,results=res),indent=2)+'\n')

if __name__=='__main__':
    run()
