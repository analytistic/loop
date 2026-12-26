"""Check cached zero and one-loop scoring paths with a shallow readout."""
from online_policy import inputs
from train_amazon import RUN,new_model,amazon_config
from loop_policy import *
import time
import torch


@torch.no_grad()
def online(m,b,extra,w,mode,threshold):
    seq,glob,mask,z,h=inputs(m,b)
    valid=mask[:,:-3]
    pooled=(seq.sum(-2)*valid.unsqueeze(-1)).sum(1)/valid.sum(1,keepdim=True)
    features=torch.cat([z[:,None],extra,glob.sum(-2).flatten(1),pooled,h],1)
    if mode!='one':
        a=features@w['rich0_w']+w['rich0_b']
        if mode=='zero':
            return a,0
        p=a.sigmoid()
        ix=torch.nonzero(p*(1-p)>threshold,as_tuple=True)[0]
        if ix.numel()==0:
            return a,0
        seq,glob,mask,z,features=[v.index_select(0,ix) for v in (seq,glob,mask,z,features)]
    H=torch.cat([seq,glob],1)
    T=H.shape[1]
    structure=torch.zeros((T,T),dtype=torch.bool,device=z.device)
    structure[:-3,-3:]=True
    H=m.loop_block(H,key_padding_mask=~mask,attn_mask=structure)
    updated=m._exit_and_predict(H,mask,~mask,3)
    r=features@w['increments1_w'][:-1]+w['increments1_b']+(updated-z)*w['increments1_w'][-1]
    if mode=='one':
        return r,len(z)
    return a.index_copy_(0,ix,r),len(ix)


@torch.no_grad()
def main():
    config=json.loads((OUT/'incremental_frozen.json').read_text())
    weights=np.load(OUT/'readout_parameters.npz')
    w={k:torch.tensor(weights[k],device='mps',dtype=torch.float32) for k in ('rich0_w','rich0_b','increments1_w','increments1_b')}
    m=new_model(amazon_config())
    m.load_state_dict(torch.load(RUN/'best.pt',weights_only=True,map_location='cpu')['model'])
    m.eval()
    x=data('test')
    f=meta('test',x).astype('f')
    ds=Amazon('test')
    mate=peers(x)
    a=np.arange(len(mate))
    rng=np.random.default_rng(317)
    pair=rng.permutation(a[a<mate])[:26*256]
    order=np.column_stack([pair,mate[pair]])
    swaps=rng.random(len(order))<.5
    order[swaps]=order[swaps,::-1]
    order=order.reshape(-1,512)
    z=dict(np.load(OUT/'readout_logits.npz'))
    dec=dict(np.load(OUT/'incremental_decisions.npz'))
    modes=['zero','one','0.25','0.5','0.75']
    latency={k:[] for k in modes}
    errors={k:[] for k in modes}
    count={k:[] for k in modes}
    for j,ix in enumerate(order):
        b=ds.batch(ix)
        del b['labels']
        static=torch.from_numpy(f[ix]).to('mps')
        torch.mps.synchronize()
        for mode in modes[j%5:]+modes[:j%5]:
            threshold=config['policies'].get(mode,{}).get('unc',0)
            st=time.perf_counter()
            s,k=online(m,b,static,w,mode,threshold)
            torch.mps.synchronize()
            ms=1000*(time.perf_counter()-st)
            d=mode=='one' if mode in ('one','zero') else dec['unc_'+mode][ix]
            target=np.where(d,z['increments1'][ix],z['rich0'][ix])
            errors[mode].extend(np.abs(target-s.cpu().numpy()))
            if j>=5:
                latency[mode].append(ms)
                count[mode].append(k/512)
    stats={}
    for mode in modes:
        t=latency[mode]
        stats[mode]=dict(avg_ms=float(np.mean(t)),median_ms=float(np.median(t)),p90_ms=float(np.quantile(t,.9)),
                         mean_loops=float(np.mean(count[mode])),max_abs_err=float(np.max(errors[mode])),
                         differences_above_1e_4=int((np.array(errors[mode])>1.e-4).sum()))
        print(mode,stats[mode])
    (OUT/'incremental_latency.json').write_text(json.dumps(dict(batch=512,warmup=5,stats=stats,times=latency),indent=2)+'\n')

if __name__=='__main__':
    main()
