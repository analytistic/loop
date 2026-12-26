"""End-to-end microbenchmark of an actual compacted 0/1 exit on the validation set."""
import json
import time
import numpy as np
import torch

from amazon_data import Amazon,CACHE
from train_amazon import RUN,new_model,amazon_config


@torch.no_grad()
def compact_exit(model,batch,threshold):
    # Amazon has exactly one sequence group. Cache Entry and avoid recomputing it.
    global_emb, groups, masks = model.embedding(batch)
    assert len(groups)==1
    n_global = global_emb.shape[1]
    def expand(v):
        return v.unsqueeze(-2).expand(-1,-1,model.n_streams,-1).clone()
    seq = model.entry_block(expand(groups[0]), key_padding_mask=~masks[0])
    glob = model.entry_block(expand(global_emb))
    state = torch.cat([seq,glob],dim=1)
    mask = torch.cat([masks[0],torch.ones(global_emb.shape[:2],dtype=torch.bool,device=state.device)],dim=1)
    pad = ~mask
    logits = model._exit_and_predict(state,mask,pad,n_global)
    idx = torch.nonzero(logits.abs()<threshold,as_tuple=True)[0]
    if idx.numel():
        active = state.index_select(0,idx)
        mask = mask.index_select(0,idx)
        pad = pad.index_select(0,idx)
        n = state.shape[1]
        structure = torch.zeros(n,n,dtype=torch.bool,device=state.device)
        structure[:-n_global,-n_global:] = True
        active = model.loop_block(active,key_padding_mask=pad,attn_mask=structure)
        updated = model._exit_and_predict(active,mask,pad,n_global)
        logits.index_copy_(0,idx,updated)
    return logits,idx.numel()


@torch.no_grad()
def main():
    pt = torch.load(RUN/'best.pt',map_location='cpu',weights_only=True)
    model = new_model(amazon_config())
    model.load_state_dict(pt['model'])
    model.eval()
    threshold=json.loads((RUN/'frozen_rules.json').read_text())['confidence0']
    data = Amazon()
    val = np.load(CACHE/'valid_idx.npy')
    ids = np.random.default_rng(42).permutation(val)[:16384]
    stats = {}
    for bs in (256,512):
        # Exercise all three paths with independent batches before measuring.
        arrays={'fixed0':[],'fixed1':[],'adaptive':[]}
        active=0
        maxdiff=0.
        for k,ix in enumerate(ids.reshape(-1,bs)):
            batch = data.batch(ix)
            torch.mps.synchronize()
            out = {}
            names = list(arrays)
            for name in names[k%3:]+names[:k%3]:
                start = time.perf_counter()
                if name=='adaptive':
                    q,count = compact_exit(model,batch,threshold)
                else:
                    model.loop_count = int(name[-1])
                    q = model(batch)
                torch.mps.synchronize()
                latency_ms = (time.perf_counter()-start)*1000
                if k>=4:
                    arrays[name].append(latency_ms)
                out[name]=q.cpu()
            expected = torch.where(out['fixed0'].abs()<threshold,out['fixed1'],out['fixed0'])
            torch.testing.assert_close(out['adaptive'],expected,rtol=1e-4,atol=2e-5)
            maxdiff=max(maxdiff,float((out['adaptive']-expected).abs().max()))
            if k>=4:
                active+=count
        n=len(arrays['adaptive'])
        report = dict(samples=n*bs,mean_loops=active/(n*bs),max_abs_logit_diff=maxdiff,
                      speedup_over_one=float(np.mean(arrays['fixed1'])/np.mean(arrays['adaptive'])),
                      times={key:dict(mean_ms=float(np.mean(v)),median_ms=float(np.median(v)),
                                      p90_ms=float(np.quantile(v,.9)),samples_per_s=float(1000*bs/np.mean(v)))
                             for key,v in arrays.items()},raw_ms=arrays)
        print(bs,report['mean_loops'],maxdiff,report['times'],flush=True)
        stats[bs]=report
        (RUN/'latency.json').write_text(json.dumps(dict(device='mps',epoch=pt['epoch'],split='validation',
            warmup_batches=4,threshold=threshold,benchmarks=stats),indent=2)+'\n')


if __name__=='__main__':
    main()
