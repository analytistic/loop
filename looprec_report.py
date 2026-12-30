"""Re-evaluate saved checkpoints on Software, with paired route replay and user CIs."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from looprec_mps import config, build, BaseReader, REPO, ITEM_ID
from looprec_memory import paired_logits, single_pass_logits
from train_looprec import BASE, write_atomic, ARMS

CONTRASTS = [('fixed','sasrec'), ('adaptive','fixed'), ('memory','adaptive'),
             ('replay','adaptive'), ('adaptive','first_gate'), ('first_gate','first_unit')]


def ndcg_mrr(scores, y):
    scores[:, -1] = -torch.inf
    top = scores.topk(100,dim=1).indices[:, :20]
    hit = (top == y[:,None]).cpu().numpy()
    rank = np.arange(1,21)
    return np.stack([hit @ (1/np.log2(rank+1)), hit @ (1/rank)],axis=1)


def changed_rows(delta):
    return dict(better=int((delta > 0).sum()), worse=int((delta < 0).sum()),
                same=int((delta == 0).sum()))


@torch.no_grad()
def evaluate(arm, seed, args, corpus):
    folder=args.out/'Software'/f'seed{seed}'/arm
    summary=json.loads((folder/'result.json').read_text())
    cfg,cls=config(arm,1024,seed,args.device)
    model=build(arm,corpus,cfg,cls)
    model.load_state_dict(torch.load(folder/'best.pt',map_location='cpu',weights_only=True))
    model.eval()
    chunks={arm: []}
    if arm == 'adaptive':
        chunks.update(replay=[], first_gate=[], first_unit=[])
        exposed, depths = [], []
        positions = np.zeros(3, dtype=np.int64)
    batch=corpus.data_dict['test']
    for i in range(0,len(batch[ITEM_ID]),1024):
        b={k:v[i:i+1024].to(args.device) for k,v in batch.items()}
        if arm=='adaptive':
            logits,other,seen,d,counts=paired_logits(model,b)
            gated,unit=single_pass_logits(model,b)
            torch.testing.assert_close(gated[d == 1], logits[d == 1], atol=1e-5, rtol=1e-5)
            chunks['replay'].append(ndcg_mrr(other,b[ITEM_ID]))
            chunks['first_gate'].append(ndcg_mrr(gated,b[ITEM_ID]))
            chunks['first_unit'].append(ndcg_mrr(unit,b[ITEM_ID]))
            exposed.append(seen.cpu().numpy())
            depths.append(d.cpu().numpy())
            positions += counts.cpu().numpy().astype(np.int64)
        else:
            logits=model(b,stage='infer')['prediction']
        chunks[arm].append(ndcg_mrr(logits,b[ITEM_ID]))
    scores = {key: np.concatenate(parts) for key,parts in chunks.items()}
    score = scores[arm]
    old=summary['test']
    if max(abs(score.mean(0)-[old['NDCG@20'],old['MRR@20']])) > 0.00011:
        raise ValueError(f'Unexpected test replay drift at {folder}')
    coverage = None
    if arm=='adaptive':
        seen, d = np.concatenate(exposed), np.concatenate(depths)
        coverage = dict(seed=seed, exposed_rows=int(seen.sum()), total_rows=len(d),
                        final_query_counts=np.bincount(d,minlength=4)[1:].tolist(),
                        all_position_counts=positions.tolist(),
                        adaptive_vs_first_gate=changed_rows((score-scores['first_gate'])[:,0]),
                        first_gate_vs_first_unit=changed_rows((scores['first_gate']-scores['first_unit'])[:,0]),
                        replay_vs_adaptive=changed_rows((scores['replay']-score)[:,0]),
                        exposed_delta_ndcg=float((scores['replay']-score)[seen,0].mean()) if seen.any() else None)
    return scores, coverage


def interval(delta,users,draws):
    # [seed, test row, metric]. Resample users, preserving seed and candidate pairing.
    ids,idx,counts=np.unique(users,return_inverse=True,return_counts=True)
    idx=idx.reshape(-1)
    rng=np.random.default_rng(42137)
    mult=rng.multinomial(len(ids),np.full(len(ids),1/len(ids)),size=draws)
    avg=delta.mean(0)
    total=np.zeros((len(ids),2))
    np.add.at(total,idx,avg)
    dist=(mult @ total)/(mult @ counts)[:,None]
    ci=np.quantile(dist,[0.025,0.975],axis=0)
    ret={}
    for i,key in enumerate(['NDCG@20','MRR@20']):
        ret[key]=dict(delta=float(avg[:,i].mean()),user_ci95=ci[:,i].tolist(),
                      per_seed=delta[:,:,i].mean(1).tolist())
    return ret


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',choices=['cuda','mps','cpu'],required=True)
    p.add_argument('--seeds',nargs='+',type=int,required=True)
    p.add_argument('--arms',nargs='+',choices=ARMS,default=list(ARMS))
    p.add_argument('--out',type=Path,default=BASE)
    p.add_argument('--data',type=Path,default=REPO/'datasets/processed_clean_v3_rearec')
    args=p.parse_args()
    cfg,_=config('sasrec',1024,42,args.device)
    cfg.path=str(args.data)
    torch.set_num_threads(4)
    corpus=BaseReader(cfg)
    users=pd.read_csv(args.data/'Software/Software.test.remap.csv',usecols=['user_id']).user_id.values
    assert len(users)==len(corpus.data_dict['test'][ITEM_ID])==1036
    scores,rows,coverage={},[],[]
    for seed in args.seeds:
        for arm in args.arms:
            evaluated, info = evaluate(arm,seed,args,corpus)
            for name, values in evaluated.items():
                scores.setdefault(name,[]).append(values)
            if info is not None:
                coverage.append(info)
        for arm in scores:
            n,m=scores[arm][-1].mean(0)
            rows.append(dict(seed=seed,arm=arm,ndcg20=float(n),mrr20=float(m)))
    scores={k:np.stack(v) for k,v in scores.items()}
    contrasts={a+' - '+b:interval(scores[a]-scores[b],users,2000)
               for a,b in CONTRASTS if a in scores and b in scores}
    result=dict(seeds=args.seeds,means={k:dict(zip(['NDCG@20','MRR@20'],v.mean((0,1)).tolist()))
              for k,v in scores.items()},coverage=coverage,contrasts=contrasts)
    root=args.out/'Software'
    write_atomic(root/'paired.json',result)
    with (root/'summary.csv.tmp').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (root/'summary.csv.tmp').replace(root/'summary.csv')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
