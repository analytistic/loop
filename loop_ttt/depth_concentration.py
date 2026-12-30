"""Estimate conditional depth preference from saved Amazon test interventions. CPU only."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
from scipy.special import expit
from scipy.stats import rankdata

LABELS = ('User','Item','Category','Sequence')
SLOTS = dict(zip(LABELS, ('user','target_item_id','target_item_category','sequence')))
THRESHOLDS = (0.,1e-4,1e-3,1e-2)


def from_shards(root):
    """Actual token_probe files have one + and one - per user in that order."""
    meta = json.loads((root/'identity.json').read_text())
    if meta['depth'] != 3 or meta['split']!='test':
        raise ValueError('Expected a 3-loop test probe')
    chunks = []
    rows = []
    for file in sorted(root.glob('part_*.npz')):
        with np.load(file,allow_pickle=False) as data:
            full,changed,ids = data['full'],data['stopped'],data['rows']
            if ids.shape!=full.shape or ids.shape[1]!=2 or changed.shape[:2]!=ids.shape or changed.shape[-1]!=2:
                raise ValueError(f'Shape mismatch in {file}')
            # Sequence positions precede three Global fields, then two group controls.
            v = changed[:,:,-5:-1,:]
            chunks.append(np.concatenate([v,np.broadcast_to(full[:,:,None,None],v.shape[:-1]+(1,))],-1))
            rows.append(ids)
    if not rows:
        raise ValueError(f'No saved part_*.npz in {root}')
    ids = np.concatenate(rows)
    if len(ids)!=meta['users'] or hashlib.sha256(ids.tobytes()).hexdigest()!=meta['rows_sha256']:
        raise ValueError('Incomplete or misaligned test shards')
    if len(np.unique(ids))!=ids.size:
        raise ValueError('Repeated test rows')
    return np.concatenate(chunks),meta


def from_scores(path):
    with np.load(path,allow_pickle=False) as f:
        z = np.stack([np.stack([f[name+'@1'],f[name+'@2'],f['native']],-1)
                      for name in SLOTS.values()],2)
        return z,dict(users=len(z),checkpoint_sha256=str(f['ckpt']))


def entropy(p):
    p = np.asarray(p)
    return float(-np.sum(p*np.log2(np.maximum(p,1e-300))))


def votes(x):
    """Larger is better. Split ties, so an exact tie does not count as a shallow win."""
    best = x == x.max(-1,keepdims=True)
    return best / best.sum(-1,keepdims=True)


def share(v):
    return v.reshape(-1,3).mean(0).tolist()


def info(distributions):
    a = np.array(distributions)
    pooled = a.mean(0)
    conditional = float(np.mean([entropy(row) for row in a]))
    h = entropy(pooled)
    return dict(entropy_bits=h,conditional_entropy_bits=conditional,mi_bits=h-conditional,
                fractional_entropy_reduction=(h-conditional)/h if h else None,
                pooled_mode=float(pooled.max()),role_modes=float(a.max(1).mean()),
                mode_advantage=float(a.max(1).mean()-pooled.max()))


def describe(z):
    # Natural shape (users, pos/neg, depths). The label signs map to BCE minima.
    signed = z*np.array([1.,-1.])[None,:,None]
    loss = np.logaddexp(0.,-signed)
    v = votes(signed)
    sorted_loss = np.sort(loss,axis=-1)
    gap = sorted_loss[:,:,1]-sorted_loss[:,:,0]
    # Exact expectation under independent random label swaps within each user.
    null = (votes(z)+votes(-z))*.5
    mean = loss.mean((0,1))
    selected = int(np.argmin(mean))
    best = float(sorted_loss[:,:,0].mean())
    r = dict(bce_oracle_share=share(v),label_swap_expectation=share(null),
             positive=share(v[:,0]),negative=share(v[:,1]),
             exact_tie=float((v.max(-1)<1).mean()),
             fixed_bce=mean.tolist(),min_mean_bce_depth=selected+1,oracle_bce=best,
             mean_regret_vs_oracle=(mean-best).tolist())
    diff = (v-null).mean(1)
    r['excess_above_swap'] = diff.mean(0).tolist()
    r['excess_se'] = (diff.std(0,ddof=1)/np.sqrt(len(z))).tolist()
    r['gap_sensitivity']={}
    for eps in THRESHOLDS:
        take = gap>eps
        r['gap_sensitivity'][str(eps)] = dict(coverage=float(take.mean()),
              distribution=share(v[take]) if take.any() else None)
    # Direct 1 vs 3 comparison. Majority preferences and aggregate gains can disagree.
    delta = loss[:,:,2]-loss[:,:,0]
    r['stop1_vs3'] = dict(fraction_better=float((delta>0).mean()),
              fraction_worse=float((delta<0).mean()),avg_gain_if_better=float(delta[delta>0].mean()) if (delta>0).any() else None,
              avg_cost_if_worse=float(-delta[delta<0].mean()) if (delta<0).any() else None,
              delta_bce=float(-delta.mean()))
    r['gap_weighted'] = ((v*gap[...,None]).sum((0,1))/gap.sum()).tolist() if gap.sum()>0 else None
    # A pairwise continuous ranking criterion and actual discrete GAUC credit.
    margins = z[:,0]-z[:,1]
    r['largest_margin'] = share(votes(margins))
    prob = expit(z.astype(np.float32))
    correct = (1.+np.sign(prob[:,0]-prob[:,1]).astype(float))/2
    r['gauc'] = correct.mean(0,dtype=float).tolist()
    r['pairs_no_change'] = float((np.ptp(correct,axis=1)==0).mean())
    unique = (correct==correct.max(1,keepdims=True)).sum(1)==1
    r['unique_gauc_winner_rate'] = float(unique.mean())
    r['unique_gauc_winner_given_unique'] = share(votes(correct[unique])) if unique.any() else None
    auc = []
    for j in range(3):
        nr = len(z)
        ranks = rankdata(prob[:,:,j].ravel().astype(np.float64))
        auc.append(float((ranks[::2].sum()-nr*(nr+1)/2)/(nr*nr)))
    r['auc'] = auc
    return r


def analyze(z,meta):
    if z.shape!=(meta['users'],2,len(LABELS),3) or not np.isfinite(z).all() or len(z)<2:
        raise ValueError('Expected finite, paired three-depth scores')
    if not np.all(z[:,:,:,2]==z[:,:,:1,2]):
        raise ValueError('All depth-three scores must be the same native predictions')
    roles = {k:describe(z[:,:,i,:].astype(float)) for i,k in enumerate(LABELS)}
    sets = {}
    for label,keys in [('four',LABELS),('global_only',LABELS[:3])]:
        sets[label] = {name:info([roles[k][name] for k in keys]) for name in
                       ('bce_oracle_share','positive','negative','label_swap_expectation','largest_margin')}
    return dict(source=meta,roles=roles,information=sets)


def pct(a):
    return ' / '.join(f'{x*100:.2f}%' for x in a) if a is not None else '—'


def report(output):
    info4 = output['information']['four']['bce_oracle_share']
    lines = [f"Amazon | {output['source']['users']:,} users | depths 1 / 2 / 3",
             'Role       BCE winner                     Random-label expectation         GAUC unchanged']
    for name,row in output['roles'].items():
        lines.append(f"{name:<10} {pct(row['bce_oracle_share']):30} {pct(row['label_swap_expectation']):32} {row['pairs_no_change']:.2%}")
    lines.append(f"MI {info4['mi_bits']:.5f} bits | entropy reduction {info4['fractional_entropy_reduction'] or 0:.3%} | pooled mode {info4['pooled_mode']:.2%} | per-role modes {info4['role_modes']:.2%}")
    for name,row in output['roles'].items():
        gap = row['gap_sensitivity']['0.001']
        lines.append(f"{name:<10} gap>0.001 kept {gap['coverage']:.2%} | {pct(gap['distribution'])} | largest margin {pct(row['largest_margin'])} | AUC {np.round(row['auc'],6).tolist()}")
    for name,row in output['roles'].items():
        d = row['stop1_vs3']
        lines.append(f"{name:<10} 1 vs 3 | lower BCE {d['fraction_better']:.2%} | delta BCE {d['delta_bce']:+.6f} | delta AUC {row['auc'][0]-row['auc'][2]:+.6f}")
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--probe',type=Path,default=Path('runs/token_probe/seed42/main/full/33_e2'))
    parser.add_argument('--scores',type=Path,help='Local paired logits from manual fixed-weight replay')
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    data = from_scores(args.scores) if args.scores else from_shards(args.probe)
    output = analyze(*data)
    print(report(output))
    if args.out:
        args.out.parent.mkdir(parents=True,exist_ok=True)
        args.out.write_text(json.dumps(output,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
