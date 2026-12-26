"""AUC decomposition for four original exits. No classifier fitting or routing."""
import json
import numpy as np
from loop_policy import RUN, fast_auc

OUT = RUN.parent / "ttt_history"


def count_wins2(a, b):
    """Twice the number of (a_i, b_j) wins, including half-credit for ties."""
    values = np.sort(b)
    return int((np.searchsorted(values, a, side='left') +
                np.searchsorted(values, a, side='right')).sum())


def joint_wins4(a, b, s, t):
    """4 * sum_ij win(a_i,b_j) win(s_i,t_j). Sweep negatives by score t.

    A Fenwick tree counts negatives with b <= a. Average the strict and weak
    sweeps for a half-tie in t, while averaging both endpoints for ties in b.
    """
    order = np.argsort(t, kind='stable')
    b, t = b[order], t[order]
    idx = np.argsort(s, kind='stable')
    a, s = a[idx], s[idx]
    values, inv = np.unique(b, return_inverse=True)
    ranks = (inv.ravel()+1).tolist()
    lt = np.searchsorted(values, a, side='left').tolist()
    le = np.searchsorted(values, a, side='right').tolist()
    total = 0
    for side in ('left','right'):
        tree = [0]*(len(values)+1)
        processed = 0
        for end, low, high in zip(np.searchsorted(t, s, side=side).tolist(), lt, le):
            while processed < end:
                k = ranks[processed]
                while k < len(tree):
                    tree[k] += 1
                    k += k & -k
                processed += 1
            for k in (low, high):
                while k:
                    total += tree[k]
                    k -= k & -k
    return total


def validate_counts():
    rng = np.random.default_rng(1945)
    def win(x,y):
        return (1 + np.sign(x[:,None]-y[None,:]))/2
    for m,n in [(1,1),(12,9),(91,38)]:
        for _ in range(10):
            a,s = rng.integers(-5,6,(2,m))
            b,t = rng.integers(-5,6,(2,n))
            assert count_wins2(a,b) == 2*win(a,b).sum()
            assert joint_wins4(a,b,s,t) == 4*(win(a,b)*win(s,t)).sum()


def measure():
    data = np.load(RUN/'test_trajectories.npz')
    z = data['logits'].astype(float)
    y = data['labels'].astype(int)
    pos,neg = y==1, y==0
    pairs = int(pos.sum()*neg.sum())
    lo,hi = z.min(1),z.max(1)
    best2 = count_wins2(hi[pos],lo[neg])
    worst2 = count_wins2(lo[pos],hi[neg])
    upper,lower = best2/(2*pairs),worst2/(2*pairs)
    span = upper-lower
    assert abs(upper-fast_auc(y,np.where(pos,hi,lo))) < 1e-12
    assert abs(lower-fast_auc(y,np.where(pos,lo,hi))) < 1e-12
    fixed = [float(fast_auc(y,score)) for score in z.T]
    base = max(fixed)
    gap = upper-base
    def stats(auc):
        assert lower <= auc <= upper
        return dict(auc=auc,recovery=(auc-base)/gap,
                    weighted_correct_on_changeable=(auc-lower)/span)
    result = dict(pairs=pairs, oracle=upper, reverse_oracle=lower, span=span,
                  gap=gap, changeable_pair_mass=(best2-worst2)/2,
                  fixed=[stats(a) for a in fixed],
                  targets={str(f):stats(base+f*gap) for f in (.3,.4,.7)})
    saved = np.load(RUN.parent/'loop_policy'/'decisions.npz')
    rules = {k:saved[k][:,0] for k in ('rich_strict','rich_backtrack','rich_fullscan')}
    rules['drift'] = np.load(RUN.parent/'exact_exit'/'stopping_depth.npz')['drift']
    result['policies'] = {k: stats(float(fast_auc(y,z[np.arange(len(z)),d])))
                          for k,d in rules.items()}
    # Only a ranking diagnostic. No claim this ordering can be produced from the exits.
    readouts = np.load(RUN.parent/'loop_policy'/'readout_logits.npz')
    result['free_comparator'] = {}
    for name in ('rich0','rich2'):
        s = readouts[name]
        right4 = (joint_wins4(hi[pos],lo[neg],s[pos],s[neg]) -
                  joint_wins4(lo[pos],hi[neg],s[pos],s[neg]))
        result['free_comparator'][name] = dict(
            auc_direct=float(fast_auc(y,s)),
            weighted_correct_on_changeable=right4/(2*(best2-worst2)))
    return result


if __name__ == '__main__':
    validate_counts()
    result = measure()
    OUT.mkdir(exist_ok=True)
    (OUT/'pair_ceiling.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
