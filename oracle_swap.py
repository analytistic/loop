"""Conditional trajectory swap. For offline diagnosis only, never for routing."""
import json
import numpy as np
from loop_policy import RUN, fast_auc


def experiment():
    data = np.load(RUN/'test_trajectories.npz')
    z = data['logits'].astype(float)
    y = data['labels'].astype(int)
    # Use logits throughout so adding offsets cannot produce invalid probabilities.
    # In exact arithmetic AUC is invariant under the increasing sigmoid.
    fixed = [float(fast_auc(y, col)) for col in z.T]
    base = int(np.argmax(fixed))
    assert base == 2
    order = np.argsort(z[:, base], kind='stable')
    anchor = z[order, base]
    y = y[order]
    residuals = z[order] - anchor[:, None]
    # Oracle sees the labels, and picks the max score on positives and min on negatives.
    hi = residuals.max(1)
    lo = residuals.min(1)
    # Always reselect using the recipient's label, including after a swap.
    max_depth = residuals.argmax(1)
    min_depth = residuals.argmin(1)
    original_depth = np.where(y, max_depth, min_depth)
    def oracle(donor):
        return float(fast_auc(y, anchor + np.where(y, hi[donor], lo[donor])))
    ids = np.arange(len(y))
    reference = oracle(ids)
    gap = reference - fixed[base]
    results = dict(rows=len(y), fixed=fixed, anchor=base, oracle=reference, gap=gap,
                   targets={str(f):dict(auc=fixed[base]+f*gap,delta=f*gap)
                            for f in (0.1,0.2,0.3,0.4,0.6,0.7)}, permutations={})
    for size in (128, 512):
        rng = np.random.default_rng(925 + size)
        end = len(y)//size*size
        bins = ids[:end].reshape(-1,size)
        trials = []
        depth_changes = []
        for _ in range(30):
            # Random cycles have no fixed points. All four offsets travel together.
            groups = rng.permuted(bins, axis=1)
            donor = np.empty_like(ids)
            donor[groups] = np.roll(groups, 1, axis=1)
            tail = rng.permutation(ids[end:])
            assert len(tail) != 1
            donor[tail] = np.roll(tail,1)
            assert (donor != ids).all() and np.all(donor//size == ids//size)
            trials.append(oracle(donor))
            new_depth = np.where(y, max_depth[donor], min_depth[donor])
            depth_changes.append(float(np.mean(new_depth != original_depth)))
        avg = float(np.mean(trials))
        results['permutations'][size] = dict(repeats=len(trials), mean_oracle=avg,
            mean_fraction_oracle_depth_changed=float(np.mean(depth_changes)),
            std=float(np.std(trials,ddof=1)), average_gap=avg-fixed[base],
            fraction_of_original_gap=(avg-fixed[base])/gap)
    return results


if __name__ == '__main__':
    result = json.dumps(experiment(),indent=2)
    (RUN.parent/'ttt_history'/'oracle_swap.json').write_text(result+'\n')
    print(result)
