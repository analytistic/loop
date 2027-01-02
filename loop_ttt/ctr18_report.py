"""Fixed-exit metrics and paired test differences for the six-arm study."""
from collections import defaultdict
import numpy as np

from loop_ttt.ctr12_report import save_table
from loop_ttt.token_depth_utils import dump, read

ARMS = ('loop_multi', 'uu_multi', 'stack_multi', 'su_multi', 'read_multi', 'dual_multi')
EXITS = tuple(f'exit{i}' for i in range(4))
METRICS = ('auc', 'gauc', 'bce', 'pair')
PAIRS = [(arm, ref) for arm in ARMS[1:] for ref in ('loop_multi', 'stack_multi') if arm != ref]
PAIRS += [('uu_multi','su_multi'), ('uu_multi','read_multi'), ('dual_multi','read_multi')]


def measures(panel, scores):
    if scores.shape != (panel.info['rows'], 4) or not np.isfinite(scores).all():
        raise ValueError('Invalid test matrix')
    if hasattr(panel, 'pair_loss'):
        return {col: panel.with_pairs(z) for col, z in zip(EXITS, scores.T, strict=True)}
    if not np.all((panel.npos == 1) & (panel.nneg == 1)):
        raise ValueError('Expected exactly one positive and one negative per test user')
    result = {}
    for col, z in zip(EXITS, scores.T, strict=True):
        values, influence = panel.compute(z)
        margins = np.bincount(panel.group, weights=np.where(panel.pos, z, -z))
        pair = np.logaddexp(0., -margins)
        values['pair'] = float(pair.mean())
        influence['pair'] = (pair - pair.mean())/len(pair)
        result[col] = values, influence
    return result


def paired(a, b):
    row = {}
    for key in METRICS:
        delta = a[0][key] - b[0][key]
        influence = a[1][key] - b[1][key]
        width = 1.96 * float(np.sqrt((influence**2).sum()*len(influence)/(len(influence)-1)))
        row.update({key:delta, key+'_low':delta-width, key+'_high':delta+width})
    return row


def saved_measures(folder, epoch, panel):
    # Large test sets save each per-user influence once for all seed-matched comparisons.
    path = folder/f'influence{epoch}.npy'
    if not path.exists():
        return measures(panel, np.load(folder/f'test{epoch}.npy', mmap_mode='r'))
    influence = np.load(path, mmap_mode='r')
    if influence.shape != (4, len(METRICS), panel.info['users']):
        raise ValueError(f'Invalid per-user matrix {path}')
    scores = read(folder/'result.json')['epochs'][epoch-1]['scores']
    return {key: (scores[key], dict(zip(METRICS, arr, strict=True)))
            for key, arr in zip(EXITS, influence, strict=True)}


def differences(folder, available, panel, refresh, epochs):
    path = folder/'paired.json'
    pairs = [(a,b) for a,b in PAIRS if a in available and b in available]
    if not pairs:
        return []
    previous = read(path) if path.exists() and not refresh else {}
    missing = [(a,b) for a,b in pairs if a+'-'+b not in previous]
    if missing:
        for a,b in missing:
            previous[a+'-'+b] = []
        for epoch in range(1, epochs+1):
            by_arm = {arm: saved_measures(folder/arm, epoch, panel)
                      for arm in {arm for pair in missing for arm in pair}}
            for a,b in missing:
                label = a+'-'+b
                for target in EXITS:
                    row = paired(by_arm[a][target], by_arm[b][target])
                    previous[label].append(dict(comparison=label, epoch=epoch, target=target, **row))
        dump(path, previous)
    return [row for a,b in pairs for row in previous[a+'-'+b]]


def report(root, seeds, panel, refresh=False, *, dataset='Amazon Electronics', epochs=2):
    root.mkdir(parents=True, exist_ok=True)
    metrics, deltas, done, todo = [], [], [], []
    groups = defaultdict(list)
    for seed in seeds:
        folder = root/f'seed{seed}'
        available = []
        for arm in ARMS:
            path = folder/arm/'result.json'
            if not path.exists():
                todo.append(f'{seed}/{arm}')
                continue
            data = read(path)
            if (data['seed'],data['arm'],data['test']) != (seed,arm,panel.info):
                raise ValueError(f'Incompatible result {path}')
            if len(data['epochs']) != epochs:
                raise ValueError(f'Wrong epoch count in {path}')
            done.append(f'{seed}/{arm}')
            available.append(arm)
            for e, row in enumerate(data['epochs'],1):
                t = row['train']
                for d, target in enumerate(EXITS):
                    scores = row['scores'][target]
                    metrics.append(dict(seed=seed, arm=arm, epoch=e, target=target, **scores,
                                        train_bce=t['train_bce'][d], train_task=t['task_bce'],
                                        train_moe=t['weighted_moe'], train_total=t['task_bce']+t['weighted_moe'],
                                        params=data['params'], reused=data['reused'],
                                        ms256=data['ms256'] if (e,d)==(epochs,3) else ''))
                    groups['score',e,arm,target].append(scores)
        for row in differences(folder, available, panel, refresh, epochs):
            deltas.append(dict(seed=seed, **row))
            groups['delta',row['epoch'],row['comparison'],row['target']].append(row)
    means = []
    for (kind, epoch, name, target), rows in groups.items():
        rec = dict(kind=kind, epoch=epoch, name=name, target=target, n=len(rows))
        for key in METRICS:
            x = np.array([r[key] for r in rows])
            rec[key] = float(x.mean())
            rec[key+'_sd'] = float(x.std(ddof=1)) if len(rows)>1 else ''
            rec[key+'_wins'] = int(((x<0) if key in ('pair','bce') else (x>0)).sum()) if kind=='delta' else ''
        means.append(rec)
    save_table(root/'metrics.csv', metrics)
    save_table(root/'contrasts.csv', deltas)
    save_table(root/'means.csv', means)
    lines = [f'# {dataset} · {len(done)}/{len(done)+len(todo)}', '',
             f'Epoch {epochs}. Train BCE is the exposure-weighted average for that exit. '
             'Pair loss averages positive-negative pairs per user, weighted by eligible exposures.', '',
             '| Seed | Arm | Exit | Train BCE | Test BCE | AUC | GAUC | Pair loss | ms/256 |',
             '|---:|---|---|---:|---:|---:|---:|---:|---:|']
    for r in metrics:
        if r['epoch'] == epochs:
            lines.append('| {seed} | {arm} | {target} | {train_bce:.6f} | {bce:.6f} | '
                         '{auc:.6f} | {gauc:.6f} | {pair:.6f} | {ms256} |'.format(**r))
    lines.extend(['', f'## Paired differences at exit 3, epoch {epochs}', '',
                  '| First minus second | Seeds | AUC | GAUC | BCE | Pair loss |',
                  '|---|---:|---:|---:|---:|---:|'])
    for r in means:
        if (r['kind'],r['epoch'],r['target']) == ('delta',epochs,'exit3'):
            lines.append('| {name} | {n} | {auc:+.6f} | {gauc:+.6f} | {bce:+.6f} | {pair:+.6f} |'.format(**r))
    (root/'summary.tmp').write_text('\n'.join(lines)+'\n')
    (root/'summary.tmp').replace(root/'summary.md')
    status = dict(complete=done,remaining=todo,metrics=len(metrics),contrasts=len(deltas))
    if not todo and len(deltas) != len(seeds)*len(PAIRS)*4*epochs:
        raise RuntimeError('Missing paired comparisons')
    dump(root/'progress.json',status)
    print('CTR18_PROGRESS', len(done), '/', len(done)+len(todo), flush=True)
    return status
