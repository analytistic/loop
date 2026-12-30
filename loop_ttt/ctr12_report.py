"""Report paired effects for the prespecified 2 x 2 x 3 Amazon study."""
from collections import defaultdict
import csv
from pathlib import Path
import numpy as np

from loop_ttt.ctr12_eval import COLUMNS, STOPS, comparisons, measure
from loop_ttt.role_metrics import contrast
from loop_ttt.token_depth_utils import dump, read

ARMS = ('loop_multi', 'stack_multi', 'loop_last', 'stack_last')
SEEDS = (42, 73, 137)
METRICS = ('auc', 'gauc', 'bce')


def save_table(path, rows):
    if not rows:
        return
    tmp = path.with_suffix('.csv.tmp')
    with tmp.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def flatten(c):
    return {key: item for m in METRICS for key, item in zip(
        (m, m+'_low', m+'_high'), (c[m]['delta'], *c[m]['ci95_user']), strict=True)}


def seed_contrasts(directory, test_panel):
    # Call once when a complete seed is available. No unpaired error propagation.
    arms = {a: measure(test_panel, np.load(directory/a/'logits.npy', mmap_mode='r')) for a in ARMS}
    return [dict(target=target, comparison=name, **flatten(contrast(x, y)))
            for target, name, x, y in comparisons(arms)]


def report(root: Path, seeds, test_panel, refresh=False):
    metrics, differences, missing, complete = [], [], [], []
    means = defaultdict(list)
    for seed in seeds:
        folder = root/f'seed{seed}'
        complete_seed = True
        for arm in ARMS:
            path = folder/arm/'result.json'
            if not path.exists():
                missing.append(f'{seed}/{arm}')
                complete_seed = False
                continue
            r = read(path)
            if (r['seed'], r['arm'], r['test']) != (seed, arm, test_panel.info):
                raise ValueError(f'Incompatible result: {path}')
            complete.append(f'{seed}/{arm}')
            for key in COLUMNS:
                score = r['scores'][key]
                metrics.append(dict(seed=seed, arm=arm, target=key, **score))
                means[key, arm, 'absolute'].append(score)
                if key in STOPS:
                    delta = flatten(r['stop_minus_exit3'][key])
                    differences.append(dict(seed=seed, target=key, comparison=arm, **delta))
                    means[key, arm, 'stop-exit3'].append(delta)
        if complete_seed:
            file = folder/'contrasts.json'
            if refresh or not file.exists():
                dump(file, seed_contrasts(folder, test_panel))
            for row in read(file):
                differences.append(dict(seed=seed, **row))
                means[row['target'], row['comparison'], 'contrast'].append(row)
    averages = []
    for (target, group, kind), rows in means.items():
        line = dict(target=target, comparison=group, kind=kind, n=len(rows))
        for m in METRICS:
            x = np.array([r[m] for r in rows])
            line[m] = float(x.mean())
            line[m+'_sd'] = float(x.std(ddof=1)) if len(rows) > 1 else ''
            line[m+'_positive'] = int((x > 0).sum()) if kind != 'absolute' else ''
        averages.append(line)
    save_table(root/'metrics.csv', metrics)
    save_table(root/'contrasts.csv', differences)
    save_table(root/'means.csv', averages)
    dump(root/'progress.json', dict(complete=complete, remaining=missing,
                                   metrics=len(metrics), contrasts=len(differences)))
    lines = [f'# Amazon · {len(complete)}/{len(ARMS)*len(seeds)}',
             'Finished runs only. All stop effects are measured against exit 3 of the same model.',
             'AUC and GAUC favor positive changes. BCE favors negative changes.', '',
             '| seed | model | exit 1 AUC | exit 3 AUC | exit 3 GAUC | exit 3 BCE | User@1 ΔAUC | ΔGAUC | ΔBCE |',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in metrics:
        if r['target'] != 'exit3':
            continue
        def at(rows, key, value):
            return next(x for x in rows if x['seed']==r['seed'] and x['target']==key and value(x))
        one = at(metrics, 'exit1', lambda x: x['arm']==r['arm'])
        stop = at(differences, 'user@1', lambda x: x['comparison']==r['arm'])
        lines.append(f"| {r['seed']} | {r['arm']} | {one['auc']:.6f} | "
                     + ' | '.join(f'{r[m]:.6f}' for m in METRICS) + ' | '
                     + ' | '.join(f'{stop[m]:+.6f}' for m in METRICS) + ' |')
    lines += ['', '## Mean stop effects and interaction across completed seeds',
              'Interaction = (loop_multi − stack_multi) − (loop_last − stack_last) on stop effects.',
              '', '| stop | comparison | n | ΔAUC | ΔGAUC | ΔBCE |', '|---|---|---:|---:|---:|---:|']
    for a in averages:
        if a['target'] in STOPS and (a['kind']=='stop-exit3' or a['comparison']=='interaction'):
            lines.append(f"| {a['target']} | {a['comparison']} | {a['n']} | "
                         + ' | '.join(f'{a[m]:+.6f}' for m in METRICS) + ' |')
    tmp = root/'summary.md.tmp'
    tmp.write_text('\n'.join(lines)+'\n')
    tmp.replace(root/'summary.md')
    print(f"Finished {len(complete)}/{len(complete)+len(missing)}. See {root/'summary.md'}", flush=True)
    return missing
