"""Summaries contain metrics and aggregate diagnostics only."""
from collections import defaultdict
import csv
import fcntl

import numpy as np
from loop_ttt.role_data import DATASETS
from loop_ttt.role_paths import ARMS
from loop_ttt.token_depth_utils import dump,read

METRICS = ('auc','gauc','bce')


def summarize(root):
    with (root/'summary.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        write(root)


def write(root):
    jobs,comparisons,rows = {},{},[]
    by = defaultdict(list)
    for name in DATASETS:
        for base in sorted((root/name).glob('seed*')):
            seed = int(base.name[4:])
            for arm in ARMS:
                path = base/arm
                if not (path/'done.json').exists():
                    continue
                key = f'{name}/{seed}/{arm}'
                final = read(path/'report.json')
                info = read(path/'done.json')
                jobs[key] = dict(**info,**final)
                if (path/'early/report.json').exists():
                    jobs[key]['epoch1'] = read(path/'early/report.json')
                for k,m in final['metrics'].items():
                    rows.append(dict(dataset=name,seed=seed,arm=arm,inference=k,**m,
                        median_ms_256=final['median_ms_256'].get(k,'')))
                if 'user@1' in final['vs_native']:
                    by[name,f'{arm}_stop - {arm}'].append((seed,final['vs_native']['user@1']))
            if (base/'comparisons.json').exists():
                table = read(base/'comparisons.json')
                comparisons[f'{name}/{seed}'] = table
                for label,values in table.items():
                    if '_stop - ' not in label:
                        by[name,label].append((seed,values))
    grouped = {}
    for (name,label),vals in sorted(by.items()):
        stats = dict(seeds=sorted(s for s,_ in vals))
        for k in METRICS:
            x = np.array([v[k]['delta'] for _,v in vals])
            stats[k] = dict(mean=float(x.mean()),sd=float(x.std(ddof=1)) if len(x)>1 else None,
                            wins=int((x<0 if k=='bce' else x>0).sum()))
        grouped[f'{name}/{label}'] = stats
    expected = {f'{name}/{seed}/{arm}' for name in DATASETS for seed in (42,73,137) for arm in ARMS}
    remaining = sorted(expected-set(jobs))
    dump(root/'summary.json',dict(jobs=jobs,comparisons=comparisons,across_seeds=grouped,remaining=remaining))
    if rows:
        with (root/'metrics.tmp').open('w',newline='') as f:
            writer = csv.DictWriter(f,fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        (root/'metrics.tmp').replace(root/'metrics.csv')
    lines = ['# LoopCTR 用户 ID 更新实验', '',
        f'目录 {root.name}，标准矩阵完成 {len(expected)-len(remaining)}/{len(expected)}。smoke 仅验证执行路径。',
        '','U2、U3 为从训练起限制 User ID 的更新次数。22_stop、33_stop 为统一训练后在推理时限制。均保留第一轮状态。差值为左减右，跨种子报告算术平均、样本标准差及改善的种子数。','',
        '| 数据 | 对照 | n | ΔAUC ± SD | AUC 胜 | ΔGAUC ± SD | GAUC 胜 | ΔBCE ± SD | BCE 胜 |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for k,v in grouped.items():
        if k.split('/')[1] not in ('33_stop - 33','22_stop - 22','U3 - 33','U2 - 22',
                                   'U3 - 33_stop','U2 - 22_stop','U2 - 21','U3 - 21','21 - 22'):
            continue
        parts = [*k.split('/'),str(len(v['seeds']))]
        for m in METRICS:
            a = v[m]
            sd = f"{a['sd']:.6f}" if a['sd'] is not None else '—'
            parts += [f"{a['mean']:+.6f} ± {sd}",str(a['wins'])]
        lines.append('| '+' | '.join(parts)+' |')
    lines += ['','## 逐种子测试结果','','| 数据 | seed | 训练 | 推理 | AUC | GAUC | BCE | ms/256 |',
              '|---|---:|---|---|---:|---:|---:|---:|']
    for row in rows:
        if row['inference'] not in ('native','user@1','restore'):
            continue
        vals = [f'{row[k]:.6f}' for k in METRICS]
        ms = row['median_ms_256']
        lines.append('| '+' | '.join([str(row[k]) for k in ('dataset','seed','arm','inference')]+
                                      vals+[f'{ms:.3f}' if ms!='' else '—'])+' |')
    (root/'summary.md.tmp').write_text('\n'.join(lines)+'\n')
    (root/'summary.md.tmp').replace(root/'summary.md')
