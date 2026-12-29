"""Lock depth choices on epoch-two validation, score all nine and compare paired users."""
import argparse
import fcntl
import time

import numpy as np
from scipy.special import expit
import torch

from amazon_data import Amazon, CACHE
import train_amazon as tr
from loop_ttt.token_depth_utils import config, dump, interval, load, metrics, read
from loop_ttt.token_depth_utils import logloss, secondary_influence
from loop_ttt.token_depth import Path as Schedule
from loop_ttt.train_token_depth import GRID, WORK, OUT, score

ARMS = sorted(GRID)
METRICS = ('auc', 'gauc', 'bce')


def select(valid):
    def pick(uniform):
        return max((a for a in ARMS if (a[0] == a[1]) == uniform), key=lambda a: valid[a]['auc'])
    return dict(uniform=pick(True), mixed=pick(False))


def contrasts(vals, infl, choice):
    def compare(arms, coeff):
        row = {}
        for metric in METRICS:
            d = float(sum(w * vals[a][metric] for a,w in zip(arms, coeff, strict=True)))
            v = sum(w * infl[a][metric] for a,w in zip(arms, coeff, strict=True))
            row[metric] = d
            row[metric+'_ci95'] = interval(d, v)
        return row
    out = {'primary': compare([choice['mixed'],choice['uniform']], [1,-1])}
    for d in '123':
        out['S3-S1_at_G'+d] = compare(['3'+d,'1'+d],[1,-1])
        out['G3-G1_at_S'+d] = compare([d+'3',d+'1'],[1,-1])
    out['(31-11)-(33-13)'] = compare(['31','11','33','13'],[1,-1,-1,1])
    return out


def collect(base, data, ids, split):
    name = 'valid_epoch2' if split == 'valid' else 'test_epoch2'
    x = data.x[ids]
    y, users = x[:,3], x[:,0]
    keys, group, counts = np.unique(users,return_inverse=True,return_counts=True)
    scores, infl = {}, {}
    for a in ARMS:
        with np.load(base/a/(name+'.npz')) as rec:
            for k, v in [('index',ids),('labels',y),('users',users)]:
                np.testing.assert_array_equal(rec[k], v)
            z = rec['logits']
        assert z.shape == y.shape and np.isfinite(z).all()
        m, u, iv = metrics(y,expit(z),users)
        np.testing.assert_array_equal(u,keys)
        m['bce'] = logloss(y,z)
        infl[a] = dict(auc=iv,**secondary_influence(y,z,group,counts,m))
        scores[a] = m
        if split == 'valid':
            assert read(base/a/'valid_epoch2.json') == m
    return scores, infl


def make_model(base, arm):
    meta = read(base/arm/'config.json')
    checkpoint = load(base/arm/'epoch2.pt')
    assert checkpoint['meta'] == meta and checkpoint['epoch'] == 2
    s, g = map(int,arm)
    assert (s,g) == (meta['sequence'],meta['global_depth'])
    cfg = config(meta['seed'],max(s,g))
    model = tr.new_model(cfg)
    model.load_state_dict(checkpoint['model'],strict=True)
    model.eval()
    return model, Schedule(s,g)


@torch.inference_mode()
def benchmark(base, data, val, repeats=9):
    # One full inference including the common Entry and Exit. Same real batches in every round.
    rng = np.random.default_rng(712)
    sample = rng.choice(val,2048,replace=False)
    sample = sample[np.argsort(data.lengths[sample],kind='stable')]
    batches = [data.batch(rows,device=tr.DEVICE) for rows in np.split(sample,8)]
    for batch in batches:
        del batch['labels']
    loaded = {a: make_model(base,a) for a in ARMS}
    def sync():
        if tr.DEVICE != 'cpu':
            getattr(torch,tr.DEVICE).synchronize()
    def once(arm):
        model, schedule = loaded[arm]
        sync()
        start = time.perf_counter()
        for batch in batches:
            schedule.forward(model,batch)
        sync()
        return 1000*(time.perf_counter()-start)/len(batches)
    samples = {a:[] for a in ARMS}
    for a in ARMS:
        once(a)
    for _ in range(repeats):
        for a in rng.permutation(ARMS).tolist():
            samples[a].append(once(a))
    return dict(device=tr.DEVICE,batch=256,rounds=repeats,
                widths=[b['seq_values_0'].size(-1) for b in batches],ms=samples,
                median_ms={a:float(np.median(v)) for a,v in samples.items()})


def table(report):
    choice, delta = report['choice'], report['test_contrasts']['primary']
    def fmt(k):
        lo, hi = delta[k+'_ci95']
        return f'{delta[k]:+.6f} [{lo:+.6f}, {hi:+.6f}]'
    rows = [f"# Amazon 异构深度实验 · seed {report['seed']}", '',
            f"验证集选中异构 {choice['mixed']} 和统一 {choice['uniform']}，固定第二轮末。",
            '测试集差值为异构减统一，方括号内为固定模型的用户配对 95% 区间。', '',
            '| ΔAUC | ΔGAUC | ΔBCE |','|---:|---:|---:|',
            '| '+' | '.join(fmt(k) for k in METRICS)+' |','',
            '| 历史 | Global | 验证 AUC | 测试 AUC | 测试 GAUC | 测试 BCE | 256 条推理中位数 (ms) |',
            '|---:|---:|---:|---:|---:|---:|---:|']
    for arm in ARMS:
        v, t = report['valid'][arm],report['test'][arm]
        ms = report['timing']['median_ms'][arm]
        rows.append(f"| {arm[0]} | {arm[1]} | {v['auc']:.6f} | {t['auc']:.6f} | {t['gauc']:.6f} | {t['bce']:.6f} | {ms:.2f} |")
    rows.extend(['','## 分别加深两类 token 的测试集效应','',
                 '| 对照 | ΔAUC | ΔGAUC | ΔBCE |','|---|---:|---:|---:|'])
    for name, row in report['test_contrasts'].items():
        if name != 'primary':
            rows.append('| '+name+' | '+' | '.join(f'{row[k]:+.6f}' for k in METRICS)+' |')
    rows.extend(['','S 表示历史深度，G 表示 Global 深度。计时采用相同设备和输入，未模拟请求内跨候选缓存。',
                 '单种子结果无法估计重新训练的不确定性。详细口径见 [实验设计](README.md)。',''])
    return '\n'.join(rows)


def run(seed, test):
    base = WORK/f'seed{seed}'
    common = read(base/'common.json')
    assert common['seed'] == seed and common['device'] == tr.DEVICE
    assert common['data'] == read(CACHE/'manifest.json')
    for a in ARMS:
        meta = read(base/a/'config.json')
        assert all(meta[k]==v for k,v in common.items())
        assert read(base/a/'complete.json') == dict(arm=a,seed=seed,epochs=2,updates=2480)
    val = np.load(CACHE/'valid_idx.npy')
    data = Amazon()
    valid, infl = collect(base,data,val,'valid')
    choice = select(valid)
    locked = dict(seed=seed,choice=choice,valid=valid,epoch=2,
                  valid_contrasts=contrasts(valid,infl,choice))
    lock = OUT/f'seed{seed}_selection.json'
    if lock.exists():
        if read(lock) != locked:
            raise RuntimeError('Validation selection changed after locking')
    else:
        dump(lock,locked)
    print('Locked on validation',choice,flush=True)
    if not test:
        return
    test_data = Amazon('test')
    ids = np.arange(len(test_data.x))
    for a in ARMS:
        dest = base/a/'test_epoch2.npz'
        if not dest.exists():
            model, path = make_model(base,a)
            score(model,path,test_data,ids,2048,dest)
            del model
            tr.release_cache()
        print('Scored',a,flush=True)
    results, inf = collect(base,test_data,ids,'test')
    report = dict(**locked,test=results,test_contrasts=contrasts(results,inf,choice))
    dump(OUT/f'seed{seed}.json',report)
    report['timing'] = benchmark(base,data,val)
    dump(OUT/f'seed{seed}.json',report)
    md = OUT/f'seed{seed}.md'
    md.write_text(table(report))
    print(md.read_text(),flush=True)
    tr.log(base,'report_complete',seed=seed,primary=report['test_contrasts']['primary'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--test',action='store_true')
    args = parser.parse_args()
    with (WORK/f'seed{args.seed}'/'train.lock').open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args.seed,args.test)
