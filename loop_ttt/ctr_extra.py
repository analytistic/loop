"""TaobaoAds and KuaiVideo adapters for the same six-arm interaction study."""
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from loop_ttt import ctr18 as study
from loop_ttt.ctr18_report import EXITS, METRICS, measures
from loop_ttt.role_data import configuration, dataset, feature_names, SIZES
from loop_ttt.role_metrics import Panel

c = study.c
NAMES = ('taobaoads','kuaivideo')
KEYS = json.loads(Path(__file__).with_name('ctr_split_keys.json').read_text())


def verify_keys(name, split, data, fc=None):
    """Compare every (user, target, click) row in order with independent CSV digests."""
    if name == 'amazon':
        users, items, y = data.x[:,0], data.x[:,1], data.x[:,3]
    else:
        target = 'adgroup_id' if name == 'taobaoads' else 'item_id'
        users, items, y = data.users, data.sparse[:,feature_names(fc).index(target)], data.y
    digest = hashlib.sha256()
    for start in range(0, len(y), 65536):
        sl = slice(start, start+65536)
        digest.update(np.column_stack((users[sl], items[sl], y[sl])).astype('<i4',copy=False))
    record = dict(rows=len(y), positive=int(y.sum()), hash=digest.hexdigest())
    if record != KEYS[name][split]:
        raise RuntimeError(f'{name}/{split} does not match original CSV keys: {record}')
    print('CTR54_SPLIT_OK', name, split, record, flush=True)


class MultiPanel(Panel):
    """Exact within-user logistic loss, weighted by eligible impressions as for GAUC."""
    def pair_loss(self, z):
        if not hasattr(self, '_pair_rows'):
            order = np.argsort(self.group, kind='stable')
            self._pair_rows = order[self.pos[order]], order[~self.pos[order]]
        pos, neg = (np.asarray(z[rows], dtype=np.float64) for rows in self._pair_rows)
        n, m = self.npos.astype('int64'), self.nneg.astype('int64')
        start_p, start_n = n.cumsum()-n, m.cumsum()-m
        pairs = n*m
        ends = pairs.cumsum()
        sums = np.zeros(len(n))
        # No quadratic matrix in memory, even for very long histories.
        chunk = 1_000_000
        for i in range(0, int(ends[-1]), chunk):
            ix = np.arange(i, min(i+chunk, int(ends[-1])))
            user = np.searchsorted(ends, ix, side='right')
            offset = ix - ends[user] + pairs[user]
            diff = neg[start_n[user]+offset%m[user]] - pos[start_p[user]+offset//m[user]]
            sums += np.bincount(user, weights=np.logaddexp(0., diff), minlength=len(n))
        loss = sums/np.maximum(pairs,1)
        mean = float(np.average(loss, weights=self.weight))
        return mean, self.weight*(loss-mean)/self.weight.sum()

    def with_pairs(self, z):
        values, influence = self.compute(z)
        values['pair'], influence['pair'] = self.pair_loss(z)
        return values, influence


def get_data(name, smoke, verify=False):
    if name not in NAMES:
        raise ValueError(name)
    fc, train, test, fit, valid, meta = dataset(name)
    if len(valid) or len(fit) != len(train.y) or (len(train.y),len(test.y)) != SIZES[name]:
        raise ValueError('Require complete original splits')
    del fit, valid
    if verify:
        verify_keys(name, 'train', train, fc)
        verify_keys(name, 'test', test, fc)
    if smoke:
        # Deterministic small subset, retain mixed-label groups.
        from loop_ttt.role_paths import sample_pairs
        ids = np.sort(sample_pairs(test, fc, 16).ravel())
        if len(ids) < 4:
            raise RuntimeError('Too few test pairs')
    else:
        ids = np.arange(len(test.y))
    panel = MultiPanel(test.y[ids], test.users[ids])
    return fc, train, test, ids, panel


def settings(name, seed, arm, smoke, fc):
    cfg = configuration(name, seed, 3)
    cfg.training.test_batch_size = 256
    rows, tests = SIZES[name]
    if smoke:
        rows = cfg.training.batch_size = 8
    steps = math.ceil(rows / cfg.training.batch_size)
    r = dict(study='ctr54_v1', dataset=name, seed=seed, arm=arm, epochs=1, smoke=smoke,
             config=json.loads(json.dumps(asdict(cfg))), fields=feature_names(fc),
             source_keys=KEYS[name], micro=c.tr.MICRO, train_rows=rows, validation_rows=0,
             source_test_rows=tests, steps_per_epoch=steps, task_weights=[.25]*4,
             checkpoint_interval=1000, device=c.tr.DEVICE, torch=str(torch.__version__),
             numpy=str(np.__version__))
    return cfg, r


def save_array(path, data):
    tmp = path.with_suffix('.tmp')
    with tmp.open('wb') as f:
        np.save(f, data, allow_pickle=False)
    tmp.replace(path)


def job(root, name, seed, arm, smoke):
    folder = root / f'seed{seed}' / arm
    fc, train, test, ids, panel = get_data(name, smoke)
    cfg, r = settings(name, seed, arm, smoke, fc)
    for f in ['config.json', 'trained.json']:
        if (folder/f).exists() and c.read(folder/f) != r:
            raise ValueError(f'Incompatible {folder/f}')
    c.dump(folder/'config.json', r)
    model = study.build(cfg, arm, fc)
    count = sum(p.numel() for p in model.parameters())
    if smoke:
        # A full-vocabulary step and evaluation. Avoid retaining 15 GB of smoke weights.
        opt = torch.optim.AdamW(c.tr.Trainer._build_param_groups(model,cfg.training),
                                lr=cfg.training.lr)
        metrics, _ = c.tr.update(model, opt, train, np.arange(r['train_rows']), cfg)
        del opt
        model.zero_grad(set_to_none=True)
        row = dict(epoch=1, updates=1, train_bce=metrics[:4].tolist(),
                   task_bce=float(metrics[:4].mean()),
                   weighted_moe=float(metrics[4])*cfg.model.moe_balance_coeff)
        c.dump(folder/'history.json', [row])
    else:
        if not (folder/'trained.json').exists():
            c.train(folder,model,train,cfg,r)
        else:
            ckpt = c.load(folder/'epoch1.pt')
            if ckpt['record'] != r or ckpt['epoch'] != 1:
                raise RuntimeError('Wrong checkpoint')
            model.load_state_dict(ckpt['model'], strict=True)
            del ckpt
        row, = c.read(folder/'history.json')
        if row['updates'] != r['steps_per_epoch']:
            raise ValueError('Wrong number of updates')
    c.tr.log(folder, 'evaluating', dataset=name, seed=seed, arm=arm, test=panel.info)
    z = study.predict(model,test,ids,cfg.training.test_batch_size)
    ms = None if smoke else study.latency(model,test,ids)
    save_array(folder/'test1.npy', z)
    measured = measures(panel, z)
    scores = {key: values for key,(values,_) in measured.items()}
    influence = np.array([[measured[k][1][m] for m in METRICS] for k in EXITS])
    save_array(folder/'influence1.npy', influence)
    result = dict(seed=seed,arm=arm,dataset=name,test=panel.info,params=count,reused=False,
                  epochs=[dict(train=row,scores=scores)],ms256=ms)
    c.dump(folder/'result.json',result)
    c.tr.log(folder,'complete',seed=seed,arm=arm,dataset=name,exit3=scores['exit3'],ms256=ms)
