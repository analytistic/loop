"""Amazon Electronics: middle-block sharing x exit supervision, 3 matched seeds."""
import argparse
from dataclasses import asdict
import json
from contextlib import contextmanager
import fcntl
import gc
import hashlib
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

import amazon_data as am
import train_amazon as tr
from loop_ttt.ctr12_eval import COLUMNS, panel, predict, summarize
from loop_ttt.ctr12_report import ARMS, SEEDS, report
from loop_ttt.stackctr import StackCTR
from loop_ttt.token_depth_utils import config, dump, load, read

# Hash the C-contiguous data, independent of directory and .npy header.
HASHES = {
    'train_features': '7d8fd28e6dcb36a7d7d1f97f474a399514cb11c2a4f82cb7c0b5929ca983d76a',
    'train_hist': 'c6a63df4994e2311e2beb000589f0d698beee03d38dc8ccec9ac0affd950db4d',
    'test_features': '61a210133672981f8ac47e110cf0039ffcf4e70ff7cfee3572287333a1e1a0e3',
    'test_hist': 'cd1d96e73a82f2b05d7b3a39556640b537798811d8b39d72a160672102cd4b46',
}


@contextmanager
def exclusive(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory/'.ctr12.lock').open('a') as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f'Another process is writing {directory}')
        yield


def prepare(cache):
    am.CACHE = cache
    if not (cache/'manifest.json').is_file():
        with exclusive(cache):
            if not (cache/'manifest.json').is_file():
                if any(cache.glob('*.npy')):
                    raise ValueError('Incomplete cache. Set CTR_CACHE to a fresh local directory.')
                subprocess.run(['bash', 'data/launch.sh', 'amazon'], cwd=am.ROOT, check=True,
                               env=dict(os.environ, PYTHON=sys.executable))
                am.prepare(full_train=True)
    for split, rows in am.SIZES.items():
        for field, shape, dtype in [('features', (rows, 5), np.int32),
                                    ('hist', (rows, 2, 100), np.uint16)]:
            name = split+'_'+field
            arr = np.load(cache/(name+'.npy'), mmap_mode='r')
            if (arr.shape != shape or arr.dtype != dtype or
                    hashlib.sha256(arr).hexdigest() != HASHES[name]):
                raise RuntimeError(f'Unexpected {name}. Use a fresh CTR_CACHE on local disk.')
    print(f'Amazon arrays verified at {cache}. No validation indices used.', flush=True)
    return am.Amazon('train'), am.Amazon('test')


def ids_for_test(test, smoke):
    if not smoke:
        return np.arange(len(test.x))
    # Whole user groups so GAUC is defined in a smoke run.
    return np.flatnonzero(np.isin(test.x[:, 0], np.unique(test.x[:, 0])[:24]))


def signature(arm, seed, smoke, train_rows):
    cfg = config(seed, 3)
    cfg.training.epochs = 2
    if smoke:
        cfg.training.batch_size = 32
    cfg.training.test_batch_size = 256
    if cfg.model.moe_balance_coeff != 0.01 or cfg.training.lr != 0.001:
        raise ValueError('Unexpected Amazon settings')
    # Upstream to_dict returns the pre-override YAML, not the live dataclasses.
    live = json.loads(json.dumps(asdict(cfg)))
    live['model']['name'] = 'stackctr' if arm.startswith('stack') else 'loopctr'
    record = dict(version=1, seed=seed, arm=arm, smoke=smoke, epochs=2, train_rows=train_rows,
                  validation_rows=0, test_rows=48 if smoke else am.SIZES['test'],
                  steps_per_epoch=math.ceil(train_rows/cfg.training.batch_size), micro=tr.MICRO,
                  task_weights=[0.25]*4 if arm.endswith('_multi') else [0, 0, 0, 1],
                  model_type=arm.split('_')[0], columns=list(COLUMNS), arrays=HASHES,
                  device=tr.DEVICE, torch=str(torch.__version__), numpy=str(np.__version__),
                  config=live)
    if not smoke and (train_rows, record['steps_per_epoch']) != (2608764, 1274):
        raise ValueError('Full training requires every Amazon training row, including the last batch')
    return cfg, record


def make_model(cfg, arm):
    tr.set_seed(cfg.seed, cfg.deterministic)
    model = StackCTR(cfg).to(tr.DEVICE) if arm.startswith('stack') else tr.new_model(cfg)
    # The two extra Stack blocks consumed RNG during initialization. Align dropout.
    tr.set_seed(cfg.seed + 100000, cfg.deterministic)
    return model


def train(folder, model, data, cfg, record):
    status = folder/'latest.pt'
    tc = cfg.training
    rows, steps = record['train_rows'], record['steps_per_epoch']
    optimizer = torch.optim.AdamW(tr.Trainer._build_param_groups(model, tc), lr=tc.lr)
    start_epoch, done, curve = 1, 0, []
    total = np.zeros(5, np.float64)
    if status.exists():
        state = load(status)
        if state['record'] != record:
            raise ValueError(f'Checkpoint settings differ: {status}')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        start_epoch, done, curve = state['epoch'], state['done'], state['curve']
        total = np.asarray(state['total'], dtype=np.float64)
        torch.set_rng_state(state['cpu_rng'])
        tr.restore_rng(state['device_rng'])
        del state
    tr.log(folder, 'training_start', seed=record['seed'], arm=record['arm'],
           epoch=start_epoch, completed=done, steps=steps, rows=rows,
           params=sum(p.numel() for p in model.parameters()))

    def checkpoint(epoch, completed):
        tr.save_atomic(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), record=record,
                            epoch=epoch, done=completed, curve=curve, total=total.tolist(),
                            cpu_rng=torch.get_rng_state(), device_rng=tr.rng_state()), status)

    for epoch in range(start_epoch, tc.epochs+1):
        perm = np.random.default_rng(cfg.seed+epoch-1).permutation(rows)
        timer, mark = time.monotonic(), done
        for k in range(done, steps):
            ids = perm[k*tc.batch_size:(k+1)*tc.batch_size]
            values, norm = tr.update(model, optimizer, data, ids, cfg,
                                     final_only=record['arm'].endswith('_last'))
            total += values.astype(float)*len(ids)
            step = k+1
            if step in (1, 5, steps) or step % 50 == 0:
                tr.log(folder, 'training', arm=record['arm'], seed=cfg.seed, epoch=epoch, step=step,
                       steps=steps, sec_per_step=round((time.monotonic()-timer)/(step-mark), 4),
                       bce=values[:4].tolist(), grad_norm=norm, reserved_bytes=tr.device_bytes())
                timer, mark = time.monotonic(), step
            if step < steps and (step % record.get('checkpoint_interval', 250) == 0 or record['smoke']):
                checkpoint(epoch, step)
        if {int(g['step'].item()) for g in optimizer.state.values()} != {epoch*steps}:
            raise RuntimeError('Unexpected optimizer step count')
        avg = total/rows
        stats = dict(epoch=epoch, updates=epoch*steps, train_bce=avg[:4].tolist(),
                     task_bce=float(avg[:4] @ record['task_weights']),
                     weighted_moe=float(avg[4]*cfg.model.moe_balance_coeff))
        curve.append(stats)
        tr.save_atomic(dict(model=model.state_dict(), epoch=epoch, record=record),
                       folder/f'epoch{epoch}.pt')
        dump(folder/'history.json', curve)
        tr.log(folder, 'epoch_complete', **stats)
        total.fill(0)
        done = 0
        if epoch < tc.epochs:
            checkpoint(epoch+1, 0)
    # A completed training marker is written last. Evaluation can be restarted alone.
    dump(folder/'trained.json', record)
    status.unlink(missing_ok=True)


def job(root, arm, seed, smoke, data, test, ids, test_panel):
    folder = root/f'seed{seed}'/arm
    folder.mkdir(parents=True, exist_ok=True)
    cfg, record = signature(arm, seed, smoke, 43 if smoke else len(data.x))
    if (folder/'config.json').exists() and read(folder/'config.json') != record:
        raise ValueError(f'Incompatible settings in {folder}. Use another CTR_OUT.')
    dump(folder/'config.json', record)
    if (folder/'result.json').exists():
        if not (folder/'logits.npy').exists() or not (folder/'epoch2.pt').exists():
            raise RuntimeError(f'Missing completed outputs in {folder}')
        print(f'Skip completed {seed}/{arm}', flush=True)
        return
    model = make_model(cfg, arm)
    if not (folder/'trained.json').exists():
        train(folder, model, data, cfg, record)
    elif read(folder/'trained.json') != record:
        raise RuntimeError('Mismatched training marker')
    saved = load(folder/'epoch2.pt')
    if saved['record'] != record or saved['epoch'] != 2:
        raise ValueError('Wrong evaluation checkpoint')
    model.load_state_dict(saved['model'])
    del saved
    tr.log(folder, 'evaluating', arm=arm, seed=seed, rows=len(ids), epoch=2)
    scores = predict(model, test, ids, cfg.training.test_batch_size)
    result = dict(arm=arm, seed=seed, **summarize(test_panel, scores))
    with (folder/'logits.tmp').open('wb') as f:
        np.save(f, scores, allow_pickle=False)
    (folder/'logits.tmp').replace(folder/'logits.npy')
    dump(folder/'result.json', result)
    tr.log(folder, 'complete', arm=arm, seed=seed, exit3=result['scores']['exit3'],
           user_stop=result['stop_minus_exit3']['user@1'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['prepare', 'smoke', 'run', 'report'])
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    smoke = a.mode == 'smoke'
    if smoke and tr.DEVICE != 'cuda':
        tr.DEVICE = 'cpu'
    if a.mode == 'run' and tr.DEVICE != 'cuda':
        p.error('Full run needs the assigned CUDA GPU. Smoke can run on CPU.')
    torch.set_num_threads(4)
    data, test = prepare(a.cache)
    if a.mode == 'prepare':
        return
    seeds = SEEDS[:1] if smoke else SEEDS
    ids = ids_for_test(test, smoke)
    test_panel = panel(test, ids)
    if not smoke and test_panel.info != dict(rows=384806, positive=192403, users=192403,
                                            gauc_users=192403, gauc_rows=384806):
        raise ValueError('Unexpected full test panel')
    root = a.out/('smoke' if smoke else 'full')
    with exclusive(root):
        if a.mode == 'report':
            report(root, seeds, test_panel, refresh=True)
            return
        print(f'Device: {tr.DEVICE}, jobs: {len(seeds)*len(ARMS)}, output: {root}', flush=True)
        for seed in seeds:
            for arm in ARMS:
                job(root, arm, seed, smoke, data, test, ids, test_panel)
                gc.collect()
                tr.release_cache()
                missing = report(root, seeds, test_panel)
        if missing:
            raise RuntimeError(f'Missing runs: {missing}')
        progress = read(root/'progress.json')
    if (progress['metrics'], progress['contrasts']) != (48*len(seeds), 92*len(seeds)):
        raise RuntimeError('Incomplete experiment tables')
    print('CTR12_SMOKE_OK' if smoke else 'CTR12_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
