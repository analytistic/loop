"""Six interaction-sharing models, three seeds, two fixed epochs of Amazon Electronics."""
import argparse
import gc
import os
from pathlib import Path
import time

import numpy as np
import torch

from loop_ttt import ctr12 as c
from loop_ttt.ctr12_report import SEEDS
from loop_ttt.ctr18_report import ARMS, EXITS, measures, report
from loop_ttt.interaction_variants import DualBlock, PrivateRead
from loop_ttt.uu_loop import UULoop

CONTROLS = ('loop_multi', 'stack_multi')
COUNTS = dict(loop_multi=17666281, stack_multi=18479121, uu_multi=18087913,
              su_multi=18087913, read_multi=18087913, dual_multi=18885541)


def settings(arm, seed, smoke, rows):
    if arm not in ARMS:
        raise ValueError(arm)
    cfg, r = c.signature(arm, seed, smoke, rows)
    r.update(study='ctr18_v1', columns=list(EXITS), params=COUNTS[arm])
    return cfg, r


def build(cfg, arm, fc=None):
    if fc is None:
        if arm in CONTROLS:
            return c.make_model(cfg, arm)
        base = c.make_model(cfg, 'loop_multi')
    else:
        c.tr.set_seed(cfg.seed, cfg.deterministic)
        base = (c.StackCTR(cfg, fc) if arm == 'stack_multi' else
                c.tr.build_model('loopctr', fc, cfg.model)).to(c.tr.DEVICE)
        c.tr.set_seed(cfg.seed + 100000, cfg.deterministic)
        if arm in CONTROLS:
            return base
    if arm == 'uu_multi':
        return UULoop(base)
    if arm in ('su_multi', 'read_multi'):
        return PrivateRead(base, split_both=arm == 'read_multi')
    if arm == 'dual_multi':
        return DualBlock(base)
    raise ValueError(arm)


def check_curve(history, steps):
    if len(history) != 2 or any(row['epoch'] != e or row['updates'] != e * steps
                                for e, row in enumerate(history, 1)):
        raise ValueError('Incomplete training history')


def reuse(folder, old, r, model):
    """Opt-in: import only exact, fully completed CTR12 controls. Never change the source."""
    if not old or r['arm'] not in CONTROLS or r['smoke'] or (folder/'latest.pt').exists():
        return False
    origin = old / folder.parent.name / r['arm']
    _, previous = c.signature(r['arm'], r['seed'], False, r['train_rows'])
    files = ['trained.json', 'config.json', 'epoch1.pt', 'epoch2.pt', 'history.json']
    if not all((origin/f).is_file() for f in files) or any(
            c.read(origin/f) != previous for f in ('trained.json', 'config.json')):
        print('No matching CTR12 control at', origin, '— training this arm', flush=True)
        return False
    curve = c.read(origin/'history.json')
    check_curve(curve, r['steps_per_epoch'])
    for epoch in (1, 2):
        path = origin/f'epoch{epoch}.pt'
        state = c.load(path)
        if state['record'] != previous or state['epoch'] != epoch:
            raise ValueError(f'Mismatched checkpoint {path}')
        model.load_state_dict(state['model'], strict=True)
        c.tr.save_atomic(dict(model=state['model'], record=r, epoch=epoch), folder/path.name)
    c.dump(folder/'history.json', curve)
    c.dump(folder/'reused.json', dict(study='ctr12', seed=r['seed'], arm=r['arm']))
    c.dump(folder/'trained.json', r)
    c.tr.log(folder, 'reused_ctr12', seed=r['seed'], arm=r['arm'])
    return True


@torch.inference_mode()
def predict(model, test, ids, batch_size):
    model.eval()
    order = np.argsort(test.lengths[ids], kind='stable')
    scores = np.empty((len(ids), 4), np.float32)
    for start in range(0, len(ids), batch_size):
        positions = order[start:start+batch_size]
        batch = test.batch(ids[positions], device=c.tr.DEVICE)
        del batch['labels']
        z = torch.stack(model.predict_all_loops(batch), 1)
        if start == 0:
            torch.testing.assert_close(z[:, -1], model(batch), rtol=1e-5, atol=1e-5)
        scores[positions] = z.cpu().numpy()
    if not np.isfinite(scores).all():
        raise FloatingPointError('Nonfinite evaluation logits')
    return scores


@torch.inference_mode()
def latency(model, test, ids):
    """Same 256 examples for every arm. Native final exit only, no transfers or labels."""
    if c.tr.DEVICE != 'cuda':
        return None
    batch = test.batch(ids[np.random.default_rng(975).choice(len(ids), 256, replace=False)],
                       device='cuda')
    batch.pop('labels')
    for _ in range(10):
        model(batch)
    events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
              for _ in range(40)]
    torch.cuda.synchronize()
    for start, end in events:
        start.record()
        model(batch)
        end.record()
    torch.cuda.synchronize()
    return float(np.median([a.elapsed_time(b) for a, b in events]))


def job(root, arm, seed, smoke, train, test, ids, panel, old):
    folder = root/f'seed{seed}'/arm
    folder.mkdir(parents=True, exist_ok=True)
    cfg, r = settings(arm, seed, smoke, 43 if smoke else len(train.x))
    for file in ('config.json', 'trained.json'):
        if (folder/file).exists() and c.read(folder/file) != r:
            raise ValueError(f'Incompatible {file} at {folder}. Use a different CTR18_OUT.')
    c.dump(folder/'config.json', r)
    if (folder/'result.json').exists():
        if not all((folder/name).is_file() for name in
                   ['epoch1.pt','epoch2.pt','trained.json','history.json','test1.npy','test2.npy']):
            raise RuntimeError(f'Missing completed outputs at {folder}')
        print('Already complete', seed, arm, flush=True)
        return
    model = build(cfg, arm)
    if sum(p.numel() for p in model.parameters()) != r['params']:
        raise ValueError('Unexpected model size')
    if not (folder/'trained.json').exists() and not reuse(folder, old, r, model):
        c.train(folder, model, train, cfg, r)
    curve = c.read(folder/'history.json')
    check_curve(curve, r['steps_per_epoch'])
    epochs = []
    for e, train_row in enumerate(curve, 1):
        state = c.load(folder/f'epoch{e}.pt')
        if state['record'] != r or state['epoch'] != e:
            raise ValueError('Incompatible evaluation weights')
        model.load_state_dict(state['model'], strict=True)
        del state
        t = time.monotonic()
        z = predict(model, test, ids, cfg.training.test_batch_size)
        with (folder/'test.tmp').open('wb') as f:
            np.save(f, z, allow_pickle=False)
        (folder/'test.tmp').replace(folder/f'test{e}.npy')
        scores = {k: v[0] for k,v in measures(panel, z).items()}
        epochs.append(dict(train=train_row, scores=scores))
        c.tr.log(folder, 'evaluated', arm=arm, seed=seed, epoch=e, seconds=time.monotonic()-t,
                 train=train_row, scores=scores)
    ms = None if smoke else latency(model, test, ids)
    c.dump(folder/'result.json', dict(seed=seed, arm=arm, test=panel.info, params=r['params'],
                                      reused=(folder/'reused.json').exists(), epochs=epochs, ms256=ms))
    c.tr.log(folder, 'complete', arm=arm, seed=seed, exit3=epochs[-1]['scores']['exit3'], ms256=ms)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['prepare', 'smoke', 'run', 'report'])
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--controls', type=Path, help='Optional previous CTR12 full directory')
    p.add_argument('--workers', type=int, default=1, help='Independent single-device jobs')
    p.add_argument('--child', nargs=2, help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.workers < 1:
        p.error('workers must be positive')
    torch.set_num_threads(2 if args.child else 4)
    smoke = args.mode == 'smoke'
    if smoke and c.tr.DEVICE != 'cuda':
        c.tr.DEVICE = 'cpu'
    if args.mode == 'run' and c.tr.DEVICE != 'cuda':
        p.error('Full run requires one visible CUDA device')
    if args.child:
        # The parent verified all four array hashes before starting workers.
        c.am.CACHE = args.cache
        train, test = c.am.Amazon('train'), c.am.Amazon('test')
    else:
        train, test = c.prepare(args.cache)
    if args.mode == 'prepare':
        return
    ids = c.ids_for_test(test, smoke)
    panel = c.panel(test, ids)
    if not smoke and panel.info != dict(rows=384806, positive=192403, users=192403,
                                        gauc_users=192403, gauc_rows=384806):
        raise ValueError('Unexpected test split')
    root = args.out/('smoke' if smoke else 'full')
    seeds = SEEDS[:1] if smoke else SEEDS
    if args.child:
        seed, arm = int(args.child[0]), args.child[1]
        if seed not in seeds or arm not in ARMS or args.mode not in ('run','smoke'):
            p.error('Invalid worker job')
        if c.tr.DEVICE == 'cuda' and torch.cuda.device_count() != 1:
            p.error('Expected exactly one visible GPU in a child process')
        with c.exclusive(root/f'seed{seed}'/arm):
            job(root, arm, seed, smoke, train, test, ids, panel, args.controls)
        return
    if args.workers > 1 and args.mode in ('smoke', 'run'):
        from loop_ttt.ctr18_parallel import slots, run
        if smoke and c.tr.DEVICE == 'cpu':
            devices = [None]*min(2, args.workers)
        else:
            devices = slots(torch.cuda.device_count(), args.workers, os.getenv('CUDA_VISIBLE_DEVICES'))
        run(root, args, seeds, panel, devices)
        return
    with c.exclusive(root):
        if args.mode == 'report':
            report(root, seeds, panel, refresh=True)
            return
        for seed in seeds:
            for arm in ARMS:
                job(root, arm, seed, smoke, train, test, ids, panel, args.controls)
                gc.collect()
                c.tr.release_cache()
                status = report(root, seeds, panel)
        if status['remaining'] or status['metrics'] != len(seeds)*len(ARMS)*2*4:
            raise RuntimeError('Incomplete matrix')
        print('CTR18_SMOKE_OK' if smoke else 'CTR18_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
