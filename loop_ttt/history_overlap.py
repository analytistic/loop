"""Read-only analysis of real-history attention in the three middle CTR54 blocks."""
import argparse
from contextlib import ExitStack
import gc
import os
from pathlib import Path
import time

import numpy as np
import torch

from loop_ttt import ctr18, ctr_extra, role_data
from loop_ttt.ctr12_report import save_table
from loop_ttt.ctr54 import DATASETS, EPOCHS

c = ctr18.c
METRICS = ('top1_12', 'top1_13', 'top1_23', 'top1', 'tv_12', 'tv_13', 'tv_23', 'tv')
SCOPES = ('nonempty', 'at_least_two')


def compare(raw, valid):
    """raw [row, depth, field, position] is the sum, not the mean of head-wise ranks."""
    raw = raw.masked_fill(~valid[:, None, None, :], 0)
    mass = raw.sum(-1, keepdim=True)
    p = raw / mass.clamp_min(torch.finfo(raw.dtype).tiny)
    best = (raw == raw.amax(-1, keepdim=True)) & valid[:, None, None, :]
    overlaps, distances = [], []
    for a, b in ((0, 1), (0, 2), (1, 2)):
        x, y = best[:, a], best[:, b]
        # Use set Jaccard when attention peaks tie. Never break ties by position.
        overlaps.append((x & y).sum(-1).to(raw.dtype) / (x | y).sum(-1).clamp_min(1))
        distances.append(.5 * (p[:, a] - p[:, b]).abs().sum(-1))
    for group in (overlaps, distances):
        group.append((group[0] + group[1]) * .5)
    n = valid.sum(-1)
    bad = (mass <= 0).flatten(1).any(1) & (n > 0)
    scores = torch.stack(overlaps + distances, -1)
    return scores.masked_fill(bad[:, None, None], float('nan')), n


class History:
    """Observe the embedding masks and actual post-softmax attention; leave model output intact."""
    def __init__(self, model):
        self.width = len(role_data.feature_names(model.embedding.fc))
        if model.embedding._long_groups:
            raise ValueError('Compressed queries cannot be treated as historical events')
        self.model = model

    def masks(self, module, inputs, output):
        glob, _, masks = output
        if glob.size(1) != self.width:
            raise ValueError('Global token layout mismatch')
        # Each sequence stream has its own BOS/EOS, including the two KuaiVideo streams.
        self.valid = torch.cat([mask[:, 1:-1] for mask in masks], 1)
        self.widths = [mask.size(1) for mask in masks]

    def attention(self, module, inputs, output):
        g = self.width
        a = output[:, :, -g:, :-g]
        real = torch.cat([v[..., 1:-1] for v in a.split(self.widths, dim=-1)], -1)
        if real.device.type == 'mps':
            real = real.cpu()
        self.maps.append(real.sum(1, dtype=torch.float64))

    def watch(self, ctx):
        ctx.enter_context(self.model.embedding.register_forward_hook(self.masks))
        blocks = self.model.blocks if hasattr(self.model, 'blocks') else [self.model.loop_block]
        for block in blocks:
            ctx.enter_context(block.attn.attn_dropout.register_forward_hook(self.attention))

    def run(self, batch):
        self.maps = []
        z = self.model(batch)
        if len(self.maps) != 3:
            raise ValueError('Expected exactly three middle-block calls')
        raw = torch.stack(self.maps, 1)
        scores, length = compare(raw, self.valid.to(raw.device))
        return z, scores, length


@torch.inference_mode()
def measure(model, test, order, batch_size, reference=None):
    model.eval()
    fields = role_data.feature_names(model.embedding.fc)
    tap = History(model)
    start = time.monotonic()
    total = counts = None
    err = 0.
    with ExitStack() as ctx:
        tap.watch(ctx)
        for i in range(0, len(order), batch_size):
            ids = order[i:i+batch_size]
            batch = test.batch(ids, device=next(model.parameters()).device)
            del batch['labels']
            z, scores, n = tap.run(batch)
            if i == 0:
                total = scores.new_zeros((2, len(fields), len(METRICS)))
                counts = n.new_zeros(2)
            keep = torch.stack((n > 0, n > 1))
            counts += keep.sum(1)
            for j in range(2):
                total[j] += (scores * keep[j, :, None, None]).sum(0)
            if reference is not None:
                err += np.abs(z.cpu().numpy() - reference[ids, 3]).sum(dtype=float)
            if i and i % (1000*batch_size) == 0:
                print('  rows', i, '/', len(order), 'seconds', round(time.monotonic()-start, 1))
    a, cnt = total.cpu().numpy(), counts.cpu().tolist()
    if cnt[0] == 0 or not np.isfinite(a).all():
        raise ValueError('No valid history or invalid attention')
    if not np.isfinite(err) or err / len(order) > 1e-4:
        raise ValueError(f'Native exit3 replay mismatch: MAE {err/len(order)}')
    rows = []
    for scope, values, count in zip(SCOPES, a, cnt):
        if not count:
            continue
        values = values / count
        for field, v in zip(['all', *fields], [values.mean(0), *values]):
            rows.append(dict(scope=scope, field=field, n=count, **dict(zip(METRICS, v.tolist()))))
    return rows


def dataset(name, cache):
    if name == 'amazon':
        if not (cache/'manifest.json').is_file():
            raise FileNotFoundError(f'Set CTR_CACHE to the existing Amazon array cache: {cache}')
        _, test = c.prepare(cache)
        fc = None
    else:
        # Require pre-existing CTR54 inputs. Never trigger downloads or cache creation.
        source = Path(os.getenv('CTR54_PROCESSED', c.am.DATA/'processed'))/name
        for f in ('manifest.json', 'vocab.pkl', 'test.pkl', 'train.pkl'):
            if not (source/f).is_file():
                raise FileNotFoundError(f'Check CTR54_PROCESSED: {source/f}')
        local = role_data.LOCAL/name
        if not (local/'signature.json').is_file():
            raise FileNotFoundError(f'Set ROLE_CACHE to the existing CTR54 array cache: {local}')
        fc, _, test, fit, valid, _ = role_data.prepare(name)
        if len(valid) or len(fit) != ctr_extra.SIZES[name][0]:
            raise ValueError('Expected full original train split')
    ctr_extra.verify_keys(name, 'test', test, fc)
    return fc, test, np.argsort(test.lengths, kind='stable')


def evaluate(folder, name, seed, arm, fc, test, order, batch_size):
    epoch = EPOCHS[name]
    ckpt = folder/f'epoch{epoch}.pt'
    state = c.load(ckpt)
    if name == 'amazon':
        cfg, expected = ctr18.settings(arm, seed, False, 2608764)
    else:
        cfg, expected = ctr_extra.settings(name, seed, arm, False, fc)
    r = state['record']
    if state['epoch'] != epoch or r != c.read(folder/'trained.json'):
        raise ValueError(f'Incomplete or mismatched weights: {ckpt}')
    # Allow a different evaluation host/version, never a different data or training protocol.
    for k in expected.keys() - {'device', 'torch', 'numpy'}:
        if r.get(k) != expected[k]:
            raise ValueError(f'Wrong checkpoint setting {k}: {ckpt}')
    model = ctr18.build(cfg, arm, fc)
    model.load_state_dict(state['model'], strict=True)
    del state
    ref = folder/f'test{epoch}.npy'
    reference = np.load(ref, mmap_mode='r') if ref.exists() else None
    rows = measure(model, test, order, batch_size, reference)
    return [dict(dataset=name, seed=seed, arm=arm, epoch=epoch, test_rows=len(order), **row)
            for row in rows]


def report(out, results):
    save_table(out/'by_field.csv', results)
    groups = {}
    for row in results:
        if row['field'] == 'all':
            key = (row['dataset'], row['seed'], row['scope'])
            groups.setdefault(key, {})[row['arm']] = row
    paired = []
    for (name, seed, scope), arms in groups.items():
        if len(arms) != 2:
            continue
        left, right = (arms[k] for k in ctr18.CONTROLS)
        if left['n'] != right['n']:
            raise ValueError('Different row counts between paired arms')
        row = dict(dataset=name, seed=seed, scope=scope, n=left['n'])
        for k in ('top1', 'tv', 'top1_12', 'top1_13', 'top1_23'):
            row.update({f'loop_{k}': left[k], f'stack_{k}': right[k],
                        f'delta_{k}': left[k]-right[k]})
        paired.append(row)
    if paired:
        save_table(out/'paired.csv', paired)
    return paired


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--datasets', nargs='+', choices=DATASETS, default=DATASETS)
    ap.add_argument('--seeds', nargs='+', type=int, choices=ctr18.SEEDS, default=ctr18.SEEDS)
    ap.add_argument('--batch', type=int, default=256)
    ap.add_argument('--out', type=Path, default=Path('runs/history_overlap'))
    args = ap.parse_args()
    if args.batch <= 0:
        ap.error('Positive batch size required')
    torch.set_num_threads(2)
    amazon = Path(os.getenv('CTR18_OUT', 'runs/ctr18'))
    sibling = Path('../loop-ctr18/runs/ctr18')
    if not os.getenv('CTR18_OUT') and not amazon.exists() and sibling.is_dir():
        amazon = sibling
    root = Path(os.getenv('CTR54_OUT', 'runs/ctr54'))/'full'
    cache = Path(os.getenv('CTR_CACHE', Path.home()/'loop_cache/ctr12_amazon'))
    results, missing, paired = [], [], []
    args.out.mkdir(exist_ok=True, parents=True)
    print('HISTORY_OVERLAP', c.tr.DEVICE, 'Amazon:', amazon, 'CTR54:', root)
    for name in args.datasets:
        base = amazon/'full' if name == 'amazon' else root/name
        data = None
        for seed in args.seeds:
            for arm in ctr18.CONTROLS:
                folder = base/f'seed{seed}'/arm
                path = folder/f'epoch{EPOCHS[name]}.pt'
                if not path.is_file() or not (folder/'trained.json').is_file():
                    print('MISSING', path)
                    missing.append(str(path))
                    continue
                dest = args.out/f'{name}_{seed}_{arm}.json'
                stamp = [str(path.resolve()), path.stat().st_size, path.stat().st_mtime_ns]
                saved = c.read(dest) if dest.is_file() else None
                if saved and saved['checkpoint'] == stamp:
                    rows = saved['rows']
                else:
                    print('EVAL', path)
                    if data is None:
                        data = dataset(name, cache)
                    rows = evaluate(folder, name, seed, arm, *data, args.batch)
                    c.dump(dest, dict(checkpoint=stamp, rows=rows))
                    gc.collect()
                    c.tr.release_cache()
                results.extend(rows)
                row = rows[0]
                print(name, seed, arm, 'n', row['n'], 'top1', format(row['top1'], '.3%'),
                      'TV', format(row['tv'], '.6f'))
            if results:
                paired = report(args.out, results)
        del data
    if not results:
        raise SystemExit('No checkpoints found. Check CTR18_OUT and CTR54_OUT above.')
    print('dataset seed scope rows Loop Stack difference(pp) TV_Loop TV_Stack')
    for r in paired:
        print(r['dataset'], r['seed'], r['scope'], r['n'], f"{r['loop_top1']:.3%}",
              f"{r['stack_top1']:.3%}", f"{100*r['delta_top1']:+.3f}",
              f"{r['loop_tv']:.6f}", f"{r['stack_tv']:.6f}")
    if missing:
        raise SystemExit(f'Incomplete. Missing {len(missing)} checkpoints. Rerun after they are ready.')
    print('COMPLETE', args.out)


if __name__ == '__main__':
    main()
