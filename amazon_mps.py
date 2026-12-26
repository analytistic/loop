"""Run a small real-data Amazon LoopCTR training and memory test on Apple Silicon."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import threading
import time
import zipfile

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
CODE = ROOT / 'LoopCTR' / 'code'
sys.path.insert(0, str(CODE))
from scripts.train import build_model
from src.data.dataset import CTRCollator, CTRDataset
from src.data.feature_config import DatasetFeatureConfig
from src.engine.trainer import Trainer
from src.utils.config import Config, load_config
from src.utils.reproducibility import set_seed

# The RecZoo AmazonElectronics_x1 CSV uses zero-based IDs. Reserve 0 for padding.
VOCAB = dict(user_count=192404, item_count=63002, cate_count=802)
GIB = 2**30


def amazon_config(batch_size=2048):
    # Use the authors' corrected objective for all new Amazon experiments.
    return Config.from_dict(load_config(
        [str(CODE / 'configs' / p) for p in ('base.yaml', 'datasets/amazon.yaml', 'models/loopctr.yaml')],
        ['model.loop_count=3', 'model.moe_balance_mode=masked', 'training.epochs=100',
         'training.test_batch_size=2048', f'training.batch_size={batch_size}']))


def rows(n):
    records = []
    with zipfile.ZipFile(ROOT / 'data/AmazonElectronics_x1.zip') as archive:
        with archive.open('train.csv') as f:
            for rec in csv.DictReader(io.TextIOWrapper(f)):
                items, cats = ([int(v) + 1 for v in rec[key].split('^') if v][:100]
                               for key in ('item_history', 'cate_history'))
                if len(items) != len(cats):
                    raise ValueError('Mismatched histories')
                records.append(dict(user_id=int(rec['user_id']) + 1,
                                    target_item_id=int(rec['item_id']) + 1,
                                    target_item_category=int(rec['cate_id']) + 1,
                                    hist_item_ids=items, hist_categories=cats,
                                    label=float(rec['label'])))
                if len(records) == n:
                    return records
    raise ValueError('Not enough training records')


class MPSSampler:
    """MPS exposes current memory, so these are observed maxima, not exact peaks."""
    def __init__(self):
        self.finish = threading.Event()
        self.live = self.driver = 0
        self.worker = threading.Thread(target=self.monitor, daemon=True)

    def sample(self):
        self.live = max(self.live, torch.mps.current_allocated_memory())
        self.driver = max(self.driver, torch.mps.driver_allocated_memory())

    def monitor(self):
        while not self.finish.wait(.005):
            self.sample()

    def __enter__(self):
        self.worker.start()
        return self

    def __exit__(self, *args):
        self.finish.set()
        self.worker.join()
        self.sample()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch', type=int, default=2048, help='Examples per optimizer step')
    parser.add_argument('--micro', type=int, default=256, help='Examples per forward/backward')
    parser.add_argument('--pad-group', type=int, help='Collate this many examples before splitting into microbatches to match padding in a speed comparison')
    parser.add_argument('--steps', type=int, default=4)
    parser.add_argument('--warmup', type=int, default=1, help='Initial updates excluded from timing summary only')
    parser.add_argument('--sort', action='store_true', help='Group similar lengths within each step')
    parser.add_argument('--save', type=Path, help='Optional weights for continuing a local experiment')
    args = parser.parse_args()
    if min(args.batch, args.micro, args.steps) <= 0 or args.batch % args.micro:
        parser.error('Positive sizes required, with batch divisible by micro')
    if args.pad_group is None:
        args.pad_group = args.micro
    if args.pad_group <= 0 or args.pad_group % args.micro or args.batch % args.pad_group:
        parser.error('Padding group must be a multiple of micro and divide the batch')
    if args.warmup < 0:
        parser.error('Timing warmup must be nonnegative')
    if not torch.backends.mps.is_available():
        raise RuntimeError('MPS is unavailable')
    cfg = amazon_config(args.batch)
    set_seed(cfg.seed, cfg.deterministic)
    rng = np.random.default_rng(cfg.seed)
    fc = DatasetFeatureConfig.from_dataset('amazon', VOCAB)
    model = build_model('loopctr', fc, cfg.model).to('mps')
    optimizer = torch.optim.AdamW(Trainer._build_param_groups(model, cfg.training), lr=cfg.training.lr)
    ds = CTRDataset(rows(args.batch * args.steps), fc)
    collate = CTRCollator(fc)
    batches = rng.permutation(len(ds)).reshape(args.steps, args.batch)
    accumulation = args.batch // args.micro
    warmup = min(args.warmup, args.steps - 1)
    print(json.dumps(dict(torch=torch.__version__, device=str(next(model.parameters()).device),
                          dtype=str(next(model.parameters()).dtype), parameters=sum(p.numel() for p in model.parameters()),
                          max_recommended_GiB=torch.mps.recommended_max_memory()/GIB,
                          batch=args.batch, micro=args.micro, steps=args.steps,
                          accumulation=accumulation, sorted=args.sort, timing_warmup=warmup, pad_group=args.pad_group,
                          indices_sha256=hashlib.sha256(batches.tobytes()).hexdigest(),
                          config=cfg.to_dict())), flush=True)
    model.train()
    durations = []

    def microbatches(indices):
        for idx in indices.reshape(-1, args.pad_group):
            group = collate([ds[i] for i in idx])
            if args.pad_group == args.micro:
                yield group
            else:
                for start in range(0, args.pad_group, args.micro):
                    yield {k: v[start:start + args.micro] for k,v in group.items()}

    torch.mps.synchronize()
    for step,indices in enumerate(batches, 1):
        start = time.perf_counter()
        if args.sort:
            indices = indices[np.argsort(ds.seq_group_lengths[0][indices,0])]
        lengths = []
        optimizer.zero_grad(set_to_none=True)
        losses = []
        with MPSSampler() as mem:
            for cpu_batch in microbatches(indices):
                batch = {k:v.to('mps') for k,v in cpu_batch.items()}
                lengths.append(batch['seq_values_0'].shape[-1])
                logits, aux = model(batch, balance_mode=cfg.model.moe_balance_mode)
                bce = torch.stack([F.binary_cross_entropy_with_logits(z,batch['labels']) for z in logits])
                loss = bce.mean() + cfg.model.moe_balance_coeff * aux
                mem.sample()
                (loss / accumulation).backward()
                losses.append(torch.cat((bce.detach(), aux.detach().reshape(1))))
                del bce, loss, logits, aux
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.training.max_grad_norm,
                                                  error_if_nonfinite=True)
            optimizer.step()
            torch.mps.synchronize()
        durations.append(time.perf_counter()-start)
        metrics = torch.stack(losses).mean(dim=0).cpu()
        if not torch.isfinite(metrics).all():
            raise ValueError('Nonfinite loss')
        print(json.dumps(dict(step=step, seconds=round(durations[-1],3), max_history=max(lengths),
                              avg_padded_len=round(float(np.mean(lengths)),2),
                              live_GiB=round(mem.live/GIB,3), driver_GiB=round(mem.driver/GIB,3),
                              bce_by_exit=[round(v,6) for v in metrics[:-1].tolist()],
                              weighted_moe_loss=round(cfg.model.moe_balance_coeff * metrics[-1].item(), 8),
                              grad_norm=round(norm.item(),4))), flush=True)
    model.eval()
    with torch.no_grad():
        all_depths = model.predict_all_loops(batch)
        assert len(all_depths)==4 and torch.isfinite(torch.stack(all_depths)).all()
        for depth, logit in enumerate(all_depths):
            model.loop_count = depth
            torch.testing.assert_close(model(batch),logit,rtol=1e-4,atol=1e-5)
        model.loop_count=3
    measured = durations[warmup:]
    print(json.dumps(dict(verified_exits=4, train_examples=len(ds),
                          steady_step_seconds=round(float(np.mean(measured)),3),
                          median_step_seconds=round(float(np.median(measured)),3),
                          examples_per_second=round(args.batch/float(np.mean(measured)),1))),flush=True)
    if args.save:
        with args.save.open('xb') as f:
            torch.save(dict(model=model.state_dict(), vocab=VOCAB, config=cfg.to_dict(),
                            steps=args.steps, batch=args.batch, micro=args.micro), f)


if __name__=='__main__':
    main()
