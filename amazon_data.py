"""Compact RecZoo arrays and a label-independent, prefix-grouped validation split."""
import csv
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
CACHE = DATA / 'amazon_prefix_v1'
ARCHIVE = DATA / 'AmazonElectronics_x1.zip'
SIZES = {'train': 2608764, 'test': 384806}
SEED = 42


def accelerator():
    import torch
    if torch.cuda.is_available():
        return 'cuda'
    if torch.backends.mps.is_available():
        return 'mps'
    return 'cpu'


def prepare(*, full_train=False):
    if (CACHE / 'manifest.json').exists():
        return
    CACHE.mkdir(exist_ok=True)
    with ARCHIVE.open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    assert f'{digest}  {ARCHIVE.name}' in (DATA / 'SHA256SUMS').read_text().splitlines()
    meta = dict(sha256=digest, seed=SEED, padding=0, history='first 100', **SIZES)
    with zipfile.ZipFile(ARCHIVE) as z:
        for split, n in SIZES.items():
            x = np.empty((n, 5), np.int32)
            h = np.lib.format.open_memmap(CACHE / f'{split}_hist.npy', mode='w+', dtype=np.uint16, shape=(n, 2, 100))
            with z.open(f'{split}.csv') as f:
                reader = csv.reader(io.TextIOWrapper(f))
                assert next(reader) == ['label','user_id','item_id','cate_id','item_history','cate_history']
                for i, (label, uid, item, cat, items, cats) in enumerate(reader):
                    a = [int(s)+1 for s in items.split('^')[:100] if s]
                    b = [int(s)+1 for s in cats.split('^')[:100] if s]
                    assert len(a) == len(b) and len(a) > 0
                    x[i] = int(uid)+1, int(item)+1, int(cat)+1, int(label), len(a)
                    h[i,:,:len(a)] = a,b
                    if (i+1) % 500000 == 0:
                        print(split, i+1, flush=True)
                assert i+1 == n
            assert (x[:,:3].min(0) > 0).all() and (x[:,:3].max(0) < [192404,63002,802]).all()
            assert (h.max((0,2)) < [63002,802]).all()
            assert set(np.unique(x[:,3])) == {0,1}
            h.flush()
            del h
            np.save(CACHE / f'{split}_features.npy', x)
            if split == 'train' and full_train:
                meta.update(fit_rows=n, valid_rows=0)
            elif split == 'train':
                uid, lengths = x[:,0], x[:,4]
                longest = np.zeros(192404, np.int32)
                np.maximum.at(longest, uid, lengths)
                # Hold out the longest available history for sampled users. Prefixes
                # tied after truncation always stay together, including both labels.
                available = np.flatnonzero(longest > 0)
                chosen = np.random.default_rng(SEED).choice(available, 32768, replace=False)
                hold = np.zeros(len(longest), bool)
                hold[chosen] = True
                valid = hold[uid] & (lengths == longest[uid])
                np.save(CACHE / 'valid_idx.npy', np.flatnonzero(valid))
                meta.update(fit_rows=int((~valid).sum()), valid_rows=int(valid.sum()),
                            valid_users=len(chosen), valid_positive=int(x[valid,3].sum()),
                            train_positive=int(x[~valid,3].sum()), train_users=len(available),
                            train_mean_length=float(lengths[~valid].mean()))
                print(meta, flush=True)
    (CACHE / 'manifest.json').write_text(json.dumps(meta, indent=2)+'\n')


class Amazon:
    def __init__(self, split='train'):
        assert (CACHE / 'manifest.json').exists()
        self.x = np.load(CACHE / f'{split}_features.npy', mmap_mode='r')
        self.h = np.load(CACHE / f'{split}_hist.npy', mmap_mode='r')
        self.lengths = self.x[:,4]

    def batch(self, idx, device=None):
        import torch
        device = device or accelerator()
        x = self.x[idx]
        width = int(x[:,4].max())
        return {
            'sparse': torch.from_numpy(x[:,:3].astype(np.int64)).to(device),
            'user_ids': torch.from_numpy(x[:,0].astype(np.int64)).to(device),
            'labels': torch.from_numpy(x[:,3].astype(np.float32)).to(device),
            'seq_lengths_0': torch.from_numpy(x[:,4:5].astype(np.int64).repeat(2,1)).to(device),
            'seq_values_0': torch.from_numpy(self.h[idx,:,:width].astype(np.int64)).to(device),
        }


if __name__ == '__main__':
    prepare()
    print((CACHE / 'manifest.json').read_text())
