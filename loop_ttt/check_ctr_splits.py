"""Recreate the ordered key fingerprints from the official raw RecZoo split files."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np


SOURCES = {
    'amazon': ('AmazonElectronics_x1', 'user_id', 'item_id', 'label'),
    'taobaoads': ('TaobaoAd_x1', 'userid', 'adgroup_id', 'clk'),
    'kuaivideo': ('KuaiVideo_x1', 'user_id', 'item_id', 'is_click'),
}


def raw_keys(folder, name, split):
    archive, user, item, label = SOURCES[name]
    h = hashlib.sha256()
    rows = positive = 0
    with ZipFile(folder/(archive+'.zip')) as z, z.open(split+'.csv') as f:
        header = f.readline().decode().strip().split(',')
        i, j, k = [header.index(field) for field in [user,item,label]]
        last = max(i,j,k)+1
        buf = np.empty((65536,3), dtype='<i4')
        for line in f:
            # These RecZoo fields are numeric and histories use the caret delimiter.
            cols = line.split(b',', last)
            buf[rows % len(buf)] = (int(cols[i])+1, int(cols[j])+1, int(cols[k]))
            rows += 1
            if rows % len(buf) == 0:
                h.update(buf)
                positive += int(buf[:,2].sum())
        remaining = buf[:rows % len(buf)]
        h.update(remaining)
        positive += int(remaining[:,2].sum())
    return dict(rows=rows, positive=positive, hash=h.hexdigest())


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=Path('data'))
    args = p.parse_args()
    expected = json.loads(Path(__file__).with_name('ctr_split_keys.json').read_text())
    for name in SOURCES:
        for split in ('train','test'):
            observed = raw_keys(args.data, name, split)
            if observed != expected[name][split]:
                raise SystemExit(f'Mismatch in {name} {split}: {observed}')
            print(name, split, observed, flush=True)
