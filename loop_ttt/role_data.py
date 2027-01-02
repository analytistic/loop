"""Same Amazon split as the 9-arm study. Stream official records to compact local arrays."""
import fcntl
import hashlib
import os
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile

import numpy as np
import torch

import amazon_data as am
from amazon_mps import CODE, Config, load_config, DatasetFeatureConfig, VOCAB, CTRDataset
from loop_ttt.token_depth_utils import config, dump, read

DATASETS = ('amazon', 'taobaoads', 'kuaivideo')
SIZES = {'taobaoads': (21929911, 3099515), 'kuaivideo': (10931092, 2730291)}
LOCAL = Path(os.environ.get('ROLE_CACHE', Path.home()/'loop_cache'/'role_v1')).resolve()
EPOCHS = dict(amazon=2, taobaoads=1, kuaivideo=1)


def configuration(name, seed, depth):
    if name == 'amazon':
        return config(seed, depth)
    files = [str(CODE/'configs'/p) for p in ('base.yaml', f'datasets/{name}.yaml','models/loopctr.yaml')]
    extra = ['model.d_attn=64'] if name == 'taobaoads' else [
        'training.weight_decay=0.0005','model.moe_balance_coeff=0.0']
    cfg = Config.from_dict(load_config(files, extra+['model.moe_balance_mode=masked']))
    cfg.seed, cfg.model.loop_count = seed, depth
    assert cfg.training.epochs == 1 and cfg.training.batch_size == 2048
    assert cfg.training.lr_scheduler == 'none' and not cfg.training.use_amp
    return cfg


def feature_names(fc):
    # FeatureTokenizer appends dense fields only after *all* sparse fields.
    names = [f.name for f in fc.sparse_features] + list(fc.dense_features)
    assert names[0] == fc.user_id_field and not fc.multihot_features
    assert set(fc.target_feature_names).issubset(names)
    return names


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()


def layout(fc):
    # KuaiVideo visual and trainable ID channels share the same raw IDs.
    fields = [f.input_field or f.name for f in fc.seq_features]
    unique = list(dict.fromkeys(fields))
    assert len(fc.seq_sparse_groups()) == 1
    return [fields.index(f) for f in unique], [unique.index(f) for f in fields]


def pack(path, source, count, fc):
    keep, _ = layout(fc)
    width = fc.seq_features[0].max_len
    def new(key, dtype, *dims):
        return np.lib.format.open_memmap(path/(key+'.npy'), mode='w+', dtype=dtype, shape=(count,*dims))
    x = new('sparse',np.int32,fc.num_sparse)
    y = new('labels',np.uint8)
    h = new('seq',np.int32,len(keep),width)
    lens = new('lens',np.uint8,len(keep))
    dense = new('dense',np.float32,fc.num_dense) if fc.num_dense else None
    limits = np.array([f.vocab_size for f in fc.sparse_features])
    sizes = {f.name:f.vocab_size for f in fc.sparse_features}
    seq_limits = np.array([f.vocab_size or sizes[f.shared_with] for f in fc.seq_features])
    i = 0
    with source.open('rb') as stream:
        while i < count:
            rows = CTRDataset(pickle.load(stream),fc)
            j = i+len(rows)
            assert i < j <= count and np.array_equal(rows.user_ids, rows.sparse[:,0])
            assert (rows.sparse>0).all() and (rows.sparse.max(0)<limits).all()
            assert np.isin(rows.labels,[0,1]).all()
            x[i:j],y[i:j] = rows.sparse,rows.labels
            if dense is not None:
                assert np.isfinite(rows.dense).all()
                dense[i:j] = rows.dense
            seq = rows.seq_group_values[0]
            assert (seq.max((0,2))<seq_limits).all() and seq.min()>=0
            h[i:j] = seq[:,keep]
            lens[i:j] = rows.seq_group_lengths[0][:,keep]
            if j//1000000 != i//1000000 or j == count:
                print('cache',fc.dataset_name,source.stem,j,count,flush=True)
            i = j
        assert stream.read(1) == b''
    for a in (x,y,h,lens,dense):
        if a is not None:
            a.flush()


class Split:
    def __init__(self, root, fc):
        self.root = root
        self.keep, self.expand = layout(fc)
        def get(key):
            return np.load(root/(key+'.npy'),mmap_mode='r')
        self.sparse,self.y,self.h,self.lens = map(get,('sparse','labels','seq','lens'))
        self.dense = get('dense') if fc.num_dense else None
        self.users = self.sparse[:,0]
        self.lengths = self.lens.max(1)
        assert len(self.h) == len(self.sparse) == len(self.y) == len(self.lens)

    def batch(self,idx,device):
        width = max(1,int(self.lengths[idx].max()))
        def tensor(a,dtype=torch.long):
            return torch.as_tensor(np.ascontiguousarray(a),device=device,dtype=dtype)
        sparse = tensor(self.sparse[idx])
        b = dict(sparse=sparse,user_ids=sparse[:,0],labels=tensor(self.y[idx],torch.float32),
                 seq_lengths_0=tensor(self.lens[idx][:,self.expand]),
                 seq_values_0=tensor(self.h[idx,:,:width][:,self.expand]))
        if self.dense is not None:
            b['dense'] = tensor(self.dense[idx],torch.float32)
        return b


def prepare(name):
    # Writes .npy files only on local storage. Never alter existing Amazon runs.
    LOCAL.mkdir(parents=True,exist_ok=True)
    def fetch(*args):
        subprocess.run(['bash','data/launch.sh',name,*args],cwd=am.ROOT,
                       env=dict(os.environ,PYTHON=sys.executable),check=True)
    if name == 'amazon':
        if not (am.CACHE/'manifest.json').exists():
            am.CACHE = LOCAL/'amazon_prefix_v1'
            if not (am.CACHE/'manifest.json').exists():
                fetch()
                am.prepare()
        meta = read(am.CACHE/'manifest.json')
        assert f"{meta['sha256']}  {am.ARCHIVE.name}" in (am.DATA/'SHA256SUMS').read_text().splitlines()
        train,test = am.Amazon(),am.Amazon('test')
        for d in (train,test):
            d.users,d.y = d.x[:,0],d.x[:,3]
        val = np.load(am.CACHE/'valid_idx.npy')
        mask = np.ones(len(train.y),bool)
        mask[val] = False
        fit = np.flatnonzero(mask)
        assert (len(fit),len(val),len(test.y)) == (2539380,69384,384806)
        return DatasetFeatureConfig.from_dataset(name,VOCAB), train,test,fit,val,meta
    src = Path(os.environ.get('CTR54_PROCESSED', am.DATA/'processed'))/name
    if not all((src/f).exists() for f in ('manifest.json','vocab.pkl','train.pkl','test.pkl')):
        if os.environ.get('CTR54_PROCESSED'):
            raise ValueError(f'Incomplete processed input at {src}')
        fetch('--prepare')
    meta = read(src/'manifest.json')
    assert meta['version']==1 and meta['limit']==0
    assert (meta['train_count'],meta['test_count'])==SIZES[name]
    with (src/'vocab.pkl').open('rb') as f:
        vocab = pickle.load(f)
    assert all(vocab[k]==v for k,v in meta.items() if k in vocab)
    fc = DatasetFeatureConfig.from_dataset(name,vocab)
    assert feature_names(fc)[0] == fc.user_id_field
    cache = LOCAL/name
    signature = dict(version=1,meta=meta,fields=feature_names(fc),sources={
        p.name:[p.stat().st_size,p.stat().st_mtime_ns] for p in src.glob('*.pkl')})
    if not cache.exists():
        with tempfile.TemporaryDirectory(dir=LOCAL,prefix=name+'-') as tmp:
            folder = Path(tmp)/'arrays'
            for split,n in zip(('train','test'),SIZES[name]):
                (folder/split).mkdir(parents=True)
                pack(folder/split,src/(split+'.pkl'),n,fc)
            dump(folder/'signature.json',signature)
            folder.rename(cache)
    if read(cache/'signature.json') != signature:
        raise RuntimeError('Stale local cache, specify a new ROLE_CACHE directory')
    train,test = Split(cache/'train',fc),Split(cache/'test',fc)
    assert (len(train.y),len(test.y))==SIZES[name]
    return fc,train,test,np.arange(len(train.y)),np.empty(0,dtype=np.int64),meta


def dataset(name):
    LOCAL.mkdir(parents=True,exist_ok=True)
    with (LOCAL/(name+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        return prepare(name)


if __name__ == '__main__':
    for name in sys.argv[1:] or DATASETS:
        fc,train,test,fit,valid,_ = dataset(name)
        print(name,feature_names(fc),len(fit),len(valid),len(test.y),test.y.mean(),flush=True)
