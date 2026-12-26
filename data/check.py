"""Smoke-test a processed split against the pinned upstream reader. No extra cache."""
import sys
from pathlib import Path
import argparse
import pickle
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'LoopCTR'/'code'))
from src.data.feature_config import DatasetFeatureConfig
from src.data.dataset import CTRDataset,CTRCollator

def check(name,forward=False):
    d=HERE/'processed'/name
    with (d/'vocab.pkl').open('rb') as f:
        vocab=pickle.load(f)
    fc=DatasetFeatureConfig.from_dataset(name,vocab)
    if name=='kuaivideo':
        mat=vocab['item_emb_matrix']
        assert mat.shape==(vocab['item_count'],64) and not np.any(mat[0])
    if forward:
        import torch
        from scripts.train import build_model
        from src.utils.config import Config,load_config
        torch.set_num_threads(2)
        conf=HERE.parent/'LoopCTR'/'code'/'configs'
        paths=[str(conf/p) for p in ('base.yaml',f'datasets/{name}.yaml','models/loopctr.yaml')]
        args=['model.loop_count=3','model.moe_balance_mode=masked']
        if name=='taobaoads': args.append('model.d_attn=64')
        model=build_model('loopctr',fc,Config.from_dict(load_config(paths,args)).model).eval()
        print(name,'parameters',sum(p.numel() for p in model.parameters()),flush=True)
    for key in ['train','test']:
        with (d/f'{key}.pkl').open('rb') as f:
            first=pickle.load(f)
        rows=CTRDataset(first,fc)
        assert len(rows)>0 and set(np.unique(rows.labels))<={0,1}
        for j,feat in enumerate(fc.sparse_features):
            assert 0<rows.sparse[:,j].min()<=rows.sparse[:,j].max()<feat.vocab_size
        sizes={feat.name:feat.vocab_size for feat in fc.sparse_features}
        for values,(_,idxs) in zip(rows.seq_group_values,rows.seq_groups):
            for j,ix in enumerate(idxs):
                feat=fc.seq_features[ix]
                size=feat.vocab_size or sizes[feat.shared_with]
                assert 0<=values[:,j].min()<=values[:,j].max()<size
        batch=CTRCollator(fc)([rows[j] for j in range(min(32,len(rows)))])
        assert len(batch['labels'])==min(32,len(rows))
        if forward:
            with torch.inference_mode():
                logits=torch.stack(model.predict_all_loops(batch),dim=1)
                assert torch.isfinite(logits).all() and logits.shape==(len(batch['labels']),4)
        print(name,key,'first batch OK',len(rows),'records, sparse fields',len(fc.sparse_features),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('names',nargs='*')
    parser.add_argument('--forward',action='store_true')
    args=parser.parse_args()
    for tag in args.names or ['amazon','taobaoads','kuaivideo']: check(tag,args.forward)
