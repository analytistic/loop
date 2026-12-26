"""Count the signs of z1-z0, z2-z1, z3-z2 for each Amazon split."""
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from train_amazon import new_model, amazon_config, Amazon, CACHE, RUN

OUT=RUN.parent/'loop_direction'


@torch.inference_mode()
def collect_fit():
    cfg=amazon_config()
    checkpoint=RUN/'best.pt'
    digest=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    assert digest==json.loads((RUN.parent/'loop_policy'/'frozen.json').read_text())['checkpoint']
    ds=Amazon('train')
    keep=np.ones(len(ds.x),bool)
    heldout=np.load(CACHE/'valid_idx.npy')
    keep[heldout]=False
    index=np.flatnonzero(keep)
    assert len(index)==json.loads((CACHE/'manifest.json').read_text())['fit_rows']
    cache=OUT/'fit_logits.npz'
    if cache.exists():
        with np.load(cache) as f:
            assert str(f['sha256'])==digest and np.array_equal(f['index'],index)
            return f['logits'],ds.x[index,3],digest
    m=new_model(cfg)
    pt=torch.load(checkpoint,map_location='cpu',weights_only=True)
    assert pt['config']==cfg.to_dict()
    m.load_state_dict(pt['model'])
    m.eval()
    # Cross-check the inference path against stored validation scores.
    ref=np.load(RUN/'validation_trajectories.npz')
    assert np.array_equal(heldout,ref['index'])
    sample=np.random.default_rng(42).choice(len(heldout),256,replace=False)
    batch=ds.batch(heldout[sample])
    del batch['labels']
    test=torch.stack(m.predict_all_loops(batch),1).cpu().numpy()
    np.testing.assert_allclose(test,ref['logits'][sample],atol=5e-5,rtol=1e-4)
    order=np.argsort(ds.lengths[index],kind='stable')
    bs=cfg.training.test_batch_size
    z=np.empty((len(index),4),dtype=np.float32)
    start=time.monotonic()
    for i in range(0,len(order),bs):
        k=order[i:i+bs]
        batch=ds.batch(index[k])
        del batch['labels']
        z[k]=torch.stack(m.predict_all_loops(batch),1).cpu().numpy()
        if (i//bs+1)%200==0 or i+bs>=len(index):
            print('scored',i+len(k),'/',len(index),'rows',round(time.monotonic()-start,1),'s',flush=True)
    assert np.isfinite(z).all()
    np.savez(cache,index=index,logits=z,sha256=digest)
    return z,ds.x[index,3],digest


def count(z,y):
    assert len(y)==len(z) and z.shape[1]==4 and np.isfinite(z).all()
    d=np.sign(np.diff(z,axis=1)).astype(np.int8)
    up=(d>0).all(1)
    down=(d<0).all(1)
    mono=up|down
    rev=(d.min(1)<0)&(d.max(1)>0)
    flat=~(mono|rev)
    same12=d[:,0]*d[:,1]>0
    same23=d[:,1]*d[:,2]>0
    assert np.array_equal(mono,same12&same23)
    ok=up==(y==1)
    key=(d+1)@np.array([9,3,1])
    patt={''.join('-0+'[i] for i in (k//9,(k//3)%3,k%3)):int(n)
          for k,n in enumerate(np.bincount(key,minlength=27)) if n}
    return dict(n=len(y),up=int(up.sum()),down=int(down.sum()),monotone=int(mono.sum()),
                reversed=int(rev.sum()),flat_no_reversal=int(flat.sum()),patterns=patt,
                aligned_1_2=float(same12.mean()),aligned_2_3=float(same23.mean()),
                p_continue_given_two_aligned=float(same23[same12].mean()),
                true_bce_improves_given_monotone=float(ok[mono].mean()),
                true_bce_worsens_given_monotone=float(1-ok[mono].mean()))


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    report={}
    for split in ('validation','test'):
        with np.load(RUN/f'{split}_trajectories.npz') as f:
            report[split]=count(f['logits'],f['labels'])
            print(split,report[split],flush=True)
    z,y,digest=collect_fit()
    report['fit']=count(z,y)
    print('fit',report['fit'])
    (OUT/'directions.json').write_text(json.dumps(dict(checkpoint=digest,splits=report),indent=2)+'\n')
    lines=['# 同一样本的三次循环是否沿同一方向改分','',
           '固定第 2 轮选出的模型，关闭 Dropout。对每条样本比较 0、1、2、3 次循环的四个原始 logit。训练集只含真正用于参数更新的记录。这里关注同一份权重的推理轨迹，训练过程中不同时间点的预测不参与比较。','',
           '| 数据 | 记录数 | 一路升 | 一路降 | 严格单调 | 出现升降反转 | 其余含持平 |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for key,name in [('fit','训练'),('validation','验证'),('test','测试')]:
        item=report[key]
        n=item['n']
        assert item['monotone']+item['reversed']+item['flat_no_reversal']==n
        lines.append(f"| {name} | {n:,} | {item['up']/n:.2%} | {item['down']/n:.2%} | {item['monotone']/n:.2%} | {item['reversed']/n:.2%} | {item['flat_no_reversal']:,} 条 |")
    lines.extend(['','| 数据 | 前两次改分同向 | 后两次改分同向 | 前两次同向时第三次延续 | 严格单调样本中真实 BCE 一路下降 |',
                  '|---|---:|---:|---:|---:|'])
    for key,name in [('fit','训练'),('validation','验证'),('test','测试')]:
        item=report[key]
        lines.append(f"| {name} | {item['aligned_1_2']:.2%} | {item['aligned_2_3']:.2%} | {item['p_continue_given_two_aligned']:.2%} | {item['true_bce_improves_given_monotone']:.2%} |")
    lines.extend(['','Sigmoid 单调递增。直接比较 logit 可避免概率四舍五入造成额外持平。正样本分数升高或负样本分数降低，逐条 BCE 才会下降。计数不反映每次变化的大小，也不能代替 AUC。','',
                  '[逐方向统计](directions.json) · [训练集四出口分数](fit_logits.npz) · [复核代码](../../audit_loop_direction.py)'])
    (OUT/'README.md').write_text('\n'.join(lines)+'\n')
