"""Generate per-seed trajectory and entry feature caches using one frozen checkpoint."""
import argparse
from pathlib import Path
import time
import hashlib
import numpy as np
import torch
from .data import RUN, AUX, CACHE, POLICY
from amazon_data import Amazon,accelerator
from amazon_mps import DatasetFeatureConfig,VOCAB,amazon_config,build_model
from online_policy import inputs

@torch.inference_mode()
def extract(m,ds,idx,device,bs):
    order=np.argsort(ds.lengths[idx],kind='stable')
    z=np.empty((len(idx),4),'f')
    hidden=np.empty((len(idx),448),'f')
    start=time.monotonic()
    for j in range(0,len(idx),bs):
        ix=order[j:j+bs]
        batch=ds.batch(idx[ix],device=device)
        del batch['labels']
        seq,glob,mask,zero,h=inputs(m,batch)
        valid=mask[:,:-3]
        pooled=(seq.sum(-2)*valid.unsqueeze(-1)).sum(1)/valid.sum(1,keepdim=True)
        entry=torch.cat([glob.sum(-2).flatten(1),pooled,h],1)
        logits=[zero]
        state=torch.cat([seq,glob],1)
        L=state.shape[1]
        struct=torch.zeros(L,L,dtype=torch.bool,device=device)
        struct[:-3,-3:]=True
        for _ in range(3):
            state=m.loop_block(state,key_padding_mask=~mask,attn_mask=struct)
            logits.append(m._exit_and_predict(state,mask,~mask,3))
        hidden[ix]=entry.cpu().numpy()
        z[ix]=torch.stack(logits,1).cpu().numpy()
        if j==0:
            expected=torch.stack(m.predict_all_loops(batch),dim=1).cpu().numpy()
            np.testing.assert_allclose(expected,z[ix],rtol=.0001,atol=.00005)
        if j%(bs*100)==0 or j+bs>=len(idx):
            print('scored',j+len(ix),'/',len(idx),'time',round(time.monotonic()-start,1),'s',flush=True)
    assert np.isfinite(z).all() and np.isfinite(hidden).all()
    return z,hidden

def load_checkpoint(path,device):
    m=build_model('loopctr',DatasetFeatureConfig.from_dataset('amazon',VOCAB),amazon_config().model)
    p=torch.load(path,map_location='cpu',weights_only=True)
    assert p['config']['model']['moe_balance_mode']=='masked'
    m.load_state_dict(p['model'])
    return m.eval().to(device)

def run(seed,device,bs,small=False):
    torch.set_num_threads(2)
    path=RUN.parent/f'amazon_masked_seed{seed}'/'best.pt'
    m=load_checkpoint(path,device)
    signature=hashlib.sha256(path.read_bytes()).hexdigest()
    print('seed',seed,device,signature,flush=True)
    for split in ('validation','test'):
        ds=Amazon('train' if split=='validation' else 'test')
        ref=np.load(RUN/f'{split}_trajectories.npz')
        ix=ref['index']
        assert np.array_equal(ds.x[ix,0],ref['users'])
        assert np.array_equal(ds.x[ix,1],ref['items'])
        if seed==42:
            if not (POLICY/f'{split}_prefix.npy').exists():
                z,h=extract(m,ds,ix,device,bs)
                np.testing.assert_allclose(z,ref['logits'],atol=5.e-5,rtol=1.e-4)
                np.save(POLICY/f'{split}_prefix.npy',h)
            continue
        z,h=extract(m,ds,ix,device,bs)
        np.save(AUX/f'z{seed}_{split}.npy',z)
        np.save(AUX/f'h{seed}_{split}.npy',h)
        del z,h
    if small: return
    ds=Amazon()
    fit=np.ones(len(ds.x),bool)
    fit[np.load(CACHE/'valid_idx.npy')]=False
    src=np.flatnonzero(fit)
    idx=np.random.default_rng(127).choice(src,400000,replace=False)
    idx=idx[np.argsort(ds.lengths[idx],kind='stable')]
    z,h=extract(m,ds,idx,device,bs)
    name='trainfore.npz' if seed==42 else f'trainfore{seed}.npz'
    np.savez(AUX/name,h=h,z=z,index=idx,checkpoint=signature)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--device',default=accelerator())
    p.add_argument('--batch',type=int,default=2048)
    p.add_argument('--small',action='store_true')
    a=p.parse_args()
    run(a.seed,a.device,a.batch,a.small)
