"""Frozen depth-0 cache. No label or later depth is an input to the projection."""
import numpy as np
import torch
from amazon_data import Amazon
from train_amazon import RUN, new_model, amazon_config

OUT = RUN.parent/'loop_policy'
OUT.mkdir(exist_ok=True)

@torch.no_grad()
def features(m, batch):
    base,groups,masks = m.embedding(batch)
    def expand(x):
        return x.unsqueeze(-2).expand(-1,-1,m.n_streams,-1).clone()
    seq = m.entry_block(expand(groups[0]),key_padding_mask=~masks[0])
    glob = m.entry_block(expand(base))
    # Use the exact same Exit and MLP, retaining the dense inputs to that MLP.
    a = glob.sum(-2)
    b = seq.sum(-2)
    v = m.exit_block(a,b,kv_padding_mask=~masks[0])
    h = v.flatten(1)
    z = m.output_layer(h).squeeze(-1)
    mean_seq = (b*masks[0].unsqueeze(-1)).sum(1)/masks[0].sum(1,keepdim=True)
    return z, torch.cat([a.flatten(1),mean_seq,h],1)

@torch.no_grad()
def make(split):
    data=Amazon('train' if split=='validation' else 'test')
    d=np.load(RUN/f'{split}_trajectories.npz')
    idx=d['index']
    m=new_model(amazon_config())
    m.load_state_dict(torch.load(RUN/'best.pt',weights_only=True,map_location='cpu')['model'])
    m.eval()
    out=np.empty((len(idx),448),np.float32)
    z=np.empty(len(idx),np.float32)
    order=np.argsort(data.lengths[idx],kind='stable')
    for i in range(0,len(order),2048):
        k=order[i:i+2048]
        batch=data.batch(idx[k])
        del batch['labels']
        score, reps=features(m,batch)
        z[k]=score.cpu().numpy()
        out[k]=reps.cpu().numpy()
    err=np.abs(z-d['logits'][:,0])
    print(split,'max logit deviation',err.max(),'size',out.shape)
    np.testing.assert_allclose(z,d['logits'][:,0],rtol=1e-4,atol=5e-5)
    np.save(OUT/f'{split}_prefix.npy',out)

if __name__=='__main__':
    for split in ('validation','test'):
        make(split)
