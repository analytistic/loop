"""Additional offline trajectory distillation data, only original model fitting rows."""
import time, sys
import torch
import numpy as np
from amazon_mps import amazon_config,DatasetFeatureConfig,VOCAB,build_model
from amazon_data import Amazon
from .data import AUX,RUN
from extract_prefix import features

@torch.inference_mode()
def main(n=300000):
    torch.set_num_threads(2)
    a=Amazon()
    d=np.load(RUN.parent/'loop_direction'/'fit_logits.npz')
    src=d['index']
    take=np.random.default_rng(127).choice(len(src),size=n,replace=False)
    take=take[np.argsort(a.lengths[src[take]],kind='stable')]
    index=src[take]
    cfg=amazon_config()
    m=build_model('loopctr',DatasetFeatureConfig.from_dataset('amazon',VOCAB),cfg.model)
    state=torch.load(RUN/'best.pt',map_location='cpu',weights_only=True)
    m.load_state_dict(state['model']); m.eval()
    z=d['logits'][take].copy()
    h=np.empty((n,448),dtype='f')
    valid=np.ones(n,bool)
    tic=time.monotonic()
    for j in range(0,n,1024):
        sl=slice(j,j+1024)
        b=a.batch(index[sl],device='cpu')
        del b['labels']
        fresh,hidden=features(m,b)
        valid[sl]=np.isclose(fresh.numpy(),z[sl,0],atol=1e-4,rtol=1e-4)
        h[sl]=hidden.numpy()
        if j%32768==0:
            print(j,round(time.monotonic()-tic,1),flush=True)
    print('excluded CPU vs MPS disagreement at 0:',(~valid).sum(),flush=True)
    assert valid.mean()>.995
    np.savez(AUX/'trainfore.npz',h=h[valid],z=z[valid],index=index[valid])
    print('done',len(index),time.monotonic()-tic,flush=True)
if __name__=='__main__':
    main(int(sys.argv[1]) if len(sys.argv)>1 else 300000)
