"""Exclude users seen by either auxiliary fit, on top of the original validation cohort."""
import json,sys
import numpy as np
from .data import OUT, AUX, CACHE, RUN, labels, get
from loop_policy import fast_auc, select

def evaluate(seed,variant):
    key=f'{seed}_{variant}'
    x=get('test',seed)
    val=np.load(RUN/'validation_trajectories.npz')['users']
    aug=np.load(AUX/('trainfore.npz' if seed==42 else f'trainfore{seed}.npz'))['index']
    fit_users=np.load(CACHE/'train_features.npy',mmap_mode='r')[aug,0]
    subset=~np.isin(x['u'],np.concatenate([val,fit_users]))
    r=np.load(AUX/f'decisions{key}.npz')
    z=x['z'][subset]
    y=labels('test')[subset]
    ac=lambda v:float(fast_auc(y,v))
    base=max(ac(s) for s in z.T)
    high=ac(np.where(y,z.max(1),z.min(1)))
    output=dict(users=int(len(y)//2),base=base,oracle=high,policies={})
    for t in ['prior','clock','em0','em1','em4','em16','wrong','kernel1','diffusion','em1_all','supervised','supervised_all','pair0','pairT','pairS']:
        v=ac(select(z,r[t][subset,0]))
        output['policies'][t]=dict(auc=v,recovery=(v-base)/(high-base))
    (OUT/f'disjoint_{key}.json').write_text(json.dumps(output,indent=2)+'\n')
    print('n',len(y)//2,output['policies']['em1'])
if __name__=='__main__':evaluate(int(sys.argv[1]),sys.argv[2])
