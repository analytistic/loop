"""Can the reference compare movable pairs? This is not itself an exit rule."""
import numpy as np
import json,sys
from .data import get,labels,AUX,OUT
from pair_ceiling import count_wins2,joint_wins4,validate_counts
from loop_policy import peers

def study(seed,variant):
    validate_counts()
    data=get('test',seed)
    z=data['z'];y=labels('test')
    pos=y==1;neg=y==0
    hi=z.max(1);lo=z.min(1)
    span2=count_wins2(hi[pos],lo[neg])-count_wins2(lo[pos],hi[neg])
    p=np.load(AUX/f'anchors{seed}.npz')
    measures=json.loads((OUT/f'measure_{seed}_{variant}.json').read_text())
    policies=measures['policies']
    baseline=policies['fixed'+str(measures['baseline_depth'])]['switch_accuracy']
    stats={}
    for key in ['prior','em0','em1','em16','wrong','diffusion','supervised','pair0','pairT']:
        v=p[key]
        a=joint_wins4(hi[pos],lo[neg],v[pos],v[neg])
        b=joint_wins4(lo[pos],hi[neg],v[pos],v[neg])
        acc=(a-b)/(2*span2)
        stats[key]=dict(free_comparison=acc,independent_pair_recovery=(acc-baseline)/(1-baseline),
                        raw_full=policies[key+'_all']['switch_accuracy'],
                        strict=policies[key]['switch_accuracy'])
        print(key,*[round(x,4) for x in stats[key].values()],flush=True)
    (OUT/f'comparison_{seed}.json').write_text(json.dumps(stats,indent=2)+'\n')
if __name__=='__main__':study(int(sys.argv[1]),sys.argv[2])
