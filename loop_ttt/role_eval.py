"""All evaluation uses the same rows in original order. Retain only scalar outputs per row."""
import time
import numpy as np
import torch

import train_amazon as tr
from loop_ttt.role_paths import variants, geometry, schedule, StopUser
from loop_ttt.role_metrics import Panel,contrast
from loop_ttt.token_depth_utils import dump


def save_array(path, array):
    tmp = path.with_suffix('.part')
    with tmp.open('wb') as f:
        np.save(f,array)
    tmp.replace(path)


@torch.inference_mode()
def timing(model,data,ids,arm,fc):
    # Timed independently from diagnostic replay, using real batches of 256.
    if tr.DEVICE != 'cuda' or len(ids)<2048:
        return {}
    paths = {'native':schedule(arm,fc)}
    if arm in ('22','33'):
        from loop_ttt.role_data import feature_names
        paths['user@1'] = StopUser(model.loop_count,len(feature_names(fc)))
    rng = np.random.default_rng(142)
    pick = rng.choice(ids,2048,replace=False)
    batches = []
    for subset in np.split(pick[np.argsort(data.lengths[pick],kind='stable')],8):
        b = data.batch(subset,device=tr.DEVICE)
        del b['labels']
        batches.append(b)
    ms = {k:[] for k in paths}
    for i in range(10):
        for label in rng.permutation(list(paths)):
            torch.cuda.synchronize()
            now = time.perf_counter()
            for b in batches:
                paths[label].forward(model,b)
            torch.cuda.synchronize()
            if i:
                ms[label].append((time.perf_counter()-now)*1000/len(batches))
    return {k:float(np.median(v)) for k,v in ms.items()}


@torch.inference_mode()
def evaluate(run,model,fc,arm,test,ids,pairs,bs,valid=None):
    model.eval()
    order = np.argsort(test.lengths[ids],kind='stable')
    logits = {}
    for i in range(0,len(order),bs):
        loc = order[i:i+bs]
        batch = test.batch(ids[loc],device=tr.DEVICE)
        del batch['labels']
        out = variants(model,batch,arm,fc)
        if not logits:
            logits = {k:np.empty(len(ids),np.float32) for k in out}
            keys = list(out)
        assert list(out)==keys
        stacked = torch.stack(list(out.values()),dim=0).cpu().numpy()
        for k,v in zip(keys,stacked):
            logits[k][loc] = v
        if i%(bs*1000)==0:
            print('test',arm,i,'/',len(ids),flush=True)
    panel = Panel(test.y[ids],test.users[ids])
    native = panel.compute(logits['native'])
    print('TEST',arm,native[0],flush=True)
    record = dict(panel=panel.info,metrics={'native':native[0]},vs_native={},step_gain={},
                  median_ms_256=timing(model,test,ids,arm,fc))
    save_array(run/'native.npy',logits['native'])
    last = None
    for key,z in logits.items():
        if key=='native':
            continue
        current = panel.compute(z)
        record['metrics'][key] = current[0]
        record['vs_native'][key] = contrast(current,native)
        if key=='user@1':
            save_array(run/'user1.npy',z)
            print('USER@1',arm,current[0],record['vs_native'][key],flush=True)
        if '@' in key:
            role,level = key.split('@')
            d = int(level)
            if d>1:
                assert last[0]==role
                record['step_gain'][f'{role}:{d-1}->{d}'] = contrast(current,last[1])
            if d==model.loop_count-1:
                record['step_gain'][f'{role}:{d}->{d+1}'] = contrast(native,current)
            last = (role,current)
    if arm in ('22','33') and len(pairs):
        # Pairs use original indices. Subsampled smoke runs deliberately skip this.
        assert np.array_equal(ids,np.arange(len(test.y)))
        record['geometry'] = geometry(model,test,fc,pairs,logits)
    if valid is not None:
        train,rows = valid
        z = []
        path = schedule(arm,fc)
        rows = rows[np.argsort(train.lengths[rows],kind='stable')]
        for i in range(0,len(rows),bs):
            batch = train.batch(rows[i:i+bs],device=tr.DEVICE)
            del batch['labels']
            z.append(path.forward(model,batch).cpu().numpy())
        record['valid'] = Panel(train.y[rows],train.users[rows]).compute(np.concatenate(z))[0]
    dump(run/'report.json',record)
    return record


def compare_seed(base,test,ids):
    """All comparisons use final checkpoints. Frozen and retrained schedules stay separate."""
    panel = Panel(test.y[ids],test.users[ids])
    from loop_ttt.role_paths import ARMS
    entries = {}
    for arm in ARMS:
        root = base/arm
        if not (root/'done.json').is_file():
            continue
        entries[arm] = root/'native.npy'
        if arm in ('22','33'):
            entries[arm+'_stop'] = root/'user1.npy'
    pairs = []
    for d in ('2','3'):
        ref = d+d
        pairs.extend([(ref+'_stop',ref),('U'+d,ref),('U'+d,ref+'_stop'),('U'+d,d+'1'),
                      (d+'1',ref),('U'+d,'11'),('U'+d,'21')])
    pairs.extend([('U3','U2'),('21','11'),('33','22')])
    for k in '123':
        for a,b in [('2','1'),('3','2'),('3','1')]:
            pairs.extend([(a+k,b+k),(k+a,k+b)])
    from functools import lru_cache
    @lru_cache(maxsize=14)
    def get(k):
        return panel.compute(np.load(entries[k]))
    result = {}
    for a,b in dict.fromkeys(pairs):
        if a in entries and b in entries:
            result[f'{a} - {b}'] = contrast(get(a),get(b))
    dump(base/'comparisons.json',result)
