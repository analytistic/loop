"""Local two-epoch LoopCTR experiment. Safe to resume from the last atomic checkpoint."""
import argparse
from datetime import datetime
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F
from scipy.special import expit

from amazon_data import Amazon, CACHE, prepare, ROOT, accelerator
from amazon_mps import amazon_config, VOCAB, DatasetFeatureConfig, build_model, Trainer, set_seed
from src.utils.metrics import compute_auc

RUN = ROOT / 'results' / 'amazon_masked_seed42'
MICRO = 256
DEVICE = accelerator()


def release_cache():
    if DEVICE != 'cpu':
        getattr(torch,DEVICE).empty_cache()


def device_bytes():
    if DEVICE == 'cuda':
        return torch.cuda.memory_reserved()
    if DEVICE == 'mps':
        return torch.mps.driver_allocated_memory()
    return 0


def rng_state():
    return torch.get_rng_state() if DEVICE=='cpu' else getattr(torch,DEVICE).get_rng_state()


def restore_rng(state):
    if DEVICE=='cpu':
        torch.set_rng_state(state)
    else:
        getattr(torch,DEVICE).set_rng_state(state)


def log(run, event, **fields):
    payload = dict(timestamp=datetime.now().astimezone().isoformat(timespec='seconds'),
                   event=event, **fields)
    line = json.dumps(payload, allow_nan=False)
    print(line, flush=True)
    with (run/'events.jsonl').open('a') as f:
        print(line, file=f)
    tmp = run / 'status.tmp'
    tmp.write_text(json.dumps(payload, indent=2)+'\n')
    tmp.replace(run/'status.json')


def new_model(cfg):
    fc = DatasetFeatureConfig.from_dataset('amazon',VOCAB)
    return build_model('loopctr',fc,cfg.model).to(DEVICE)


def update(model, opt, data, idx, cfg, *, final_only=False):
    model.train()
    opt.zero_grad(set_to_none=True)
    idx = idx[np.argsort(data.lengths[idx], kind='stable')]
    values = []
    for start in range(0,len(idx),MICRO):
        ids = idx[start:start+MICRO]
        batch = data.batch(ids,device=next(model.parameters()).device)
        logits, aux = model(batch, balance_mode=cfg.model.moe_balance_mode)
        # Both objectives use exactly the same forward calls and router statistics.
        if final_only:
            task = F.binary_cross_entropy_with_logits(logits[-1], batch['labels'])
            with torch.no_grad():
                early = [F.binary_cross_entropy_with_logits(z, batch['labels']) for z in logits[:-1]]
                bce = torch.stack(early + [task.detach()])
        else:
            bce = torch.stack([F.binary_cross_entropy_with_logits(z, batch['labels']) for z in logits])
            task = bce.mean()
        weight = len(ids)/len(idx)
        loss = task+cfg.model.moe_balance_coeff*aux
        (weight*loss).backward()
        values.append(torch.cat([bce.detach(),aux.detach().view(1)])*weight)
        del loss, logits, aux, bce, batch
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(),cfg.training.max_grad_norm,error_if_nonfinite=True)
    opt.step()
    result = torch.stack(values).sum(0).cpu().numpy()
    if not np.isfinite(result).all():
        raise FloatingPointError('nonfinite losses')
    return result, norm.item()


@torch.no_grad()
def validate(model, data, idx, batch_size):
    model.eval()
    pred = np.empty((len(idx),model.loop_count+1), np.float32)
    order = np.argsort(data.lengths[idx], kind='stable')
    for i in range(0,len(idx),batch_size):
        loc = order[i:i+batch_size]
        batch = data.batch(idx[loc],device=next(model.parameters()).device)
        pred[loc] = torch.stack(model.predict_all_loops(batch),1).cpu().numpy()
    if not np.isfinite(pred).all():
        raise FloatingPointError('nonfinite validation logits')
    y = data.x[idx,3]
    return pred, [compute_auc(y, expit(z)) for z in pred.T]


def save_atomic(obj, path):
    tmp = path.with_suffix('.tmp')
    torch.save(obj,tmp)
    tmp.replace(path)


def train(run, epochs, seed=None, loops=3, save_epochs=False):
    prepare()
    data = Amazon()
    val = np.load(CACHE/'valid_idx.npy')
    use = np.ones(len(data.x),bool)
    use[val] = False
    fit = np.flatnonzero(use)
    cfg = amazon_config()
    cfg.model.loop_count=loops
    if seed is not None:
        cfg.seed = seed
    assert cfg.model.moe_balance_mode == 'masked'
    tc = cfg.training
    assert tc.optimizer=='adamw' and tc.lr_scheduler=='none' and not tc.use_amp
    set_seed(cfg.seed,cfg.deterministic)
    model = new_model(cfg)
    opt = torch.optim.AdamW(Trainer._build_param_groups(model, tc), lr=tc.lr)
    steps = math.ceil(len(fit)/tc.batch_size)
    run.mkdir(parents=True, exist_ok=True)
    start_epoch, done, best, best_epoch = 1, 0, -1., 0
    last = run/'latest.pt'
    if last.exists():
        state = torch.load(last,map_location='cpu',weights_only=True)
        assert state['config']==cfg.to_dict() and state['micro']==MICRO
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        start_epoch, done = state['epoch'], state['step']
        best, best_epoch = state['best'],state['best_epoch']
        restore_rng(state[DEVICE+'_rng'])
        del state
    info = dict(config=cfg.to_dict(), micro=MICRO, target_epochs=epochs, steps_per_epoch=steps,
                parameters=sum(p.numel() for p in model.parameters()), sort_within_step=True,
                data=json.loads((CACHE/'manifest.json').read_text()), validation=f'AUC at depth {loops}',
                torch=str(torch.__version__),device=DEVICE)
    (run/'config.json').write_text(json.dumps(info,indent=2)+'\n')
    log(run,'start',pid=os.getpid(),epoch=start_epoch,step=done,epochs=epochs,steps=steps,
        training=len(fit),validation=len(val),best_epoch=best_epoch)
    def checkpoint(ep, step):
        save_atomic(dict(model=model.state_dict(),optimizer=opt.state_dict(),epoch=ep,step=step,
                         config=cfg.to_dict(),micro=MICRO,**{DEVICE+'_rng':rng_state()},
                         best=best,best_epoch=best_epoch),last)
    for epoch in range(start_epoch,min(epochs,tc.epochs)+1):
        if epoch-best_epoch > tc.early_stopping_patience and best_epoch:
            break
        ids = np.random.default_rng(cfg.seed+epoch-1).permutation(fit)
        tic = time.perf_counter()
        window = []
        for k in range(done,steps):
            start = k*tc.batch_size
            metrics, grad = update(model,opt,data,ids[start:start+tc.batch_size],cfg)
            window.append(metrics)
            step = k+1
            if step in (1,5) or step%20==0 or step==steps:
                avg = np.mean(window,axis=0)
                seconds = (time.perf_counter()-tic)/len(window)
                log(run,'training',epoch=epoch,step=step,steps=steps,seconds=round(seconds,3),
                    train_minutes_left_in_epoch=round((steps-step)*seconds/60,1),
                    bce=avg[:-1].tolist(),weighted_moe=float(avg[-1])*cfg.model.moe_balance_coeff,
                    grad_norm=float(grad),driver_gib=round(device_bytes()/2**30,2))
                window.clear()
                tic = time.perf_counter()
            if step%100==0 or step==steps or step==20:
                checkpoint(epoch,step)
                if device_bytes()>18*2**30:
                    release_cache()
        log(run,'validating',epoch=epoch)
        release_cache()
        pred, auc = validate(model,data,val,tc.test_batch_size)
        np.savez(run/f'valid_epoch{epoch}.npz',index=val,logits=pred,labels=data.x[val,3])
        weights=dict(model=model.state_dict(),config=cfg.to_dict(),epoch=epoch,
                     validation_auc=auc,vocab=VOCAB)
        if save_epochs or loops!=3:
            save_atomic(weights,run/f'epoch{epoch}.pt')
        if auc[loops]>best:
            best, best_epoch = auc[loops],epoch
            save_atomic(weights,run/'best.pt')
        done = 0
        checkpoint(epoch+1,0)
        log(run,'validated',epoch=epoch,auc=auc,best_epoch=best_epoch,best_auc=best)
        release_cache()
    log(run,'training_complete',best_epoch=best_epoch,best_auc=best)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs',type=int,default=2)
    parser.add_argument('--loops',type=int,choices=range(4),default=3,
                        help='Training depth. Reduced depths use separate directories under runs/readout/.')
    parser.add_argument('--readout',action='store_true',
                        help='Use runs/readout/ for every depth and save fixed-epoch checkpoints.')
    parser.add_argument('--seed',type=int,default=42,help='Model and shuffle seed, preserving the original data split')
    args=parser.parse_args()
    RUN = ROOT / 'results' / f'amazon_masked_seed{args.seed}'
    if args.readout or args.loops!=3:
        RUN = ROOT / 'runs' / 'readout' / f'L{args.loops}_seed{args.seed}'
    try:
        train(RUN,args.epochs,args.seed,args.loops,save_epochs=args.readout)
    except Exception as exc:
        RUN.mkdir(parents=True,exist_ok=True)
        log(RUN,'error',reason=repr(exc))
        raise
