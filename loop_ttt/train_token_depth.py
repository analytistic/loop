"""Run the fixed two-epoch Amazon sequence/global grid. Resume by rerunning."""
import argparse
import fcntl
import hashlib
import math
import os
import time

import numpy as np
import torch
from scipy.special import expit

from amazon_data import ROOT, CACHE, Amazon, prepare
import train_amazon as tr
from loop_ttt.token_depth_utils import config, dump, load, metrics, read
from loop_ttt.token_depth import Path

WORK = ROOT / 'runs' / 'token_depth'
OUT = ROOT / 'results' / 'token_depth'
GRID = ('11', '31', '13', '33', '22', '21', '12', '32', '23')


class SingleExit(torch.nn.Module):
    """Expose one native logit to the existing trainer without adding parameters."""

    def __init__(self, model, path):
        super().__init__()
        self.model = model
        self.path = path

    def forward(self, batch, *, balance_mode=None):
        return self.path.forward(self.model, batch, balance_mode)


def score(model, path, data, ids, bs, dest):
    order = np.argsort(data.lengths[ids], kind='stable')
    logits = np.empty(len(ids), np.float32)
    model.eval()
    with torch.inference_mode():
        for i in range(0, len(ids), bs):
            loc = order[i:i+bs]
            batch = data.batch(ids[loc], device=tr.DEVICE)
            del batch['labels']
            logits[loc] = path.forward(model, batch).cpu().numpy()
    if not np.isfinite(logits).all():
        raise FloatingPointError('Nonfinite prediction')
    x = data.x[ids]
    y, users = x[:, 3], x[:, 0]
    scores, _, _ = metrics(y, expit(logits), users)
    scores['bce'] = float(np.logaddexp(0., (1-2*y)*logits.astype(float)).mean())
    tmp = dest.with_suffix('.tmp.npz')
    np.savez(tmp, index=ids, users=users, labels=y, logits=logits)
    tmp.replace(dest)
    tr.release_cache()
    return scores


def train(base, seed, arm, data, fit, val):
    run = base / arm
    run.mkdir(exist_ok=True)
    s, g = map(int, arm)
    path = Path(s, g)
    cfg = config(seed, max(s, g))
    tc = cfg.training
    tr.set_seed(seed, cfg.deterministic)
    model = tr.new_model(cfg)
    training_model = SingleExit(model, path)
    opt = torch.optim.AdamW(tr.Trainer._build_param_groups(model, tc), lr=tc.lr)
    steps = math.ceil(len(fit)/tc.batch_size)
    assert steps == 1240 and tc.batch_size == 2048 and tr.MICRO == 256
    raw = cfg.to_dict()
    raw['seed'], raw['model']['loop_count'] = seed, max(s, g)
    digest = hashlib.sha256()
    for tensor in model.state_dict().values():
        digest.update(tensor.cpu().numpy().tobytes())
    shuffles = [np.random.default_rng(seed+e).permutation(fit) for e in range(2)]
    shared = dict(seed=seed, data=read(CACHE/'manifest.json'), torch=str(torch.__version__),
                  device=tr.DEVICE, micro=tr.MICRO, init_sha256=digest.hexdigest(),
                  order_sha256=[hashlib.sha256(x.tobytes()).hexdigest() for x in shuffles],
                  params=sum(p.numel() for p in model.parameters()), steps=steps, epochs=2,
                  valid_sha256=hashlib.sha256(val.tobytes()).hexdigest(), loss='single_exit_masked')
    if (base/'common.json').exists():
        if shared != read(base/'common.json'):
            raise RuntimeError('Mismatched data, environment, initialization or training order')
    else:
        dump(base/'common.json', shared)
    meta = dict(**shared, config=raw, sequence=s, global_depth=g, schedule='start_together')
    if (run/'config.json').exists() and read(run/'config.json') != meta:
        raise RuntimeError('Conflicting configuration')
    dump(run/'config.json', meta)
    if (run/'complete.json').exists():
        return
    last = run/'latest.pt'
    start_ep, done = 1, 0
    if last.exists():
        state = load(last)
        assert state['meta'] == meta
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        start_ep, done = state['epoch'], state['step']
        tr.restore_rng(state['rng'])
        torch.set_rng_state(state['cpu_rng'])
        del state
        assert {int(st['step']) for st in opt.state.values()} == {(start_ep-1)*steps+done}
    def checkpoint(epoch, step):
        tr.save_atomic(dict(meta=meta, model=model.state_dict(), optimizer=opt.state_dict(),
                            epoch=epoch, step=step, rng=tr.rng_state(), cpu_rng=torch.get_rng_state()), last)
    tr.log(run,'start',arm=arm,epoch=start_ep,step=done,steps=steps,seed=seed,pid=os.getpid())
    for ep in range(start_ep, 3):
        ids = shuffles[ep-1]
        now, buf = time.monotonic(), []
        for k in range(done, steps):
            step = k+1
            mb = ids[k*tc.batch_size:step*tc.batch_size]
            result, norm = tr.update(training_model, opt, data, mb, cfg)
            assert result.shape == (2,)
            buf.append(result)
            if step in (1, 5, steps) or step%20 == 0:
                elapsed = (time.monotonic()-now)/len(buf)
                bce, aux = np.mean(buf,axis=0)
                tr.log(run,'training',arm=arm,epoch=ep,step=step,steps=steps,seconds=round(elapsed,3),
                       bce=float(bce), weighted_moe=float(aux)*cfg.model.moe_balance_coeff,
                       norm=norm, driver_gib=round(tr.device_bytes()/2**30,2))
                now, buf = time.monotonic(), []
            if step in (20, steps) or step%100 == 0:
                checkpoint(ep, step)
                if tr.device_bytes()>18*2**30:
                    tr.release_cache()
        assert {int(st['step']) for st in opt.state.values()} == {ep*steps}
        tr.save_atomic(dict(model=model.state_dict(),meta=meta,epoch=ep),run/f'epoch{ep}.pt')
        tr.release_cache()
        valid = score(model,path,data,val,tc.test_batch_size,run/f'valid_epoch{ep}.npz')
        dump(run/f'valid_epoch{ep}.json', valid)
        tr.log(run,'validated',arm=arm,epoch=ep,**valid)
        done = 0
        checkpoint(ep+1, done)
    dump(run/'complete.json', dict(arm=arm, epochs=2, updates=2*steps, seed=seed))
    tr.log(run,'training_complete',arm=arm,epoch=2,step=steps)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--arms',choices=GRID,nargs='+',default=GRID)
    args = parser.parse_args()
    base = WORK/f'seed{args.seed}'
    base.mkdir(parents=True,exist_ok=True)
    with (base/'train.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        (base/'worker.pid').write_text(str(os.getpid())+'\n')
        prepare()
        data = Amazon()
        val = np.load(CACHE/'valid_idx.npy')
        keep = np.ones(len(data.x),dtype=bool)
        keep[val] = False
        fit = np.flatnonzero(keep)
        assert (len(fit),len(val)) == (2539380,69384)
        for arm in args.arms:
            tr.log(base,'running',arm=arm,seed=args.seed,pid=os.getpid())
            try:
                train(base,args.seed,arm,data,fit,val)
            except Exception as error:
                tr.log(base,'failed',arm=arm,reason=repr(error))
                raise
            tr.release_cache()
        tr.log(base,'finished',arms=args.arms,seed=args.seed)


if __name__ == '__main__':
    main()
