"""Matched single-exit training, read-only Amazon reuse and epoch-boundary evaluations."""
import gc
import math
import os
import time

import numpy as np
import torch

import train_amazon as tr
from amazon_data import ROOT
from loop_ttt.train_token_depth import SingleExit
from loop_ttt.token_depth_utils import dump,load,read
from loop_ttt.role_data import configuration,digest,feature_names,EPOCHS
from loop_ttt.role_paths import dims,schedule
from loop_ttt.role_eval import evaluate

VERSION = 1


def settings(name,seed,arm,fc,meta,fit,valid,ids,smoke):
    depth = max(dims(arm))
    cfg = configuration(name,seed,depth)
    if smoke:
        cfg.training.batch_size = len(fit)
    epochs = 1 if smoke else EPOCHS[name]
    conf = cfg.to_dict()
    conf['seed'] = seed
    conf['model']['loop_count'] = depth
    shared = dict(version=VERSION,dataset=name,data=meta,seed=seed,epochs=epochs,
                  steps=math.ceil(len(fit)/cfg.training.batch_size),micro=tr.MICRO,
                  loss='single_exit_masked',fields=feature_names(fc),device=tr.DEVICE,
                  torch=str(torch.__version__),smoke=smoke,valid_sha256=digest(valid),
                  fit_sha256=digest(fit),test_sha256=digest(ids))
    return cfg,shared,conf


def check_previous(old,shared,arm,epoch,conf):
    fields = ('seed','data','steps','micro','epochs','loss','valid_sha256',
              'init_sha256','order_sha256','params','torch','device')
    info = old['meta']
    bad = [f for f in fields if shared[f]!=info[f]]
    if (info['sequence'],info['global_depth'])!=dims(arm) or old['epoch']!=epoch:
        bad.append('schedule')
    if info['config']!=conf or info['schedule']!='start_together':
        bad.append('config')
    if bad:
        raise ValueError('Old checkpoint mismatch: '+str(bad))


def train(run,cfg,model,arm,fc,train,fit,record):
    tc = cfg.training
    shared = record['shared']
    epochs,steps = shared['epochs'],shared['steps']
    net = SingleExit(model,schedule(arm,fc))
    opt = torch.optim.AdamW(tr.Trainer._build_param_groups(model,tc),lr=tc.lr)
    last = run/'latest.pt'
    first,done = 1,0
    if last.exists():
        state = load(last)
        assert state['record']==record
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        first,done = state['epoch'],state['step']
        tr.restore_rng(state['rng'])
        torch.set_rng_state(state['cpu_rng'])
        del state
    def checkpoint(epoch,step):
        tr.save_atomic(dict(record=record,model=model.state_dict(),optimizer=opt.state_dict(),
                            epoch=epoch,step=step,rng=tr.rng_state(),cpu_rng=torch.get_rng_state()),last)
    tr.log(run,'start',arm=arm,epoch=first,step=done,steps=steps,pid=os.getpid())
    for ep in range(first,epochs+1):
        order = np.random.default_rng(shared['seed']+ep-1).permutation(fit)
        assert digest(order)==shared['order_sha256'][ep-1]
        now,losses = time.monotonic(),[]
        for k in range(done,steps):
            idx = order[k*tc.batch_size:(k+1)*tc.batch_size]
            result,norm = tr.update(net,opt,train,idx,cfg)
            assert result.shape==(2,)
            losses.append(result)
            step = k+1
            if step in (1,5,steps) or step%50==0:
                seconds = (time.monotonic()-now)/len(losses)
                bce,aux = np.mean(losses,axis=0)
                tr.log(run,'training',arm=arm,epoch=ep,step=step,steps=steps,
                       sec_per_step=round(seconds,4),bce=float(bce),norm=norm,
                       weighted_moe=float(aux)*cfg.model.moe_balance_coeff,
                       memory_gib=round(tr.device_bytes()/2**30,3))
                now,losses = time.monotonic(),[]
            if step%500==0 and step!=steps:
                checkpoint(ep,step)
        assert {int(x['step']) for x in opt.state.values()}=={ep*steps}
        if ep==epochs or arm in ('22','33'):
            tr.save_atomic(dict(record=record,model=model.state_dict(),epoch=ep),run/f'epoch{ep}.pt')
        done = 0
        if ep<epochs:
            checkpoint(ep+1,0)
    dump(run/'trained.json',dict(epochs=epochs,updates=steps*epochs))


def job(base,name,seed,arm,inputs,ids,pairs,smoke,bs,reuse):
    fc,data,test,fit,val,meta = inputs
    cfg,shared,conf = settings(name,seed,arm,fc,meta,fit,val,ids,smoke)
    record = dict(arm=arm,shared=shared,config=conf)
    run = base/arm
    run.mkdir(exist_ok=True)
    prior = run/'args.json'
    if prior.exists():
        old = read(prior)
        assert all(old['shared'][k]==v for k,v in shared.items()), 'Change --tag for a new run'
        assert old['config']==conf and old['arm']==arm
        if (run/'done.json').exists():
            for key in ['native.npy','report.json']+(['user1.npy'] if arm in ('22','33') else []):
                assert (run/key).exists(),key
            print('already completed',name,seed,arm,flush=True)
            return
    tr.set_seed(seed,cfg.deterministic)
    model = tr.build_model('loopctr',fc,cfg.model).to(tr.DEVICE)
    import hashlib
    h = hashlib.sha256()
    for tensor in model.state_dict().values():
        h.update(np.ascontiguousarray(tensor.detach().cpu().numpy()).view(np.uint8))
    epochs = shared['epochs']
    shared.update(init_sha256=h.hexdigest(),params=sum(p.numel() for p in model.parameters()),
                  order_sha256=[digest(np.random.default_rng(seed+i).permutation(fit)) for i in range(epochs)])
    common = base/'common.json'
    if common.exists():
        assert read(common)==shared, 'Unmatched data order, configuration or initialization'
    else:
        dump(common,shared)
    if prior.exists():
        assert old==record
    else:
        dump(prior,record)
    orig = ROOT/'runs'/'token_depth'/f'seed{seed}'/arm
    eval_epochs = [1,2] if epochs==2 and arm in ('22','33') else [epochs]
    def restore(ep,external):
        ck = load((orig if external else run)/f'epoch{ep}.pt')
        if external:
            check_previous(ck,shared,arm,ep,conf)
        else:
            assert ck['record']==record and ck['epoch']==ep
        model.load_state_dict(ck['model'])
    source = run/'source.json'
    if source.exists():
        external = read(source)['reused']
    else:
        external = False
        if (reuse and not smoke and name=='amazon' and arm.isdigit()
                and all((orig/f'epoch{e}.pt').exists() for e in eval_epochs)):
            try:
                for e in eval_epochs:
                    ck = load(orig/f'epoch{e}.pt')
                    check_previous(ck,shared,arm,e,conf)
                    del ck
                external = True
            except (KeyError,ValueError) as err:
                print(err,'Training a new model in an independent directory.',flush=True)
        dump(source,{'reused':external})
    if external:
        tr.log(run,'reuse',arm=arm,seed=seed)
    elif not (run/'trained.json').exists():
        train(run,cfg,model,arm,fc,data,fit,record)
    gc.collect()
    tr.release_cache()
    for e in eval_epochs:
        dest = run if e==epochs else run/'early'
        dest.mkdir(exist_ok=True)
        if not (dest/'report.json').exists():
            restore(e,external)
            tr.log(run,'evaluating',arm=arm,epoch=e)
            evaluate(dest,model,fc,arm,test,ids,pairs,bs,
                     valid=(data,val) if len(val) and not smoke else None)
    score = read(run/'report.json')['metrics']['native']
    dump(run/'done.json',dict(seed=seed,arm=arm,reused=external,**score))
    tr.log(run,'complete',dataset=name,arm=arm,seed=seed,reused=external,**score)
    # Retain final weights. Only discard the scratch optimizer of this completed job.
    (run/'latest.pt').unlink(missing_ok=True)
