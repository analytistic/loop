"""Run the Software baselines. Match the upstream runner, save progress per epoch."""
import argparse
import fcntl
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import time
import numpy as np
import torch
from looprec_mps import ROOT, REPO, BaseReader, BaseRunner, ITEM_ID, config, build

BASELINES = ('adaptive', 'fixed', 'sasrec')
ARMS = BASELINES + ('memory',)
CATEGORIES = ('Software', 'Office_Products', 'Patio_Lawn_and_Garden')
BASE = ROOT / 'runs' / 'looprec'


def write_atomic(path, value):
    tmp = path.with_suffix(path.suffix + '.part')
    if path.suffix == '.pt':
        torch.save(value, tmp)
    else:
        tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    os.replace(tmp, path)


def emit(event, **kw):
    print(json.dumps(dict(event=event, **kw), allow_nan=False), flush=True)


def optimizer_state(optimizer):
    state = optimizer.state_dict()
    # The upstream cosine scheduler returns numpy.float64. Save the same
    # learning rate as a Python float so weights_only accepts this checkpoint.
    for group in state['param_groups']:
        group['lr'] = float(group['lr'])
    return state


def load_progress(path):
    # Older local runs used numpy's scalar learning rates. Keep weights-only
    # loading, permitting just that scalar representation for backward compatibility.
    from numpy.core.multiarray import scalar
    with torch.serialization.safe_globals([scalar, np.dtype, type(np.dtype('float64'))]):
        return torch.load(path, map_location='cpu', weights_only=True)


def rng(device, restore=None):
    backend = getattr(torch, device) if device != 'cpu' else None
    if restore is None:
        return [torch.get_rng_state(), backend.get_rng_state() if backend else None]
    torch.set_rng_state(restore[0])
    if backend:
        backend.set_rng_state(restore[1])


def run_one(args, corpus, fingerprints, arm, seed, folder):
    cfg, cls = config(arm, args.batch, seed, args.device)
    cfg.dataset = args.dataset
    cfg.path = str(args.data)
    cfg.log_file = str(folder / 'train.log')
    cfg.model_path = str(folder / 'best.pt')
    cfg.epoch = args.epochs
    cfg.num_layers = args.layers
    if arm in ('adaptive', 'memory'):
        cfg.num_recursion = args.loops
    signature = dict(arm=arm, seed=seed, dataset=args.dataset, device=args.device, files=fingerprints,
                     batch=args.batch, layers=cfg.num_layers, loops=args.loops if arm!='sasrec' else 1,
                     max_epochs=cfg.epoch, torch=str(torch.__version__))
    result = folder / 'result.json'
    progress = folder / 'last.pt'
    if result.exists():
        if json.loads(result.read_text())['config'] != signature:
            raise ValueError(f'Existing results have different settings in {folder}')
        emit('already_done', path=str(result))
        return
    model = build(arm, corpus, cfg, cls)
    datasets = {}
    for split in ['train','valid','test']:
        datasets[split] = cls.Dataset(model, corpus, split)
        datasets[split].prepare()
    runner = BaseRunner(cfg)
    runner.is_main_process = False  # only suppress train tqdm in BaseRunner.fit
    steps = math.ceil(len(datasets['train']) / cfg.batch_size)
    runner.total_steps = cfg.epoch * steps
    runner.warmup_steps = cfg.warmup_epochs * steps
    if arm in ('adaptive', 'memory'):
        model.set_looprec_warmup_steps(steps)
    model.optimizer = runner._build_optimizer(model)
    rows = []
    done = False
    best_epoch = 0
    if progress.exists():
        state = load_progress(progress)
        if state['config'] != signature:
            raise ValueError(f'Incompatible checkpoint in {folder}')
        model.load_state_dict(state['weights'])
        model.optimizer.load_state_dict(state['optimizer'])
        runner.current_step = state['step']
        if arm in ('adaptive', 'memory'):
            model.looprec_wrapper.training_step = runner.current_step
        rows, done, best_epoch = state['rows'], state['done'], state['best_epoch']
        rng(args.device, state['rng'])
        del state
    else:
        # Keep the same initial eval passes (and DataLoader RNG calls) as upstream.
        for split in ['valid','test']:
            runner.evaluate(datasets[split], runner.topk, runner.metrics)
    write_atomic(folder / 'config.json', dict(config=signature, options={k:str(v) for k,v in vars(cfg).items()}))
    emit('start', arm=arm, seed=seed, steps=steps, completed=len(rows),
         params=sum(p.numel() for p in model.parameters()), device=str(next(model.parameters()).device))
    depth = []
    if arm in ('adaptive', 'memory'):
        def count_routes(module, inputs, output):
            if module.training:
                depth.append(output.depth_counts.detach())
        model.looprec_wrapper.register_forward_hook(count_routes)
    for epoch in range(len(rows)+1, cfg.epoch+1):
        if done:
            break
        depth.clear()
        t = time.monotonic()
        gc.collect()
        if args.device == 'cuda':
            torch.cuda.empty_cache()
        loss = runner.fit(datasets['train'], epoch=epoch)
        if not math.isfinite(loss):
            raise FloatingPointError(f'Nonfinite loss in epoch {epoch}')
        valid = runner.evaluate(datasets['valid'], [20], runner.metrics)
        score = float(valid['NDCG@20'])
        if not math.isfinite(score):
            raise FloatingPointError('Nonfinite validation metric')
        row = dict(epoch=epoch, loss=float(loss), valid_ndcg20=score,
                   valid_mrr20=float(valid['MRR@20']), seconds=round(time.monotonic()-t,3))
        if depth:
            v = torch.stack(depth).sum(0).cpu()
            row['train_depth_fractions'] = (v / v.sum()).tolist()
        rows.append(row)
        curve = [r['valid_ndcg20'] for r in rows]
        # Match upstream: latest tied best weights, early stopping on first maximum.
        if score == max(curve):
            best_epoch = epoch
            write_atomic(folder / 'best.pt', model.state_dict())
        done = epoch == cfg.epoch or runner.eval_termination(curve)
        write_atomic(progress,dict(config=signature, weights=model.state_dict(),
                                  optimizer=optimizer_state(model.optimizer), step=runner.current_step,
                                  rows=rows, best_epoch=best_epoch, done=done, rng=rng(args.device)))
        write_atomic(folder / 'history.json', rows)
        emit('epoch', arm=arm, seed=seed, best_epoch=best_epoch, **row)
    model.load_state_dict(torch.load(folder/'best.pt', map_location='cpu', weights_only=True))
    metrics = runner.evaluate(datasets['test'], runner.topk, runner.metrics)
    summary = dict(config=signature, epochs=len(rows), best_epoch=best_epoch,
                   valid_ndcg20=rows[best_epoch-1]['valid_ndcg20'],
                   test={k:float(v) for k,v in metrics.items()}, train_valid_s=sum(r['seconds'] for r in rows))
    write_atomic(result,summary)
    emit('test', arm=arm, seed=seed, best_epoch=best_epoch, metrics=summary['test'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--arms',nargs='+',choices=ARMS,default=list(BASELINES))
    p.add_argument('--dataset',choices=CATEGORIES,default='Software')
    p.add_argument('--data',type=Path,default=REPO/'datasets'/'processed_clean_v3_rearec')
    p.add_argument('--out',type=Path,default=BASE)
    p.add_argument('--device',choices=['cuda','mps','cpu'],required=True)
    p.add_argument('--seeds',nargs='+',type=int,default=[42])
    p.add_argument('--batch',type=int,default=1024)
    p.add_argument('--epochs',type=int,default=100)
    p.add_argument('--layers',type=int,default=2)
    p.add_argument('--loops',type=int,default=3)
    args=p.parse_args()
    if args.layers!=2 or args.loops!=3:
        p.error('This matched baseline setup uses L2R3.')
    if args.batch<1 or args.epochs<1:
        p.error('Choose a positive batch size and epoch count.')
    if args.device=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('No CUDA device available')
    if args.device=='mps' and not torch.backends.mps.is_available():
        raise RuntimeError('No MPS device available')
    torch.set_num_threads(4)
    cfg,_=config('sasrec',args.batch,args.seeds[0],args.device)
    cfg.dataset=args.dataset
    cfg.path=str(args.data)
    fingerprints={s:hashlib.sha256((args.data/args.dataset/f'{args.dataset}.{s}.remap.csv').read_bytes()).hexdigest()
                  for s in ['train','valid','test']}
    corpus=BaseReader(cfg)
    sizes=[len(corpus.data_dict[k][ITEM_ID]) for k in ['train','valid','test']]
    if args.dataset=='Software' and (sizes!=[11597,11645,1036] or corpus.n_items-1!=9706 or corpus.n_users-1!=13444):
        raise ValueError(f'Unexpected Software manifest {sizes}')
    emit('data',dataset=args.dataset,sizes=sizes,items=int(corpus.n_items)-1)
    for seed in args.seeds:
        for arm in args.arms:
            folder=args.out/args.dataset/f'seed{seed}'/arm
            folder.mkdir(exist_ok=True,parents=True)
            with (folder/'run.lock').open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                run_one(args,corpus,fingerprints,arm,seed,folder)
            gc.collect()
            if args.device=='mps': torch.mps.empty_cache()
    emit('complete')


if __name__=='__main__':
    main()
