"""Single GPU, multi-dataset role intervention study."""
import argparse
import fcntl
import gc
import os
from pathlib import Path

import numpy as np
import torch

import train_amazon as tr
from amazon_data import ROOT
from loop_ttt.role_data import DATASETS, dataset, feature_names
from loop_ttt.role_paths import ARMS, sample_pairs
from loop_ttt.role_eval import compare_seed
from loop_ttt.role_train import job
from loop_ttt.role_report import summarize

SEEDS = (42,73,137)


def study(root,name,args,arms):
    inputs = dataset(name)
    fc,data,test,fit,val,meta = inputs
    print('Dataset',name,'fit',len(fit),'valid',len(val),'test',len(test.y),
          'fields',feature_names(fc),flush=True)
    if args.prepare_only:
        return
    pairs = sample_pairs(test,fc,32 if args.smoke else 50000)
    if args.smoke:
        inputs = (fc,data,test,fit[:8],val[:0],meta)
        ids = np.sort(pairs.ravel())
        pairs = pairs[:0]
        assert len(ids)>=4
    else:
        ids = np.arange(len(test.y))
    for seed in args.seeds:
        base = root/name/f'seed{seed}'
        base.mkdir(parents=True,exist_ok=True)
        with (base/'worker.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            for arm in arms:
                tr.log(base,'running',seed=seed,dataset=name,arm=arm)
                try:
                    job(base,name,seed,arm,inputs,ids,pairs,args.smoke,args.eval_batch,not args.no_reuse)
                except Exception as exc:
                    tr.log(base,'failed',arm=arm,reason=repr(exc))
                    raise
                gc.collect()
                tr.release_cache()
                summarize(root)
            compare_seed(base,test,ids)
            tr.log(base,'requested_arms_complete',arms=arms)
            summarize(root)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--datasets',choices=DATASETS,nargs='+',default=DATASETS)
    p.add_argument('--seeds',nargs='+',type=int)
    p.add_argument('--arms',nargs='+',choices=ARMS)
    p.add_argument('--eval-batch',type=int,default=256)
    p.add_argument('--no-reuse',action='store_true')
    p.add_argument('--tag',default='main')
    g = p.add_mutually_exclusive_group()
    g.add_argument('--smoke',action='store_true')
    g.add_argument('--prepare-only',action='store_true')
    g.add_argument('--report-only',action='store_true')
    args = p.parse_args()
    if not args.tag.isalnum() or args.eval_batch<1:
        p.error('Invalid tag or eval batch')
    if args.seeds is None:
        args.seeds = [42] if args.smoke else SEEDS
    if args.arms:
        stages = [args.arms]
    elif args.smoke or args.prepare_only:
        stages = [['33','U3']]
    else:
        # Give every dataset and seed the two main contrasts before finishing the grid.
        stages = [('33','U3','22','U2','21'),('11','31','13','12','32','23')]
        assert set(stages[0]+stages[1])==set(ARMS)
    root = Path(os.environ.get('ROLE_RUNS',ROOT/'runs/role_study'))/args.tag
    root = root/('smoke' if args.smoke else 'full')
    root.mkdir(parents=True,exist_ok=True)
    if args.report_only:
        summarize(root)
        return
    if not torch.cuda.is_available() and not args.prepare_only:
        if not args.smoke:
            raise SystemExit('The full study needs a visible CUDA GPU. CPU checks use --smoke.')
        tr.DEVICE = 'cpu'
    print('Device',tr.DEVICE,torch.__version__,'output',root,flush=True)
    for arms in stages:
        for name in args.datasets:
            study(root,name,args,arms)
            gc.collect()
            tr.release_cache()
    print('Requested jobs complete',root,flush=True)


if __name__=='__main__':
    main()
