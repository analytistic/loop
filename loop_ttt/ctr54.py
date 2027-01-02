"""One queue for six architectures × three seeds × three original RecZoo splits."""
import argparse
from collections import deque
from contextlib import ExitStack
import csv
import fcntl
import gc
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

from loop_ttt import ctr18 as study, ctr_extra as extra
from loop_ttt.ctr12_report import save_table
from loop_ttt.ctr18_parallel import slots
from loop_ttt.ctr18_report import ARMS, PAIRS, report

c = study.c
DATASETS = ('amazon', *extra.NAMES)
EPOCHS = dict(amazon=2, taobaoads=1, kuaivideo=1)
PRIORITY = ('uu_multi','loop_multi','dual_multi','stack_multi','su_multi','read_multi')


def tasks(seeds):
    # Alternate datasets in the first wave. Assign any free GPU the next pending job.
    return [(name, seed, arm) for arm in PRIORITY for seed in seeds for name in DATASETS]


def inputs(name, smoke, cache):
    if name == 'amazon':
        train, test = c.prepare(cache)
        for split, data in [('train',train), ('test',test)]:
            extra.verify_keys(name, split, data)
        ids = c.ids_for_test(test, smoke)
        return c.panel(test, ids), None
    fc, _, _, _, panel = extra.get_data(name, smoke, verify=True)
    return panel, fc


def validate(root, name, seeds, fc, smoke):
    completed = set()
    for seed in seeds:
        for arm in ARMS:
            folder = root/f'seed{seed}'/arm
            if not (folder/'result.json').is_file():
                continue
            required = ['history.json','test1.npy']
            if name == 'amazon':
                _, r = study.settings(arm,seed,smoke,43 if smoke else 2608764)
                required += ['test2.npy','epoch1.pt','epoch2.pt','trained.json']
            else:
                _, r = extra.settings(name,seed,arm,smoke,fc)
                required.append('influence1.npy')
                if not smoke:
                    required += ['epoch1.pt','trained.json']
            if not all((folder/f).is_file() for f in required):
                raise ValueError(f'Missing outputs in {folder}')
            if c.read(folder/'config.json') != r or (
                    'trained.json' in required and c.read(folder/'trained.json') != r):
                raise ValueError(f'Incompatible dataset or protocol in {folder}')
            completed.add((name,seed,arm))
    return completed


def summarize(out, roots, seeds, panels, changed, refresh=False):
    for name in changed:
        report(roots[name],seeds,panels[name],refresh=refresh,dataset=name,epochs=EPOCHS[name])
    done, todo = [], []
    for name, root in roots.items():
        status = c.read(root/'progress.json')
        done.extend(f'{name}/{label}' for label in status['complete'])
        todo.extend(f'{name}/{label}' for label in status['remaining'])
    counts = {}
    for table in ('metrics','contrasts','means'):
        rows = []
        for name, root in roots.items():
            path = root/(table+'.csv')
            if path.is_file():
                with path.open(newline='') as f:
                    rows.extend(dict(dataset=name,**row) for row in csv.DictReader(f))
        save_table(out/(table+'.csv'), rows)
        counts[table] = len(rows)
    status = dict(complete=done,remaining=todo,**counts)
    c.dump(out/'progress.json', status)
    lines = [f'# CTR54 · {len(done)}/{len(done)+len(todo)}', '']
    for root in roots.values():
        lines.append((root/'summary.md').read_text().replace('# ', '## '))
    (out/'summary.tmp').write_text('\n'.join(lines))
    (out/'summary.tmp').replace(out/'summary.md')
    print('CTR54_PROGRESS',len(done),'/',len(done)+len(todo),flush=True)
    if not todo:
        n = len(seeds)*sum(EPOCHS.values())*4
        if counts['metrics'] != len(ARMS)*n or counts['contrasts'] != len(PAIRS)*n:
            raise RuntimeError('Invalid aggregate row count')
    return status


def launch(args, roots, task, device, locks):
    name, seed, arm = task
    folder = roots[name]/f'seed{seed}'/arm
    folder.mkdir(parents=True,exist_ok=True)
    if name == 'amazon':
        cmd = [sys.executable,'-u','-m','loop_ttt.ctr18',args.mode,
               '--cache',str(args.cache),'--out',str(args.amazon),'--child',str(seed),arm]
        if args.controls:
            cmd.extend(['--controls',str(args.controls)])
    else:
        cmd = [sys.executable,'-u','-m','loop_ttt.ctr54',args.mode,
               '--out',str(args.out),'--child',name,str(seed),arm]
    env = dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
    if device is not None:
        env['CUDA_VISIBLE_DEVICES'] = device
    with (folder/'worker.log').open('ab') as log:
        proc = subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,
                                pass_fds=tuple(f.fileno() for f in locks))
    print('CTR54_START',*task,'device',device,'pid',proc.pid,flush=True)
    return proc


def dispatch(args, out, roots, pending, devices, locks, seeds, panels):
    free = deque(range(len(devices)))
    active, failed = {}, []
    while active or pending:
        while free and pending:
            slot, task = free.popleft(), pending.popleft()
            active[slot] = task,launch(args,roots,task,devices[slot],locks)
        finished = [slot for slot,(_,p) in active.items() if p.poll() is not None]
        if not finished:
            time.sleep(1)
            continue
        changed = set()
        for slot in finished:
            (name,seed,arm), p = active.pop(slot)
            folder = roots[name]/f'seed{seed}'/arm
            if p.returncode or not (folder/'result.json').is_file():
                failed.append((name,seed,arm))
                print('CTR54_FAILED',name,seed,arm,folder/'worker.log',flush=True)
            else:
                r = c.read(folder/'result.json')
                print('CTR54_DONE',name,seed,arm,'device',devices[slot],'reused',r['reused'],
                      'exit3',r['epochs'][-1]['scores']['exit3'],flush=True)
                changed.add(name)
            free.append(slot)
        if changed:
            summarize(out,roots,seeds,panels,changed)
    if failed:
        raise RuntimeError(f'Failed {failed}. Resume with the same command.')


def lock_folder(ctx, path, wait=False):
    path.mkdir(parents=True,exist_ok=True)
    f = ctx.enter_context((path/'.ctr12.lock').open('a'))
    try:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        if not wait:
            raise SystemExit(f'Another CTR54 coordinator is active in {path}')
        print('Waiting for existing CTR18 run in',path,flush=True)
        fcntl.flock(f,fcntl.LOCK_EX)
    return f


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['smoke','run','prepare','report'])
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--amazon',type=Path)
    p.add_argument('--cache',type=Path)
    p.add_argument('--controls',type=Path)
    p.add_argument('--workers',type=int,default=8)
    p.add_argument('--child',nargs=3,help=argparse.SUPPRESS)
    args = p.parse_args()
    torch.set_num_threads(2)
    smoke = args.mode == 'smoke'
    sub = 'smoke' if smoke else 'full'
    out = args.out/sub
    if smoke and c.tr.DEVICE != 'cuda':
        c.tr.DEVICE = 'cpu'
    if args.child:
        name, seed, arm = args.child
        if name not in extra.NAMES or int(seed) not in study.SEEDS or arm not in ARMS:
            p.error('Invalid worker assignment')
        if not smoke and (c.tr.DEVICE != 'cuda' or torch.cuda.device_count()!=1):
            p.error('One CUDA device per worker required')
        root = out/name
        with c.exclusive(root/f'seed{seed}'/arm):
            extra.job(root,name,int(seed),arm,smoke)
        return
    if not args.amazon or not args.cache:
        p.error('Supply the Amazon experiment and data directories')
    devices = [None]
    if args.mode == 'run' or (smoke and c.tr.DEVICE == 'cuda'):
        devices = slots(torch.cuda.device_count(),args.workers,os.getenv('CUDA_VISIBLE_DEVICES'))
    roots = dict(amazon=args.amazon/sub,**{name:out/name for name in extra.NAMES})
    if len({path.resolve() for path in [out,*roots.values()]}) != 4:
        p.error('Use separate CTR18_OUT and CTR54_OUT locations')
    seeds = study.SEEDS[:1] if smoke else study.SEEDS
    with ExitStack() as ctx:
        locks = [lock_folder(ctx,out)]
        panels, completed = {}, set()
        for name in DATASETS:
            panel,fc = inputs(name,smoke,args.cache)
            panels[name] = panel
            print('CTR54_DATA',name,panel.info,flush=True)
            if name != 'amazon' and args.mode != 'prepare':
                completed.update(validate(roots[name],name,seeds,fc,smoke))
            del fc
            gc.collect()
        if args.mode == 'prepare':
            return
        # Wait for a legacy CUDA run rather than starting workers on its allocated cards.
        locks.append(lock_folder(ctx,args.amazon/'full',wait=True))
        if smoke:
            locks.append(lock_folder(ctx,roots['amazon'],wait=True))
        completed.update(validate(roots['amazon'],'amazon',seeds,None,smoke))
        summarize(out,roots,seeds,panels,DATASETS,refresh=args.mode=='report')
        if args.mode == 'report':
            return
        pending = deque(task for task in tasks(seeds) if task not in completed)
        dispatch(args,out,roots,pending,devices,locks,seeds,panels)
        if c.read(out/'progress.json')['remaining']:
            raise RuntimeError('Incomplete experiment matrix')
        print('CTR54_SMOKE_OK' if smoke else 'CTR54_COMPLETE',flush=True)


if __name__ == '__main__':
    main()
