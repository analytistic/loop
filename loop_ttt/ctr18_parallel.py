"""Dispatch independent CTR18 jobs onto a subset of the scheduler's visible devices."""
from collections import deque
import fcntl
import os
import subprocess
import sys
import time

import torch

from loop_ttt import ctr18 as study
from loop_ttt.ctr18_report import ARMS, report

c = study.c


def slots(count, requested, mask):
    """Map local device indices to the original physical indices or GPU UUIDs."""
    if requested < 1 or requested > count:
        raise ValueError(f'Requested {requested} GPUs but {count} are visible')
    visible = [str(i) for i in range(count)] if mask is None else [
        s.strip() for s in mask.split(',')]
    chosen = visible[:requested]
    if len(set(chosen)) != requested or any(s in ('', '-1') for s in chosen):
        raise ValueError('Inconsistent CUDA_VISIBLE_DEVICES')
    return chosen


def schedule(root, seeds):
    # Early results for all seeds of the main comparison. Start the costlier
    # dual branches early, so they do not extend the final wave unnecessarily.
    priority = ('uu_multi', 'loop_multi', 'dual_multi', 'stack_multi', 'read_multi', 'su_multi')
    assert set(priority) == set(ARMS)
    return [(seed, arm) for arm in priority for seed in seeds
            if not (root/f'seed{seed}'/arm/'result.json').exists()]


def launch(root, args, task, gpu, lock):
    seed, arm = task
    folder = root/f'seed{seed}'/arm
    folder.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, '-u', '-m', 'loop_ttt.ctr18', args.mode,
           '--cache', str(args.cache), '--out', str(args.out), '--child', str(seed), arm]
    if args.controls:
        cmd.extend(['--controls', str(args.controls)])
    env = dict(os.environ, OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1')
    if gpu is not None:
        env['CUDA_VISIBLE_DEVICES'] = gpu
    with (folder/'worker.log').open('ab') as log:
        # Children inherit the root lock even if the parent is lost.
        child = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT,
                                 pass_fds=(lock.fileno(),))
    print('CTR18_START', seed, arm, 'device', gpu, 'pid', child.pid, flush=True)
    return child


def run(root, args, seeds, panel, devices):
    root.mkdir(parents=True, exist_ok=True)
    with (root/'.ctr12.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f'Another process is writing {root}. Do not launch duplicate jobs.')
        for seed in seeds:
            for arm in ARMS:
                folder = root/f'seed{seed}'/arm
                if not (folder/'result.json').exists():
                    continue
                _, r = study.settings(arm, seed, args.mode=='smoke', 43 if args.mode=='smoke' else 2608764)
                for name in ('config.json', 'trained.json'):
                    if c.read(folder/name) != r:
                        raise ValueError(f'Incompatible settings at {folder}')
                if not all((folder/f).is_file() for f in
                           ('epoch1.pt','epoch2.pt','history.json','test1.npy','test2.npy')):
                    raise RuntimeError(f'Missing completed outputs at {folder}')
        queue = deque(schedule(root, seeds))
        # Numeric worker keys are distinct even when CPU smoke uses two None entries.
        free = deque(range(len(devices)))
        active, failed = {}, []
        status = report(root, seeds, panel)
        while active or queue:
            while free and queue:
                slot = free.popleft()
                task = queue.popleft()
                active[slot] = task, launch(root, args, task, devices[slot], lock)
            done = [slot for slot, (_, proc) in active.items() if proc.poll() is not None]
            if not done:
                time.sleep(1)
                continue
            for slot in done:
                (seed, arm), proc = active.pop(slot)
                folder = root/f'seed{seed}'/arm
                if proc.returncode or not (folder/'result.json').is_file():
                    print('CTR18_FAILED', seed, arm, folder/'worker.log', flush=True)
                    failed.append((seed, arm))
                else:
                    r = c.read(folder/'result.json')
                    print('CTR18_DONE', seed, arm, 'GPU', devices[slot], 'reused', r['reused'],
                          'exit3', r['epochs'][1]['scores']['exit3'], flush=True)
                free.append(slot)
            # Only the coordinator may write aggregate reports.
            status = report(root, seeds, panel)
        if failed or status['remaining'] or status['metrics'] != len(seeds)*len(ARMS)*8:
            raise RuntimeError(f'Failed {failed}, unfinished {status["remaining"]}. Rerun to resume.')
        print('CTR18_SMOKE_OK' if args.mode=='smoke' else 'CTR18_COMPLETE', flush=True)
