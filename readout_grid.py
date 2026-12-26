"""One isolated training run per GPU. Coordinate on CPU and resume at epoch checkpoints."""
import argparse
import concurrent.futures
import os
import queue
import subprocess
import sys
import time
from readout_probe import directory, summarize

def job(seed, loops, gpu, smoke):
    path=directory(seed,loops)
    path.mkdir(exist_ok=True,parents=True)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu)
    def call(args):
        print(f'[GPU {gpu}]',*args,flush=True)
        with (path/'console.log').open('a') as f:
            ret=subprocess.run([sys.executable,'-u',*args],env=env,stdout=f,stderr=subprocess.STDOUT)
        if ret.returncode: raise RuntimeError(f'{args} failed on {gpu}: see {path}/console.log')
    if smoke:
        call(['readout_probe.py','--smoke','--seed',str(seed),'--loops',str(loops)])
        return
    if not (path/'epoch2.pt').exists():
        call(['train_amazon.py','--readout','--seed',str(seed),'--loops',str(loops),'--epochs','2'])
    call(['readout_probe.py','--seed',str(seed),'--loops',str(loops)])
    print(f'[GPU {gpu}] finished L{loops} seed {seed}',flush=True)

def main(mode):
    if mode=='summarize':
        summarize()
        return
    import torch
    physical=os.environ.get('CUDA_VISIBLE_DEVICES')
    gpus=[i.strip() for i in physical.split(',')] if physical else list(map(str,range(torch.cuda.device_count())))
    gpus=gpus[:min(2,torch.cuda.device_count())]
    if not gpus or len(set(gpus))!=len(gpus):
        raise RuntimeError('Set CUDA_VISIBLE_DEVICES to one or two distinct visible GPUs')
    tasks=[(42,3),(42,0)]
    if mode=='all':
        tasks.extend([(73,3),(73,0),(42,2),(42,1),(73,2),(73,1)])
    pending=queue.Queue()
    for t in tasks:pending.put(t)
    errors=[]
    def worker(gpu):
        while True:
            try:s,L=pending.get_nowait()
            except queue.Empty:return
            try:job(s,L,gpu,mode=='smoke')
            except Exception as exc:
                errors.append(str(exc))
                print(exc,file=sys.stderr,flush=True)
                return
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        work=[pool.submit(worker,g) for g in gpus]
        while work:
            done,waiting=concurrent.futures.wait(work,timeout=60,return_when=concurrent.futures.FIRST_COMPLETED)
            for f in done:f.result()
            work=list(waiting)
            if work:print(time.ctime(),'running, inspect runs/readout/L*_seed*/console.log',flush=True)
    if mode!='smoke':
        finished=summarize()
        missing=set(tasks)-finished
        if missing:errors.append(f'Missing {sorted(missing)}')
    if errors:raise RuntimeError('\n'.join(errors))
    print(mode,'complete',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['first','all','smoke','summarize'])
    main(p.parse_args().mode)
