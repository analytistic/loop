"""Time official LoopRec / SASRec code on Software, with a shared-depth SASRec control.

Run in LoopRec/.venv. This benchmark keeps the upstream source tree unchanged.
"""
import argparse
import gc
import json
import math
from pathlib import Path
import shlex
import sys
import time
from types import SimpleNamespace
import numpy as np
import torch

ROOT=Path(__file__).resolve().parent
REPO=ROOT/'LoopRec'
OUT=ROOT/'runs'/'looprec_mps'
sys.path.insert(0,str(REPO/'src'))
# Importing upstream main changes CUDA_VISIBLE_DEVICES even on import.
# Preserve the GPU mask supplied by the cluster scheduler.
def parse_global_args(parser):
    parser.add_argument('--train',type=int,default=1)
    parser.add_argument('--load',type=int,default=0)
    parser.add_argument('--regenerate',type=int,default=0)
    parser.add_argument('--random_seed',type=int,default=None)
    parser.add_argument('--data_profile',default='')
    parser.add_argument('--log_file',default='')
    return parser

from models.SASRec import SASRec
from models.LoopRec import LoopRec
from helpers.BaseReader import BaseReader
from helpers.BaseRunner import BaseRunner
from utils.constants import ITEM_ID, ITEM_SEQ, ITEM_SEQ_LEN, MAX_ITEM_SEQ_LEN

def config(arm,bs,seed,device):
    cls=LoopRec if arm in ('adaptive','memory') else SASRec
    p=parse_global_args(argparse.ArgumentParser(add_help=False))
    BaseReader.parse_data_args(p)
    BaseRunner.parse_runner_args(p)
    cls.parse_model_args(p)
    conf='looprec_sasrec' if cls is LoopRec else 'sasrec'
    opts=[]
    for line in (REPO/f'src/scripts/config/{conf}.conf').read_text().splitlines():
        if not line or line.startswith('#'):continue
        k,v=line.split('=',1)
        if k in ('MODEL_NAME','GPU','MODEL_PATH'):continue
        if k=='CLIP_GRAD':
            opts.append('--clip_grad')
        else:
            opts.extend(['--'+k.lower(), shlex.split(v)[0]])
    opts+=['--path',str(REPO/'datasets/processed_clean_v3_rearec'),'--dataset','Software',
           '--data_profile','amazon_abs_v3_rearec','--random_seed',str(seed),'--num_workers','0',
           '--batch_size',str(bs),'--eval_batch_size','1024','--log_file',str(OUT/'timer.log')]
    a=p.parse_args(opts)
    a.device=torch.device(device)
    a.is_main_process=True
    assert a.emb_size==256 and a.num_layers==2 and a.num_heads==2
    assert a.use_full_seq_loss and a.epoch==100 and a.main_metric=='NDCG@20'
    return a,cls


def build(arm,corpus,cfg,cls):
    torch.manual_seed(cfg.random_seed)
    np.random.seed(cfg.random_seed)
    m=cls(cfg,corpus)
    if arm=='fixed':
        # Table 5: no dedicated upstream entry. Use the exact same two SASRec
        # layers at each of three full-sequence passes, with one input embedding.
        before=sum(p.numel() for p in m.parameters())
        m.trm_encoder.layer=torch.nn.ModuleList(list(m.trm_encoder.layer)*3)
        m.model.n_layers=len(m.trm_encoder.layer)
        assert m.model.n_layers==6 and m.trm_encoder is m.model.transformer
        assert all(m.trm_encoder.layer[i] is m.trm_encoder.layer[i%2] for i in range(6))
        assert before==sum(p.numel() for p in m.parameters())
    if cls is LoopRec:
        assert m.num_recursion==3 and m.looprec_warmup_epochs==10
    if arm=='memory':
        from looprec_memory import install_memory
        install_memory(m)
    return m.to(cfg.device)


def sync():
    torch.mps.synchronize()


def timed(f,*args,**kw):
    sync()
    t=time.perf_counter()
    v=f(*args,**kw)
    sync()
    return time.perf_counter()-t,v


def smoke():
    c=SimpleNamespace(n_items=9707,n_users=13445)
    b=32
    x=torch.randint(c.n_items-1,(b,MAX_ITEM_SEQ_LEN))
    x[:,:23]=c.n_items-1
    batch={ITEM_SEQ:x,ITEM_ID:torch.randint(c.n_items-1,(b,)),ITEM_SEQ_LEN:(x!=c.n_items-1).sum(1)}
    for arm in ['sasrec','fixed','adaptive']:
        cfg,cls=config(arm,1024,42,'mps')
        model=build(arm,c,cfg,cls)
        out=model({k:v.to('mps') for k,v in batch.items()})
        loss=model.loss(out)
        loss.backward()
        sync()
        print('smoke',arm,'loss',loss.item(),'params',sum(p.numel() for p in model.parameters()),flush=True)
        assert torch.isfinite(loss)
        if arm=='adaptive':
            print(out['looprec_output'].depth_counts)


def bench(c,arm,n,cfg,cls,save):
    gc.collect()
    torch.mps.empty_cache()
    model=build(arm,c,cfg,cls)
    assert next(model.parameters()).device.type=='mps'
    datasets={}
    for split in ['train','valid','test']:
        datasets[split]=cls.Dataset(model,c,split)
        datasets[split].prepare()
    runner=BaseRunner(cfg)
    steps=math.ceil(len(datasets['train'])/cfg.batch_size)
    runner.total_steps=steps*cfg.epoch
    runner.warmup_steps=steps*cfg.warmup_epochs
    if arm=='adaptive':
        model.set_looprec_warmup_steps(steps)
    assert steps>0
    save(event='model',arm=arm,steps=steps,nparams=sum(p.numel() for p in model.parameters()),
         batch=cfg.batch_size,options=vars(cfg))
    # Match upstream's pre-training validation and test evaluation passes.
    for split in ['valid','test']:
        dur,_=timed(runner.evaluate,datasets[split],runner.topk,runner.metrics)
        save(event='initial_eval',arm=arm,split=split,seconds=dur)
    routes=[]
    if arm=='adaptive':
        def record(module,inputs,output):
            if module.training:
                routes.append(output.depth_counts.detach())
        model.looprec_wrapper.register_forward_hook(record)
    for epoch in range(1,n+1):
        routes.clear()
        sync()
        t=time.perf_counter()
        gc.collect()
        loss=runner.fit(datasets['train'],epoch=epoch)
        sync()
        elapsed=time.perf_counter()-t
        assert np.isfinite(loss)
        dur,result=timed(runner.evaluate,datasets['valid'],[runner.main_topk],runner.metrics)
        assert np.isfinite(float(result[runner.main_metric]))
        extra={}
        if arm=='adaptive':
            counts=torch.stack(routes).sum(0).cpu().numpy()
            extra=dict(depth_shares=(counts/counts.sum()).tolist(),
                       warmup=epoch<=cfg.looprec_warmup_epochs)
        save(event='epoch',arm=arm,epoch=epoch,train_s=elapsed,step_s=elapsed/steps,
             valid_s=dur,loss=float(loss),valid_ndcg20=float(result[runner.main_metric]),
             driver_after_gib=torch.mps.driver_allocated_memory()/2**30,**extra)
    dur,_=timed(runner.evaluate,datasets['test'],runner.topk,runner.metrics)
    save(event='test_timing',arm=arm,seconds=dur)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--arms',nargs='+',choices=['sasrec','fixed','adaptive'],default=['sasrec','fixed','adaptive'])
    p.add_argument('--batch',type=int,default=1024)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--epochs',type=int,default=3)
    p.add_argument('--adaptive-epochs',type=int,default=13)
    p.add_argument('--name',default='mps1024')
    a=p.parse_args()
    torch.set_num_threads(4)
    if not torch.backends.mps.is_available(): raise RuntimeError('Requires MPS')
    if a.smoke: return smoke()
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/(a.name+'.jsonl')).open('x') as f:
        def save(**d):
            s=json.dumps(d,default=str)
            print(s if d['event']!='model' else s.split('"options"')[0],flush=True)
            print(s,file=f,flush=True)
        cfg,_=config('sasrec',a.batch,a.seed,'mps')
        t=time.perf_counter()
        corpus=BaseReader(cfg)
        lengths=corpus.data_dict['train'][ITEM_SEQ_LEN]
        save(event='data',torch=torch.__version__,users=int(corpus.n_users)-1,items=int(corpus.n_items)-1,
             sizes={k:len(v[ITEM_ID]) for k,v in corpus.data_dict.items()},
             train_len_mean=float(lengths.float().mean()),width=int(corpus.data_dict['train'][ITEM_SEQ].shape[1]),
             read_s=time.perf_counter()-t)
        for arm in a.arms:
            cfg,cls=config(arm,a.batch,a.seed,'mps')
            bench(corpus,arm,a.adaptive_epochs if arm=='adaptive' else a.epochs,cfg,cls,save)
        save(event='complete',runtime_s=time.perf_counter()-t)

if __name__=='__main__':
    main()
