"""Predict the next changes of a frozen LoopCTR. No click or optimal-depth labels."""
import sys,time
import numpy as np
import torch
from torch import nn
from .data import get,split_masks,AUX

def net():
    return nn.Sequential(nn.Linear(449,192),nn.SiLU(),nn.Linear(192,96),nn.SiLU(),nn.Linear(96,3))

def tensors(h,z0):
    return torch.from_numpy(np.column_stack((h,z0)).astype('f'))

def train(seed=42,steps=85,variant='base'):
    torch.set_num_threads(3)
    torch.manual_seed(232)
    x=get(seed=seed)
    fit,dev=split_masks()
    u=x['u']; y=np.diff(x['z'],axis=1)
    inn=tensors(x['h'],x['z'][:,0])
    f=torch.from_numpy(fit)
    d=torch.from_numpy(dev)
    if variant=='large':
        s=np.load(AUX/('trainfore.npz' if seed==42 else f'trainfore{seed}.npz'))
        tr=torch.cat([inn[f],tensors(s['h'],s['z'][:,0])])
        ty=torch.from_numpy(np.concatenate((y[fit],np.diff(s['z'],axis=1))).astype('f'))
    else:
        tr=inn[f]
        ty=torch.from_numpy(y[fit].astype('f'))
    mu=tr.mean(0);sd=tr.std(0).clamp(min=.01)
    ts=ty.std(0).clamp(min=.01)
    tr=(tr-mu)/sd; ty=ty/ts
    val=(inn[d]-mu)/sd
    vy=torch.from_numpy(y[dev].astype('f'))
    model=net()
    opt=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=.02)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=steps,eta_min=.00006)
    best=-1.
    start=time.monotonic()
    for e in range(steps):
        for ids in torch.randperm(len(tr)).split(512):
            pred=model(tr[ids])
            y0=ty[ids]
            err=pred-y0
            loss=err.square().mean()+.2*(err*ts).sum(1).square().mean()/ts.square().sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sch.step()
        with torch.no_grad():
            p=model(val)*ts
            total=p.sum(1);real=vy.sum(1)
            r2=1-(total-real).square().sum()/(real-real.mean()).square().sum()
            hit=((real*total)>0).float().mean()
            var=1-(p-vy).square().sum(0)/(vy-vy.mean(0)).square().sum(0)
            if e in (0,1,4,9) or (e+1)%10==0 or e==steps-1:
                print(e+1,round(time.monotonic()-start,1),'r2',r2.item(),'same sign',hit.item(),'step r2',var.tolist(),flush=True)
            if r2>best:
                best=r2.item()
                torch.save(dict(seed=seed,mu=mu,sd=sd,ts=ts,model=model.state_dict(),epoch=e+1,r2=best),AUX/f'forecast{seed}_{variant}.pt')

def load(seed=42,variant='base'):
    b=torch.load(AUX/f'forecast{seed}_{variant}.pt',weights_only=True,map_location='cpu')
    m=net()
    m.load_state_dict(b['model'])
    m.eval()
    return m,b

@torch.no_grad()
def predict(x,seed=42,variant='base'):
    m,b=load(seed,variant)
    pred=[]
    for j in range(0,len(x['z']),4096):
        sl=slice(j,j+4096)
        inn=tensors(x['h'][sl],x['z'][sl,0])
        pred.append((m((inn-b['mu'])/b['sd'])*b['ts']).numpy())
    return np.vstack(pred).astype(float)

if __name__=='__main__':
    train(int(sys.argv[1]) if len(sys.argv)>1 else 42,int(sys.argv[2]) if len(sys.argv)>2 else 85,sys.argv[3] if len(sys.argv)>3 else 'base')
