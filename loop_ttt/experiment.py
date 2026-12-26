"""Freeze on validation, predict from prefixes, then evaluate from a second process."""
import json,sys,hashlib,time
from pathlib import Path
import numpy as np
import torch
from loop_policy import sigmoid_fit,apply,peers,walk,select
from . import forecast,season,inner,mixture,fast,diffusion
from .data import OUT,AUX,RUN,get,split_masks,labels
from .refs import anchor_parts,prior_matrix,lean,reference
from .stop import rollout,full

torch.set_num_threads(2)
PRIMARY='em1'
CORRECTION=.55

def hash_file(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def permute(x):
    # Each requested history is replaced by a different user's sequence of
    # similar length. No original ordering or candidate score is used.
    u=x['u']
    people,first,back=np.unique(u,return_index=True,return_inverse=True)
    g=x['n'][first].clip(max=25)
    rng=np.random.default_rng(526)
    order=np.empty_like(first)
    for k in np.unique(g):
        members=np.flatnonzero(g==k)
        ids=rng.permutation(members)
        assert len(ids)>1
        order[ids]=first[np.roll(ids,1)]
    donor=order[back.ravel()]
    assert (u!=u[donor]).all()
    return donor

def views(x,split,seed):
    def stored(key,fn):
        p=AUX/(key+'.npz')
        if p.exists():return dict(np.load(p))
        t=time.time()
        data=fn()
        np.savez(p,**data)
        print('computed',key,round(time.time()-t,1),flush=True)
        return data
    f=stored(('vfeat' if split=='validation' else 'tfeat')+str(seed),lambda:fast.make(x,seed))
    s=stored('season_'+split,lambda:season.adapt(x))
    a=stored('inner_'+split,lambda:inner.adapt(x))
    r=stored('mix_'+split,lambda:mixture.adapt(x))
    g=stored('diff_'+split,lambda:diffusion.adapt(x))
    f['zero']=x['z'][:,0]
    return f,s,a,r,g

def extra_inputs(x,f,s,a,r,g,name):
    if name=='supervised':
        return np.column_stack([prior_matrix(x,f,s,a),*g.values()])
    if name=='staticfit':
        return prior_matrix(x,f,s,a,'static')
    raise ValueError(name)

def parts(f,s,a,r,g):
    base,clock,mem=anchor_parts(f,s,a)
    return base,clock,mem,r['gain1']

def fit(seed,variant):
    x=get(seed=seed)
    train,dev=split_masks()
    y=labels('validation')
    f,s,a,r,g=views(x,'validation',seed)
    base,clock,mem,gain=parts(f,s,a,r,g)
    print('calibrating reference controls',flush=True)
    par={'clock_mean':clock[train].mean(),'gain_mean':gain[train].mean()}
    for tag in ('staticfit','supervised'):
        X=extra_inputs(x,f,s,a,r,g,tag)
        w,b=sigmoid_fit(X[train],y[train],.001)
        par[tag+'_w']=w
        par[tag+'_b']=b
        del X
    paramfile=AUX/f'params{seed}.npz'
    np.savez(paramfile,**par)
    spec=dict(seed=seed,method=PRIMARY,fit_users=int(train.sum()//2),dev_users=int(dev.sum()//2),
              rule='raw logit immediately at first stop',forecast=variant,innovation=CORRECTION,
              controls=['frozen prior','same history zero EM updates','wrong history',
                        'weak signal','direct reference','matched random','paired stress','validation click heads'],
              params=hash_file(paramfile),forecaster=hash_file(AUX/f'forecast{seed}_{variant}.pt'),
              checkpoint=hash_file(RUN.parent/f'amazon_masked_seed{seed}'/'best.pt'),
              sources={p.name:hash_file(p) for p in sorted(Path(__file__).parent.glob('*.py'))})
    (OUT/f'frozen_{seed}_{variant}.json').write_text(json.dumps(spec,indent=2)+'\n')
    print('frozen',seed,variant,flush=True)

def get_references(x,seed,params):
    f,s,a,r,g=views(x,'test',seed)
    base,clock,mem,gain=parts(f,s,a,r,g)
    refs={'prior':base+params['clock_mean']+.65*params['gain_mean'],
          'clock':base+clock+.65*params['gain_mean'],
          'noclock':base+params['clock_mean']+.65*gain,
          'pure':.6*f['zero']+.4*(f['pop']+gain),
          'kernel1':reference(f,s,a,1,intercept=-.7),
          'kernel4':reference(f,s,a,4,intercept=-.7),
          'kernel16':reference(f,s,a,16,intercept=-.7),
          'diffusion':reference(f,s,a,1,intercept=-.7)+.4*(g['diffU']-.7),
          'lean':lean(f,s,a),
          'flat':f['zero']*.93}
    for k in (0,1,4,16): refs['em'+str(k)]=base+clock+.65*r['gain'+str(k)]
    references={k:v for k,v in refs.items()}
    # No query outcome enters any of the above calculations.
    for name in ('staticfit','supervised'):
        X=extra_inputs(x,f,s,a,r,g,name)
        references[name]=apply(X,(params[name+'_w'],params[name+'_b']))
        del X
    rolled=AUX/'wrong_history.npz'
    if not rolled.exists():
        donor=permute(x)
        swapped=mixture.adapt(x,perm=donor)
        s2=season.adapt(x,cohort=donor)
        _,clk,_=anchor_parts(f,s2,a)
        np.savez(rolled,gain=swapped['gain1'],clock=clk)
    bad=np.load(rolled)
    references['wrong']=base+bad['clock']+.65*bad['gain']
    mate=peers(dict(users=x['u']))
    assert (mate>=0).all() and (x['u'][mate]==x['u']).all()
    for name,ref in [('pair0',f['zero']),('pairT',refs[PRIMARY]),('pairS',references['supervised'])]:
        references[name]=ref-ref[mate]
    references['fakepair']=refs[PRIMARY]-refs[PRIMARY][np.random.default_rng(7).permutation(mate)]
    return references

def routes(x,refs,pred):
    z=x['z']
    def add(id_,depth,cost=None):
        cost=depth if cost is None else cost
        assert (depth>=0).all() and (depth<=cost).all() and (cost<=3).all()
        out[id_]=np.column_stack([depth,cost]).astype('i1')
    out={}
    for key,anchor in refs.items():
        assert np.isfinite(anchor).all()
        add(key,rollout(z,anchor,pred,'sign',CORRECTION))
        add(key+'_all',full(z,anchor),np.full(len(z),3))
        if key in [PRIMARY,'supervised','pairT','pair0','pairS','diffusion']:
            add(key+'_wait',*walk(z,anchor))
            add(key+'_back',*walk(z,anchor,True))
            add(key+'_coarse',rollout(z,anchor,pred,'sign',0))
            add(key+'_sq',rollout(z,anchor,pred,'sq',CORRECTION))
    for key in (PRIMARY,'supervised','pairT','diffusion'):
        exit_d=out[key][:,0]
        for t in range(3):
            z2=z.copy()
            z2[exit_d<=t,t+1:]=1e3
            assert np.array_equal(exit_d,rollout(z2,refs[key],pred,'sign',CORRECTION))
    return out

def predict(seed,variant):
    spec=json.loads((OUT/f'frozen_{seed}_{variant}.json').read_text())
    assert spec['params']==hash_file(AUX/f'params{seed}.npz')
    assert spec['forecaster']==hash_file(AUX/f'forecast{seed}_{variant}.pt')
    assert spec['checkpoint']==hash_file(RUN.parent/f'amazon_masked_seed{seed}'/'best.pt')
    for name,checksum in spec['sources'].items():
        assert checksum==hash_file(Path(__file__).with_name(name)),name
    x=get('test',seed)
    par=dict(np.load(AUX/f'params{seed}.npz'))
    refs=get_references(x,seed,par)
    pred=forecast.predict(x,seed,variant)
    out=routes(x,refs,pred)
    if variant=='large':
        out['base_forecast']=np.repeat(rollout(x['z'],refs[PRIMARY],forecast.predict(x,seed,'base'),'sign',CORRECTION)[:,None],2,axis=1).astype('i1')
    np.savez(AUX/f'anchors{seed}.npz',**refs)
    np.savez(AUX/f'decisions{seed}_{variant}.npz',**out)
    np.save(AUX/f'forecast{seed}_{variant}.npy',pred)
    print('saved',len(out),'policies and',len(refs),'references; exit prefix tests passed',flush=True)

if __name__=='__main__':
    cmd=sys.argv[1]
    assert cmd in ['fit','predict']
    (fit if cmd=='fit' else predict)(int(sys.argv[2]),sys.argv[3])
