"""Does the frozen forward update locally equal a scalar-gradient step? CPU autograd."""
import numpy as np
import torch
import json
from .data import AUX,OUT,RUN,split_masks,get
from amazon_mps import amazon_config, DatasetFeatureConfig, VOCAB, build_model
from amazon_data import Amazon
from online_policy import inputs

def dot(x,y):
    return (x*y).flatten(1).sum(1)

def evaluate():
    torch.set_num_threads(2)
    torch.manual_seed(513)
    x=get()
    _,dev=split_masks()
    take=np.random.default_rng(513).choice(np.flatnonzero(dev),4096,replace=False)
    take=take[np.argsort(x['n'][take])]
    ds=Amazon('train')
    m=build_model('loopctr',DatasetFeatureConfig.from_dataset('amazon',VOCAB),amazon_config().model)
    m.load_state_dict(torch.load(RUN/'best.pt',map_location='cpu',weights_only=True)['model'])
    m.eval().requires_grad_(False)
    record={}
    def collect(tag,r):
        record.setdefault(tag,[]).append(r.detach().numpy())
    for b in range(0,len(take),128):
        ix=take[b:b+128]
        batch=ds.batch(x['idx'][ix],device='cpu')
        del batch['labels']
        with torch.no_grad():
            seq,glob,mask,z0,_=inputs(m,batch)
            H=torch.cat([seq,glob],dim=1)
            L=H.shape[1]
            struct=torch.zeros(L,L,dtype=torch.bool)
            struct[:-3,-3:]=True
            gmask=torch.zeros_like(mask)
            gmask[:,-3:]=True
            smask=mask&~gmask
            S=smask[:,:,None,None]
            G=gmask[:,:,None,None]
            valid=S|G
        for t in range(3):
            h=H.detach().requires_grad_(True)
            nxt=m.loop_block(h,key_padding_mask=~mask,attn_mask=struct)
            step=(nxt-h)*valid
            def vjp(v):
                return torch.autograd.grad(step,h,v,retain_graph=True)[0]*valid
            s=torch.randn_like(h)*S
            g=torch.randn_like(h)*G
            other=torch.randn_like(h)*G
            sg=vjp(s)
            gg=vjp(g)
            og=vjp(other)
            # Projection of the Jacobian on off-diagonal and global-global blocks.
            collect(f'{t}_seq_to_glob',dot(gg*S,gg*S))
            collect(f'{t}_glob_to_seq',dot(sg*G,sg*G))
            collect(f'{t}_total_glob',dot(gg,gg))
            collect(f'{t}_total_seq',dot(sg,sg))
            a=dot(gg,other);b2=dot(og,g)
            collect(f'{t}_g_pair',(a-b2)**2)
            collect(f'{t}_g_norm',a.square()+b2.square())
            r=torch.randn_like(h)*S
            b1=dot(sg+gg,r+other)
            a=dot(vjp(r)+og,s+g)
            collect(f'{t}_all_pair',(a-b1)**2)
            collect(f'{t}_all_norm',a.square()+b1.square())
            z=m._exit_and_predict(h,mask,~mask,3)
            grad=torch.autograd.grad(z.sum(),h)[0]
            collect(f'{t}_z',z)
            collect(f'{t}_linear',dot(grad,step))
            collect(f'{t}_linear_global',dot(grad,step*G))
            collect(f'{t}_linear_seq',dot(grad,step*S))
            collect(f'{t}_dircos',dot(grad,step)/(dot(grad,grad)*dot(step,step)).sqrt().clip(min=1.e-10))
            with torch.no_grad():
                score=m._exit_and_predict(nxt,mask,~mask,3)
                collect(f'{t}_change',score-z)
                # Actual swap of only the global or only the sequence part.
                s_only=m._exit_and_predict(h+step*S,mask,~mask,3)
                g_only=m._exit_and_predict(h+step*G,mask,~mask,3)
                collect(f'{t}_seq_change',s_only-z)
                collect(f'{t}_glob_change',g_only-z)
            H=nxt.detach()
    rec={k:np.concatenate(v).astype(float) for k,v in record.items()}
    np.savez(AUX/'field.npz',take=take,**rec)
    summary=[]
    for t in range(3):
        def r(k):return rec[f'{t}_{k}']
        info={'from':t,'rows':len(take),
              'global_reads_seq_fraction':r('seq_to_glob').sum()/r('total_glob').sum(),
              'seq_reads_global_fraction':r('glob_to_seq').sum()/r('total_seq').sum(),
              'seq_reads_global_max_squared':r('glob_to_seq').max(),
              'global_reads_seq_nonzero':np.mean(r('seq_to_glob')>1.e-12),
              'global_skew_fraction':r('g_pair').sum()/(2*r('g_norm').sum()),
              'full_skew_fraction':r('all_pair').sum()/(2*r('all_norm').sum()),
              'median_abs_cos_derivative':np.median(abs(r('dircos'))),
              'mae_mps':np.abs(r('z')-x['z'][take,t]).mean()}
        for k in ['linear','linear_global','linear_seq','seq_change','glob_change']:
            info[k+'_corr']=np.corrcoef(r(k),r('change'))[0,1]
            info[k+'_same_sign']=np.mean(r(k)*r('change')>0)
            info[k+'_mean_absolute']=np.abs(r(k)).mean()
        info['actual_mean_absolute']=np.abs(r('change')).mean()
        summary.append(info)
    (OUT/'field.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=1))
if __name__=='__main__':
    evaluate()
