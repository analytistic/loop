"""References for adaptive compute. The analytic reference has no fitted click head.
Coefficients are development choices, not universal estimates of a click probability."""
import numpy as np
from .data import AUX
from loop_policy import sigmoid_fit,apply

def anchor_parts(f,s,a,step=1,decay='R'):
    # Popularity is in units of the mean catalog count. The coefficient on the
    # fixed z0 is shared even when an entire source of information is removed.
    base=.6*f['zero'] + .2*(f['pop']+f['last']) + .35*f['neg'] + .4*s['regular'] + 1.4*s['regularctx']
    clock= -s['regularerrabs'] - 1.7*s['regularearly'] + .05*s['regularnll']
    affinities=[a[view+decay+str(step)] for view in ('ii','ic','ci','cc')]
    memory=.3*affinities[0]+.2*affinities[1]+.25*affinities[2]+.4*affinities[3]
    return base,clock,memory

def reference(f,s,a,step=1,decay='R',intercept=-.55):
    base,clock,memory=anchor_parts(f,s,a,step,decay)
    return base+clock+memory+intercept

def lean(f,s,a,step=1):
    # No training negative-count statistics. Round coefficients are explored
    # on the development data. No per-user click receives a depth label.
    k=sum(a[view+'R'+str(step)] for view in ('ii','ic','ci','cc'))/4
    clock=1.5*s['regular']-s['regularerrabs']-2*s['regularearly']
    return .55*f['zero']+.4*f['pop']+k+clock-.5

def prior_matrix(x,f,s,a,method='mix',step=1):
    base=[x['z'][:,0],f['neg'],f['pop'],f['late'],f['last'],f['logn'],f['catpop']]
    if method=='baseline':
        return np.column_stack(base+[x['h']])
    inner=[a[v+k+str(step)] for v in ['ii','ic','ci','cc'] for k in ['R','U']]
    contextual=[f[k] for k in ('nmatch','itemhits','adjR','adj','sim','simR','expR','catdiff')]
    temporal=list(s.values())
    if method=='short':
        return np.column_stack(base+inner+temporal)
    if method=='mix':
        return np.column_stack(base+inner+temporal+contextual+[x['h']])
    if method=='static':
        return np.column_stack(base+[s[k] for k in ('regular','loose','early','regularctx','regularerr','loosectx','regularend','looseend')]+[x['h']])
    raise ValueError(method)
