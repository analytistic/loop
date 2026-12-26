from .devcore import x,train,dev,z,y,s,f,h,a,np,pred,calibrated,card
from .refs import anchor_parts,reference,lean,prior_matrix
from .stop import show
from loop_policy import fast_auc,select
f['zero']=z[:,0]
for k in [1,4,16]:
    card(lean(f,s,a,k),'lean '+str(k))
    card(reference(f,s,a,k),'manual '+str(k))
    card(reference(f,s,a,k,'U'),'uniform '+str(k))
    card(calibrated(prior_matrix(x,f,s,a,'short',k)),'short fit '+str(k))
    card(calibrated(prior_matrix(x,f,s,a,'mix',k)),'mix fit '+str(k))
for k in ['baseline','static']:
    card(calibrated(prior_matrix(x,f,s,a,k)),k)
b,c,m=anchor_parts(f,s,a)
for v in (b,c,m,b+c+m):
    print('parts quantile and mean',np.round(np.quantile(v[train],[.05,.3,.5,.7,.95]),3),round(v[train].mean(),3))
for v,name in [(reference(f,s,a),'man'),(lean(f,s,a),'lean'),(calibrated(prior_matrix(x,f,s,a)),'fit')]:
    for intercept in [-.2,0,.2]:
        for k in [.8,1,1.2]:
            card(v*k+intercept,name+f' {k} {intercept}')
