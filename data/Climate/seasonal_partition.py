"""First differences 1980-2014. Fit within folds; no interpolation of missing months."""
from after_enso import *
@cache
def seasonal():
    y=tree(1979,2014)
    h=local6()[-35:]
    en=oceans()[-35:,:,0]
    tab=pd.read_csv(base/'03_Monsoon/EASMI_LiJianping_monthly.csv',index_col='year').loc[1979:2014]
    mv,da=[np.diff(tab[[tag+'_'+m for m in ['Jun','Jul','Aug']]].values,axis=0) for tag in ['MVPI','DAI']]
    assert all(np.isfinite(v).all() and len(v)==35 for v in [y,h,en,mv,da])
    return y,h,en,mv,da
def month_test():
    y,h,en,mv,da=seasonal()
    raw=np.concatenate([h.transpose(0,1,3,2),np.broadcast_to(en[:,None,None,:],(35,6,1,4))],axis=2)
    x=np.concatenate([raw.reshape(35,6,16),np.broadcast_to(mv[:,None,:],(35,6,3))],axis=-1)
    x=(x-x.mean(0))/x.std(0)
    r=np.einsum('ij,ijk->jk',center(y),x)/len(y)
    sims=center(rotate(y,4999,9201))
    null=np.einsum('bij,ijk->bjk',sims,x)/len(y)
    p=np.empty_like(r)
    for j in range(5):
        sl=slice(j*4,(j+1)*4)
        peak=np.abs(null[:,:,sl]).max((1,2))
        p[:,sl]=(1+(peak[:,None,None]>=abs(r[:,sl])).sum(0))/5000
    print('monthly',r.round(2),'adjusted hits',np.where(p<.05))
    def pad(m):
        return np.column_stack([m[:,:16],np.full(6,np.nan),m[:,16:]]).reshape(6,5,4)
    return pad(r),pad(p)
def covar(x):
    return np.swapaxes(x,-2,-1)@x/x.shape[-2]
def parts(t,x):
    z=center(t);u=center(x)
    def fitted(a):return a@(np.linalg.pinv(a)@z)
    e,m,b=[covar(fitted(q)) for q in (u[...,:1],u[...,1:],u)]
    result=np.stack([b-m,b-e,e+m-b,b,covar(z)-b],axis=-3)
    np.testing.assert_allclose(result[...,:3,:,:].sum(-3),b,atol=1e-9)
    return result
def diag(x):return np.diagonal(x,axis1=-2,axis2=-1)
def off(x):return x[...,*np.triu_indices(6,1)]
def cvres(y,x,L=5):
    return ols(x,L=L)@y
def select(y,en,mv,L=5):
    # One common month pair for all six regions, chosen from training years only.
    e=np.empty_like(y);choice=[]
    for i in range(0,len(y),L):
        k=np.arange(len(y));train=(k<i-1)|(k>i+L)
        models=[np.column_stack([np.ones(len(y)),v,w]) for v in en.T for w in mv.T]
        def loss(X):
            z=center(y[train]);A=X[train]
            return np.mean((z-A@np.linalg.pinv(A)@z)**2)
        j=np.argmin([loss(X) for X in models]);f=models[j]
        choice.append((5+j//3,6+j%3))
        e[i:i+L]=y[i:i+L]-f[i:i+L]@np.linalg.pinv(f[train])@y[train]
    print('training windows',np.array(choice).T)
    return e
def summarize():
    y,h,en,mv,da=seasonal()
    e,m=en[:,1:2],mv[:,1:2];x=np.column_stack([e,m])
    a=parts(y,x)
    print('index r',metric(e[:,0],m[:,0]),'R2',diag(a),'mean components',off(a).mean(1))
    ix=s.block(len(y),241,3999,5)
    boot=parts(y[ix],x[ix])
    print('dominance CI',np.quantile(diag(boot[:,0]-boot[:,1]),[.025,.975],axis=0))
    ref=cvres(y,np.empty((35,0)))
    models=[e,m,x,np.column_stack([x,e*m]),np.column_stack([e,da[:,1]])]
    residual=[cvres(y,q) for q in models]+[select(y,en,mv)]
    local=np.stack([np.column_stack([cvres(y[:,g],h[:,g,k,0,None]) for g in range(6)]) for k in range(4)])
    add=np.column_stack([cvres(y[:,g],np.column_stack([x,h[:,g,2,0]])) for g in range(6)])
    dual=np.column_stack([cvres(y[:,g],np.column_stack([x,h[:,g,1:3,0]])) for g in range(6)])
    out=np.stack([*residual,add,dual,*local])
    skill=100*(1-(out*out).sum(1)/(ref*ref).sum(0))
    print('skill',skill.round(1),'sync',sync(y),sync(out),'G3-G5',coef(out))
    print('pairs',np.stack([pairs_r(y),pairs_r(out[0]),pairs_r(out[2]),pairs_r(out[5]),pairs_r(out[6]),*off(a[:3])],axis=1))
    for L in [3,5,7]:
        print('test length',L,'mean r', [sync(cvres(y,q,L)) for q in models[:3]],'G3-G5', [coef(cvres(y,q,L)) for q in models[:3]])
    fixed=tree(1979,2014,s.composite(1979,2014,True))
    print('fixed sample',sync(fixed),sync(cvres(fixed,x)),coef(fixed),coef(cvres(fixed,x)))
    return a,boot,skill,out


def validation():
    y,h,en,mv,da=seasonal()
    x=np.column_stack([en[:,1],mv[:,1]])
    models=[x,np.column_stack([x,x.prod(1)]),np.column_stack([en[:,1],da[:,1]])]
    # Compare lead pair and regional fits against a common-phase null, searching all 12 month pairs.
    sims=np.concatenate([y[None],rotate(y,3999,2391)])
    ref=ols(np.empty((35,0)))@sims
    scores=[];ds=[]
    for v in en.T:
        for w in mv.T:
            err=ols(np.column_stack([v,w]))@sims
            scores.append(1-(err**2).sum(1)/(ref**2).sum(1))
            ds.append(sync(sims)-sync(err))
    scores=np.array(scores);ds=np.array(ds)
    peak=scores[:,1:].max((0,2))
    print('skill P across 6 and 12', (1+(peak[:,None]>=scores[4,0]).sum(0))/4000,
          'overall skill P',(1+(scores[:,1:].mean(2).max(0)>=scores[4,0].mean()).sum())/4000,
          'synchrony shift P',(1+(ds[:,1:].max(0)>=ds[4,0]).sum())/4000)
    # Predictive comparison of alternative local windows. No choice informed by the test block.
    local=np.column_stack([h[:,g,1 if g==4 else 2,0] for g in range(6)])
    def loc(t,xx):
        return np.column_stack([ols(xx[:,g])@t[:,g] for g in range(6)])
    def stats(t):
        q=ols(np.empty((35,0)))@t
        e=[ols(x)@t,loc(t,local),loc(t,h[:,:,1:3,0]),loc(t,h[:,:,1:3,0].mean(2)),loc(t,np.concatenate([np.broadcast_to(x[:,None,:],(35,6,2)),local[:,:,None]],axis=2))]
        return np.array([100*(1-(v*v).sum(0)/(q*q).sum(0)) for v in e]),np.array([[sync(v),coef(v)] for v in e])
    z,c=stats(y);print('local skills',z,'sync & 35',c)
    print('fixed',stats(tree(1979,2014,s.composite(1979,2014,True)))[1])
    return z,c


