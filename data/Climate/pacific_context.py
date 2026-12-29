"""May-August Pacific context of annual changes. Epoch boundary omitted from comparisons."""
from drivers import *
from scipy.stats import false_discovery_control
from scipy.signal import detrend
years=np.arange(1871,2015)
enso,japan,_=seas()
tree6=tree(1870,2014)
pdat=pd.read_csv(inputs.data/'large scale/01_Ocean/PDO_ERSSTv5_monthly.csv').pivot(index='year',columns='month',values='pdo')
assert pdat.loc[1855:2014].notna().all().all() and pdat.shape[1]==12
dp=np.diff(pdat.loc[1870:2014,5:8].values@np.array([31,30,31,31])/123)
def slow(L=10):
    return pdat.mean(1).rolling(L).mean().shift().loc[years].values
def jpbg(L=10):
    # Detrended prior May-August SST, index relative to 1870.
    v=detrend(np.r_[0,np.cumsum(japan)])
    return pd.Series(v).rolling(L).mean().values[:-1]
def rc(u,v):
    return (center(u[...,None])*center(v)).mean(-2)
def masks(split=1970):
    return years<split,years>split
def period(f,a,b):
    return rc(enso[a-1871:b-1870],tree(a-1,b,f))
def fieldscan(L=31,B=1999):
    # Stationary multivariate phase null preserves regional and ocean cross-spectra.
    z=np.column_stack([enso,tree6])
    def rolls(u):
        def avg(v):
            w=np.pad(v.cumsum(1),((0,0),(1,0),(0,0)))
            return (w[:,L:]-w[:,:-L])/L
        m=avg(u);sd=np.sqrt(avg(u**2)-m**2)
        return (avg(u[:,:,:1]*u[:,:,1:])-m[:,:,:1]*m[:,:,1:])/(sd[:,:,:1]*sd[:,:,1:])
    actual=rolls(z[None])[0]
    null=np.ptp(rolls(phases(z,B)),axis=1).max(1)
    return years[L//2:-L//2+1],actual,(1+(null[:,None]>=np.ptp(actual,axis=0)).sum(0))/(B+1)
def partial(x,y,w):
    d=np.column_stack([np.ones(len(w)),w])
    v=np.column_stack([x,y]);v-=d@np.linalg.lstsq(d,v,rcond=None)[0]
    return rc(v[:,0],v[:,1:])
def moderation(split=1970,L=10,extra=False,lagged=False,f=nets[0],a=1871,b=2014,block=5):
    # Joint moving-block pairs bootstrap. All slopes per full-sample SD.
    m=(years!=split)&(years>=a)&(years<=b)
    y=center(tree(a-1,b,f)[years[(years>=a)&(years<=b)]!=split])
    e,p,j,d=center(np.column_stack([enso,slow(L),jpbg(L) if lagged else japan,dp])[m]).T
    epoch=(years[m]>split)*1.
    X=np.column_stack([np.ones(len(e)),epoch,e,p,j,e*epoch,e*p,e*j])
    if extra:X=np.column_stack([X,d])
    def coef(x,z):return (np.linalg.pinv(x)@z)[...,5:8,:]
    beta=coef(X,y)
    idx=s.block(len(e),850,3999,block)
    bs=coef(X[idx],y[idx])
    se=bs.std(0)
    maxT=(abs(bs-beta)/se).max((1,2))
    adj=(1+(maxT[:,None,None]>=abs(beta)/se).sum(0))/4000
    return beta,np.quantile(maxT,.95)*se,adj
def mod_skill():
    # Blocked validation with one-year buffer; predictors use observed contemporaneous SST.
    keep=years!=1970
    y=tree6[keep];e=enso[keep];p=slow()[keep];j=japan[keep];post=(years[keep]>1970)*1.
    base=np.column_stack([np.ones(len(y)),post,e,e*post])
    full=np.column_stack([base,p,j,e*p,e*j])
    def sse(x):
        err=np.zeros_like(y)
        for a in range(1871,2015,5):
            yr=years[keep]
            train=(yr<a-1)|(yr>a+5);test=(yr>=a)&(yr<a+5)
            err[test]=y[test]-x[test]@np.linalg.lstsq(x[train],y[train],rcond=None)[0]
        return (err*err).sum(0)
    return 100*np.array([1-sse(full[:,ix])/sse(base) for ix in [[0,1,2,3,4,6],[0,1,2,3,5,7],list(range(8))]])

def epoch_interactions(L=10,split=1970,f=nets[0],a=1871,b=2014,block=5,extra=False,B=2999):
    keep=(years>=a)&(years<=b)
    t=center(tree(a-1,b,f))
    e,p,j,d=center(np.column_stack([enso,slow(L),japan,dp])[keep]).T
    X=np.column_stack([np.ones(len(e)),e,p,j,e*p,e*j])
    if extra:X=np.column_stack([X,d])
    def fit(m):
        u,v=X[m],t[m]
        idx=s.block(len(v),len(v)+712,B,block)
        def slopes(w,z):return (np.linalg.pinv(w)@z)[...,4:6,:]
        return np.concatenate([slopes(u,v)[None],slopes(u[idx],v[idx])])
    r1,r2=[fit(k[keep]) for k in masks(split)]
    return np.stack([r1,r2,r2-r1],axis=1)
def envelope(a):
    se=a[1:].std(0)
    peak=(np.abs(a[1:]-a[0])/se).reshape(len(a)-1,-1).max(1)
    adj=(1+(peak.reshape((-1,)+(1,)*se.ndim)>=abs(a[0])/se).sum(0))/len(a)
    return a[0],np.quantile(peak,.95)*se,adj
def modern():
    t,h,p=climate()
    return [z[20:] for z in (t,h,p)]
def modern_fields():
    q=inputs.flow('mean_flow')
    reg=(89,31,145,58)
    e,j,d=enso[-44:],japan[-44:],dp[-44:]
    sg=inputs.grids('S2')
    for i,(obj,key,label) in enumerate([(air(),'z','Z500'),(sg,'RH','RH'),(sg,'d18Op','Precipitation δ¹⁸O')]):
        x,y,z=cut(obj,key,1970,2014,reg)
        mask=np.isfinite(z).all(0)&(z.std(0)>1e-8)
        for k,(u,v) in enumerate([(e,j),(j,e)]):
            W=np.c_[np.ones(len(v)),v,d]
            P=np.eye(len(v))-W@np.linalg.pinv(W)
            res=center((P@u)[:,None])[:,0]
            mat=center(P@z[:,mask])
            r=np.full(mask.shape,np.nan);r[mask]=res@mat/len(v)
            null=phases(res[:,None],999)[:,:,0]@P
            peak=np.abs(center(null.T).T@mat/len(v)).max(1)
            prob=(1+(peak>=np.nanmax(abs(r))).sum())/1000
            arrows=None
            if not i:
                arrows=[np.einsum('i,ijk->jk',res,cut(q,name,1970,2014,reg)[2])/len(v) for name in ['u','v']]
            yield i,k,label,x,y,r,np.sort(peak)[949],prob,arrows,reg
def decompose(start,end=2014,f=nets[0],B=2999):
    # Exact identity r = slope * SD(x) / sqrt(slope**2 * Var(x) + Var(residual)).
    # Average the marginal differences over all six replacement orders.
    import itertools
    def fit(a,b):
        X=enso[a-1871:b-1870]
        z=np.column_stack([X,tree(a-1,b,f)])
        j=s.block(len(z),a+50,B,5)
        v=np.concatenate([z[None],z[j]])
        v-=v.mean(1,keepdims=True)
        x,y=v[:,:,:1],v[:,:,1:]
        beta=(x*y).mean(1)/(x*x).mean(1)
        return [beta,x.std(1),(y-x*beta[:,None]).std(1)]
    def cor(v):
        m,sig,noise=v
        return m*sig/np.hypot(m*sig,noise)
    early,late=fit(start,1969),fit(1971,end)
    parts=np.zeros((B+1,3,6))
    for order in itertools.permutations(range(3)):
        q=early.copy()
        for j in order:
            old=cor(q);q[j]=late[j]
            parts[:,j]+=(cor(q)-old)/6
    np.testing.assert_allclose(parts.sum(1),cor(late)-cor(early),atol=1e-10)
    return parts
