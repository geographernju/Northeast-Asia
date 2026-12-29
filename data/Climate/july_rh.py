"""Interannual July humidity at the six fixed regional sets of ERA5 cells."""
from seasonal_six import *
from july_fields import atm,transport
yr=np.arange(1951,2015)
@cache
def local():
    import met_reader as met
    old=met.MONTHS
    try:
        met.MONTHS=pd.period_range('1950-01','2014-12',freq='M')
        raw,gr=met._read(met.CLIM,s.meta.loc[s.keys],())
    finally:met.MONTHS=old
    def sat(t):
        c=t-273.15
        return np.exp(17.27*c/(237.3+c))
    A=100*sat(raw['d2m']);B=1/sat(raw['t2m'])
    rh=np.clip(A*B,0,100)
    a=A[6::12];b=B[6::12]
    moist=np.diff(a,axis=0)*(b[:-1]+b[1:])/2
    thermal=np.diff(b,axis=0)*(a[:-1]+a[1:])/2
    def regions(x):
        mats=[]
        for g in G:
            k=np.array([s.keys.index(i) for i in s.ids[g]])
            ix=k[np.unique(np.array(gr['ERA'])[k],axis=0,return_index=True)[1]]
            mats.append(x[:,ix].mean(1))
        return np.column_stack(mats)
    levels=regions(rh[6::12]);h=np.diff(levels,axis=0)
    np.testing.assert_allclose(h,regions(moist+thermal),atol=1e-7)
    return h,regions(moist),regions(thermal),levels,regions(np.diff(raw['tp'][6::12],axis=0))
def shifts(x,y=yr,k=1970):
    return np.array([sync(x[y<k]),sync(x[y>k])])
def bootdiff(x,y=yr,k=1970):
    def calc(u):
        z=x[u]; ix=s.block(len(z),49+len(z),3999,5)
        return np.r_[sync(z),sync(z[ix])]
    return calc(y>k)-calc(y<k)
def contributions(h,m,t):
    def part(v):
        u=(v-v.mean(-2,keepdims=True))/h.std(-2,keepdims=True)
        return ((u.sum(-1)**2-(u*u).sum(-1))/30).mean(-1)
    x=part(m);y=part(t)
    return np.stack([x,y,sync(h)-x-y,sync(h)],axis=-1)
def thermo():
    def term(mask):
        z=[v[mask] for v in local()[:3]]
        ix=s.block(len(z[0]),23+len(z[0]),3999,5)
        return np.vstack([contributions(*z),contributions(*[v[ix] for v in z])])
    return term(yr<1970),term(yr>1970)
def monsoon():
    base=inputs.data/'large scale/03_Monsoon'
    li=pd.read_csv(base/'EASMI_LiJianping_monthly.csv',index_col='year').loc[1951:2014]
    x=li[['MVPI_Jul','DAI_Jul','MVPI_JJA','DAI_JJA']].copy()
    for f,key in [('NCEP-EASMI_1948-2016.csv','EASMI_NCEP'),('20th-CR-v2c-EASM_1851-2014.csv','EASM')]:
        x[key]=pd.read_csv(base/f,index_col='year')[key]
    assert np.array_equal(x.index,yr) and np.isfinite(x.values).all() and np.abs(x.values).max()<90
    return np.diff(x,axis=0)
mlabels=['MVPI Jul','DAI Jul','MVPI JJA','DAI JJA','NCEP','20CR']
def reg(u,x):
    return center(u).T@center(x)/len(x)
def scan():
    h=local()[0];allh=local6()
    np.testing.assert_allclose(h,allh[:,:,2,0],atol=1e-7)
    z=allh[:,:,:,0].reshape(len(h),-1)
    ks=np.arange(1966,2000)
    def score(x):
        x=x.reshape(len(x),len(h),6,4).transpose(0,3,1,2)
        return np.stack([sync(x[:,:,yr>k])-sync(x[:,:,yr<k]) for k in ks],axis=-1)
    v=score(z[None])[0]
    u=phases(z,1999)
    null=np.concatenate([abs(score(batch)).max(axis=-1) for batch in np.array_split(u,40)])
    return ks,v,(1+(null>=abs(v).max(1)).sum(0))/2000,(1+(null.max(1)>=abs(v).max()).sum())/2000

def ridge(K,L=5,lam=.25):
    # Area-weighted field increments, zero origin, penalty set relative to training energy.
    n=len(K);out=np.zeros_like(K)
    for k in range(0,n,L):
        tr=(np.arange(n)<k-1)|(np.arange(n)>k+L)
        A=K[tr][:,tr]
        out[k:k+L,tr]=np.linalg.solve(A+lam*np.trace(A)*np.eye(len(A)),K[k:k+L,tr].T).T
    return out
def gram(d,keys,bounds=(85,25,145,58)):
    x,y=d['x'],d['y'];w,b,e,n=bounds
    mask=(x[None,:]>=w)&(x[None,:]<=e)&(y[:,None]>=b)&(y[:,None]<=n)
    K=0
    for key in keys:
        m=mask&np.isfinite(d[key]).all(0)
        z=np.diff(d[key][:,m],axis=0)*np.sqrt(np.cos(np.radians(y[np.where(m)[0]])))
        K+=z@z.T
    return K
def op(x,L=5):
    return proj(x,np.eye(len(x)),L)
def fits(L=5,lam=.25,bounds=(85,25,145,58)):
    z=atm();f=transport();u=monsoon()
    yield 'July EASM',yr[1:],op(u[:,:2],L)
    for keys,name in [('Z','Z500'),('UV','850 hPa flux')]:
        yield name,yr,ridge(gram(z,keys,bounds),L,lam)
    for keys,name in [('UV','Column IVT'),('M','Column MFC')]:
        yield name,np.arange(1962,2012),ridge(gram(f,keys,bounds),L,lam)
def check(year,k):
    h=local()[0][year-1951]
    v=k@h
    m=center(h).mean(1)
    o=k@m
    x=np.vstack([m,phases(m[:,None],1999)[:,:,0]])
    scores=1-((x-x@k.T)**2).sum(1)/(x*x).sum(1)
    return scores[0],(scores>=scores[0]).mean(),np.corrcoef(o,m)[0,1],shifts(h,year),shifts(h-v,year),corr(h,v)
def spatial(d,key,y,h):
    arr=np.diff(d[key],axis=0)
    assert len(arr)==len(y)==len(h)
    mask=np.isfinite(arr).all(0)

    v=center(arr[:,mask]);n=len(v)
    common=center(h).mean(1);q=modes(h)[:,1]
    scores=center(np.column_stack([common,q]))
    noise=phases(scores,1999)
    for i,a in enumerate([v,center(np.abs(arr[:,mask]))]):
        r=np.full(mask.shape,np.nan)
        r[mask]=scores[:,i]@a/n
        peak=np.abs(noise[:,:,i]@a/n).max(1)
        vec=None
        if i==0:vec=[np.einsum('i,ijk->jk',scores[:,0],np.diff(d[k],axis=0))/n for k in ['U','V']]
        yield r,np.sort(peak)[1899],(1+sum(peak>=np.nanmax(abs(r))))/2000,vec

def regime():
    # Simultaneous test of changes in correlations under stationary joint cross-spectra.
    x=np.column_stack([monsoon()[:,:2],local()[0][1:]])
    def stats(a,k):
        def val(m):
            z=center(a[:,m]);return (z[:,:,:2].swapaxes(1,2)@z[:,:,2:])/m.sum()
        return val(yr[1:]>k)-val(yr[1:]<k)
    obs=stats(x[None],1970)[0]
    null=phases(x,4999)
    mx=abs(stats(null,1970)).max((1,2))
    allmx=np.max([abs(stats(null,i)).max((1,2)) for i in range(1968,1999)],axis=0)
    return obs,*[(1+(w[:,None,None]>=abs(obs)).sum(0))/5000 for w in (mx,allmx)]
def segment(u,h,k=1970,L=5):
    y=yr[1:]
    preds=[]
    for m in (y<k,y>k):
        x=u[m];t=h[m]
        H=op(x,L)
        v=H@t
        scores=1-((t-v)**2).sum(0)/(t**2).sum(0)
        preds.append((reg(x,t),sync(t),sync(t-v),scores,1-((t-v)**2).sum()/(t**2).sum()))
    return preds

