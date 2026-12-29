from humidity_check import *
@cache
def regional():
    t,r=arrays()
    c,w=cru(6)
    assert w[-65:,4].min()>0
    h=r[2].copy();h[:,4]=r[1,:,4]
    q=r[4].copy();q[:,4]=np.diff(c[-65:,4])
    return t,np.stack([*r[:4],h,q])
@cache
def local(month):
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
    a=A[month-1::12];b=B[month-1::12]
    moist=np.diff(a,axis=0)*(b[:-1]+b[1:])/2
    thermal=np.diff(b,axis=0)*(a[:-1]+a[1:])/2
    def regions(x):
        mats=[]
        for g in G:
            k=np.array([s.keys.index(i) for i in s.ids[g]])
            ix=k[np.unique(np.array(gr['ERA'])[k],axis=0,return_index=True)[1]]
            mats.append(x[:,ix].mean(1))
        return np.column_stack(mats)
    levels=regions(rh[month-1::12]);h=np.diff(levels,axis=0)
    np.testing.assert_allclose(h,regions(moist+thermal),atol=1e-7)
    return h,regions(moist),regions(thermal),levels,regions(np.diff(raw['tp'][month-1::12],axis=0))

def match_fields():
    fields=[]
    for j,k in zip(local(7),local(6)):
        v=j.copy();v[:,4]=k[:,4];fields.append(v)
    h,m,th,l,rain=fields
    iso=local6()[:,:,2,2].copy()
    iso[:,4]=local6()[:,4,1,2]
    np.testing.assert_allclose(h,regional()[1][4],atol=1.e-7)
    return np.stack([h,m,th,rain,iso])
def block_eval(B=3999,L=5,other=False):
    t,r=regional()
    if other:r=match_fields()
    ix=np.column_stack([s.block(19,457,B,L),np.full(B,19),20+s.block(44,458,B,L)])
    vals=[]
    for q in r:
        a=experiment(t,q)
        vals.append(np.vstack([a,experiment(t[ix],q[ix])]))
    return np.stack(vals)
def null_test(B=3999):
    # Rotate climate relative to rings separately in each era. Preserve within-era
    # regional/seasonal covariance and autocorrelation under random phases.
    t,r=regional()
    obs=changes(experiment(np.broadcast_to(t,r.shape),r))[:,-1]
    rng=np.random.default_rng(571)
    def rotate(z,n):
        spec=np.fft.rfft(z,axis=1)
        phi=np.exp(2j*np.pi*rng.random((n,1,spec.shape[1],1)))
        phi[:,:,0]=1
        if z.shape[1]%2==0:phi[:,:,-1]=rng.choice([-1,1],(n,1,1))
        return np.fft.irfft(spec[None]*phi,n=z.shape[1],axis=2)
    draws=[]
    for i in range(0,B,100):
        n=min(100,B-i)
        z=np.concatenate([rotate(r[:,:19],n),np.zeros((n,len(r),1,6)),rotate(r[:,20:],n)],axis=2)
        draws.append(changes(experiment(np.broadcast_to(t,z.shape),z))[...,-1])
    v=np.concatenate(draws)
    return obs,(1+(v>=obs).sum(0))/(B+1),(1+(v.max(1)[:,None]>=obs).sum(0))/(B+1)
def sensitivities():
    t,r=regional()
    dates=np.arange(1951,2015)
    results=[]
    for f in nets:
        z=tree(1950,2005,f)
        results.append([changes(experiment(z,h[:55])) for h in r[[4,5]]])
    for g in range(6):
        keep=np.arange(6)!=g
        results.append([changes(experiment(t[:,keep],h[:,keep])) for h in r[[4,5]]])
    return np.array(results)
def outside():
    t,r=regional();yrs=np.arange(1951,2015)
    cal=(yrs>=1981)&(yrs<=2003)
    mk=[yrs<1970,((yrs>=1971)&(yrs<=1979))|(yrs>=2005)]
    a=[]
    for h in r:
        u=residual(t[cal],h[cal],t,h)
        a.append([[sync(x[m]) for m in mk] for x in [t,h,u]])
    return np.array(a)
