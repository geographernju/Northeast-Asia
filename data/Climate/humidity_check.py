"""Validation of first differences. CRU monthly vapour pressure / saturation pressure at monthly temperature is an RH approximation."""
from seasonal_six import *
@cache
def cru(month=7):
    pts=s.meta.loc[s.keys]; fields=[]
    for key in ['vap','tmp']:
        f=inputs.clim/'CRU/CRU'/f'cru_ts4.09.1901.2024.{key}.dat.nc'
        with nc.Dataset(f) as d:
            assert d[key].units==('hPa' if key=='vap' else 'degrees Celsius')
            tv=d['time']
            dates=pd.PeriodIndex([str(k)[:7] for k in nc.num2date(tv[:],tv.units)],freq='M')
            ii=dates.get_indexer([f'{a}-{month:02d}' for a in range(1901,2015)])
            assert min(ii)>=0
            lat,lon=d['lat'][:].data,d['lon'][:].data
            def read(v):
                return np.stack([d[v][i,240:294,545:650].astype(float).filled(np.nan) for i in ii])
            fields.extend([read(key),read('stn')])
    vap,sv,temp,st=fields
    valid=np.isfinite(vap+temp).all(0)
    a,b=np.where(valid)
    loc=[]
    for pt in pts.itertuples():
        dist=((lat[a+240]-pt.latitude)**2+((lon[b+545]-pt.longitude)*np.cos(np.radians(pt.latitude)))**2)**.5
        j=dist.argmin();assert dist[j]<.8
        loc.append([a[j],b[j]])
    loc=np.array(loc)
    rh=100*vap/(6.112*np.exp(17.67*temp/(temp+243.5)))
    data=[];count=[]
    for g in G:
        i,j=np.unique(loc[pts.index.get_indexer(s.ids[g])],axis=0).T
        data.append(rh[:,i,j].mean(1))
        count.append(np.minimum(sv[:,i,j],st[:,i,j]).min(1))
    return np.column_stack(data),np.column_stack(count)
def transfer(t,r,yr,split=1970):
    # Slopes estimated exclusively in the other period, including intercept.
    pred=np.empty_like(t)
    for test,train in [(yr<split,yr>split),(yr>split,yr<split)]:
        u=r[train]-r[train].mean(0)
        pred[test]=t[train].mean(0)+(r[test]-r[train].mean(0))*(u*t[train]).sum(0)/(u*u).sum(0)
    pred[yr==split]=0
    return pred
def compare(t,r,yr):
    pre=yr<1970;post=yr>1970
    v=transfer(t,r,yr)
    return np.array([[sync(u[m]) for m in (pre,post)] for u in [t,r,t-v]])

@cache
def arrays():
    c,w=cru()
    assert w[-65:].min()>0
    return tree(1950,2014),np.concatenate([local6()[:,:,:,0],np.diff(c[-65:],axis=0)[:,:,None]],axis=2).transpose(2,0,1)
def residual(train_t,train_r,test_t,test_r):
    u=train_r-train_r.mean(-2,keepdims=True)
    b=(u*train_t).sum(-2,keepdims=True)/(u*u).sum(-2,keepdims=True)
    return test_t-train_t.mean(-2,keepdims=True)-b*(test_r-train_r.mean(-2,keepdims=True))
def experiment(t,r):
    # All models refit for each replicate. The 1969 to 1970 transition is excluded.
    a,b=t[...,:19,:],t[...,20:,:]
    c,d=r[...,:19,:],r[...,20:,:]
    u=residual(b,d,a,c);v=residual(a,c,b,d)
    return np.stack([sync(a),sync(b),sync(c),sync(d),sync(u),sync(v)],axis=-1)
def changes(z):
    d=z[...,1::2]-z[...,::2]
    return np.concatenate([d,(d[...,0]-d[...,2])[...,None]],axis=-1)
def block_eval(B=3999,L=5,other=False):
    t,r=arrays()
    if other:r=alternatives()
    ix=np.column_stack([s.block(19,457,B,L),np.full(B,19),20+s.block(44,458,B,L)])
    vals=[]
    for q in r:
        a=experiment(t,q)
        vals.append(np.vstack([a,experiment(t[ix],q[ix])]))
    return np.stack(vals)
def null_test(B=3999):
    # Rotate climate relative to rings separately in each era. Preserve within-era
    # regional/seasonal covariance and autocorrelation under random phases.
    t,r=arrays()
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
    t,r=arrays()
    dates=np.arange(1951,2015)
    results=[]
    for f in nets:
        z=tree(1950,2005,f)
        results.append([changes(experiment(z,h[:55])) for h in r[[2,4]]])
    for g in range(6):
        keep=np.arange(6)!=g
        results.append([changes(experiment(t[:,keep],h[:,keep])) for h in r[[2,4]]])
    return np.array(results)
def outside():
    t,r=arrays();yrs=np.arange(1951,2015)
    cal=(yrs>=1981)&(yrs<=2003)
    mk=[yrs<1970,((yrs>=1971)&(yrs<=1979))|(yrs>=2005)]
    a=[]
    for h in r:
        u=residual(t[cal],h[cal],t,h)
        a.append([[sync(x[m]) for m in mk] for x in [t,h,u]])
    return np.array(a)
def alternatives():
    from july_rh import local
    h,m,th,l,rain=local()
    iso=local6()[:,:,2,2]
    np.testing.assert_allclose(h,local6()[:,:,2,0],atol=1.e-7)
    return np.stack([h,m,th,rain,iso])

def site_transfer(t,r):
    years=np.arange(1951,2015);pred=transfer(t,r,years)
    return np.array([100*(1-((t[k]-pred[k])**2).sum(0)/((t[k]-t[train].mean(0))**2).sum(0)) for k,train in [(years<1970,years>1970),(years>1970,years<1970)]])

