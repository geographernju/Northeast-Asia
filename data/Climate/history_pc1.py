"""Interregional coherence of projected tree-ring PC1. No pre-instrumental climate estimates."""
import numpy as np
import pandas as pd
from scipy.signal import detrend
import regional_pc1 as s
from functools import cache
G=s.G
nets=[s.X,s.composite(1800,2005,True),s.composite(1900,2005,True)]
labels=['Available records','Fixed 8','Fixed 17']
for q,n in zip(nets[1:],[8,17]):
    assert s.z.loc[q.index].dropna(axis=1).shape[1]==n
def center(a):
    z=a-a.mean(axis=-2,keepdims=True)
    return z/z.std(axis=-2,keepdims=True)
def values(x,diff):
    return np.diff(x,axis=0) if diff else detrend(x,axis=0)
def sync(a):
    z=center(a)
    p=z.shape[-1]
    return (p*(z.mean(-1)**2).mean(-1)-1)/(p-1)
def rolling(frame,n=31,diff=False):
    y=np.array([sync(values(frame.values[i:i+n],diff)) for i in range(len(frame)-n+1)])
    return pd.Series(y,index=frame.index[n//2:len(frame)-n//2])
def ci(x,y,seed=532,L=5,B=5000):
    # Resample already differenced or detrended years jointly, preserving regional pairing.
    a=sync(y[s.block(len(y),seed,B,L)])-sync(x[s.block(len(x),seed+1,B,L)])
    return np.r_[sync(y)-sync(x),np.percentile(a,[2.5,97.5])]
def contrast(f,diff=True,start=1900,stop=2005,L=5):
    x=values(f.loc[start:1969].values,diff)
    y=values(f.loc[1970:stop].values,diff)
    return np.r_[sync(x),sync(y),ci(x,y,L=L)]
def leave(f):
    return [contrast(f.drop(columns=g))[2] for g in G]
def stats():
    for f in nets:
        for diff in [False,True]:
            print(f.index[0],diff,contrast(f,diff))
        print('block 3,8',contrast(f,L=3),contrast(f,L=8),'leave',leave(f))
        for n in [21,31,45]:
            r=rolling(f,n,True)
            print(n,r.idxmin(),r.min(),r.idxmax(),r.max(),r.iloc[-1])
        if f.index[0]==1800:print('19th',sync(values(f.loc[:1899].values,True)),contrast(f,start=1800))
    print('to 2014',contrast(nets[0],stop=2014))
@cache
def weather():
    import met_reader as met
    import netCDF4 as nc
    months=pd.period_range('1950-01','2014-12',freq='M')
    old=met.MONTHS
    pts=s.meta.loc[s.keys]
    try:
        met.MONTHS=months
        raw,grid=met._read(met.CLIM,pts,())
    finally:met.MONTHS=old
    idx=np.arange(65)[:,None]*12+np.arange(4,8)
    days=months.days_in_month.to_numpy()[idx]
    def sat(k):
        temp=raw[k][idx]-273.15
        return np.exp(17.27*temp/(237.3+temp))
    rh=np.average(np.clip(100*sat('d2m')/sat('t2m'),0,100),axis=1,weights=days[0])
    rain=raw['tp'][idx]*days[:,:,None]
    with nc.Dataset(s.DATA/'O/5. Global_Precip_d18O.nc') as ds:
        tv=ds['time']
        t=pd.PeriodIndex([str(dt)[:7] for dt in nc.num2date(tv[:],tv.units)],freq='M')
        k=t.get_indexer(months)
        assert min(k)>=0 and np.all(np.diff(k)==1)
        lat,lon=ds['latitude'][:].data,ds['longitude'][:].data
        ij=np.array([(abs(lat-v.latitude).argmin(),abs(lon-v.longitude).argmin()) for v in pts.itertuples()])
        iso=ds['d18Op'][k[0]:k[-1]+1].filled(np.nan).astype(float)
        iso=iso[:,ij[:,0],ij[:,1]][idx]
    def unique(k):
        return k[np.unique(np.array(grid['ERA'])[k],axis=0,return_index=True)[1]]
    climate=[]
    for g in G:
        ix=pts.index.get_indexer(s.ids[g])
        cells,first,inv=np.unique(ij[ix],axis=0,return_index=True,return_inverse=True)
        w=np.stack([rain[:,:,unique(ix[inv.ravel()==j])].mean(2) for j in range(len(cells))],axis=-1)
        p=(iso[:,:,ix[first]]*w).sum(1)/w.sum(1)
        climate.append((rh[:,unique(ix)],p))
    return climate
def regional(a,b):
    sl=slice(a-1950,b-1949)
    def reg(j):
        return np.stack([center(detrend(c[j][sl],axis=0)).mean(1) for c in weather()],axis=1)
    return [detrend(s.X.loc[a:b].values,axis=0),-reg(0),reg(1)]
def common(a,b,diff):
    mat=regional(a,b)
    z=[center(np.diff(x,axis=0) if diff else x) for x in mat]
    m=np.stack([v.mean(1) for v in z],axis=1)
    sd=np.stack([v.std(1) for v in z],axis=1)
    return center(m),center(sd),np.array([sync(x) for x in z])
def corr_ci(a,L=4):
    def calc(y):
        z=center(y)
        return (z[...,:1]*z[...,1:]).mean(-2)
    draws=calc(a[s.block(len(a),124,5000,L)])
    return np.stack([calc(a),*np.percentile(draws,[2.5,97.5],axis=0)],axis=1)

def combinations():
    from itertools import product
    data=s.d.loc[1900:2005].dropna(axis=1)
    subset=[[k for k in s.ids[g] if k in data] for g in G]
    ix=np.array([[data.columns.get_loc(k) for k in keys] for keys in product(*subset)])
    assert ix.shape==(432,6)
    def score(x):
        return sync(np.diff(x.to_numpy(),axis=0)[:,ix].transpose(1,0,2))
    return score(data.loc[:1969]),score(data.loc[1970:])
def same_direction(f):
    pos=f.diff().dropna().gt(0).sum(axis=1)
    return np.maximum(pos,6-pos)
def instrument(a,b):
    # One standardized six-region climate network, no extrapolation outside ERA5.
    return [np.diff(v[a-1950:b-1949],axis=0) for v in regional(1950,2014)]

def pair_history(f,n=31,B=1999):
    """Annual PC1 increments in n-year windows. Shared phases preserve cross-spectra."""
    i,j=np.triu_indices(6,1)
    x=np.diff(f.to_numpy(),axis=0)
    def running(v):
        def avg(a):
            cs=np.cumsum(a,axis=1)
            cs=np.pad(cs,((0,0),(1,0),(0,0)))
            return (cs[:,n-1:]-cs[:,:1-n])/(n-1)
        mu=avg(v)
        sd=np.sqrt(avg(v*v)-mu*mu)
        return (avg(v[:,:,i]*v[:,:,j])-mu[:,:,i]*mu[:,:,j])/(sd[:,:,i]*sd[:,:,j])
    r=running(x[None])[0]
    np.testing.assert_allclose(r.mean(1),rolling(f,n,True),atol=1e-9)
    spec=np.fft.rfft(x,axis=0)
    rng=np.random.default_rng(15031)
    def metrics(u):
        avg=u.mean(axis=2,keepdims=True)
        patterns=u-avg
        return np.column_stack([np.ptp(avg[:,:,0],axis=1),np.sqrt(patterns.var(axis=1).mean(axis=1))])
    net=[]
    null=[]
    for k in range(0,B,50):
        ph=np.exp(2j*np.pi*rng.random((min(50,B-k),len(spec),1)))
        ph[:,0]=1
        if len(x)%2==0:ph[:,-1]=rng.choice([-1,1],size=(len(ph),1))
        v=np.fft.irfft(spec[None]*ph,n=len(x),axis=1)
        np.testing.assert_allclose(v[0].T@v[0],x.T@x,atol=1e-9)
        ru=running(v)
        net.append(metrics(ru))
        null.append(np.ptp(ru,axis=1).max(axis=1))
    p=(1+(np.array(np.concatenate(null))[:,None]>=np.ptp(r,axis=0)).sum(0))/(B+1)
    print('Network',f.index[0],f.index[-1],n,metrics(r[None]),(1+(np.concatenate(net)>=metrics(r[None])).sum(axis=0))/(B+1))
    return f.index[n//2:len(f)-n//2],r,p


def scan(f,B=1999,minimum=30):
    """Unknown split: exclude the transition straddling the boundary.
    Maxima of the absolute mean shift and the RMS shift of demeaned edges.
    Both segments must include at least minimum calendar years.
    """
    i,j=np.triu_indices(6,1)
    x=np.diff(f.to_numpy(),axis=0)
    cuts=np.arange(minimum,len(f)-minimum+1)
    def calc(v):
        def edge(y,k):
            def mean(u):
                return np.cumsum(u,axis=1)[:,k-1]/k[None,:,None]
            a=mean(y)
            b=np.sqrt(mean(y*y)-a*a)
            return (mean(y[:,:,i]*y[:,:,j])-a[:,:,i]*a[:,:,j])/(b[:,:,i]*b[:,:,j])
        change=edge(v[:,::-1],len(f)-cuts-1)-edge(v,cuts-1)
        loc=change.mean(axis=2)
        rms=change.std(axis=2)
        return np.stack([loc,rms],axis=2)
    result=calc(x[None])[0]
    q=np.where(cuts+f.index.min()==1970)[0]
    if len(q):
        np.testing.assert_allclose(result[q[0],0],contrast(f,start=f.index.min(),stop=f.index.max())[2])
    spec=np.fft.rfft(x,axis=0)
    rng=np.random.default_rng(16072)
    null=[]
    for k in range(0,B,40):
        ph=np.exp(2j*np.pi*rng.random((min(40,B-k),len(spec),1)))
        ph[:,0]=1
        if len(x)%2==0:ph[:,-1]=rng.choice([-1,1],size=(len(ph),1))
        v=np.fft.irfft(spec[None]*ph,n=len(x),axis=1)
        null.append(abs(calc(v)).max(axis=1))
    null=np.concatenate(null)
    peak=np.argmax(abs(result),axis=0)
    p=(1+(null>=abs(result).max(0)).sum(0))/(B+1)
    return f.index[cuts].to_numpy(),result,peak,p,np.percentile(null,95,axis=0)

def backgrounds():
    """Contemporaneous May-Aug climate anomalies vs annual contributions to mean r."""
    import netCDF4 as nc
    import inputs
    with nc.Dataset('H:/Climatic data/other/SST.nc') as ds:
        t=ds['time']
        dates=pd.PeriodIndex([str(v)[:7] for v in nc.num2date(t[:],t.units)],freq='M')
        sel=dates.get_indexer([f'{y}-{m:02d}' for y in range(1870,2015) for m in range(5,9)])
        assert sel.min()>=0
        lon=ds['longitude'][:].data
        lat=ds['latitude'][:].data
        ix=np.where(lon>=50)[0]
        iy=np.where((lat>=-20)&(lat<=60))[0]
        a=ds['sst'][:sel.max()+1,iy.min():iy.max()+1,ix.min():].filled(np.nan)[sel].astype(float)
        a[(a<-2)|(a>42)]=np.nan
        sea=np.average(a.reshape(145,4,len(iy),len(ix)),axis=1,weights=[31,30,31,31])
    z=inputs.grids('Fig10')
    flow=inputs.flow('mean_flow')
    return [(np.arange(1870,2015),lon[ix],lat[iy],sea),(z['years'],z['lon'],z['lat'],z['z']),(flow['years'],flow['lon'],flow['lat'],flow['div'])]
def field_test(years,x,y,a,start,end,seed):
    # Include the previous year's PC1 only to form the first increment.
    u=center(np.diff(s.X.loc[start-1:end].values,axis=0))
    i,j=np.triu_indices(6,1)
    q=(u[:,i]*u[:,j]).mean(1)
    np.testing.assert_allclose(q.mean(),sync(u))
    q=center(detrend(q)[:,None])[:,0]
    mat=a[(years>=start)&(years<=end)]
    n=len(q)
    assert len(mat)==n
    mask=np.isfinite(mat).all(0)&(np.nan_to_num(mat).std(0)>1e-6)
    if x.max()<170:
        mask &= (x[None,:]>=70)&(x[None,:]<=149)&(y[:,None]>=16)&(y[:,None]<=59)
    v=detrend(mat[:,mask],axis=0)
    v=center(v)
    r=q@v/n
    rng=np.random.default_rng(seed)
    spec=np.fft.rfft(q)
    phase=np.exp(2j*np.pi*rng.random((999,len(spec))))
    phase[:,0]=1
    if n%2==0:phase[:,-1]=rng.choice([-1,1],999)
    null=np.fft.irfft(phase*spec,n=n,axis=1)
    maximum=np.abs(null@v/n).max(1)
    out=np.full(mask.shape,np.nan)
    out[mask]=r
    return out,(1+(maximum>=abs(r).max()).sum())/1000

