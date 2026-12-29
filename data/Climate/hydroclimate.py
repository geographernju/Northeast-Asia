from regional_pc1 import *
from scipy.stats import t
import inputs as core
from met_reader import CLIM,MONTHS,WINDOWS,_read
import netCDF4 as nc
ROOT=DATA.parent
# Zero-based offsets. Monthly windows for Fig. S6.
FIG3_WINDOWS={**{str(m):[m-1] for m in range(5,9)},'6–7':[5,6],'5–8':[4,5,6,7]}
SEASON_WINDOWS={**WINDOWS,**FIG3_WINDOWS}
@cache
def seasonal(level=False):
    months=MONTHS
    sites=meta.loc[keys]
    raw,grid=_read(CLIM,sites)
    assert grid['SPEI1']==grid['SPEI3']
    years=np.arange(1970,2015)
    days=months.days_in_month.to_numpy()
    T=raw['t2m']-273.15
    sat=lambda t:.6108*np.exp(17.27*t/(t+237.3))
    es=sat(T);ea=sat(raw['d2m']-273.15)
    rain=raw['tp']*1000*days[:,None]
    fields={'T':T,'P':rain,'RH':np.clip(100*ea/es,0,100),'VPD':np.maximum(es-ea,0),
            'SPEI-1':raw['SPEI1'],'SPEI-3':raw['SPEI3']}
    with nc.Dataset(ROOT/'data/O/5. Global_Precip_d18O.nc') as ds:
        tv=ds['time']
        t=pd.PeriodIndex([str(dt)[:7] for dt in nc.num2date(tv[:],tv.units)],freq='M')
        tt=t.get_indexer(months)
        assert (tt>=0).all() and (np.diff(tt)==1).all()
        lat,lon=ds['latitude'][:].data,ds['longitude'][:].data
        ij=[(abs(lat-v.latitude).argmin(),abs(lon-v.longitude).argmin()) for v in sites.itertuples()]
        grid['d18Op']=ij
        iso=ds['d18Op'][tt[0]:tt[-1]+1].filled(np.nan).astype(float)
        fields['d18Op']=np.column_stack([iso[:,i,j] for i,j in ij])
    assert all(np.isfinite(u).all() for u in fields.values())
    annual=[]
    for g in G:
        inds=sites.index.get_indexer(ids[g])
        assert min(inds)>=0
        for var,values in fields.items():
            key={'d18Op':'d18Op','SPEI-1':'SPEI1','SPEI-3':'SPEI3'}.get(var,'ERA')
            cells,first,inv=np.unique(np.asarray(grid[key])[inds],axis=0,return_index=True,return_inverse=True)
            use=inds[first]
            if key=='d18Op':
                weights=[]
                for i in range(len(cells)):
                    sub=inds[inv.ravel()==i]
                    unique=sub[np.unique(np.asarray(grid['ERA'])[sub],axis=0,return_index=True)[1]]
                    weights.append(rain[:,unique].mean(1))
                weights=np.column_stack(weights)
            for window in ['Apr','May','Jun','Jul','Aug','Sep','Oct','JJA','May–Sep','Apr–Oct',*FIG3_WINDOWS]:
                idx=12*(years[:,None]-1970)+np.asarray(SEASON_WINDOWS[window])
                v=values[:,use][idx]
                if var=='P':x=v.sum(1)
                elif var.startswith('SPEI-') or v.shape[1]==1:x=v.mean(1)
                elif var=='d18Op':
                    w=weights[idx]
                    assert (w.sum(1)>0).all()
                    x=(v*w).sum(1)/w.sum(1)
                else:
                    w=days[idx][:,:,None]
                    x=(v*w).sum(1)/w.sum(1)
                if level:reg=x.mean(1)
                else:
                    x=detrend(x,axis=0)
                    reg=(x/x.std(axis=0,ddof=1)).mean(1)
                annual.append(pd.DataFrame(dict(group=g,year=years,variable=var,window=window,climate=reg)))
    return pd.concat(annual,ignore_index=True)

@cache
def variables():
    raw=seasonal()
    raw=raw[raw.window=='5–8']
    vals={k:norm(raw[raw.variable==k].pivot(index='year',columns='group',values='climate').loc[1970:2014,G]) for k in ('RH','P','d18Op','SPEI-1','T','VPD')}
    vals['Index']=norm(X.loc[1970:2014])
    return vals
def metrics(a):
    z=standard(a,-3)
    u,v,w=np.moveaxis(z,-1,0)
    r,s,c=[(x*y).mean(-2) for x,y in [(u,v),(u,w),(v,w)]]
    shared=r*r+s*s-(r*r+s*s-2*r*s*c)/(1-c*c)
    return np.stack([r,s,c,100*shared],axis=-1)
def blocks(n=8000,length=4):
    rng=np.random.default_rng(716)
    return ((rng.integers(45,size=(n,45//length+1,1))+np.arange(length))%45).reshape(n,-1)[:,:45]
def spatial(x,y):
    a=standard(x)[:,None,None]
    b=standard(y)
    r=(a*b).mean(0)
    lag=lambda u:(standard(u[1:])*standard(u[:-1])).mean(0)
    prod=lag(a)*lag(b)
    df=np.minimum(45,45*(1-prod)/(1+prod))-3
    p=2*t.sf(abs(r)*np.sqrt(df/(1-r*r)),df)
    return r,p,(a*y).mean(0)
def local():
    v=variables()
    a=np.stack([v[k] for k in ('Index','RH','d18Op')],axis=-1)
    def partition(sample):
        t,u,w=standard(sample,1).transpose(3,0,1,2)
        j,k,l=[(x*y).mean(1) for x,y in [(t,u),(t,w),(u,w)]]
        full=(j*j+k*k-2*j*k*l)/(1-l*l)
        return np.stack([j,k,l,full-k*k,full-j*j,j*j+k*k-full,full],axis=-1)
    data=partition(a[None])[0]
    lo,hi=np.percentile(partition(a[block(45,731,4000,4)]),[2.5,97.5],axis=0)
    return data,lo,hi
def windows():
    v=variables()
    a=np.stack([v[k] for k in ('Index','RH','d18Op')],axis=-1)
    return np.stack([metrics(detrend(a[i:i+21],axis=0)) for i in range(25)])
def month_matrix(level=False):
    raw=seasonal(level)
    transform=(lambda x:standard(np.asarray(x))) if level else norm
    variables=['T','VPD','d18Op','RH','P','SPEI-1']
    windows=list(FIG3_WINDOWS)
    idx=transform(X.loc[1970:2014])
    from scipy.stats import t
    tab=np.zeros((6,len(variables),len(windows)))
    p=np.zeros_like(tab)
    for j,k in enumerate(variables):
        for h,w in enumerate(windows):
            y=transform(raw[(raw.variable==k)&(raw.window==w)].pivot(index='year',columns='group',values='climate').loc[:,G])
            r=(idx*y).mean(0)
            lag=lambda a:(standard(a[1:])*standard(a[:-1])).mean(0)
            prod=lag(y)*lag(idx)
            df=np.minimum(45,45*(1-prod)/(1+prod))-(2 if level else 3)
            tab[:,j,h]=r
            p[:,j,h]=2*t.sf(abs(r)*np.sqrt(df/(1-r*r)),df)
    return tab,p  # Two-sided, autocorrelation-adjusted, no multiple-testing correction.
def circulation(field):
    # Spatial correlations with projected PC1. Vectors are
    # slopes per index SD, in native units for the integrated flux.
    if field=='column':
        f=core.flow('mean_flow')
        keys=['div','u','v']
    else:
        f=core.grids('Fig10')
        keys=['z','e','n']
    ix=np.flatnonzero(f['years']>=1970)
    assert np.array_equal(f['years'][ix],np.arange(1970,2015))
    def remove(a):
        x=a[ix].astype(float)
        mask=np.isfinite(x).all(0)
        x[:,mask]=detrend(x[:,mask],axis=0)
        x[:,~mask]=np.nan
        return x
    a,u,v=[remove(f[k]) for k in keys]
    index=norm(X.loc[1970:2014])
    maps=[]
    for i in range(6):
        x=index[:,i]
        r,p,_=spatial(x,a)
        b,c=[np.mean(x[:,None,None]*w,axis=0) for w in [u,v]]
        maps.append((r,p,b,c))
    return f['lon'],f['lat'],maps

