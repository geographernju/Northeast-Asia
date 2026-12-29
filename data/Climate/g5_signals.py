"""G5 diagnostics for seasonal first differences. No changes to existing chronologies."""
from pacific_context import *
T,H,P=modern()
E,J=enso[-44:],japan[-44:]
Y,R,I=T[:,4],H[:,4],P[:,4]
ids=s.ids['G5']
def metrics(e,t,h):
    a=rc(e,t);b=rc(e,h);c=(center(t)*center(h)).mean(-2)
    cov=a-b*c
    adj=cov/np.sqrt((1-b*b)*(1-c*c))
    return np.stack([a,b,c,cov,cov/(1-b*b),adj,adj-a],axis=-2)
def boot(L=5):
    ix=s.block(len(E),452,5999,L)
    return metrics(E[ix],T[ix],H[ix])
def residual(x,w):
    a=np.column_stack([np.ones(len(x)),w])
    return x-a@np.linalg.lstsq(a,x,rcond=None)[0]
def flux(prod='mean_flow',n=44,bounds=(125,32,140,39)):
    f=inputs.flow(prod)
    cols=[]
    for key in ['u','v','div']:
        x,y,a=cut(f,key,1970,1970+n,bounds)
        cols.append(box(a,x,y,bounds)*(-1 if key=='div' else 1))
    return np.column_stack(cols)
def tests(prod='mean_flow',n=44):
    z=np.column_stack([E[:n],Y[:n],R[:n],I[:n],J[:n],flux(prod,n)])
    names=['Raw','RH','RH + Japan SST','RH + δ¹⁸Oₚ','RH + transport','All controls']
    specs=[[],[2],[2,4],[2,3],[2,5,6,7],[2,3,4,5,6,7]]
    idx=s.block(n,117,2999,5)
    mat=center(np.concatenate([z[None],z[idx]]))
    out=[]
    for ix in specs:
        v=mat[:,:,:2]
        if ix:
            w=mat[:,:,ix]
            v=v-w@(np.linalg.pinv(w)@v)
        out.append(np.stack([(v[:,:,0]*v[:,:,1]).mean(1)/(v[:,:,0]**2).mean(1),rc(v[:,:,0],v[:,:,1:])[:,0]],axis=-1))
    return names,np.stack(out,axis=1)
def sites():
    a=s.z.loc[1970:2014,ids]
    series=[(i,a[i].dropna()) for i in ids]
    series+=[(k,s.project(a[l].dropna(),s.loads['G5'])) for k,l in [('Korea',ids[:4]),('Japan',ids[4:]),('All six',ids)]]
    series.append(('Available',nets[0].loc[1970:2014,'G5']))
    for k,u in series:
        n=len(u)-1
        assert u.index[0]==1970 and u.index[-1]==1970+n
        t=np.diff(u)
        v=metrics(E[:n],t[:,None],R[:n,None])[:,0]
        yield k,n,[v[0],v[5],v[2],np.corrcoef(t,I[:n])[0,1],np.corrcoef(t,J[:n])[0,1]]
@cache
def monthly(group="G5",first=1970):
    import met_reader as met
    pts=s.meta.loc[s.ids[group]]
    months=pd.period_range(f"{first}-01","2014-12",freq="M")
    n=2015-first
    old=met.MONTHS
    try:
        met.MONTHS=months
        raw,grid=met._read(met.CLIM,pts,())
    finally:met.MONTHS=old
    _,ix=np.unique(grid['ERA'],axis=0,return_index=True)
    def get(k):return raw[k].reshape(n,12,-1)[:,4:8,:]
    rain=get('tp')*np.array([31,30,31,31])[None,:,None]
    def sat(k):
        z=get(k)-273.15
        return np.exp(17.27*z/(237.3+z))
    rh=np.clip(100*sat('d2m')/sat('t2m'),0,100)[:,:,ix].mean(2)
    with nc.Dataset(s.DATA/'O/5. Global_Precip_d18O.nc') as ds:
        tv=ds['time']
        dates=pd.PeriodIndex([str(dt)[:7] for dt in nc.num2date(tv[:],tv.units)],freq='M')
        kk=dates.get_indexer(months)
        assert kk.min()>=0 and np.all(np.diff(kk)==1)
        i,j=[np.abs(ds[k][:].data[:,None]-pts[k].values).argmin(0) for k in ['latitude','longitude']]
        ij=np.unique(np.stack([i,j],axis=1),axis=0)
        iso=np.stack([ds['d18Op'][kk[0]:kk[-1]+1,a,b].filled(np.nan) for a,b in ij],axis=1).reshape(n,12,-1)[:,4:8,:].mean(2)
    np.testing.assert_allclose(-np.diff(np.average(rh,axis=1,weights=[31,30,31,31 ]))[-44:],H[:,G.index(group)],atol=1e-7)
    return [np.diff(v,axis=0) for v in [rh,rain[:,:,ix].mean(2),iso]]

def column():
    from Fig10.fields import coarse,coordinate_weights
    x=np.arange(110,151);y=np.arange(20,51)
    with nc.Dataset(inputs.data/'large scale/06_Moisture_transport/ERA5_column.nc') as d:
        tv=d['valid_time']
        times=pd.PeriodIndex([str(k)[:7] for k in nc.num2date(tv[:],tv.units)],freq='M')
        idx=times.get_indexer([f'{year}-{month:02d}' for year in range(1970,2012) for month in range(5,9)])
        assert min(idx)>=0
        wx=coordinate_weights(d['longitude'][:].data,x,1)
        wy=coordinate_weights(d['latitude'][:].data,y,1,True)
        out=[]
        for key in ['viwve','viwvn','vimdf']:
            v=coarse(d[key][:].filled(np.nan)[idx],wy,wx).astype(float).reshape(42,4,len(y),len(x))
            out.append(np.diff(v,axis=0)*(-86400 if key=='vimdf' else 1))
    return x,y,out
def regionflux(x,y,v):
    return box(v.reshape(-1,len(y),len(x)),x,y,(125,32,140,39)).reshape(-1,4)
def phase_test(u,v,B=4999):
    a=center(u[:,None]);b=center(v)
    obs=a[:,0]@b/len(u)
    null=np.abs(phases(a,B)[:,:,0]@b/len(u)).max(1)
    return obs,(1+(null[:,None]>=abs(obs)).sum(0))/(B+1)
def nested(e,y,ws,B=3999):
    z=np.column_stack([e,y,*ws])
    v=center(np.concatenate([z[None],z[s.block(len(e),677,B,5)]]))
    out=[]
    for k in range(len(ws)+1):
        r=v[:,:,:2]
        if k:
            w=v[:,:,2:2+k];r=r-w@(np.linalg.pinv(w)@r)
        out.append((r[:,:,0]*r[:,:,1]).sum(1)/(r[:,:,0]**2).sum(1))
    return np.array(out).T


def early_ocean():
    with nc.Dataset(root/'SST.nc') as d:
        tv=d['time']
        dates=pd.PeriodIndex([str(k)[:7] for k in nc.num2date(tv[:],tv.units)],freq='M')
        i=dates.get_loc('1969-12');j=dates.get_loc('2014-08')
        lon=d['longitude'][:].data%360;lat=d['latitude'][:].data
        x=np.flatnonzero((lon>=190)&(lon<=240));y=np.flatnonzero(abs(lat)<=5)
        z=d['sst'][i:j+1,y[0]:y[-1]+1,x[0]:x[-1]+1].filled(np.nan)
        a=np.average(z.mean(2),axis=1,weights=np.cos(np.radians(lat[y])))
        vals=np.diff(a[np.arange(45)[:,None]*12+np.arange(9)],axis=0)
        np.testing.assert_allclose(np.average(vals[:,5:],axis=1,weights=[31,30,31,31]),E,atol=1e-5)
        return np.column_stack([vals[:,:3].mean(1),vals[:,3:5].mean(1),vals[:,5:],E])


def cvgain(x,e,y):
    # Error reduction from adding ENSO to a fixed set of local variables.
    def err(z):
        d=np.column_stack([np.ones(len(e)),*z]);out=np.empty(len(e))
        for i in range(0,len(e),5):
            tr=(np.arange(len(e))<i-1)|(np.arange(len(e))>i+5)
            out[i:i+5]=y[i:i+5]-d[i:i+5]@np.linalg.lstsq(d[tr],y[tr],rcond=None)[0]
        return out@out
    return 100*(1-err(x+[e])/err(x))
