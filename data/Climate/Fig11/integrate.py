"""Approximate mean-flow moisture transport from 300 hPa to local surface. Never use underground values."""
from pathlib import Path
import numpy as np,pandas as pd,netCDF4 as nc,runpy
base=Path(__file__).resolve().parents[3]
support=runpy.run_path(str(Path(__file__).resolve().parents[1]/'Fig10/fields.py'))
wx=support['coordinate_weights'];coarse=support['coarse']
src=Path('H:/Climatic data')
lon=np.arange(68,153);lat=np.arange(13,63)
x=np.arange(67,153.01,.25);y=np.arange(63,11.99,-.25)
wy,ww=wx(y,lat,1,True),wx(x,lon,1)
def times(d,n):
    t=d['valid_time']
    dates=pd.PeriodIndex([str(i)[:7] for i in nc.num2date(t[:],t.units)],freq='M')
    ix=dates.get_indexer([f'{yr}-{m:02d}' for yr in range(1961,1961+n) for m in range(5,9)])
    assert min(ix)>=0 and dates.is_unique
    return ix
def read(d,key,lev=()):
    v=d[key];tt=times(d,54);step=v.chunking()[0]
    yy,xx=d['latitude'][:].data,d['longitude'][:].data
    ii=np.abs(xx[:,None]-x).argmin(0);jj=np.abs(yy[:,None]-y).argmin(0)
    assert np.max(abs(xx[ii]-x))<.051 and np.max(abs(yy[jj]-y))<.051
    a=np.empty((len(tt),len(y),len(x)),np.float32)
    for block in np.unique(tt//step):
        take=tt//step==block;ix=tt[take]
        vals=v[(slice(ix[0],ix[-1]+1),)+lev+(slice(jj.min(),jj.max()+1),slice(ii.min(),ii.max()+1))].filled(np.nan)
        a[take]=vals[(ix-ix[0])[:,None,None],(jj-jj.min())[None,:,None],(ii-ii.min())[None,None,:]]
    if key=='sp':
        missing=~np.isfinite(a)
        assert (missing==missing[0]).all()
        print('Fixed lower boundary 1000 hPa where ERA5-Land is masked:',missing.mean(),flush=True)
        a[missing]=100000.
    assert np.isfinite(a).all()
    return a
def avg(a):
    return coarse(np.average(a.reshape(-1,4,len(y),len(x)),axis=1,weights=[31,30,31,31]),wy,ww).astype(float)
def divergence(u,v):
    c=np.cos(np.radians(lat))[:,None]
    return 86400*(np.gradient(u,np.radians(lon),axis=2)+np.gradient(v*c,np.radians(lat),axis=1))/(6371000*c)
with nc.Dataset(src/'ERA5/mixed.nc') as d:
    sp=read(d,'sp')
    assert sp.min()>30000 and sp.max()<110000
with nc.Dataset(src/'other/specific_humidity.nc') as d:
    levels=d['pressure_level'][:].data*100.
    assert list(levels)==[100000,92500,85000,70000,60000,50000,40000,30000]
    total=[np.zeros_like(sp) for _ in range(2)]
    for i in reversed(range(len(levels))):
        q=read(d,'q',(i,))
        print(levels[i],q.min(),q.max(),flush=True)
        assert q.min()>-.001 and q.max()<.06
        q=np.maximum(q,0)
        new=[q*read(d,k,(i,)) for k in ('u','v')]
        if i<7:
            # trapezoids between valid levels, constant flux below lowest above-ground level
            dp=np.clip(sp-levels[i+1],0,levels[i]-levels[i+1])
            for j in range(2):
                total[j]+=dp*np.where(sp>=levels[i],.5*(prev[j]+new[j]),prev[j])
        prev=new
    u,v=[avg((a+np.maximum(sp-100000,0)*z)/9.80665) for a,z in zip(total,prev)]
div=divergence(u,v)
mean_flow=dict(years=np.arange(1961,2015),lon=lon,lat=lat,u=u,v=v,div=div)
with nc.Dataset(base/'data/large scale/06_Moisture_transport/ERA5_column.nc') as d:
    ref_ix=times(d,51)
    np.testing.assert_allclose(d['latitude'][:],y);np.testing.assert_allclose(d['longitude'][:],x)
    U,V,D=[avg(d[k][ref_ix].filled(np.nan)) for k in ['viwve','viwvn','vimdf']]
    D*=86400
reference=dict(years=np.arange(1961,2012),lon=lon,lat=lat,u=U,v=V,div=D)
