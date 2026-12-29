'''May–August circulation fields and products of monthly mean specific humidity and wind. Index calculations are separate.'''
from pathlib import Path
import numpy as np,pandas as pd,netCDF4 as nc,runpy,sys
from scipy.stats import t as student


from scipy.sparse import csr_matrix
raw=Path('H:/Climatic data/other')
base=Path(__file__).resolve().parents[3]
def coordinate_weights(source, target, step, latitude=False):
    native = float(np.median(np.abs(np.diff(source))))
    low = np.maximum(target[:, None] - step / 2, source[None, :] - native / 2)
    high = np.minimum(target[:, None] + step / 2, source[None, :] + native / 2)
    weights = np.where(high > low, np.sin(np.radians(high)) - np.sin(np.radians(low)), 0) if latitude else np.maximum(high - low, 0)
    weights /= weights.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(weights.sum(axis=1), 1, atol=1e-12)
    return csr_matrix(weights)
def spatial_sum(values, wy, wx):
    nt, ny, nx = values.shape
    a = (wx @ values.reshape(nt * ny, nx).T).T.reshape(nt, ny, wx.shape[0])
    return (wy @ a.transpose(1, 0, 2).reshape(ny, -1)).reshape(wy.shape[0], nt, wx.shape[0]).transpose(1, 0, 2)
def coarse(values, wy, wx):
    finite = np.isfinite(values)
    coverage = spatial_sum(finite.astype(np.float32), wy, wx)
    total = spatial_sum(np.where(finite, values, 0), wy, wx)
    return np.divide(total, coverage, out=np.full(total.shape, np.nan), where=coverage >= 0.5 - 1e-08).astype(np.float32)
lat=np.arange(61)
lon=np.arange(60,151)
def divergence(east,north):
    # Horizontal spherical divergence in 10^-6 g kg^-1 s^-1, positive outward.
    coslat=np.cos(np.deg2rad(lat))[:,None]
    a=6371000.
    dx=(east[...,2:]-east[...,:-2])/(2*np.deg2rad(1))
    f=north*coslat
    dy=(f[...,2:,:]-f[...,:-2,:])/(2*np.deg2rad(1))
    div=np.full(east.shape,np.nan)
    div[...,1:-1,1:-1]=1e6*(dx[...,1:-1,:]+dy[...,1:-1])/(a*coslat[1:-1])
    div[~np.isfinite(east+north)]=np.nan
    return div

def seasonal():
    def load(ds,key,level=None):
        first,ny=1970,45
        weights=[31,30,31,31]
        offsets=np.arange(4,8)
        tt=pd.to_datetime(ds['valid_time'][:].data,unit='s').to_period('M')
        start=tt.get_loc(f'{first}-01')
        assert tt[start:start+12*ny].equals(pd.period_range(f'{first}-01',periods=ny*12,freq='M'))
        yy=ds['latitude'][:].data
        xx=ds['longitude'][:].data
        def cut(test):
            jj=np.flatnonzero(test)
            return slice(jj.min(),jj.max()+1)
        sy=cut((yy>=-.6)&(yy<=60.6))
        sx=cut((xx>=59.4)&(xx<=150.6))
        wy=coordinate_weights(yy[sy],lat,1,True)
        wx=coordinate_weights(xx[sx],lon,1)
        lev=(list(ds['pressure_level'][:]).index(level),) if level else ()
        def avg(x):
            fields=coarse(x,wy,wx).reshape(ny,len(weights),61,91)
            return np.average(fields,axis=1,weights=weights)
        times=start+(np.arange(ny)[:,None]*12+offsets).ravel()
        v=ds[key]
        step=v.chunking()[0]
        parts=[]
        for block in np.unique(times//step):
            ids=times[times//step==block]
            sl=(slice(ids[0],ids[-1]+1),)+lev+(sy,sx)
            a=v[sl].filled(np.nan)[ids-ids[0]]
            if key=='sp':a=coarse(a,wy,wx)
            parts.append(a)
        x=np.concatenate(parts)
        if key=='sp':
            return np.average(x.reshape(ny,len(weights),61,91),axis=1,weights=weights)
        assert np.isfinite(x).all()
        return x,avg
    with nc.Dataset(raw.parent/'ERA5/mixed.nc') as ds:
        mask=(load(ds,'sp')<85000).any(0)
    with nc.Dataset(raw/'wind.nc') as wind,nc.Dataset(raw/'specific humidity.nc') as hum,nc.Dataset(raw/'w.nc') as vert:
        for key in ['latitude','longitude','valid_time']:
            assert np.array_equal(wind[key][:],hum[key][:])
        z,avg=load(wind,'z',500)
        z=avg(z/9.80665)
        w,avg=load(vert,'w',500)
        w=avg(w)
        q,avg=load(hum,'q',850)
        q*=1000
        u,avg=load(wind,'u',850)
        e=avg(q*u)
        v,avg=load(wind,'v',850)
        n=avg(q*v)
    e[:,mask]=n[:,mask]=np.nan
    return z,w,e,n

def build():
    z,w,e,n=seasonal()
    return dict(years=np.arange(1970,2015),lat=lat,lon=lon,z=z,w=w,e=e,n=n,div=divergence(e,n))
if __name__=='__main__':build()
