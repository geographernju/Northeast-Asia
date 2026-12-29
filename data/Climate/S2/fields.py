"""Sample ERA5 at the nearest grid cell to each precipitation isotope grid node."""
from pathlib import Path
import netCDF4 as nc, pandas as pd, numpy as np
base=Path(__file__).resolve().parents[3]
def build():
    months=pd.period_range('1970-01','2014-12',freq='M')
    years=np.arange(1970,2015)
    def idx(ds):
        t=ds['time' if 'time' in ds.variables else 'valid_time']
        dates=pd.PeriodIndex([str(k)[:7] for k in nc.num2date(t[:],t.units)],freq='M')
        pos=dates.get_indexer(months)
        assert pos.min()>=0 and (np.diff(pos)==1).all()
        return pos.reshape(45,12)[:,4:8].ravel()
    with nc.Dataset(base/'data/O/5. Global_Precip_d18O.nc') as ds:
        y,x=[ds[k][:].data for k in ['latitude','longitude']]
        j=np.flatnonzero((y>=30)&(y<=63));i=np.flatnonzero((x>=88)&(x<=147))
        lat=y[j];lon=x[i]
        iso=ds['d18Op'][idx(ds),j[0]:j[-1]+1,i[0]:i[-1]+1].filled(np.nan).astype(float)
    def fetch(key):
        file='mixed2.nc' if key=='tp' else 'mixed.nc'
        with nc.Dataset(Path('H:/Climatic data/ERA5')/file) as ds:
            y,x=[ds[k][:].data for k in ['latitude','longitude']]
            j=np.abs(y[:,None]-lat).argmin(0); i=np.abs(x[:,None]-lon).argmin(0)
            times=idx(ds); v=ds[key]; step=v.chunking()[0]
            parts=[]
            for block in np.unique(times//step):
                b=times[times//step==block]
                a=v[b[0]:b[-1]+1,j.min():j.max()+1,i.min():i.max()+1].filled(np.nan)
                parts.append(a[b[:,None,None]-b.min(),j[None,:,None]-j.min(),i[None,None,:]-i.min()])
            return np.concatenate(parts).astype(float)
    days=np.array([31,30,31,31])[None,:,None,None]
    def shape(a):return a.reshape(45,4,len(lat),len(lon))
    rain=shape(fetch('tp'))*days
    sat=lambda x:np.exp(17.27*x/(237.3+x))
    rh=shape(np.clip(100*sat(fetch('d2m')-273.15)/sat(fetch('t2m')-273.15),0,100))
    rh=(rh*days).sum(1)/days.sum()
    di=(shape(iso)*rain).sum(1)/rain.sum(1)
    print(np.isfinite(di).mean(),np.nanmean(rh),np.nanmean(di))
    return dict(years=years,lat=lat,lon=lon,RH=rh,d18Op=di)
if __name__=='__main__':build()
