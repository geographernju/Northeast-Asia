"""ERA5-Land RH and MJJ ONI. Only June/July 1970-2014; coastal points use the original site cells."""
from pathlib import Path
import numpy as np
import netCDF4 as nc
from circulation_1970 import months2,inputs
from enso_pathways import yr,standard,oni_mjj
from regional_source import rawsource
src=inputs.clim/'ERA5/mixed.nc'
def build():
    with nc.Dataset(src) as ds:
        dates=months2(ds,1970,2014)
        assert len(dates)==90
        def coord(key,l,h):
            u=ds[key][:].data
            i=np.flatnonzero((u>=l)&(u<=h))
            step=round(.5/abs(float(u[1]-u[0])))
            sl=slice(i[0],i[-1]+1,step)
            return sl,u[sl]
        ix,x=coord('longitude',94,150)
        iy,y=coord('latitude',15,56)
        def pressure(key):
            v=ds[key];chunk=v.chunking()[0];data=[]
            for b in np.unique(dates//chunk):
                t=dates[dates//chunk==b]
                raw=v[t[0]:t[-1]+1,iy,ix].filled(np.nan)[t-t[0]].astype(float)-273.15
                data.append(np.exp(17.27*raw/(237.3+raw)))
            return np.concatenate(data)
        rh=np.clip(100*pressure('d2m')/pressure('t2m'),0,100)
    assert np.isfinite(rh).mean()>.32
    return dict(x=x,y=y,rh=rh.reshape(45,2,len(y),len(x)))
def spatial():
    raw=inputs.expensive('JJ_RH_half_degree_1970_2014',[Path(__file__),src,Path(__file__).with_name('modern_fields.py')],build)
    def corr(z):
        return np.tensordot(standard(oni_mjj),standard(z),axes=(0,0))/len(yr)
    values=corr(rawsource()[0][:,5:7])
    return raw['x'],raw['y'],corr(raw['rh']),values
