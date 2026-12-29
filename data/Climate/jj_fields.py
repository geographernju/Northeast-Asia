"""June and July ERA5 fields. q times wind is a monthly mean-flow approximation."""
from drivers import *
from Fig10.fields import coordinate_weights,coarse
def months2(d,a,b):
    t=d['valid_time']
    dates=pd.PeriodIndex([str(k)[:7] for k in nc.num2date(t[:],t.units)],freq='M')
    ix=dates.get_indexer([f'{yr}-{m:02d}' for yr in range(a,b+1) for m in [6,7]])
    assert ix.min()>=0 and dates.is_unique
    return ix
def read(d,key,lev=0):
    v=d[key];ii=months2(d,1950,2014)
    y,x=[d[k][:].data for k in ['latitude','longitude']]
    step=v.chunking()[0]
    j=np.where((y>=14.4)&(y<=60.6))[0];i=np.where((x>=74.4)&(x<=155.6))[0]
    sl=(slice(j.min(),j.max()+1),slice(i.min(),i.max()+1))
    if lev:sl=(list(d['pressure_level'][:]).index(lev),)+sl
    out=[]
    for k in np.unique(ii//step):
        m=ii[ii//step==k]
        a=v[(slice(m[0],m[-1]+1),)+sl].filled(np.nan)[m-m[0]]
        out.append(a)
    return x[i],y[j],np.concatenate(out)
def build():
    xx=np.arange(75,156);yy=np.arange(15,61)
    def avg(x,y,m):
        return coarse(m,coordinate_weights(y,yy,1,True),coordinate_weights(x,xx,1)).astype(float)
    with nc.Dataset(inputs.clim/'ERA5/mixed.nc') as d:
        x,y,sp=read(d,'sp')
        bad=(avg(x,y,sp)<85000).any(0)
    with nc.Dataset(root/'wind.nc') as d,nc.Dataset(root/'specific humidity.nc') as e:
        x,y,q=read(e,'q',850)
        for k in ('longitude','latitude'):assert np.array_equal(d[k][:],e[k][:])
        z=avg(*read(d,'z',500))/9.80665
        u,v=[avg(x,y,q*1000*read(d,k,850)[2]) for k in ['u','v']]
        u[:,bad]=np.nan;v[:,bad]=np.nan
    return dict(x=xx,y=yy,Z=z,U=u,V=v)
@cache
def atm():
    return inputs.expensive('JJ_1950_2014',[Path(__file__),inputs.here/'Fig10/fields.py',root/'wind.nc',root/'specific humidity.nc',inputs.clim/'ERA5/mixed.nc'],build)
@cache
def transport():
    with nc.Dataset(inputs.data/'large scale/06_Moisture_transport/ERA5_column.nc') as d:
        ix=months2(d,1961,2011)
        x,y=[d[k][:].data for k in ['longitude','latitude']]
        xx=np.arange(75,151);yy=np.arange(15,61)
        wx=coordinate_weights(x,xx,1);wy=coordinate_weights(y,yy,1,True)
        u,v,m=[coarse(d[k][:].filled(np.nan)[ix],wy,wx).astype(float) for k in ['viwve','viwvn','vimdf']]
        return dict(x=xx,y=yy,U=u,V=v,M=-86400*m)

