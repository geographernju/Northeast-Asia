"""Monthly mean-flow approximation. 1000 to 300 hPa, terrain masked, midpoint pressure slabs.
No below-surface wind or humidity. Compare with ERA5 column diagnostics separately."""
from modern_fields import *
xx=np.arange(85,151);yy=np.arange(15,61)
def build_flow():
    with nc.Dataset(inputs.clim/'ERA5/mixed.nc') as d:
        x,y,ps=read(d,'sp')
        # read() returns June & July in 1979-2014
        from scipy.interpolate import RegularGridInterpolator
        interp=RegularGridInterpolator((y,x),ps[2:].transpose(1,2,0))
    with nc.Dataset(root/'specific_humidity.nc') as d:
        ix=months2(d,1980,2014)
        assert len(ix)==70
        x,y=[d[k][:].data for k in ['longitude','latitude']]
        jy=np.flatnonzero((y>=14.5)&(y<=60.5));jx=np.flatnonzero((x>=84.5)&(x<=150.5))
        x=x[jx];y=y[jy]
        ps=interp(np.stack(np.meshgrid(y,x,indexing='ij'),axis=-1)).transpose(2,0,1)/100
        # ERA5-Land has no ocean cells. Use the nominal 1000 hPa lower limit there.
        ps=np.minimum(1000.,np.nan_to_num(ps,nan=1000.))
        print('pressure',np.nanmin(ps),np.nanmax(ps),np.isnan(ps).mean());assert np.isfinite(ps).all() and 300<ps.min()<ps.max()<1100
        wy=coordinate_weights(y,yy,1,True);wx=coordinate_weights(x,xx,1)
        u=np.zeros_like(ps);v=u.copy()
        lev=d['pressure_level'][:].data
        assert np.array_equal(lev,[1000,925,850,700,600,500,400,300])
        def get(key,i):
            var=d[key];chunks=ix//var.chunking()[0];pieces=[]
            for k in np.unique(chunks):
                t=ix[chunks==k]
                pieces.append(var[t[0]:t[-1]+1,i,jy[0]:jy[-1]+1,jx[0]:jx[-1]+1].filled(np.nan)[t-t[0]])
            return np.concatenate(pieces).astype(float)
        depth=np.zeros_like(ps)
        for i,p in enumerate(lev):
            bottom=ps if not i else np.where(ps<lev[i-1],ps,(p+lev[i-1])/2)
            top=(p+lev[i+1])/2 if i<7 else p
            dp=np.where(ps>=p,bottom-top,0)
            depth+=dp
            moist=get('q',i)*dp*100/9.80665
            u+=moist*get('u',i);v+=moist*get('v',i)
        np.testing.assert_allclose(depth,ps-300,atol=.001)
        assert np.isfinite(u+v).all()
        return dict(x=xx,y=yy,U=coarse(u,wy,wx).astype(float),V=coarse(v,wy,wx).astype(float))
@cache
def flow():
    return inputs.expensive('event_flow_1980_2014',[Path(__file__),Path(__file__).with_name('modern_fields.py'),inputs.clim/'ERA5/mixed.nc',root/'specific_humidity.nc'],build_flow)
def convergence(d):
    lat=np.deg2rad(d['y']);lon=np.deg2rad(d['x']);cs=np.cos(lat[:,None])
    return -86400*(np.gradient(d['U'],lon,axis=-1)+np.gradient(d['V']*cs,lat,axis=-2))/(6371000*cs)



