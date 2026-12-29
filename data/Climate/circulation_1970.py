"""Monthly mean-flow approximation. 1000 to 300 hPa, terrain masked, midpoint pressure slabs.
No below-surface wind or humidity. Compare with ERA5 column diagnostics separately."""
from modern_fields import *
xx=np.arange(85,151);yy=np.arange(15,61)
def build_flow():
    with nc.Dataset(inputs.clim/'ERA5/mixed.nc') as d:
        x,y,ps=read_pair(d,'sp')
        # read() returns June & July in 1970-2014
        from scipy.interpolate import RegularGridInterpolator
        interp=RegularGridInterpolator((y,x),ps.transpose(1,2,0))
    with nc.Dataset(root/'specific_humidity.nc') as d:
        ix=months2(d,1970,2014)
        assert len(ix)==90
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
    return inputs.expensive('event_flow_1970_2014',[Path(__file__),Path(__file__).with_name('modern_fields.py'),inputs.clim/'ERA5/mixed.nc',root/'specific_humidity.nc'],build_flow)

def read_pair(d,key,lev=0):
    v=d[key];ii=months2(d,1970,2014)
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

def heights():
    x=np.arange(85,181);y=np.arange(0,56)
    out={'x':x,'y':y}
    with nc.Dataset(root/'wind.nc') as d:
        ix=months2(d,1970,2014)
        X,Y=[d[k][:].data for k in ['longitude','latitude']]
        i=np.where((X>=84.5)&(X<=180.5))[0];j=np.where((Y>=-.5)&(Y<=55.5))[0]
        wy=coordinate_weights(Y[j],y,1,True);wx=coordinate_weights(X[i],x,1)
        for k,lev in [('z',500)]:
            a=d[k];blocks=ix//a.chunking()[0];z=[]
            for b in np.unique(blocks):
                t=ix[blocks==b]
                z.append(a[t[0]:t[-1]+1,list(d['pressure_level'][:]).index(lev),j[0]:j[-1]+1,i[0]:i[-1]+1].filled(np.nan)[t-t[0]])
            out[k]=coarse(np.concatenate(z),wy,wx).astype(float)/(9.80665 if k=='z' else 1)
            assert np.isfinite(out[k]).all()
    return out
@cache
def maps():
    g=heights()
    f=flow()
    assert len(g['z'])==len(f['V'])==90
    return g,f
