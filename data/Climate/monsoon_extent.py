"""July changes and circulation. The RH association footprint is not a monsoon boundary."""
from july_rh import *
from july_fields import july,coordinate_weights,coarse
from scipy.signal import detrend
from scipy.stats import spearmanr
Y=yr[1:]
X=monsoon()[:,:2]
periods=[Y<1970,Y>1970]
labels=['1952–1969','1971–2014']
indices=['MVPI','DAI']
def build_rh():
    x=np.arange(90,146);y=np.arange(28,61)
    with nc.Dataset(inputs.clim/'ERA5/mixed.nc') as ds:
        tt=july(ds,1951,2014)
        def take(n,u):
            v=ds[n][:].data
            j=np.flatnonzero((v>=u.min()-.56)&(v<=u.max()+.56))
            return slice(j[0],j[-1]+1),v[j]
        yy,lat=take('latitude',y);xx,lon=take('longitude',x)
        wx=coordinate_weights(lon,x,1);wy=coordinate_weights(lat,y,1,True)
        def sat(k):
            v=ds[k];step=v.chunking()[0]
            z=[]
            for b in np.unique(tt//step):
                i=tt[tt//step==b]
                raw=v[i[0]:i[-1]+1,yy,xx].filled(np.nan)[i-i[0]]-273.15
                z.append(np.exp(17.27*raw/(237.3+raw)))
            return np.concatenate(z)
        rh=coarse(np.clip(100*sat('d2m')/sat('t2m'),0,100),wy,wx).astype(float)
    return dict(x=x,y=y,rh=rh)
@cache
def land():
    return inputs.expensive('July_land_rh',[inputs.clim/'ERA5/mixed.nc',inputs.here/'Fig10/fields.py',Path(__file__)],build_rh)
def relate(v,ms=periods):
    r=np.array([reg(X[m],v[m].reshape(m.sum(),-1)).reshape(2,*v.shape[1:]) for m in ms])
    return np.concatenate([r,(r[1]-r[0])[None]])
def area(r,x,y,bounds):
    w,s,e,n=bounds
    ok=(x[None,:]>=w)&(x[None,:]<=e)&(y[:,None]>=s)&(y[:,None]<=n)&np.isfinite(r).all(axis=tuple(range(r.ndim-2)))
    weights=np.broadcast_to(np.cos(np.radians(y[:,None])),ok.shape)[ok]
    return np.average(r[...,ok],axis=-1,weights=weights)
def g4():
    h,m,t,l,p=local();d=atm()
    def region(k,b):
        return np.diff(box(d[k][1:],d['x'],d['y'],b))
    return np.column_stack([h[1:,3],m[1:,3],t[1:,3],p[1:,3],region('Z',(117,48,127,56)),region('V',(117,46,127,50)),region('U',(117,46,127,50))])
def decomp(m,ix=range(6)):
    h=center(local()[0][1:][m][:,ix])
    x=center(X[m]);p=np.triu_indices(len(ix),1)
    out=[]
    for k in [[0],[1],[0,1]]:
        f=x[:,k]@np.linalg.lstsq(x[:,k],h,rcond=None)[0];e=h-f
        def cov(a):return (a.T@a/len(a))[p]
        np.testing.assert_allclose(cov(f)+cov(e),cov(h),atol=1e-10)
        out.append([cov(h),cov(f),cov(e)])
    return np.array(out)

def convergence(radius=1):
    d=atm();w,e=122-(radius+2),122+(radius+2);b,n=52-radius-1,52+radius+1
    def edge(k,bd):return np.diff(box(d[k][1:],d['x'],d['y'],bd))
    cos=lambda a: np.cos(np.radians(a))
    ew=(edge('U',(w,b,w,n))-edge('U',(e,b,e,n)))/cos(52)/(e-w)
    ns=(edge('V',(w,b,e,b))*cos(b)-edge('V',(w,n,e,n))*cos(n))/cos(52)/(n-b)
    return (ew+ns)*1e6/(6371000*np.pi/180)
def map_test(v,B=999):
    valid=np.isfinite(v).all(0)
    mat=np.column_stack([X,v[:,valid]])
    spec=np.fft.rfft(mat,axis=0)
    rng=np.random.default_rng(112)
    obs=relate(v)
    maxval=[]
    for a in range(0,B,15):
        ph=np.exp(2j*np.pi*rng.random((min(15,B-a),len(spec),1)));ph[:,0]=1
        u=np.fft.irfft(spec[None]*ph,n=len(mat),axis=1)
        def r(mask):
            z=center(u[:,mask])
            return z[:,:,:2].swapaxes(1,2)@z[:,:,2:]/mask.sum()
        maxval.append(abs(r(periods[1])-r(periods[0])).max((1,2)))
    mx=np.concatenate(maxval)
    return obs,np.quantile(mx,.95),(1+(mx[:,None]>=np.nanmax(abs(obs[2]),axis=(1,2))).sum(0))/(B+1)
def zonal(d):
    r=relate(np.diff(d['rh'],axis=0))
    out=[]
    for lat in np.arange(30,60,3):
        out.append(area(r,d['x'],d['y'],(110,lat,135,lat+2)))
    return np.array(out)
def network(m,block=5,B=3999):
    p=np.triu_indices(6,1);touch=(p[0]==3)|(p[1]==3)
    v=np.c_[X,local()[0][1:]][m]
    z=center(np.concatenate([v[None],v[s.block(len(v),204+len(v),B,block)]]))
    h=z[:,:,2:];x=z[:,:,:2]
    def pairs(a):
        mat=a.swapaxes(1,2)@a/len(v)
        return mat[:,p[0],p[1]]
    total=pairs(h);fit=pairs(x@(np.linalg.pinv(x)@h))
    q=np.stack([total,fit,total-fit],axis=1)
    return np.stack([q.mean(2),q[:,:,touch].sum(2)/15,q[:,:,~touch].sum(2)/15],axis=1)
def robustness():
    l=local()[3][2:,3]
    x=pd.read_csv(inputs.data/'large scale/03_Monsoon/EASMI_LiJianping_monthly.csv',index_col='year').loc[Y,['MVPI_Jul','DAI_Jul']].values
    y=g4()[:,0]
    for m in periods:
        yield np.stack([reg(X[m],y[m,None])[:,0],np.array([spearmanr(v,y[m]).statistic for v in X[m].T]),reg(detrend(x[m],axis=0),detrend(l[m])[:,None])[:,0],reg(X[m&~np.isin(Y,[1954,1955])],y[m&~np.isin(Y,[1954,1955]),None])[:,0]])
