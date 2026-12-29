"""May-August changes across all six regional chronologies."""
import numpy as np, pandas as pd, netCDF4 as nc, inputs
from history_pc1 import nets,s,center,sync,weather,G
from patterns import climate
from functools import cache
from pathlib import Path
root=inputs.clim/'other'
def atmospheric():
    from Fig10.fields import coarse,coordinate_weights
    lat=np.arange(10,60);lon=np.arange(65,150)
    with nc.Dataset(root/'wind.nc') as d:
        t=d['valid_time']
        dates=pd.PeriodIndex([str(i)[:7] for i in nc.num2date(t[:],t.units)],freq='M')
        ids=dates.get_indexer([f'{yr}-{m:02d}' for yr in range(1950,2015) for m in range(5,9)])
        assert ids.min()>=0
        yy,xx=d['latitude'][:].data,d['longitude'][:].data
        def sl(v,m,M):
            i=np.where((v>=m-.6)&(v<=M+.6))[0];return slice(i.min(),i.max()+1)
        a,b=sl(yy,10,59),sl(xx,65,149)
        wy=coordinate_weights(yy[a],lat,1,True);wx=coordinate_weights(xx[b],lon,1)
        v=d['z'];level=list(d['pressure_level'][:]).index(500)
        step=v.chunking()[0];z=[]
        for k in np.unique(ids//step):
            j=ids[ids//step==k]
            u=v[j[0]:j[-1]+1,level,a,b].filled(np.nan)[j-j[0]]
            z.append(coarse(u,wy,wx))
        z=np.average(np.concatenate(z).reshape(65,4,len(lat),len(lon)),axis=1,weights=[31,30,31,31])/9.80665
        assert np.isfinite(z).all()
        return dict(years=np.arange(1950,2015),lon=lon,lat=lat,z=z)
@cache
def air():
    return inputs.expensive('Z500_MJJA_1950',[Path(__file__).parent/'Fig10/fields.py',root/'wind.nc',Path(__file__)],atmospheric)


@cache
def sea():
    with nc.Dataset(root/'SST.nc') as d:
        t=d['time'];dates=pd.PeriodIndex([str(i)[:7] for i in nc.num2date(t[:],t.units)],freq='M')
        ix=dates.get_indexer([f'{yr}-{m:02d}' for yr in range(1870,2015) for m in range(5,9)])
        assert ix.min()>=0
        x=d['longitude'][:].data;y=d['latitude'][:].data
        j=np.where(x>=40)[0][0];i=np.where((y<=60)&(y>=-20))[0]
        u=d['sst'][:ix.max()+1,i[0]:i[-1]+1,:].filled(np.nan)[ix].astype(float)
        u[(u<-2)|(u>42)]=np.nan
        u=np.average(u.reshape(145,4,len(i),len(x)),axis=1,weights=[31,30,31,31])
        return dict(years=np.arange(1870,2015),lon=np.r_[x[j:],360+x[x<-90]],lat=y[i],sst=np.concatenate([u[:,:,j:],u[:,:,x<-90]],axis=2))
def cut(obj,key,a,b,bounds):
    w,so,e,n=bounds
    x,y=obj['lon'],obj['lat']
    lon=(x>=w)&(x<=e);lat=(y>=so)&(y<=n)
    yr=obj['years'];t=(yr>=a)&(yr<=b)
    assert np.array_equal(yr[t],np.arange(a,b+1))
    return x[lon],y[lat],np.diff(obj[key][t][:,lat][:,:,lon],axis=0)
def tree(a,b,f=nets[0]):
    return np.diff(f.loc[a:b].values,axis=0)
def modes(t):
    u=center(t)
    return np.column_stack([u.mean(1),(u.sum(1)**2-(u*u).sum(1))/30])
def phases(x,B=999):
    rng=np.random.default_rng(457);n=len(x)
    spec=np.fft.rfft(x,axis=0)
    ph=np.exp(2j*np.pi*rng.random((B,len(spec),1)));ph[:,0]=1
    if n%2==0:ph[:,-1]=rng.choice([-1,1],(B,1))
    return np.fft.irfft(ph*spec,n=n,axis=1)
def maps(grid,t):
    # Signed field change vs signed mean, absolute change vs contribution to mean r.
    valid=np.isfinite(grid).all(0)&(grid.std(0)>1.e-7)&(abs(grid).std(0)>1.e-7)
    u=grid[:,valid];v=center(modes(t));n=len(t)
    null=phases(v)
    for i,a in enumerate([u,abs(u)]):
        z=center(a);r=v[:,i]@z/n
        h=abs(null[:,:,i]@z/n).max(1)
        field=np.full(valid.shape,np.nan);field[valid]=r
        yield field,np.sort(h)[949],(1+sum(h>=max(abs(r))))/1000
def kernel(obj,keys,a,b,bounds):
    K=0
    for key in keys:
        x,y,v=cut(obj,key,a,b,bounds)
        mask=np.isfinite(v).all(0)
        w=np.broadcast_to(np.cos(np.radians(y[:,None])),mask.shape)[mask]
        z=v[:,mask]*np.sqrt(w)
        K=K+z@z.T
    return K
def operator(K,L=5,lam=.25):
    # Kernel ridge on uncentred changes with training-fold centring, one-year buffer.
    n=len(K);out=np.zeros_like(K);years=np.arange(n)
    for i in range(0,n,L):
        test=years[i:i+L];train=years[(years<i-1)|(years>test[-1]+1)]
        R=np.eye(len(train))-1/len(train)
        A=K[np.ix_(train,train)]
        S=R@A@R
        H=(K[np.ix_(test,train)]-A.mean(0))@R
        out[np.ix_(test,train)]=np.linalg.solve(S+lam*np.trace(S)*np.eye(len(train)),H.T).T@R+1/len(train)
    return out
def skill_cv(t,H):
    m=center(t).mean(1)
    u=np.vstack([m,phases(m[:,None],1999)[:,:,0]])
    y=u@H.T
    r=(center(u.T)*center(y.T)).mean(0)
    return r[0],(1+(r[1:]>=r[0]).sum())/len(r),1-np.sum((u[0]-y[0])**2)/np.sum(m**2)
east=(80,20,145,59)
ocean=(40,-20,270,60)
def predictors(a,b):
    yield 'SST',kernel(sea(),['sst'],a,b,ocean)
    yield 'Z500',kernel(air(),['z'],a,b,east)
    if a>=1961:
        flow=inputs.flow('mean_flow')
        yield 'IVT',kernel(flow,['u','v'],a,b,east)
        yield 'MFC',kernel(flow,['div'],a,b,east)
def local(t,r,p):
    # Local regressions refit for each held-out block and region.
    for v in [[r],[p],[r,p]]:
        pred=np.zeros_like(t)
        for g in range(6):
            x=np.column_stack([np.ones(len(t))]+[j[:,g] for j in v])
            for i in range(0,len(t),5):
                k=np.arange(len(t));tr=(k<i-1)|(k>i+5)
                pred[i:i+5,g]=x[i:i+5]@np.linalg.lstsq(x[tr],t[tr,g],rcond=None)[0]
        yield pred
def shift(z,yrs,split=1970):
    return np.array([sync(z[yrs<split]),sync(z[yrs>split])])
def amplitude(obj,keys,a,b,bounds=east):
    x,y,z=cut(obj,keys[0],a,b,bounds)
    if len(keys)==1:z=np.abs(z)
    else:z=np.hypot(z,cut(obj,keys[1],a,b,bounds)[2])
    mask=np.isfinite(z).all(0);w=np.broadcast_to(np.cos(np.radians(y[:,None])),mask.shape)[mask]
    A=z[:,mask]*np.sqrt(w)
    return A@A.T
def models():
    for name,obj,keys,a,b,bounds in [('SST',sea(),['sst'],1870,2014,ocean),('SST',sea(),['sst'],1950,2014,ocean),('Z500',air(),['z'],1950,2014,east),('IVT*',inputs.flow('mean_flow'),['u','v'],1961,2014,east),('MFC*',inputs.flow('mean_flow'),['div'],1961,2014,east),('IVT',inputs.flow('reference'),['u','v'],1961,2011,east),('MFC',inputs.flow('reference'),['div'],1961,2011,east)]:
        t=tree(a,b);q=modes(t)[:,1,None]
        yield name,a,b,t,kernel(obj,keys,a,b,bounds),amplitude(obj,keys,a,b,bounds)
def paired(arr,yr,split=1970):
    def mat(m):
        z=arr[:,m,:];j=s.block(m.sum(),103+m.sum(),2999,5)
        return np.column_stack((sync(z),sync(z[:,j])))
    d=mat(yr>split)-mat(yr<split)
    return d,d[0]-d
def gain(t,K,L=5,lam=.25):
    H=operator(K,L,lam)
    ref=np.zeros_like(H)
    for i in range(0,len(H),L):
        k=np.arange(len(H));tr=(k<i-1)|(k>i+L)
        ref[i:i+L,tr]=1/tr.sum()
    m=center(t).mean(1)
    u=np.vstack([m,phases(m[:,None],1999)[:,:,0]])
    skill=1-((u-u@H.T)**2).sum(1)/((u-u@ref.T)**2).sum(1)
    return skill[0],(skill>=skill[0]).mean()
def box(z,x,y,bounds):
    a,b,c,d=bounds
    mask=((x>=a)&(x<=c))[None,:]&((y>=b)&(y<=d))[:,None]&np.isfinite(z).all(0)
    return np.average(z[:,mask],axis=1,weights=np.broadcast_to(np.cos(np.radians(y[:,None])),mask.shape)[mask])
def seas():
    x,y,z=cut(sea(),'sst',1870,2014,ocean)
    return [box(z,x,y,b) for b in [(190,-5,240,5),(130,30,145,36),(138,33,139,34)]]
def components(t,u):
    # Contributions on original regional SDs, not restandardized residuals.
    v=(u-u.mean(-2,keepdims=True))/t.std(-2,keepdims=True)
    e=center(t)-v
    def f(z):return ((z.sum(-1)**2-(z*z).sum(-1))/30).mean(-1)
    return np.stack([f(v),sync(t)-f(v)-f(e),f(e)],axis=-1)
def parts(t,u,yr,k):
    def segment(m):
        x=t[m];v=u[m];ix=s.block(len(x),81+len(x),3999,5)
        return np.vstack([components(x,v),components(x[ix],v[ix])])
    return segment(yr>k)-segment(yr<k)
def nino_check(f):
    # Descriptive within-period linear adjustment, distinct from blocked prediction.
    u=seas()[0]
    def part(a,b):
        z=np.column_stack([tree(a,b,f),u[a-1870:b-1870]])
        j=s.block(len(z),202+a,4999,5)
        v=center(np.concatenate([z[None],z[j]]))
        r=(v[:,:,:6]*v[:,:,6:]).mean(1)
        adj=v[:,:,:6]-v[:,:,6:]*r[:,None,:]
        return np.column_stack([r,sync(v[:,:,:6]),sync(adj)])
    return part(1900,1969),part(1970,2005)
