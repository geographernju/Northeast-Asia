"""Six-region annual increments. Calendar spans refer to the original annual observations.
All variance shares use an orthonormal common and centered longitude axis.
No humidity estimates are extrapolated outside the instrumental period.
"""
import numpy as np
from itertools import permutations,product
from history_pc1 import G,nets,labels,center,s,weather
coords=np.array([s.meta.loc[s.ids[g],['longitude','latitude']].mean().values for g in G])
def axes(lon):
    a=lon-lon.mean()
    return np.stack([np.ones(len(a))/np.sqrt(len(a)),a/np.linalg.norm(a)],axis=1)
U=axes(coords[:,0])
np.testing.assert_allclose(U.T@U,np.eye(2),atol=1e-12)
periods=[(1800,1899),(1900,1969),(1970,2014)]
def delta(f,a,b):
    x=f.loc[a:b].values
    assert len(x)==b-a+1 and np.isfinite(x).all()
    return np.diff(x,axis=0)
def loo(x):
    z=center(x)
    return (z*center(z.sum(-1,keepdims=True)-z)).mean(-2)
def fraction(x,u=U,normalize=True):
    z=center(x) if normalize else x-x.mean(-2,keepdims=True)
    var=(z*z).mean(-2).sum(-1)
    v=((z@u)**2).mean(-2)/var[...,None]
    return np.concatenate([v,1-v.sum(-1,keepdims=True)],axis=-1)*100
def sliding(f,n,fn):
    return f.index[n//2:len(f)-n//2],np.array([fn(np.diff(x,axis=0)) for x in np.lib.stride_tricks.sliding_window_view(f.values,n,axis=0).transpose(0,2,1)])
def paired(f,fn,L=5,B=5000):
    a,b=delta(f,1900,1969),delta(f,1970,2005)
    e=fn(b)-fn(a)
    sims=fn(b[s.block(len(b),318,B,L)])-fn(a[s.block(len(a),317,B,L)])
    return np.stack([e,*np.percentile(sims,[2.5,97.5],axis=0)],axis=-1)
def geo(f):
    a,b=[center(delta(f,*t)) for t in [(1900,1969),(1970,2005)]]
    u=np.array(list(permutations(U[:,1])))
    vals=((a@u.T).var(0)-(b@u.T).var(0))/6*100
    return vals[0],np.mean(vals>=vals[0]-1e-10)
def single():
    x=s.d.loc[1900:2005].dropna(axis=1)
    groups=[[k for k in s.ids[g] if k in x] for g in G]
    ix=np.array([[x.columns.get_loc(k) for k in ks] for ks in product(*groups)])
    def arr(a,b):
        return delta(x,a,b)[:,ix].transpose(1,0,2)
    a,b=arr(1900,1969),arr(1970,2005)
    return fraction(b)-fraction(a),loo(b)-loo(a)
def physical(x,u=U):
    y=x-x.mean(-2,keepdims=True)
    m=(y@u).var(-2)
    return np.concatenate([m,(y.var(-2).sum(-1)-m.sum(-1))[...,None]],axis=-1)/u.shape[0]
def full_test():
    for f in nets:
        print('net',f.index[[0,-1]].tolist())
        for a,b in periods+[(1970,2005)]:
            if f.index[0]<=a and f.index[-1]>=b:
                x=delta(f,a,b)
                print(a,b,loo(x),fraction(x))
        print('CI',paired(f,fraction),'geo',geo(f))
        scale=delta(f,1900,2005).std(0)
        print('amplitude',paired(f,lambda x:physical(x/scale)))
        print('loo diff',paired(f,loo))
    for z in single():print('single',np.percentile(z,[5,50,95],axis=0),(z>0).sum(0))
    for k,g in enumerate(G):
        mask=np.arange(6)!=k
        print(g,paired(nets[0],lambda x:fraction(x[...,mask],axes(coords[mask,0])),B=999)[:,0])

def climate_arrays(f):
    # Regional annual changes. Standardize each grid cell on the training period only.
    return delta(f,1950,f.index[-1]),[[np.diff(c[k][:f.index[-1]-1949],axis=0) for c in weather()] for k in [0,1]]
def validate(f=nets[0]):
    tree,grids=climate_arrays(f)
    yr=np.arange(1951,f.index[-1]+1)
    def std(x,tr):
        a=x[tr]
        return (x-a.mean(0))/a.std(0)
    def fold(tr,te):
        blocks=[tree]+[np.column_stack([std(x,tr).mean(1) for x in cells]) for cells in grids]
        z=[std(x,tr)@U for x in blocks]
        y=np.stack(z[1:],axis=2)
        v=z[0]
        slope=(y[tr]*v[tr,:,None]).sum(0)/(v[tr]**2).sum(0)[:,None]
        est=v[:,:,None]*slope
        scale=y[tr].std(0)
        return y[te]/scale,est[te]/scale,v[te]/v[tr].std(0),slope
    def result(obs,pred):
        return (center(obs.reshape(len(obs),-1))*center(pred.reshape(len(obs),-1))).mean(0).reshape(2,2),1-(np.square(obs-pred).sum(0)/np.square(obs).sum(0))
    # Forward and backward tests separated by a one-increment gap.
    early=yr<1970;late=yr>1970
    out=[]
    for tr,te in [(late,early),(early,late)]:
        y,p,v,m=fold(tr,te)
        out.append((yr[te],y,p,v,m,*result(y,p)))
    obs=np.empty((len(yr),2,2));pred=np.empty_like(obs)
    for ix in np.array_split(np.arange(len(yr)),8):
        tr=(yr<yr[ix.min()]-1)|(yr>yr[ix.max()]+1)
        obs[ix],pred[ix],_,_=fold(tr,ix)
    return out,yr,obs,pred,*result(obs,pred)


def early_site_test():
    # Always retain the same six ERA5 targets. Vary tree sites, not the target.
    dates=np.arange(1951,2006)
    tr=dates>=1971
    te=dates<1970
    def std(x):
        return (x-x[tr].mean(0))/x[tr].std(0)
    cells=climate_arrays(nets[1])[1][0]
    target=std(np.column_stack([std(x).mean(1) for x in cells]))@U
    results=[]
    for first in [1800,1900]:
        base=s.d.loc[first:2005].dropna(axis=1)
        groups=[[k for k in s.ids[g] if k in base] for g in G]
        ix=np.array([[base.columns.get_loc(k) for k in ks] for ks in product(*groups)])
        x=std(delta(base,1950,2005))[:,ix]@U
        beta=(x[tr]*target[tr,None,:]).sum(0)/(x[tr]**2).sum(0)
        results.append(1-((target[te,None,:]-beta*x[te])**2).sum(0)/(target[te]**2).sum(0))
    return results

def historical_gradient(f):
    """Model a standardized May-August year-to-year RH contrast, never RH levels."""
    x,grids=climate_arrays(f)
    def std(a):return (a-a.mean(0))/a.std(0)
    y=std(np.column_stack([std(z).mean(1) for z in grids[0]]))@U[:,1]
    y=std(y)
    dx=np.diff(f.values,axis=0)
    v=((dx-x.mean(0))/x.std(0))@U[:,1]
    years=f.index[1:].values
    tr=years>=1951
    np.testing.assert_allclose(v[tr],std(x)@U[:,1])
    beta=v[tr]@y/(v[tr]@v[tr])
    assert beta<0
    return years,beta*v,y

def climate_modes():
    """Instrumental attribution of changes, using detrending-free annual increments."""
    x,cells=climate_arrays(nets[0])
    blocks=[x]+[np.column_stack([center(a).mean(1) for a in block]) for block in cells]
    v=np.stack([center(center(q)@U) for q in blocks],axis=-1)
    def part(a):
        z=(a-a.mean(axis=-3,keepdims=True))/a.std(axis=-3,keepdims=True)
        t,h,p=np.moveaxis(z,-1,0)
        r,b,c=[(i*j).mean(-2) for i,j in [(t,h),(t,p),(h,p)]]
        R=(r*r+b*b-2*r*b*c)/(1-c*c)
        return np.stack([r,b,c,R-b*b,R-r*r,r*r+b*b-R,R],axis=-1)
    return v,part(v),np.percentile(part(v[s.block(64,1948,5000,5)]),[2.5,97.5],axis=0)

def mode_field(field,years,seed):
    """Spatial correlation of annual changes. Simultaneous null envelope within each panel."""
    x=delta(nets[0],int(years[0]),int(years[-1]))
    z=center(center(x)@U)
    valid=np.isfinite(field).all(0)
    v=np.diff(field[:,valid].astype(float),axis=0)
    use=v.std(0)>1.e-8
    a=center(v[:,use])
    n=len(v)
    assert len(z)==n
    corr=z.T@a/n
    rng=np.random.default_rng(seed)
    spec=np.fft.rfft(z,axis=0)
    phase=np.exp(2j*np.pi*rng.random((999,len(spec),1)))
    phase[:,0]=1
    if n%2==0:phase[:,-1]=rng.choice([-1,1],(999,1))
    null=np.fft.irfft(spec[None]*phase,n=n,axis=1)
    out=np.full((2,*valid.shape),np.nan)
    out.reshape(2,-1)[:,np.flatnonzero(valid)[use]]=corr
    thresholds=[]
    for k in range(2):
        crit=np.max(np.abs(null[:,:,k]@a/n),axis=1)
        thresholds.append(np.sort(crit)[949])
    return out,thresholds
def mode_maps(details=False):
    import inputs
    if details:
        from history_pc1 import backgrounds
        arrays=backgrounds()[:2]
        names=['Sea surface temperature','500 hPa height']
    else:
        f=inputs.grids('S2')
        q=inputs.flow('mean_flow')
        arrays=[(f['years'],f['lon'],f['lat'],f[k]) for k in ('RH','d18Op')]+[(q['years'],q['lon'],q['lat'],q['div'])]
        names=['RH','Precipitation δ¹⁸O','Moisture flux divergence']
    for i,((years,x,y,v),title) in enumerate(zip(arrays,names)):
        bounds=(50,-20,180,60) if details and i==0 else ((89,31,146,62) if not details and i<2 else (70,16,149,59))
        w,so,e,n=bounds
        x,y=np.asarray(x),np.asarray(y)
        use=(x>=w)&(x<=e)
        lat=(y>=so)&(y<=n)
        R,lim=mode_field(v[:,lat][:,:,use],years,300+i)
        yield title,years,x[use],y[lat],R,lim,bounds
