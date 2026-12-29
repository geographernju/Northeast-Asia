"""Spatial concentration checks for Fig. 5. No output files."""
from itertools import permutations
import numpy as np
import isotope_fields as f
import regional_pc1 as s

def median_d(d,w):
    # Area-weighted median along the last axis, including ties at identical distances.
    ix=np.argsort(d,axis=-1)
    d=np.take_along_axis(d,ix,-1)
    ww=np.take_along_axis(w,np.broadcast_to(ix,w.shape),-1)
    c=ww.cumsum(-1)
    idx=(c>=.5*c[...,-1:]).argmax(-1)
    return np.where(c[...,-1]>0,np.take_along_axis(np.broadcast_to(d,w.shape),idx[...,None],-1)[...,0],np.nan)

def ranks(z,w):
    # Cumulative area strictly above each rank. Fractionally weight the last cell.
    ix=np.argsort(-z,axis=-1)
    ordered=w[ix]
    start=ordered.cumsum(-1)-ordered
    a=np.empty_like(start)
    np.put_along_axis(a,ix,start,axis=-1)
    return a

def top_area(a,w,frac):
    return np.clip(frac*w.sum()-a,0,w)

def stat(d):
    # First aggregate six groups, then take paired differences within each group.
    return np.concatenate([np.median(d,axis=-2),np.median(d[...,2:3]-(d[...,:1]+d[...,1:2])/2,axis=-2),
                           np.median(d[...,2:3]-d[...,3:4],axis=-2)],axis=-1)

def fields(x,y,c):
    shared=x*x+y*y-(x*x+y*y-2*x*y*c)/(1-c*c)
    return np.stack([x*x,y*y,abs(shared),np.minimum(x*x,y*y)],axis=-2)

def calculate():
    lon,lat=np.meshgrid(f.lon.astype(float),f.lat.astype(float))
    use=f.mask&(lon>=89)&(lon<=146)&(lat>=31)&(lat<=62)
    w=np.cos(np.radians(lat[use]))
    dist=[]
    for g in s.G:
        pts=s.meta.loc[s.ids[g]]
        dl,dt=pts.longitude.to_numpy()[:,None],pts.latitude.to_numpy()[:,None]
        h=np.sin(np.radians(lat[use]-dt)/2)**2+w*np.cos(np.radians(dt))*np.sin(np.radians(lon[use]-dl)/2)**2
        dist.append(12742*np.arcsin(np.sqrt(h)).min(0))
    dist=np.array(dist)
    x=f.annual[:,:,0].T
    rh,iso=f.A[:,use],f.B[:,use]
    c=f.c[use]
    obs=fields(x@rh/45,x@iso/45,c)
    # Reproduce all three original Fig. 5 maps, then harmonize their pointwise intervals.
    sig=[]
    for i in range(6):
        for j in range(3):
            orig=f.maps[j][i][0][use]
            np.testing.assert_allclose(obs[i,j],orig**2 if j<2 else abs(orig)/100,atol=1e-10)
        mx,sx=f.moments(x[i,:,None])
        flags=[]
        for values,mu,sd in [(f.a,f.ma,f.sa),(f.b,f.mb,f.sb)]:
            boot=(f.weights@(values*x[i,:,None])-mu*mx)/(sd*sx)
            lo,hi=np.percentile(boot[:,use[f.mask]],[2.5,97.5],axis=0)
            flags.append((lo>0)|(hi<0))
        sig.append([*flags,f.maps[2][i][1][use]<.05,flags[0]&flags[1]])
    sig=np.array(sig)
    area=(sig*w).sum(-1)/w.sum()*100
    sd=median_d(dist[:,None,:],sig*w)
    edges=np.arange(0,2501,250)
    av=[]
    for low,high in zip(edges,edges[1:]):
        ww=w*((dist>=low)&(dist<high))
        assert (ww.sum(1)>0).all()
        av.append((obs*ww[:,None,:]).sum(-1)/ww.sum(1)[:,None]*100)
    rank=ranks(obs,w)
    fracs=np.arange(1,26)
    curve=np.array([median_d(dist[:,None,:],top_area(rank,w,j/100)) for j in fracs])
    # Permute the six site networks as intact units, keeping field shapes and all sites.
    perm=list(permutations(range(6)))
    weights=top_area(rank,w,.1)
    np.testing.assert_allclose(weights.sum(-1),.1*w.sum())
    pairs=np.stack([median_d(np.broadcast_to(d,(6,1,len(w))),weights) for d in dist])
    spatial=stat(pairs[np.array(perm),np.arange(6)])
    # Same matched-area contrast at the actual size of the shared mask.
    matched=median_d(dist[:,None,:],top_area(rank,w,area[:,2,None,None]/100))
    print('Matched to observed shared area',matched.round(),np.median(matched,axis=0))
    signed=np.array([f.maps[2][i][0][use] for i in range(6)])
    posd=median_d(dist,top_area(ranks(signed,w),w,.10))
    print('Positive shared top decile',posd.round(),np.median(posd))
    dsig=np.stack([median_d(np.broadcast_to(d,(6,1,len(w))),sig*w) for d in dist])
    sp_sig=stat(dsig[np.array(perm),np.arange(6)])
    print('Significant masks, spatial P', (sp_sig<=sp_sig[0]+1e-8).mean(0),sp_sig[0])
    actual=stat(curve[9])
    np.testing.assert_allclose(spatial[0],actual)
    # Apply identical random Fourier phases to all six detrended PC1s. Preserve
    # their cross-spectra, the climate fields and RH-isotope covariance.
    rng=np.random.default_rng(11052026)
    spec=np.fft.rfft(x,axis=1)
    null=[]
    for batch in range(40):
        phase=np.exp(2j*np.pi*rng.random((25,1,spec.shape[-1])))
        phase[:,:,0]=1
        xx=np.fft.irfft(spec[None]*phase,n=45,axis=-1)
        np.testing.assert_allclose(xx[0]@xx[0].T,x@x.T,atol=1e-10)
        vals=fields(xx@rh/45,xx@iso/45,c)
        wt=top_area(ranks(vals,w),w,.1)
        null.append(stat(median_d(dist[None,:,None,:],wt)))
    temporal=np.concatenate(null)
    p=np.array([(spatial<=actual+1.e-8).mean(0),((temporal<=actual).sum(0)+1)/(len(temporal)+1)])
    print('Significant area, distance',area.round(2),sd.round())
    print('Top 10%',curve[9].round(),'observed',actual.round(),'P',p)
    print('Null quantiles',np.percentile(spatial,[2.5,50,97.5],axis=0).round(),np.percentile(temporal,[2.5,50,97.5],axis=0).round())
    print('profiles',np.mean(av,1).round(2))
    return edges,np.array(av),area,sd,fracs,curve,actual,spatial,temporal,p

