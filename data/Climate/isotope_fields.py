from hydroclimate import *
std=standard
annual=norm(X.loc[1970:2014]).reshape(45,6,1)
W,E,S,N=89,146,31,62
f=core.grids('S2')
assert np.array_equal(f['years'],np.arange(1970,2015))
lon,lat=f['lon'],f['lat']
mask=np.isfinite(f['d18Op']+f['RH']).all(0)
a,b=[std(detrend(f[key][:,mask],axis=0)) for key in ['RH','d18Op']]
def grid(x):
    g=np.full((45,*mask.shape),np.nan)
    g[:,mask]=x
    return g
A,B=grid(a),grid(b)
c=(A*B).mean(0)
maps=[[],[],[]]
# Synchronous four-year circular block bootstrap. Weighted moments avoid copying the maps per replicate.
weights=np.array([np.bincount(ids,minlength=45) for ids in blocks(2000)])/45
def moments(z):
    mean=weights@z
    return mean,np.sqrt(np.maximum(weights@(z*z)-mean*mean,0))
ma,sa=moments(a);mb,sb=moments(b)
bc=(weights@(a*b)-ma*mb)/(sa*sb)
for i in range(6):
    x=annual[:,i,0]
    r,p,_=spatial(x,A)
    s,q,_=spatial(x,B)
    common=lambda r,s,c:100*(r*r+s*s-(r*r+s*s-2*r*s*c)/(1-c*c))
    shared=common(r,s,c)
    mx,sx=moments(x[:,None])
    br=(weights@(x[:,None]*a)-mx*ma)/(sx*sa)
    bs=(weights@(x[:,None]*b)-mx*mb)/(sx*sb)
    lo,hi=np.percentile(common(br,bs,bc),[2.5,97.5],axis=0)
    ci=np.full_like(c,np.nan)
    ci[mask]=np.where((lo>0)|(hi<0),0.,1.)
    for j,item in enumerate([(r,p),(s,q),(shared,ci)]):maps[j].append(item)
