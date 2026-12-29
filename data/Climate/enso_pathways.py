"""1970–2014 exploratory associations. No lagged causal identification."""
from pathlib import Path
from functools import cache
import numpy as np
from history_pc1 import center
from regional_source import dataset,cvstat,blockfit,skill
from circulation_1970 import maps
from jj_link import regionalmean
from event_flow import convergence
data=Path(__file__).resolve().parents[1]
from pc1_events import s,G,classify
import pandas as pd
yr=np.arange(1970,2015)
# DJF of year y and year y+1 bracket summer y. Pad both ends for ONI runs only.
oni=pd.read_csv(data/'large scale/05_ENSO_events/oni.csv',index_col='Year').loc[1969:2016]
assert np.array_equal(oni.index,np.arange(1969,2017))
assert oni.columns.tolist()=='DJF JFM FMA MAM AMJ MJJ JJA JAS ASO SON OND NDJ'.split()
assert np.isfinite(oni.values).all()
warm=oni.to_numpy().ravel()>=.5
kernel=np.ones(5,int)
runs=np.convolve(warm,kernel,'valid')==5
in_event=np.convolve(runs,kernel,'full')>0
djf=in_event.reshape(-1,12)[:,0]
a=djf[yr-oni.index[0]]
b=djf[yr+1-oni.index[0]]
phases=np.stack([~a&b,a&~b,a==b])
assert np.all(s.X.index.get_indexer(yr)>=0)
assert np.all(phases.sum(0)==1)
st,ev=classify(s.X)
region=st[s.X.index.get_indexer(yr)]>0
count=region.sum(1);dry=count>=4
assert np.array_equal(dry,ev[s.X.index.get_indexer(yr),0]>0)
X=s.X.loc[yr,G].values
O=oni.loc[yr].values
R=np.corrcoef(np.column_stack([X,count,O]).T)[:7,7:]
assert np.isfinite(R).all()

oni_mjj=O[:,5]
def standard(x):return (x-x.mean(0))/x.std(0)
def regmap(x):
    return np.tensordot(standard(oni_mjj),x,axes=(0,0))/len(yr)
def contrast(x):
    # Dry minus non-dry within each El Nino phase, weighted 4:3.
    assert not np.any(dry&phases[-1])
    return sum((dry&k).sum()/dry.sum()*(x[dry&k].mean(0)-x[~dry&k].mean(0)) for k in phases[:2])
@cache
def local():
    d=dataset(1970)
    assert np.array_equal(d['D'],dry) and np.array_equal(d['Y'],yr)
    return d['T'],d['H'],d['I']
def part(T,H,I):
    r,h,c=[(standard(x)*standard(y)).mean(0) for x,y in [(T,H),(T,I),(H,I)]]
    total=(r*r+h*h-2*r*h*c)/(1-c*c)
    # Commonality, including negative shared terms
    return np.array([total-h*h,total-r*r,r*r+h*h-total,total])
@cache
def fields():
    g,f=maps()
    def area(obj,z,b):
        return regionalmean(obj['x'],obj['y'],z.reshape(45,2,len(obj['y']),len(obj['x'])),b)
    Z=area(g,g['z'],(120,20,140,30))
    V=area(f,f['V'],(110,25,125,32))
    M=convergence(f)
    def collect(span=1):
        arr=[]
        for j in G:
            p=s.meta.loc[list(s.ids[j])];x,y=p.longitude.mean(),p.latitude.mean()
            arr.append(area(f,M,(x-5*span,y-3*span,x+5*span,y+3*span)))
        return np.stack(arr,1)
    return Z,V,collect(),collect(.8),collect(1.2)
def matched(v):
    if v.ndim==2:v=np.repeat(v[:,None,:],6,axis=1)
    return np.column_stack([v[:,i,0 if g=='G5' else 1] for i,g in enumerate(G)])
def make(span=2):
    z,v,*ms=fields()
    t,h,i=local()
    a=np.broadcast_to(oni_mjj[:,None],t.shape)
    x=np.stack([a,matched(z),matched(v),matched(ms[span-2]),h,i,t],axis=-1)
    assert np.isfinite(x).all()
    return x
def pair(x,i,j):return (standard(x[:,:,i])*standard(x[:,:,j])).mean(0)
def paths(x):
    # x: year by region by variable. Decompose the standardized ONI association.
    z=standard(x).transpose(1,0,2)
    def fit(j,idx):
        return (np.linalg.pinv(z[:,:,idx])@z[:,:,j,None])[:,:,0].T
    a=fit(3,[0])[0]
    h=fit(4,[0,3]);i=fit(5,[0,3])
    t=fit(6,[0,3,4,5])
    out=np.array([a*h[1]*t[2],a*i[1]*t[3],h[0]*t[2],i[0]*t[3],a*t[1],t[0]])
    np.testing.assert_allclose(out.sum(0),pair(x,0,6),atol=1.e-7)
    return out
def check():
    x=make();T,H,I=local()
    print('Y',yr[dry]);print('common',part(T,H,I))
    for ks in [[H],[I],[H,I]]:
        print('CV',cvstat(T,ks))
    for k in range(7):
        print(k,np.round([pair(x,k,j) for j in range(k+1,7)],2))
    for v in fields()[:2]:
        print('ONI and phase weighted diff',regmap(v),contrast(v))
    print('case diff',contrast(standard(x)).T)
    print('path',paths(x))
    for j in [3,4]:print('sens',paths(make(j))[:2].sum(0))
    for key in ['H','HI']:
        P=blockfit(1970,key)
        thr=(s.X.loc[1900:].quantile(.75).values-T.mean(0))/T.std(0)
        k=(P>=thr).sum(1)
        print(key,k[dry],yr[k>=4],np.corrcoef(count,k)[0,1])
def path_check(x,B=3999):
    # Partial regressions in spatial order: ONI, western flank Z500, gateway IVT,
    # regional MFC, parallel RH and d18Op, then tree PC1. Same-year diagnostic.
    ids=np.vstack([np.arange(len(yr)),s.block(len(yr),604,B,5)])
    out=[]
    for ids0 in np.array_split(ids,40):
        z=x[ids0].transpose(0,2,1,3)
        z=(z-z.mean(2,keepdims=True))/z.std(2,keepdims=True)
        def beta(j,cols):
            X=z[:,:,:,cols]
            return (np.linalg.pinv(X)@z[:,:,:,j,None])[...,0]
        az=beta(1,[0])[...,0];v=beta(2,[0,1]);m=beta(3,[0,1,2])
        h=beta(4,[0,1,2,3]);i=beta(5,[0,1,2,3]);t=beta(6,[0,1,2,3,4,5])
        full=az*v[...,1]*m[...,2]*(h[...,3]*t[...,4]+i[...,3]*t[...,5])
        # Shorter local paths do not force Z500 or the gateway to be mediators.
        a=beta(3,[0])[...,0];bh=beta(4,[0,3])[...,1];bi=beta(5,[0,3])[...,1];c=beta(6,[0,3,4,5])
        short=a*(bh*c[...,2]+bi*c[...,3])
        total=beta(6,[0])[...,0]
        out.append(np.stack([total,short,full],axis=1))
    v=np.concatenate(out)
    return v[0],np.quantile(v[1:],[.025,.975],axis=0)
def permute(v):
    from itertools import combinations
    # Exact two-sided permutations within the two phase strata. Exploratory, not independent ENSO episodes.
    obs=contrast(v)
    means=[]
    for k in phases[:2]:
        p=int((k&dry).sum());X=v[k]
        S=X[np.array(list(combinations(range(len(X)),p)))].sum(axis=1)
        means.append(p/dry.sum()*(S/p-(X.sum(axis=0)-S)/(len(X)-p)))
    test=means[0][:,None]+means[1][None]
    return obs,(abs(test)>=abs(obs)-1.e-10).mean((0,1))
def checks():
    from scipy.signal import detrend
    x=make();z,v,*_=fields()
    print('perm',permute(np.column_stack([oni_mjj,z,v,x[:,:,3].mean(1),x[:,:,4].mean(1),x[:,:,5].mean(1),x[:,4,5]])))
    for a in [x,detrend(x,axis=0),x[:-3]]:
        print('MFC links',pair(a,3,4),pair(a,3,5),'ONI',pair(a,0,3),pair(a,0,6))
    point,ci=path_check(x)
    print('paths',point,ci)
    t,h,i=local()
    for k in [t,skill(t,[h]),skill(t,[h,i])]:
        print('sync',np.corrcoef(np.diff(k,axis=0).T)[np.triu_indices(6,1)].mean())
    print('pc count vs oni',np.corrcoef(count,oni_mjj)[0,1])
    print('G5',pair(x,0,5)[4],pair(x,2,5)[4])
def residual_test(x):
    from history_pc1 import sync
    vals=[]
    for keys in [[],[0],[3],[4],[5],[4,5]]:
        t=x[:,:,6]
        res=skill(t,[x[:,:,k] for k in keys]) if keys else t
        vals.append(sync(np.diff(res,axis=0)))
    return np.array(vals)
def sensitivity():
    from history_pc1 import sync
    x=make()
    for end in [2011,2014]:
        y=x[yr<=end];T=y[:,:,6]
        for L in (3,5,7):
            print(end,L,[round(float(sync(np.diff(skill(T,[y[:,:,i] for i in keys],L) if keys else T,axis=0))),4) for keys in ([],[0],[3],[4],[5],[4,5])])
    print('Dry vs other in same phase',contrast(x[:,:,4]),contrast(x[:,:,5]))
    for f in fields()[2:]:
        print('MFC sensitivity',np.array([(standard(matched(f))*standard(x[:,:,i])).mean(0) for i in [4,5]]))

