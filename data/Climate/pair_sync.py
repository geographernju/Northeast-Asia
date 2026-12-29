"""Spatial structure of within-epoch first differences. No 1969-70 increment."""
from history_pc1 import np, s, nets, G, center
i,j=np.triu_indices(6,1)
A=np.eye(6)[i]+np.eye(6)[j]
names=[G[a]+'–'+G[b] for a,b in zip(i,j)]
def pairs(d):
    z=center(d)
    return (z.swapaxes(-2,-1)@z/d.shape[-2])[...,i,j]
def simultaneous(x):
    # Max standardized bootstrap error across dependent contrasts
    e=x[1:]-x[0]
    sd=e.std(0)
    q=np.quantile(abs(e/sd).max(1),.95)
    return x[0]+np.array([[-1],[1]])*q*sd
def heterogeneity(x):
    h=x-x.mean(1,keepdims=True)
    e=h[1:]-h[0]
    sd=e.std(0)
    return (1+(abs(e/sd).max(1)>=abs(h[0]/sd).max()).sum())/len(h)
def compute(f=nets[0],L=5,B=5999):
    p=[]
    assert list(f.columns)==list(G) and (np.diff(f.index)==1).all()
    for k,xx in enumerate([f.loc[:1969],f.loc[1970:]]):
        d=np.diff(xx,axis=0)
        ix=s.block(len(d),715+k,B,L)
        p.append(np.vstack([pairs(d)]+[pairs(d[q]) for q in np.array_split(ix,12)]))
    v=p[1]-p[0]
    r=v@A/5
    leave=v@(1-A)/10
    print('Heterogeneity P, pairs and regions',heterogeneity(v),heterogeneity(r))
    print('Leave one out',leave[0],simultaneous(leave))
    return p[0][0],p[1][0],v[0],simultaneous(v),r[0],np.percentile(r[1:],[2.5,97.5],0)
def adjusted(L=5,end=2014,direct=False):
    # Blocked held-out predictions on levels, then annual differences of residuals.
    from enso_pathways import local,oni_mjj,skill
    t,h,u=local()
    np.testing.assert_allclose(t,nets[0].loc[1970:2014,G])
    a=np.broadcast_to(oni_mjj[:,None],t.shape)
    def crop(z):
        v=z[:end-1969]
        return np.diff(v,axis=0) if direct else v
    out=[]
    for predictors in ([],[a],[h],[u],[h,u],[a,h,u]):
        v=skill(crop(t),list(map(crop,predictors)),L) if predictors else crop(t)
        out.append(pairs(v if direct else np.diff(v,axis=0)))
    return np.stack(out,axis=1)
