"""Six-region analyses. No intermediate files. Time intervals refer to endpoint spacing."""
from history_pc1 import G,nets,center,s,sync,labels,weather,scan
import numpy as np
periods=[(1800,1899),(1900,1969),(1970,2014)]
names=[f'{a}–{b}' for a,b in periods]
def inc(f,a,b,h=1):
    z=f.loc[a:b].values
    assert len(z)==b-a+1
    return z[h:]-z[:-h]
def counts(z):
    valid=z[(z!=0).all(1)]
    return np.bincount((valid>0).sum(1),minlength=7)
def trim(z,n):
    v=center(z)
    q=(v.sum(1)**2-(v*v).sum(1))/30
    return sync(z[np.argsort(-q)[n:]])
def scale(f,L=7):
    # Paired endpoint bootstrap for lag 1 vs 5; same years and blocks for both.
    def sample(a,b):
        z=inc(f,a,b,5)
        idx=s.block(len(z),815+a,4999,L)
        out=[]
        for x in (inc(f,a,b)[4:],z):
            out.append(np.r_[sync(x),sync(x[idx])])
        return np.array(out)
    d=sample(1970,2005)-sample(1900,1969)
    d=np.vstack([d,d[0]-d[1]])
    return np.column_stack([d[:,0],np.quantile(d[:,1:],[.025,.975],axis=1).T])
def climate():
    tree=inc(nets[0],1950,2014)
    r,p=[np.diff(np.column_stack([c[j].mean(1) for c in weather()]),axis=0) for j in [0,1]]
    return tree,-r,p
def spatial(x):
    z=center(x)
    return z-z.mean(-1,keepdims=True)
def corr(x,y):return (center(x)*center(y)).mean(-2)
def skill(t,y):
    a,b=spatial(t),spatial(y)
    idx=s.block(len(t),618,4999,5)
    ci=np.quantile(corr(spatial(t[idx]),spatial(y[idx])),[.025,.975],axis=0)
    return corr(a,b),ci,corr(a.T,b.T)
def classify(B=199):
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    from threadpoolctl import threadpool_limits
    x=center(inc(nets[0],1800,2014))
    rng=np.random.default_rng(321)
    spec=np.fft.rfft(x,axis=0)
    # Shared phases preserve all circular cross-correlations and marginal spectra.
    def surrogate():
        phase=np.exp(2j*np.pi*rng.random((len(spec),1)))
        phase[0]=1;phase[-1]=rng.choice([-1,1])
        return np.fft.irfft(spec*phase,axis=0,n=len(x))
    def scores(z):
        return [silhouette_score(z,KMeans(n_clusters=k,n_init=8,random_state=10).fit_predict(z)) for k in range(2,7)]
    with threadpool_limits(limits=1):
        actual=np.array(scores(x))
        null=np.array([scores(surrogate()) for _ in range(B)])
    return actual,null


pairs=np.triu_indices(6,1)
pairnames=[G[i]+'–'+G[j] for i,j in zip(*pairs)]
def edges(z):
    u=center(z)
    return (u.swapaxes(-2,-1)@u/u.shape[-2])[...,pairs[0],pairs[1]]
def pairtest(f,B=4999):
    # Same calendar span across networks. Omit the transition from 1969 to 1970.
    x=inc(f,1900,2005)
    def change(z):
        d=edges(z[...,70:,:])-edges(z[...,:69,:])
        return np.stack([d,d-d.mean(-1,keepdims=True)],axis=-2)
    d=change(x)
    rng=np.random.default_rng(728)
    spec=np.fft.rfft(x,axis=0)
    null=[]
    for i in range(0,B,100):
        ph=np.exp(2j*np.pi*rng.random((min(100,B-i),len(spec),1)))
        ph[:,0]=1
        assert len(x)%2==1
        v=np.fft.irfft(ph*spec,axis=1,n=len(x))
        null.append(abs(change(v)).max(-1))
    mx=np.concatenate(null)
    prob=(1+(mx[...,None]>=abs(d)).sum(0))/(B+1)
    return d,prob,np.percentile(mx,95,axis=0)
def lagtest(f,B=2999):
    # Generate a stationary surrogate of annual increments, then aggregate to
    # exactly the same overlapping h-year differences as observed.
    x=inc(f,1900,2005)
    def stat(z):
        v=np.cumsum(np.pad(z,((0,0),(1,0),(0,0))),axis=1)
        def curve(u):
            return np.column_stack([sync(u[:,h:]-u[:,:-h]) for h in range(1,11)])
        return curve(v[:,70:])-curve(v[:,:70])
    d=stat(x[None])[0]
    rng=np.random.default_rng(707)
    spec=np.fft.rfft(x,axis=0)
    null=[]
    for i in range(0,B,100):
        ph=np.exp(2j*np.pi*rng.random((min(100,B-i),len(spec),1)))
        ph[:,0]=1
        null.append(stat(np.fft.irfft(ph*spec,axis=1,n=len(x))))
    u=np.vstack([d,*null])
    def test(v):
        m=v.mean(0);sd=v.std(0)
        z=abs((v-m)/sd)
        maxstat=z.max(1)
        p=(maxstat[:,None]>=z[0]).mean(0)
        lim=np.quantile(maxstat,.95)*sd
        return v[0],m-lim,m+lim,p
    a,b=np.triu_indices(10,1)
    return test(u),[j[:9] for j in test(u[:,a]-u[:,b])]
