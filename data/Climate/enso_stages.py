"""1980-2014 climatology. Phase tests start 1981 to exclude December 1979.
Winter tags require five successive overlapping ONI seasons above/below threshold.
Warm and cold transitions are counted separately, never added as independent events.
"""
from dry_wet_drivers import *
from scipy.stats import fisher_exact
from itertools import combinations
from phase_flux import split
from modern_fields import atm
oni=pd.read_csv(base/'05_ENSO_events/oni.csv',index_col='Year').loc[1980:2016]
assert oni.shape==(37,12) and np.isfinite(oni.values).all()
def tags(sign=1,month=0,threshold=.5):
    ok=oni.values.ravel()*sign>=threshold
    ok[:1]=False
    r=np.convolve(ok.astype(int),np.ones(5),'valid')==5
    event=np.convolve(r.astype(int),np.ones(5),'full')>0
    i=12*np.arange(35)+month
    prev=event[i];nxt=event[i+12];keep=years>=1981
    return [keep&~prev&nxt,keep&prev&~nxt,keep&prev&nxt,keep&~prev&~nxt]
def eventsets():
    dev,dec,persist,none=tags()
    _,dry,_,_,x,_=data35()
    return [dev,dec,(dev|dec)&dry,(dev|dec)&~dry]
def stage_stats():
    st,d,w,t,x,h=data35()
    v,c=flows()
    z=np.column_stack([x[:,:2],v.mean(1),c.mean(1),h.mean(1)])
    for sign in [1,-1]:
        for mask in tags(sign):
            print(sign,years[mask],years[mask&d],years[mask&w],t[mask,0].mean(),z[mask].mean(0))
    dev,dec,hit,miss=eventsets()
    for k in [dev,dec,hit,miss]:
        print(years[k],(st[k]>0).mean(0),h[k].mean(0))
    def test(a,b):
        return fisher_exact([[d[a].sum(),(~d[a]).sum()],[d[b].sum(),(~d[b]).sum()]]).pvalue
    print('Fisher phase & nonphase',test(dev,dec),test(dev|dec,tags()[3]))
    for mo in [-1,0,1]:
        print('phase counts',mo,[(k.sum(),years[k&d]) for k in tags(month=mo)])
    print('events year ONI MJJ, JJA, SST, MVPI, flux, MFC, RH, dry')
    print(np.column_stack([years,oni.loc[1980:2014,['MJJ','JJA']],z,t[:,0]])[dev|dec])
    return z
def stratified(a):
    # Compare common dry to other years within each warm phase, fixed hit weights.
    dev,dec,dry,other=eventsets();choices=[]
    for k in [dev,dec]:
        idx=np.flatnonzero(k);n=(k&dry).sum()
        W=np.full((len(list(combinations(idx,n))),len(a)) ,0.)
        W[:,idx]=-1/(len(idx)-n)
        for i,ids in enumerate(combinations(idx,n)):W[i,list(ids)]=1/n
        choices.append(W*n/dry.sum())
    w=(choices[0][:,None]+choices[1][None,:]).reshape(-1,len(a))
    obs=sum((k&dry).sum()/dry.sum()*(a[k&dry].mean(0)-a[k&other].mean(0)) for k in [dev,dec])
    null=w@a
    p=(abs(null)>=abs(obs)-1e-10).mean(0)
    z=abs(null/null.std(0))
    adj=(z.max(1)[:,None]>=abs(obs/null.std(0))-1e-10).mean(0)
    print('stratified',len(w),obs,p,adj)
    return obs,p,adj


@cache
def components():
    f=split()
    np.testing.assert_allclose(f['V'],flow()['V'],atol=.0001)
    raw=boxes(f,'V',35);unit=raw.std(0)
    def anomaly(a):return (a-a.mean(0))/unit
    total,wind,water=[anomaly(boxes(dict(f,V=f[k]),'V',35)) for k in ['V','wind','water']]
    return np.stack([total,wind,water,total-wind-water],axis=-1)
def evaluate():
    st,d,w,t,x,h=data35();v,c=flows()
    a=components()
    for mask in eventsets():
        print(years[mask],'V breakdown',a[mask].mean((0,1)), 'wind',a[mask,:,1].mean(0),'mfc',c[mask].mean(0))
    print('annual',np.column_stack([years,a.mean(1)])[d])
    print('Niño vs wind+moist',corr(x[:,:1],a.mean(1)))
    print('V, MFC, RH split')
    dev,dec,hit,miss=eventsets()
    for k in [dev&d,dev&~d,dec&d,dec&~d]:
        print(years[k],x[k,0].mean(),a[k].mean((0,1)),c[k].mean(),h[k].mean())
    for sel in [oni.loc[1980:2014,'MJJ'].values>=.5,x[:,0]>0]:
        for k in [dev,dec]:
            print('warm',years[k&sel],years[k&sel&d])
    print('warm vs cold phase transition')
    for k in [dev,dec]:
        warm=x[:,0]>0
        print(k.sum(),fisher_exact([[(k&warm&d).sum(),(k&warm&~d).sum()],[(k&~warm&d).sum(),(k&~warm&~d).sum()]]))
    z=np.column_stack([v.mean(1),c.mean(1),h.mean(1)])
    for j in [hit,miss]:
        print('common/other',z[j].mean(0))
    for f in nets:
        _,E=classify(f);k=(f.index>=1980);u=E[k,0].astype(bool)
        print('sensitivity events',years[:len(u)][u])
    for q in [.2,.25,.30]:
        d2=classify(nets[0],q=q)[1][-35:,0].astype(bool)
        print(q,years[d2],(dev&d2).sum(),(dec&d2).sum())
    return a


def timing_test():
    from scipy.stats import pearsonr
    st,d,w,t,x,h=data35();v,c=flows()
    k=years>1980
    # Same years for lagged vs current SST; no use of following winter as predictor.
    X=np.column_stack([oni.loc[1981:2014,'DJF'],x[k,0],oni.loc[1981:2014,'MJJ']])
    y=np.column_stack([t[k,0],v[k].mean(1),c[k].mean(1),h[k].mean(1)])
    raw=np.array([corr(y,X[:,i:i+1]) for i in range(3)])
    out=[]
    for i in range(2):
        R=ols(X[:,[1-i]],False)
        out.append(corr(R@y,R@X[:,[i]]))
    from scipy.signal import detrend
    print('links: prior,June,MJJ',raw,'partial',np.array(out))
    for L in [3,5,7]:
        ref=ols(np.empty((len(y),0)),L=L)@y
        def skill(z):
            e=ols(z,L=L)@y
            return 100*(1-(e**2).sum(0)/(ref**2).sum(0))
        print('skill',L,np.array([skill(X[:,[i]]) for i in range(3)]+[skill(X[:,:2])]))
    # Pair development and decay of the same event (including persistent 1987).
    dev,dec,hit,miss=eventsets()
    j=np.flatnonzero(dev)[:-1];l=np.flatnonzero(dec)
    assert np.all((l>j)&(l-j<=2))
    a=np.column_stack([t[:,0],v.mean(1),c.mean(1),h.mean(1)])
    dif=a[j]-a[l]
    signs=np.array([[(1 if i>>k&1 else -1) for k in range(len(j))] for i in range(2**len(j))])
    print('pairs',years[j],years[l],dif.mean(0),'two-sided P',(np.abs(signs@dif)>=np.abs(dif.sum(0))-1e-9).mean(0))
    print('phase sets',[(int(k.sum()),int((k&d).sum())) for k in [dev,dec]])
    return raw,np.array(out)

def corridor(z=None):
    # Exploratory after map inspection. Stratify on development and decay.
    if z is None:z=atm()
    f=flow();a=data35()[4][:,0]
    H=z['Z'][2:].reshape(35,2,len(z['y']),len(z['x']))
    def reg(d,u,b):
        y=regionalmean(d['x'],d['y'],u,b);return y-y.mean(0)
    g=reg(z,H,(125,25,145,37))-reg(z,H,(100,25,120,37))
    dev,dec,hit,miss=eventsets()
    def stats(v):
        def comp(mask):
            return sum((k&hit).sum()/hit.sum()*(v[k&hit&mask].mean(0)-v[k&miss&mask].mean(0)) for k in [dev,dec])
        loo=np.array([comp(years!=i) for i in years[dev|dec]])
        return comp(years>0),loo.min(0),loo.max(0)
    print('Z500 E-W',stats(g))
    mats=[]
    for b in [(110,25,125,32),(105,25,120,32),(115,25,130,32),(110,23,125,30),(110,27,125,34)]:
        v=reg(f,f['V'].reshape(35,2,46,66),b)
        print(b,stats(v),corr(g,v))
        mats.append(v)
    stratified(np.column_stack([g,*mats]))
    print('full SST vs height gradient / transport',corr(a[:,None],g),corr(a[:,None],mats[0]))
    for k in [dev&hit,dev&miss,dec&hit,dec&miss]:
        print('groups',years[k],mats[0][k,0],mats[0][k].mean(0))
    # Verify directly from the available 1980-2011 ERA5 column fields.
    orig=transport()
    q=reg(orig,orig['V'][2:].reshape(32,2,len(orig['y']),len(orig['x'])),(110,25,125,32))
    print('ref',corr(q,mats[0][:32]))
    for k in [dev&hit,dev&miss,dec&hit,dec&miss]:
        print('overlap',q[k[:32]].mean(0))
    return g,mats[0]
