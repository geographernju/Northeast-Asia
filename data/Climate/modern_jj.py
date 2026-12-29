from jj_link import metric,regionalmean
from seasonal_six import *
from modern_fields import atm,transport
from scipy.signal import detrend
@cache
def humidity():
    import met_reader as met
    old=met.MONTHS
    try:
        met.MONTHS=pd.period_range('1979-01','2014-12',freq='M')
        raw,cells=met._read(met.CLIM,s.meta.loc[s.keys],())
    finally:met.MONTHS=old
    def es(k):
        t=raw[k]-273.15
        return np.exp(17.27*t/(237.3+t))
    h=np.clip(100*es('d2m')/es('t2m'),0,100).reshape(36,12,-1)
    groups=[]
    for g in G:
        k=np.array([s.keys.index(i) for i in s.ids[g]])
        ix=k[np.unique(np.array(cells['ERA'])[k],axis=0,return_index=True)[1]]
        groups.append(h[:,5:7,ix].mean(-1))
    return np.stack(groups,axis=1)
@cache
def features():
    d=atm();x,y=d['x'],d['y']
    def flat(k):
        v=np.diff(d[k].reshape(36,2,len(y),len(x)),axis=0)[:,0]
        m=(y[:,None]>=20)&(y[:,None]<=50)&(x>=100)&(x<=145)&np.isfinite(v).all(0)
        return v[:,m]*np.sqrt(np.cos(np.deg2rad(y[np.where(m)[0]])))
    z=flat('Z');u=np.column_stack([flat('U'),flat('V')])
    sea=oceans()[-35:,1,:2]
    mon=pd.read_csv(inputs.data/'large scale/03_Monsoon/EASMI_LiJianping_monthly.csv',index_col='year').loc[1979:2014]
    assert sea.shape==(35,2) and np.isfinite(sea).all()
    return [sea,np.diff(mon[['MVPI_Jun','DAI_Jun']].values,axis=0),u,z]
def operator(a,L=5,pen=.1):
    # Linear smoother using only training-block statistics; neighbours excluded.
    n=len(a);H=np.zeros((n,n))
    for i in range(0,n,L):
        k=np.arange(n);tr=(k<i-1)|(k>i+L);te=(k>=i)&(k<i+L)
        w=a-a[tr].mean(0)
        if a.shape[1]<5:w=w/a[tr].std(0)
        K=w@w[tr].T
        W=K[te]@np.linalg.inv(K[tr]+np.eye(tr.sum())*np.trace(K[tr])*pen)
        H[np.ix_(te,tr)]=W+(1-W.sum(1,keepdims=True))/tr.sum()
    return H
def fit():
    h=np.diff(humidity(),axis=0);t=tree(1979,2014)
    targets=np.column_stack([h[:,4,0],h[:,2,1],t[:,4],t[:,2]])
    rng=np.random.default_rng(817)
    phase=np.exp(2j*np.pi*rng.random((18,1,3999)));phase[0]=1
    null=np.fft.irfft(np.fft.rfft(targets,axis=0)[:,:,None]*phase,n=35,axis=0)
    stack=np.concatenate([targets[:,:,None],null],axis=2)
    ref=np.zeros((35,35))
    for i in range(0,35,5):
        k=np.arange(35);tr=(k<i-1)|(k>i+5);ref[i:i+5,tr]=1/tr.sum()
    def err(H):return stack-(H@stack.reshape(35,-1)).reshape(stack.shape)
    base=(err(ref)**2).sum(0)
    score=[];links=[]
    for a in features():
        e=err(operator(a))
        score.append(100*(1-(e**2).sum(0)/base))
        links.append([metric(e[:,i,0],e[:,i+1,0]) for i in (0,2)])
    v=np.array(score);p=(1+(v[:,:,1:].max((0,1))>=v[:,:,0,None]).sum(-1))/4000
    print('skill',v[:,:,0],'adjusted P',p,'resid corr',np.array(links))
    for pen in [.03,.1,.3]:
        e=err(operator(features()[-1],pen=pen))
        print(pen,100*(1-(e[:,:,0]**2).sum(0)/base[:,0]))
    return v[:,:,0],p,np.array(links)
def check():
    h=humidity();a=h[:,4,0];b=h[:,2,1]
    for k in [0,5,10,15]:
        print(1980+k,'delta, detrended',metric(np.diff(a[k:]),np.diff(b[k:])),metric(detrend(a[k:]),detrend(b[k:])))
    z=np.diff(h,axis=0)
    t=tree(1979,2014)
    ix=np.vstack([np.arange(35),s.block(35,715,3999,5)])
    out=[]
    for i in [0,1,2,3,5]:
        out.append(np.stack([metric(f[ix],g[ix]) for f,g in [(t[:,4],t[:,i]),(z[:,4,0],z[:,i,1]),(z[:,4,1],z[:,i,0])]],axis=1))
    print('links',np.array(out)[:,0],np.percentile(np.array(out)[:,1:],[2.5,97.5],axis=1))
    return np.array(out)
def column():
    d=transport();x,y=d['x'],d['y']
    def series(k,b):
        z=np.diff(d[k].reshape(33,2,len(y),len(x)),axis=0)
        return regionalmean(x,y,z,b)
    a=np.diff(humidity(),axis=0)[:32]
    A=a[:,4,0];B=a[:,2,1]
    c=series('M',(125,32,140,39))[:,0];e=series('M',(105,31,113,37))[:,1]
    u=series('V',(125,28,140,31))[:,0];v=series('V',(105,28,113,31))[:,1]
    ix=np.vstack([np.arange(32),s.block(32,580,3999,5)])
    z=np.stack([metric(f[ix],g[ix]) for f,g in [(A,c),(B,e),(c,e),(A,u),(B,v),(u,v),(A,B)]],axis=1)
    print('column',z[0],np.percentile(z[1:],[2.5,97.5],axis=0))
    return z


def ocean_test():
    h=np.diff(humidity(),axis=0);t=tree(1979,2014)
    X=oceans()[-35:,:2,:2]
    targets=np.column_stack([h[:,4,0],h[:,2,1],t[:,4],t[:,2]])
    ix=np.vstack([np.arange(35),s.block(35,715,3999,5)])
    links=np.stack([corr(targets[ix],X[ix,j,k,None]) for j in [0,1] for k in [0,1]],axis=1)
    print('ocean links',links[0],np.percentile(links[1:],[2.5,97.5],axis=0))
    R=[]
    for j in [0,1]:
        for cols in [[0],[1],[0,1]]:
            a=X[:,j,cols]
            e=targets-operator(a)@targets
            ref=np.zeros_like(targets)
            for i in range(0,35,5):
                k=np.arange(35);ref[i:i+5]=targets[(k<i-1)|(k>i+5)].mean(0)
            skill=100*(1-(e**2).sum(0)/((targets-ref)**2).sum(0))
            R.append([*skill,metric(e[:,0],e[:,1]),metric(e[:,2],e[:,3])])
    print('ocean cv',np.array(R))
    return links,np.array(R)

def ocean_path():
    d=transport();x,y=d['x'],d['y']
    a=np.diff(humidity(),axis=0)[:32]
    n=oceans()[-35:,1,0][:32]
    ix=np.vstack([np.arange(32),s.block(32,580,3999,5)])
    out=[]
    for j,g,box1,box2 in [(0,4,(125,32,140,39),(125,28,140,31)),(1,2,(105,31,113,37),(105,28,113,31))]:
        def series(k,b):
            z=np.diff(d[k].reshape(33,2,len(y),len(x)),axis=0)
            return regionalmean(x,y,z,b)[:,j]
        c=series('M',box1);v=series('V',box2)
        out.append(np.stack([metric(n[ix],f[ix]) for f in [v,c,a[:,g,j]]],axis=1))
    z=np.array(out)
    print('nino pathway',z[:,0],np.percentile(z[:,1:],[2.5,97.5],axis=1))
    return z
