"""Event states, not first differences. Meteorological analyses restricted to 1980-2014."""
from pc1_events import classify,nets
from modern_jj import humidity,regionalmean,metric,transport
from event_flow import flow,convergence
from after_enso import ols,base
from seasonal_six import *
years=np.arange(1980,2015)
@cache
def data35():
    st,ev=classify(nets[0]);st=st[-35:];ev=ev[-35:]
    dry,wet=ev[:,0].astype(bool),ev[:,1].astype(bool)
    n=pd.read_csv(base/'01_Ocean/Nino34_monthly.csv').pivot(index='year',columns='month',values='Nino34').loc[1980:2014,6]
    tab=pd.read_csv(base/'03_Monsoon/EASMI_LiJianping_monthly.csv',index_col='year').loc[1980:2014]
    x=center(np.column_stack([n,tab.MVPI_Jul,tab.DAI_Jul]))
    h=humidity()[1:];h=center(np.column_stack([h[:,g,0 if g==4 else 1] for g in range(6)]))
    counts=np.column_stack([(st>0).sum(1),(st<0).sum(1)])
    assert np.array_equal(dry,counts[:,0]>=4) and np.array_equal(wet,counts[:,1]>=4)
    assert np.isfinite(x).all()
    return st,dry,wet,counts,x,h
def boxes(d,k,n):
    raw=d[k].reshape(-1,2,len(d['y']),len(d['x']))[-n:]
    out=[]
    for g in G:
        p=s.meta.loc[list(s.ids[g])];x,y=p.longitude.mean(),p.latitude.mean()
        b=(x-5,y-7,x+5,y-4) if k=='V' else (x-5,y-3,x+5,y+3)
        out.append(regionalmean(d['x'],d['y'],raw,b)[:,0 if g=='G5' else 1])
    return np.column_stack(out)
@cache
def flows():
    f=flow();d=dict(f,M=convergence(f))
    col=transport()
    results=[]
    for k in ['V','M']:
        v=boxes(d,k,35);r=boxes(col,k,32)
        print(k,'vs ERA column',corr(v[:32],r))
        results.append(center(v))
    return results
def association():
    st,d,w,t,x,h=data35()
    v,c=flows()
    X=np.column_stack([x,h.mean(1),v.mean(1),c.mean(1)])
    ix=np.vstack([np.arange(35),s.block(35,792,4999,4)])
    a=center(t[ix]);b=center(X[ix])
    r=np.swapaxes(a,1,2)@b/35
    delta=r.sum(1)
    print('extent correlations',r[0], 'asymmetry 95%',np.nanquantile(delta[1:],[.025,.975],axis=0))
    print('event means',X[d].mean(0),X[w].mean(0),X[~(d|w)].mean(0))
    print('individual',np.column_stack([years[d|w],X[d|w]]))
    print('all dry and wet RH',h[d].mean(0),h[w].mean(0))
    for k in [d,w]:
        print('north / convergence',v[k].mean(0),c[k].mean(0))
    print('drivers and mediators',corr(X[:,:1],X[:,3:]),corr(X[:,1:2],X[:,3:]))
    ref=ols(np.empty((35,0)))@t
    skill=[]
    for var in [x[:,:1],x[:,1:2],x[:,:2],x[:,[0,2]],X[:,4:6],X[:,3:4]]:
        e=ols(var)@t
        skill.append(100*(1-(e*e).sum(0)/(ref*ref).sum(0)))
    print('skill',np.array(skill))
    for masks in [d,w]:
        aa=X[masks]
        print('leave one out',np.stack([np.delete(aa,i,axis=0).mean(0) for i in range(len(aa))]))
    return X,r,np.array(skill)
def historical():
    out=[]
    for net in nets:
        state,_=classify(net);periods=[]
        for mask in [(net.index>=1900)&(net.index<1970),net.index>=1970]:
            a=state[mask];n=len(a)
            shifts=np.random.default_rng(971+n).integers(n,size=(9999,1,6))
            z=a[(np.arange(n)[None,:,None]+shifts)%n,np.arange(6)]
            rows=[]
            for sign in [1,-1]:
                freq=100*((a==sign).sum(1)>=4).mean()
                sim=100*((z==sign).sum(2)>=4).mean(1)
                # Exact expectation under independent random rotations
                p=np.array([1.])
                for f in (a==sign).mean(0):p=np.convolve(p,[1-f,f])
                rows.append([freq,100*p[4:].sum(),(1+(sim>=freq).sum())/10000])
            periods.append(rows)
        out.append(periods)
    print('obs expected p',np.array(out))
    return np.array(out)


def robustness():
    from scipy.signal import detrend
    st,d,w,t,x,h=data35()
    print('detrended',corr(detrend(t,axis=0),detrend(x[:,0,None],axis=0)))
    def count(u):return np.column_stack([(u>0).sum(1),(u<0).sum(1)])
    print('dry wet counts leave one out')
    for v in [x[:,0],x[:,1]]:
        r=np.array([corr(t[years!=j],v[years!=j,None]) for j in years])
        print(r.min(0),r.max(0))
    # Bootstrap signed difference r(dry,Nino) - r(wet,-Nino).
    for q,ref in [(.20,1900),(.25,1900),(.30,1900),(.25,1980)]:
        u=classify(nets[0],q=q,ref=ref)[0][-35:]
        print(q,ref,corr(count(u),x[:,:1]),(count(u)>=4).sum(0))
    for f in nets:
        u=classify(f)[0][f.index>=1980]
        print('counts 1980-2005',corr(count(u[:26]),x[:26,:1]))
    print('mean annual dry/wet count by SST sign',t[x[:,0]>0].mean(0),t[x[:,0]<=0].mean(0))
    print('event coverage')
    for k in [years<1998,years>=1998]:
        print(corr(t[k],x[k,:1]))
    for sign in [1,-1]:
        print('state',sign,'Nino',corr((st==sign)*1.,x[:,:1]),'MVPI',corr((st==sign)*1.,x[:,1:2]))
    # Recompute within-period quartiles to isolate timing from shifts in the marginal distributions.
    for f in [nets[0].loc[1900:1969],nets[0].loc[1970:]]:
        print('within-period',classify(f)[1].sum(0))
    for cut in [1900,1970]:
        z=classify(nets[0])[0][(nets[0].index>=cut)&(nets[0].index< (1970 if cut==1900 else 2015))]
        print(cut,'marginal dry/wet',(z==1).mean(0),(z==-1).mean(0))

def partial_checks():
    st,d,w,t,x,h=data35()
    v,c=flows()
    m=np.column_stack([v.mean(1),c.mean(1),h.mean(1)])
    for u in [x[:,1:2],m[:,:2],m[:,2:],m]:
        R=ols(u,False)
        print('Niño 3.4 conditional correlations',corr(R@x[:,:1],R@t))
    print('RH with transport and convergence',corr(m[:,2:],m[:,:2]))
    for i in [0,1]:
        R=ols(x[:,[1-i]],False)
        print(i,corr(R@x[:,i:i+1],R@t),corr(R@x[:,i:i+1],R@m),corr(R@x[:,i:i+1],R@h))
    for k in [d,w]:
        for key in ['V','M']:
            y=center(boxes(transport(),key,32))
            print('ERA column',key,y[k[:32]].mean(1))
