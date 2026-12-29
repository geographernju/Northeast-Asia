"""Six regional first differences. Fixed calendar windows are proxies for seasonal timing."""
from drivers import *
from scipy.stats import false_discovery_control
months=['May','Jun','Jul','Aug']
seasons=['May–Jun','Jul–Aug']
@cache
def local6():
    import met_reader as met
    pts=s.meta.loc[s.keys]
    dates=pd.period_range('1950-01','2014-12',freq='M')
    orig=met.MONTHS
    try:
        met.MONTHS=dates
        raw,cells=met._read(met.CLIM,pts,())
    finally:met.MONTHS=orig
    def load(k):return raw[k].reshape(65,12,-1)[:,4:8]
    def sat(k):
        a=load(k)-273.15
        return np.exp(17.27*a/(237.3+a))
    rh=np.clip(100*sat('d2m')/sat('t2m'),0,100)
    rain=load('tp')*np.array([31,30,31,31])[None,:,None]
    with nc.Dataset(s.DATA/'O/5. Global_Precip_d18O.nc') as d:
        t=d['time']
        tt=pd.PeriodIndex([str(i)[:7] for i in nc.num2date(t[:],t.units)],freq='M')
        idx=tt.get_indexer(dates);assert idx.min()>=0 and (np.diff(idx)==1).all()
        coord=np.column_stack([np.abs(d[k][:].data[:,None]-pts[k].values).argmin(0) for k in ['latitude','longitude']])
        m=d['d18Op'][idx[0]:idx[-1]+1].filled(np.nan).astype(float)
        iso=m[:,coord[:,0],coord[:,1]].reshape(65,12,-1)[:,4:8]
    arr=[]
    for g in G:
        ix=pts.index.get_indexer(s.ids[g])
        def uniq(c):return ix[np.unique(np.asarray(c)[ix],axis=0,return_index=True)[1]]
        j=uniq(cells['ERA'])
        arr.append([rh[:,:,j].mean(2),rain[:,:,j].mean(2),iso[:,:,uniq(coord)].mean(2)])
    out=np.diff(np.array(arr).transpose(2,0,3,1),axis=0)
    assert out.shape==(64,6,4,3) and np.isfinite(out).all()
    return out
@cache
def oceans():
    with nc.Dataset(root/'SST.nc') as d:
        t=d['time'];tt=pd.PeriodIndex([str(i)[:7] for i in nc.num2date(t[:],t.units)],freq='M')
        times=tt.get_indexer([f'{a}-{m:02d}' for a in range(1870,2015) for m in range(5,9)])
        assert times.min()>=0
        x=d['longitude'][:].data%360;y=d['latitude'][:].data
        out=[]
        for a,b,c,h in [(190,-5,240,5),(120,20,160,40),(130,30,145,36)]:
            i=np.flatnonzero((x>=a)&(x<=c));j=np.flatnonzero((y>=b)&(y<=h))
            z=d['sst'][:times.max()+1,j[0]:j[-1]+1,i[0]:i[-1]+1].filled(np.nan)[times].astype(float)
            z[(z<-2)|(z>42)]=np.nan
            out.append(np.diff(box(z,x[i],y[j],(a,b,c,h)).reshape(145,4),axis=0))
    return np.stack(out,axis=-1)
def corr(x,y):return (center(x)*center(y)).mean(-2)
def cv(x,t,L=5):
    # x: year, group, predictors. Withhold contiguous blocks and adjacent differences.
    n=len(t);pred=np.zeros_like(t);ref=np.zeros_like(t)
    for i in range(0,n,L):
        k=np.arange(n);tr=(k<i-1)|(k>i+L);te=(k>=i)&(k<i+L)
        A=np.concatenate([np.ones((*x.shape[:2],1)),x],axis=-1).transpose(1,0,2)
        b=np.linalg.pinv(A[:,tr])@t[tr].T[:,:,None]
        pred[te]=(A[:,te]@b)[:,:,0].T
        ref[te]=t[tr].mean(0)
    return 100*(1-((t-pred)**2).sum(0)/((t-ref)**2).sum(0)),pred
def phasefit(n=44):
    t=tree(2014-n,2014);x=local6()[-n:,:,:,:][:,:,:,[0,2]]
    return np.stack([cv(v,t)[0] for v in [*x.transpose(2,0,1,3),x[:,:,:2].mean(2),x[:,:,2:].mean(2),x.mean(2)]])
def field(x,y,B=4999):
    # Each column aligned to the corresponding response. Common random phases preserve dependence.
    u=center(x);v=center(y);r=(u*v).mean(0)
    null=phases(u,B)
    peak=np.max(abs(np.einsum('bik,ik->bk',null,v)/len(u)),axis=1)
    return r,(1+(peak[:,None]>=abs(r)).sum(0))/(B+1)
def local_r():
    t=tree(1970,2014);x=local6()[-44:]
    r,p=field(np.repeat(t,12,axis=1),x.reshape(44,-1))
    return r.reshape(6,4,3),p.reshape(6,4,3)
def remote_r():
    x=local6()[-44:];o=oceans()[-44:]
    # Max statistic across both SST domains, six groups, four months and three fields.
    flat=np.broadcast_to(o[:,None,:,None,:2],(*x.shape,2)).reshape(44,-1)
    r,p=field(flat,np.repeat(x.reshape(44,-1),2,axis=1),2999)
    return r.reshape(6,4,3,2),p.reshape(6,4,3,2)

def windows(a):
    return [a[:,:,i,:] for i in range(4)]+[a[:,:,:2].mean(2),a[:,:,2:].mean(2),a.mean(2)]
def checks():
    t=tree(1950,2014)
    h=local6()[:,:,:,0]
    mat=np.stack([corr(np.repeat(t[m,:,None],4,axis=2).reshape(len(t[m]),-1),h[m].reshape(len(t[m]),-1)).reshape(6,4) for m in [slice(0,19),slice(20,42),slice(42,None),slice(20,None)]])
    z=np.concatenate([t[-44:,:,None],h[-44:]],axis=2)
    ii=s.block(44,71,4999,5)
    u=z[ii]
    u=(u-u.mean(1,keepdims=True))/u.std(1,keepdims=True)
    rr=(u[:,:,:,:1]*u[:,:,:,1:]).mean(1)
    return mat,(rr.argmin(2)[:,:,None]==np.arange(4)).mean(0)
def signals():
    t=tree(1970,2014);x=local6()[-44:,:,:,:][:,:,:,[0,2]]
    return t, [cv(w,t)[1] for w in windows(x)]
def proj(o,t,L=5):
    # Cross-validated projection of increments with zero intercept; no shared omitted-block mean.
    pred=np.zeros_like(t)
    for a in range(0,len(t),L):
        tr=(np.arange(len(t))<a-1)|(np.arange(len(t))>a+L)
        pred[a:a+L]=o[a:a+L]@np.linalg.lstsq(o[tr],t[tr],rcond=None)[0]
    return pred
def stage_sst(o):
    return [o[:,:2].mean(1),o[:,2:].mean(1),o.mean(1)]
def hist(a,b,f=nets[0],domain=1,L=5):
    t=tree(a,b,f)
    o=oceans()[a-1870:b-1870][:,:,[0,domain]]
    x,y,z=stage_sst(o)
    predictors=[x,y,z,z[:,0:1],z[:,1:2],np.column_stack([x,y])]
    return np.stack([t]+[t-proj(w,t,L) for w in predictors])
def shifts(start=1870,end=2014,f=nets[0],domain=1,L=5):
    def fit(a,b):
        v=hist(a,b,f,domain,L)
        ix=s.block(b-a,170+b,2999,5)
        return np.c_[sync(v),sync(v[:,ix])]
    before=fit(start,1969);after=fit(1970,end)
    rise=after-before
    return before[:,0],after[:,0],rise,rise[0]-rise
def cross():
    t,pred=signals()
    out=[]
    for o in stage_sst(oceans()[-44:]):
        out.append(np.array([center(o).T@center(u)/44 for u in [t,t-pred[4],t-pred[5]]]))
    return np.array(out)
def recent(f,stop):
    t=tree(1970,stop,f)
    x=local6()[20:20+len(t)][:,:,:,[0,2]]
    return np.stack([t]+[t-cv(w,t)[1] for w in windows(x)])
def reduce_sync(z):
    ix=s.block(z.shape[1],125,2999,5)
    m=np.c_[sync(z),sync(z[:,ix])]
    delta=m[0]-m
    return m[:,0],delta[:,0],np.quantile(delta[:,1:],[.025,.975],axis=1)
def modern_shift():
    t=tree(1950,2014)
    w=windows(local6()[:,:,:,[0,2]])
    v=np.stack([t]+[t-cv(z,t)[1] for z in w])
    yr=np.arange(1951,2015)
    def compare(i):
        def run(ix):
            z=v[:,ix]
            b=s.block(len(yr[ix]),502+ix.sum(),2999,5)
            return np.column_stack([sync(z),sync(z[:,b])])
        return run(yr>i)-run(yr<i)
    return np.stack([compare(k) for k in (1970,1975,1980)])
def attribution():
    t=tree(1950,2014);x=local6()
    z=x[:,:,2,:][:,:,[0,2]]
    predictors=[x[:,:,1,:][:,:,[0,2]],z[:,:,:1],z[:,:,1:],z]
    v=np.stack([t,x[:,:,1,0],z[:,:,0],z[:,:,1]]+[t-cv(w,t)[1] for w in predictors])
    def stats(m):
        y=v[:,m]
        j=s.block(y.shape[1],712+y.shape[1],3999,5)
        return np.column_stack([sync(y),sync(y[:,j])])
    return stats(slice(0,19)),stats(slice(20,None))
