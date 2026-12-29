"""June G5 and July G3, annual first differences. No June-to-July differencing."""
from seasonal_six import *
from jj_fields import atm,transport
years=np.arange(1951,2015)
def fields(column=False):
    d=transport() if column else atm()
    yrs=np.arange(1962,2012) if column else years
    def diff(k):
        a=d[k]
        return np.diff(a.reshape(len(yrs)+1,2,*a.shape[1:]),axis=0)
    return yrs,d['x'],d['y'],[diff(k) for k in ('MUV' if column else 'ZUV')]
def rh():
    return local6()[:,:,1:3,0]
def regionalmean(x,y,v,bounds):
    w,s,e,n=bounds
    i=(x>=w)&(x<=e);j=(y>=s)&(y<=n)
    z=v[...,j,:][...,i]
    ok=np.isfinite(z).all(axis=(0,1))
    assert ok.mean()>.45,(bounds,ok.mean())
    weights=np.broadcast_to(np.cos(np.deg2rad(y[j]))[:,None],ok.shape)
    return np.average(z[...,ok],axis=-1,weights=weights[ok])
def metric(x,y):
    return (center(x[...,None])*center(y[...,None])).mean(-2)[...,0]
def partial(x,y,q):
    def res(v):
        a=center(v[...,None])
        z=center(q)
        return (a-z@(np.linalg.pinv(z)@a))[...,0]
    return metric(res(x),res(y))
def periods(yr):
    return [yr<1970,yr>1970]
def samples(mask,B=3999):
    i=np.where(mask)[0];return i[np.vstack([np.arange(len(i)),s.block(len(i),457+int(i[0]>10),B,5)])]
def indices():
    a=pd.read_csv(inputs.data/'large scale/03_Monsoon/EASMI_LiJianping_monthly.csv',index_col='year').loc[1951:2014]
    return [np.diff(a[[k+'_Jun',k+'_Jul']].values,axis=0) for k in ['MVPI','DAI']]
def diagnostic():
    h=rh();t=tree(1950,2014)
    a=h[:,4,0];b=h[:,2,1]
    q=np.column_stack([h[:,2,0],h[:,4,1]])
    yr,x,y,(z,u,v)=fields()
    # Fixed geographic boxes, not fitted to correlation maps
    east=regionalmean(x,y,z,(125,20,145,30))
    west=regionalmean(x,y,z,(105,20,125,30))
    south=regionalmean(x,y,v,(110,25,125,32))
    out=[]
    for mask in periods(yr):
        k=samples(mask)
        def r(f,g):return metric(f[k],g[k])
        def p(f,g,d):return partial(f[k],g[k],d[k])
        vals=[r(t[:,4],t[:,2]),r(a,b),r(h[:,4,1],h[:,2,0]),r(a,h[:,2,0]),r(h[:,4,1],b),p(a,b,q),p(t[:,4],t[:,2],np.column_stack([a,b]))]
        if mask[0]:k=samples(mask & (yr>1951))
        short=[r(a,b)]
        for g in indices()+[east-west,south]:
            if len(g)==63:g=np.vstack([np.full(2,np.nan),g])
            short.extend([r(g[:,0],g[:,1]),r(a,g[:,0]),r(b,g[:,1]),p(a,b,g)])
        out.append(np.stack(vals+short,axis=1))
    return np.array(out)
def column_test():
    yr,x,y,(m,u,v)=fields(True)
    h=rh()[yr-1951];a=h[:,4,0];b=h[:,2,1]
    c=regionalmean(x,y,m,(125,32,140,39))[:,0]
    d=regionalmean(x,y,m,(105,31,113,37))[:,1]
    print('M range',np.percentile(m,[0,.5,99.5,100]))
    for mask in periods(yr):
        k=samples(mask)
        z=np.stack([metric(f[k],g[k]) for f,g in [(a,b),(a,c),(c,d),(d,b),(a,d)]],axis=1)
        print('column',z[0],np.percentile(z[1:],[2.5,97.5],axis=0))


def flow(column=False):
    yr,x,y,(z,u,v)=fields(column)
    h=rh()[yr-1951];a=h[:,4,0];b=h[:,2,1]
    g5=regionalmean(x,y,v,(125,28,140,31))
    g3=regionalmean(x,y,v,(105,28,113,31))
    out=[]
    for mask in periods(yr):
        k=samples(mask)
        c=g5[:,0];d=g3[:,1]
        out.append(np.stack([*[metric(f[k],g[k]) for f,g in [(a,c),(c,d),(d,b),(a,d),(a,b)]],partial(a[k],b[k],np.column_stack([c,d])[k])],axis=1))
    return np.array(out)
residual_link=[]
def predict():
    residual_link.clear()
    yr,x,y,(z,u,v)=fields()
    h=rh()
    def flat(A):
        m=(y[:,None]>=20)&(y[:,None]<=50)&(x>=100)&(x<=145)&np.isfinite(A).all(axis=(0,1))
        return A[:,:,m]*np.sqrt(np.cos(np.deg2rad(y[np.where(m)[0]])))
    Z=flat(z);F=np.concatenate([flat(u),flat(v)],axis=-1)
    def cvfit(a,b,L=5,reg=.1):
        # Ridge on area-weighted fields, penalty a fixed fraction of training variance.
        num=den=0;preds=[]
        for i in range(0,len(b),L):
            k=np.arange(len(b));tr=(k<i-1)|(k>i+L);te=(k>=i)&(k<i+L)
            w=a-a[tr].mean(0);o=b-b[tr].mean(axis=0)
            K=w@w[tr].T
            pred=K[te]@np.linalg.solve(K[tr]+np.eye(tr.sum())*np.trace(K[tr])*reg,o[tr])
            num=num+np.sum((o[te]-pred)**2,axis=0);den=den+np.sum(o[te]**2,axis=0);preds.extend(pred+b[tr].mean())
        return 100*(1-num/den),np.array(preds)
    predictors=[h[:,4,0,None],h[:,2,0,None],Z[:,0],F[:,0],Z[:,1],F[:,1]]
    out=[];rng=np.random.default_rng(337)
    for k in periods(yr):
        b=h[k,2,1]
        r=np.fft.rfft(b)
        phase=np.exp(2j*np.pi*rng.random((len(r),3999)))
        phase[0]=1
        if len(b)%2==0:phase[-1]=rng.choice([-1,1],3999)
        bs=np.column_stack([b,np.fft.irfft(r[:,None]*phase,n=len(b),axis=0)])
        skills=[]
        for reg in [.03,.1,.3]:
            for i,w in enumerate(predictors):
                v,pred=cvfit(w[k],bs,reg=reg if i>1 else 1e-8)
                skills.append(v)
                if i==2 and reg==.1:
                    residual_link.append(float(metric(h[k,4,0],b-pred[:,0])))
                    print('G5 vs predicted G3 and residual',metric(h[k,4,0],pred[:,0]),metric(h[k,4,0],b-pred[:,0]))
        skills=np.array(skills)
        p=(1+(skills[:,1:].max(axis=0)>=skills[:,0,None]).sum(1))/4000
        out.append(np.stack([skills[:,0],p]).reshape(2,3,6))
    return np.array(out)
