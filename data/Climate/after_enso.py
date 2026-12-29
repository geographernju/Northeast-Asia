"""1980-2014 annual changes. Predictors trained anew in each block."""
from enso_six import *
base=inputs.data/'large scale'
def ols(x,cv=True,L=5):
    n=len(x);X=np.column_stack((np.ones(n),x))
    if not cv:return np.eye(n)-X@np.linalg.pinv(X)
    A=np.eye(n)
    for i in range(0,n,L):
        k=np.arange(n);tr=(k<i-1)|(k>i+L)
        A[i:i+L,tr]-=X[i:i+L]@np.linalg.pinv(X[tr])
    return A
def indices():
    names=['AO','NAO','EA','EA_WR','WP','EP_NP','PNA','SCA','POL','U200','U850','MVPI','DAI','SASMI','SCSSMI','PDO','IPO','AMO','DMI','IOB','NW Pacific','S Japan']
    out=[]
    for name in names:
        if name in ['NW Pacific','S Japan']:
            out.append(oceans()[-35:,1:3,1 if name=='NW Pacific' else 2]);continue
        tag='EASMI' if name in ['MVPI','DAI'] else name
        f=next(base.rglob(tag+'_*monthly.csv'))
        x=pd.read_csv(f)
        if 'month' in x:
            y=x.pivot(index='year',columns='month',values=x.columns[-1]).loc[1979:2014,[6,7]]
        else:
            prefix=name if name in ['MVPI','DAI'] else 'norm'
            y=x.set_index('year').loc[1979:2014,[prefix+'_Jun',prefix+'_Jul']]
        assert y.shape==(36,2) and np.isfinite(y.values).all() and abs(y.values).max()<90,name
        out.append(np.diff(y.values,axis=0))
    return names,np.stack(out,axis=2)
def inputs6():
    a=oceans()[-35:,1,0,None]
    y=tree(1979,2014)
    v=local6()[-35:]
    h,p,d=[np.column_stack([v[:,i,1 if i==4 else 2,k] for i in range(6)]) for k in range(3)]
    return a,y,h,p,d
def coef(y):return metric(y[...,2],y[...,4])
def local_test(L=5):
    a,y,h,p,d=inputs6()
    m=pd.read_csv(base/'01_Ocean/Nino34_monthly.csv').pivot(index='year',columns='month',values='Nino34')
    winter=(m.loc[1978:2013,12].values+m.loc[1979:2014,[1,2]].sum(axis=1).values)/3
    lag=np.repeat(np.diff(winter)[:,None],6,axis=1)
    ens=np.repeat(a,6,axis=1)
    extras=[[],[lag],[h],[p],[d],[h,d],[h,p,d]]
    def adjust(v,extra,cv=True):
        return np.column_stack([ols(np.column_stack([u[:,i] for u in [ens]+extra]),cv,L)@v[:,i] for i in range(6)])
    z=np.stack([adjust(y,e) for e in extras])
    full=np.stack([adjust(y,e,False) for e in extras])
    skill=100*(1-(z*z).sum(1)/(z[0]*z[0]).sum(0))
    print('L',L,'CV',coef(z),'fit',coef(full),'skill',skill[:,[2,4]],'mean',sync(z))
    print('climate residual r',*[coef(adjust(v,[])) for v in [h,p,d]])
    return z,skill
def scan():
    a,y,h,p,d=inputs6()
    names,x=indices();X=x.reshape(35,-1)
    R=ols(a,False)
    z=center(R@y)
    common=center(z[:,[2,4]].mean(1,keepdims=True))
    target=np.column_stack([z[:,2],z[:,4],common])
    Q=center(R@X)
    r=Q.T@target/35
    null=rotate(common,4999,646)
    mx=abs(center(R@null)[:,:,0]@Q/35).max(1)
    pv=(1+(mx[:,None]>=abs(r[:,2])).sum(0))/5000
    b=ols(a)@y
    e=np.stack([ols(np.column_stack([a,v]))@y for v in X.T])
    skill=100*(1-(e*e).sum(1)/(b*b).sum(0))
    print('name, G3 G5 common P, residual r, skill')
    for k in np.argsort(-abs(r[:,2]))[:10]:
        print(names[k%len(names)],6+k//len(names),r[k],pv[k],coef(e[k]),skill[k,[2,4]])
    return names,r.reshape(2,-1,3),pv.reshape(2,-1),coef(e).reshape(2,-1),skill.reshape(2,-1,6)


def mv():
    names,x=indices()
    return x[:,1,names.index('MVPI'),None]
def extra():
    a,y,h,p,d=inputs6();m=mv();R=ols(a,False);D=ols(np.hstack([a,m]),False)
    print('residual MVPI relationships')
    vals=np.stack([corr(R@m,R@v) for v in [y,h,local6()[-35:,:,2,0],d,local6()[-35:,:,2,2],local6()[-35:,:,2,1]]])
    print(vals)
    print('projected r June vs July')
    rows=[]
    for k in range(4):
        u=local6()[-35:,:,k,:]
        rows.append(np.array([[metric(R@y[:,g],R@u[:,g,j]) for j in [0,2]] for g in [2,4]]))
    print(np.array(rows))
    alt=local6()[-35:,:,2,0]
    test=[[],[m],[h],[alt],[h,alt],[d],[h,d],[h,m],[h,m,d]]
    def stat(al,n=35,L=5,t=y):
        e=np.stack([ols(np.column_stack([a]+[q[:,min(i,q.shape[1]-1)] for q in al])[:n],L=L)@t[:n,i] for i in range(6)],axis=1)
        return e
    for n,L in [(35,5),(35,3),(35,7),(26,5)]:
        e=np.stack([stat(q,n,L) for q in test])
        print(n,L,coef(e),sync(e))
        if n==35 and L==5:
            E=e;S=100*(1-(e*e).sum(1)/(e[0]*e[0]).sum(0));print('MVPI skill',S[1],'pairs',pairs_r(e[0])-pairs_r(e[1]),'G3 G5 skill',S[:,[2,4]])
    for t in nets:
        v=tree(1979,2005,t)
        print('fixed',coef(stat([],26,t=v)),coef(stat([m],26,t=v)))
    def fit(j):
        x=ols(a[j],False);w=ols(np.hstack([a,m])[j],False)
        return [coef(x@y[j]),coef(w@y[j]),*corr(x@m[j],x@y[j])[ [2,4] ]]
    loo=np.array([fit(np.arange(35)!=i) for i in range(35)])
    print('loo',loo.min(0),loo.max(0))
    for j in [slice(0,17),slice(17,None)]:print('split',fit(j))
    u=center(R@y);b=center(u[:,[2,4]].mean(1,keepdims=True))
    print('strongest ocean')
    names,x=indices()
    for j in range(2):print(names[15:],corr(R@x[:,j,15:],b))
    # Joint resampling within the original held-out predictions, conditional on fitted models.
    ix=s.block(35,711,3999,5)
    print('conditional change intervals',np.quantile(np.array([coef(E[0][ix])-coef(v[ix]) for v in E]),[.025,.975],axis=1))
    return vals,E,S

def robustness():
    a,y,h,p,d=inputs6()
    names,x=indices();X=x.reshape(35,-1);m=mv()
    # Choose one predictor using training years only; fit two separate slopes.
    nested=[]
    for pool in [np.arange(X.shape[1]),np.array([i for i in range(X.shape[1]) if i%len(names)>=15])]:
        e=np.zeros_like(y);chosen=[]
        for i in range(0,35,5):
            k=np.arange(35);tr=(k<i-1)|(k>i+5);te=(k>=i)&(k<i+5)
            R=ols(a[tr],False);c=center(R@y[tr][:,[2,4]]).mean(1,keepdims=True)
            idx=pool[np.argmax(abs(corr(c,R@X[tr][:,pool])))]
            chosen.append((names[idx%len(names)],6+idx//len(names)))
            F=np.column_stack([np.ones(35),a,X[:,idx]])
            e[te]=y[te]-F[te]@np.linalg.pinv(F[tr])@y[tr]
        nested.append(e);print('nested',chosen,coef(e),100*(1-(e**2).sum(0)/((ols(a)@y)**2).sum(0)))
    f=s.composite(1979,2014,True)
    fixed=tree(1979,2014,f)
    print('fixed 1979',s.z.loc[1979:2014].dropna(axis=1).columns.tolist())
    out=[]
    for t,A,M in [(y,a,m),(fixed,a,m),(y[:26],a[:26],m[:26]),(y[::2],a[::2],m[::2]),(y[1::2],a[1::2],m[1::2])]:
        out.append([coef(ols(v)@t) for v in [A,np.column_stack([A,M])]])
    print('check',np.array(out))
    # Independent check of differencing using detrended index levels
    m0=pd.read_csv(base/'03_Monsoon/EASMI_LiJianping_monthly.csv',index_col='year').loc[1979:2014,'MVPI_Jul'].values
    A=detrend(np.r_[0.,np.cumsum(a)])[:,None]
    Y=detrend(s.X.loc[1979:2014].values,axis=0)
    R=ols(A,False)
    print('levels',coef(R@Y),coef(ols(np.column_stack([A,detrend(m0)]),False)@Y),corr(R@Y,R@detrend(m0)[:,None]))
    return np.array(out),np.array(nested)

def sst_check():
    a=oceans()[-35:,1,0,None]; R=ols(a,False)
    z=center(R@tree(1979,2014)[:,[2,4]]).mean(1,keepdims=True)
    with nc.Dataset(root/'SST.nc') as d:
        t=d['time'];tt=pd.PeriodIndex([str(i)[:7] for i in nc.num2date(t[:],t.units)],freq='M')
        idx=tt.get_indexer([f'{i}-{m:02d}' for i in range(1979,2015) for m in [6,7]])
        assert idx.min()>=0
        x=d['longitude'][:].data%360;y=d['latitude'][:].data
        j=np.flatnonzero((y>=-35)&(y<=60))
        k=np.argsort(x);k=k[(x[k]>=35)&(x[k]<=285)]
        v=d['sst'][idx[0]:idx[-1]+1,j[0]:j[-1]+1,:].filled(np.nan)[idx-idx[0]][:,:,k].astype(float)
    v[(v<-2)|(v>42)]=np.nan
    v=np.diff(v.reshape(36,2,len(j),len(k)),axis=0)
    good=np.isfinite(v).all(0)&(v.std(0)>1.e-6)
    Q=center(R@v[:,good])
    out=np.full(good.shape,np.nan)
    out[good]=center(z).ravel()@Q/35
    sims=center(R@rotate(z,1999,973))[:,:,0]
    maxima=np.maximum.reduce([np.abs(sims@q/35).max(1) for q in np.array_split(Q,24,axis=1)])
    print('SST peak',np.nanmax(abs(out)),'threshold',np.quantile(maxima,.95),'P',(1+(maxima>=np.nanmax(abs(out))).sum())/2000)
    return x[k],y[j],out,np.quantile(maxima,.95)

