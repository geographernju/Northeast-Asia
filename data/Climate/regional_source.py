from land_jj import *
import met_reader as met
@cache
def rawsource():
    pts=s.meta.loc[s.keys];dates=pd.period_range('1970-01','2014-12',freq='M')
    old=met.MONTHS
    try:
        met.MONTHS=dates
        raw,cells=met._read(met.CLIM,pts,())
    finally:met.MONTHS=old
    def sat(k):
        t=raw[k]-273.15
        return np.exp(17.27*t/(237.3+t))
    rh=np.clip(100*sat('d2m')/sat('t2m'),0,100)
    rain=raw['tp']*np.array(dates.days_in_month)[:,None]
    with nc.Dataset(s.DATA/'O/5. Global_Precip_d18O.nc') as d:
        t=d['time'];tt=pd.PeriodIndex([str(i)[:7] for i in nc.num2date(t[:],t.units)],freq='M')
        idx=tt.get_indexer(dates);assert idx.min()>=0 and (np.diff(idx)==1).all()
        coord=np.column_stack([np.abs(d[k][:].data[:,None]-pts[k].values).argmin(0) for k in ['latitude','longitude']])
        iso=d['d18Op'][idx[0]:idx[-1]+1].filled(np.nan)[:,coord[:,0],coord[:,1]].astype(float)
    with nc.Dataset(met.CLIM/'ERA5/soil.nc') as d:
        t=d['valid_time'];tt=pd.PeriodIndex([str(i)[:7] for i in nc.num2date(t[:],t.units)],freq='M')
        ii=tt.get_indexer(dates);assert ii.min()>=0 and (np.diff(ii)==1).all()
        ij=np.asarray(cells['ERA'])
        for j,k in enumerate(['latitude','longitude']):assert np.array_equal(ij[:,j],np.abs(d[k][:].data[:,None]-pts[k].values).argmin(0))
        soil=np.zeros_like(rh)
        for k,w in enumerate([.07,.21,.72]):
            v=d['swvl'+str(k+1)];_,b,c=v.chunking()
            for u,z in set(map(tuple,ij//[b,c])):
                sel=np.where(((ij//[b,c])==[u,z]).all(1))[0]
                i,j=ij[sel].T
                chunk=v[ii[0]:ii[-1]+1,i.min():i.max()+1,j.min():j.max()+1].filled(np.nan)
                soil[:,sel]+=w*chunk[:,i-i.min(),j-j.min()]
    out=[]
    for g in G:
        ix=pts.index.get_indexer(s.ids[g])
        def uniq(c):return ix[np.unique(np.asarray(c)[ix],axis=0,return_index=True)[1]]
        e=uniq(ij)
        out.append([a[:,e].mean(1) for a in [rh,rain,soil]]+[iso[:,uniq(coord)].mean(1)])
    out=np.array(out).transpose(1,2,0).reshape(4,45,12,6)
    assert np.isfinite(out).all()
    return out
@cache
def dataset(start=1980):
    H,P,S,I=rawsource()[:,start-1970:]
    def win(x,j=0):return np.column_stack([x[:,(5 if g=='G5' else 6)+j,i] for i,g in enumerate(G)])
    def weighted(lo,hi):
        return sum(win(P*I,k) for k in range(lo,hi+1))/sum(win(P,k) for k in range(lo,hi+1))
    Y=np.arange(start,2015);T=s.X.loc[start:2014].values
    st,ev=classify(s.X);st=st[-len(Y):];D=ev[-len(Y):,0].astype(bool)
    return dict(Y=Y,T=T,st=st,D=D,H=win(H),S=win(S,-1),I=win(I),A=weighted(-2,-1),W=weighted(-2,0),P=win(P),B=win(P,-1),J=win(H,-1),K=win(I,-1))
def skill(t,x,L=5):
    return np.column_stack([ols(np.column_stack([a[:,i] for a in x]) if x else np.empty((len(t),0)),L=L)@t[:,i] for i in range(6)])
def cvstat(t,x,L=5):
    return 100*(1-(skill(t,x,L)**2).sum(0)/(skill(t,[],L)**2).sum(0))
def inspect_src(start):
    d=dataset(start)
    t,h,u,i,a,w=[d[k] for k in 'THSIAW']
    for key in 'HSIAWK':
        print(key,corr(d[key],t))
    for key in 'SIAWK':
        print('partial',key,pr(d[key],t,h,*([u] if key!='S' else [w])))
    for ks in ['H','HS','HI','HA','HW','HSI','HSA','HSW']:
        print(ks,cvstat(t,[d[k] for k in ks]).round(1))
    D=d['D']
    print(d['Y'][D])
    print(np.stack([center(d[k])[D,0] for k in 'THSIAWK'],1))
    print('avg',np.stack([center(d[k])[D].mean(0) for k in 'THSIAW']))
def held(start=1980):
    d=dataset(start);D=d['D'];tr=~D
    Z={k:center(d[k]) for k in 'THSI'}
    t=Z['T'];X=np.stack([Z[k] for k in 'HSI'],2)
    parts=[];pred=[];rh=[]
    for i in range(6):
        A=np.column_stack([np.ones(len(t)),X[:,i]])
        b=np.linalg.lstsq(A[tr],t[tr,i],rcond=None)[0]
        parts.append((A[D,1:]-A[tr,1:].mean(0))*b[1:])
        pred.append(A[D]@b)
        rh.append(A[D,:2]@np.linalg.lstsq(A[tr,:2],t[tr,i],rcond=None)[0])
    return np.stack(parts,1),np.array(pred).T,np.array(rh).T,t[D]
def extra():
    for start in [1980,1970]:
        d=dataset(start);D=d['D'];t,h,u,i=[d[k] for k in 'THSI'];g=D&(d['st'][:,0]>0)
        print(start,'G1 means',[(k,center(d[k])[g,0].mean()) for k in 'THSI'])
        print('pr S',pr(u,t,h,i),'pr I',pr(i,t,h,u))
        for L in [3,5,7]:
            print('gain',L,cvstat(t,[h,u,i],L)-cvstat(t,[h],L))
        c,v,f,r=held(start)
        print('parts',c.mean(0).T,'pred',v.mean(0),'obs',r.mean(0))
        print('G1 event',np.c_[r[:,0],f[:,0],v[:,0]])
        print('RMSE',*[np.mean((m-r)**2,axis=0)**.5 for m in [f,v]])
        print('G1 no events',pr(u[~D],t[~D],h[~D],i[~D]),pr(i[~D],t[~D],h[~D],u[~D]))
        print('RH neg',((center(h)[D]<0)&(d['st'][D]>0)).sum(1),d['st'][D])
        print('all dry',np.array([center(d[k])[d['st']>0].mean() for k in 'HSI']))
def blockfit(start=1980,ks='HSI',L=5):
    d=dataset(start);t=d['T']
    pred=t-skill(t,[d[k] for k in ks],L)
    return (pred-t.mean(0))/t.std(0)
def sync_check(start=1980):
    d=dataset(start);D=d['D'];t=d['T'];Z=center(t)
    thr=(np.quantile(s.X.loc[1900:].values,.75,axis=0)-t.mean(0))/t.std(0)
    def stat(y):return np.corrcoef(y.T)[np.triu_indices(6,1)].mean()
    print('obs',stat(Z),thr)
    for ks in ['H','HS','HI','HSI','HSW']:
        r=blockfit(start,ks);g=D&(d['st'][:,0]>0)
        print(ks,'full',stat(r),stat(Z-r),'event est',r[D].mean(0),'count',(r[D]>=thr).sum(1),'G1',r[D,0],np.sqrt(np.mean((Z[D]-r[D])**2,0)),np.sqrt(np.mean((Z[g,0]-r[g,0])**2)))
    for key in 'HSI':
        print(key,center(d[key])[D].round(1))
def eventcheck(start=1980):
    d=dataset(start);D=d['D'];t=d['T']
    thr=(np.quantile(s.X.loc[1900:].values,.75,axis=0)-t.mean(0))/t.std(0)
    for ks in ['H','HS','HI','HSI']:
        r=blockfit(start,ks);c=(r>=thr).sum(1);k=c>=4
        print(start,ks,'hits',d['Y'][D&k],'false',d['Y'][~D&k],'r',metric(c,(d['st']>0).sum(1)))
    Q=(d['st']>0)
    print('other 3+',d['Y'][Q[:,1:].sum(1)>=3])
    for key in 'HSI':
        print(key,'dry case mean',np.array([center(d[key])[D&Q[:,i],i].mean() for i in range(6)]))
    print('case counts',Q[D].sum(0),'RH',((center(d['H'])[D]<0)&Q[D]).sum(0))
    print('g1 S only and annual R and partial')
    for k in ['H','S','I']:
        print(k,pr(d[k],t,*[d[j] for j in 'HSI' if k!=j]))
    for k in 'HSI':
        print('diff',k,corr(np.diff(d[k],axis=0),np.diff(t,axis=0)))
    print('comp',np.stack([np.array([center(d[key])[D&Q[:,i],i].mean() for i in range(6)]) for key in 'HSI']))
def support_check():
    d=dataset();Y=d['Y'];c=s.cnt.loc[Y]
    print(c.loc[d['D']|((c<2).any(axis=1).values)])
    print('g1 counts',c.G1.values)
    for mask in [c.G1.values==5,c.G1.values>=2,Y<=2011]:
        t,h,u,i=[d[k][mask] for k in 'THSI']
        print('support',mask.sum(),pr(u,t,h,i)[0],pr(i,t,h,u)[0],cvstat(t,[h,u,i])[0],cvstat(t,[h])[0])
    print('threshold distance',(center(d['T'])[d['D'],0]-(s.X.loc[1900:,'G1'].quantile(.75)-d['T'][:,0].mean())/d['T'][:,0].std()))
    for k in 'HSI':
        print(k,'without 2014',center(d[k])[(d['D']&(d['st'][:,0]>0)&(Y<2014)),0].mean())

