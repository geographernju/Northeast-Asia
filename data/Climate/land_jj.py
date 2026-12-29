from wnp_link import *
from pairwind import pairwind,months2
def site_data():
    out={}
    for file,keys in [('soil',['swvl1','swvl2','swvl3']),('mixed2',['tp'])]:
        with nc.Dataset(inputs.clim/('ERA5/'+file+'.nc')) as d:
            ii=months2(d,1980,2014)
            x,y=[d[q][:].data for q in ['longitude','latitude']]
            for key in keys:
                v=d[key];a,b,c=v.chunking()
                cells={}
                for g in G:
                    p=s.meta.loc[list(s.ids[g])]
                    cells[g]=set((np.abs(y-r.latitude).argmin(),np.abs(x-r.longitude).argmin()) for r in p.itertuples())
                allpts=set.union(*cells.values());raw={}
                for u,w in set((i//b,j//c) for i,j in allpts):
                    pts=[(i,j) for i,j in allpts if i//b==u and j//c==w]
                    m,n=np.min(pts,0);M,N=np.max(pts,0)
                    z=v[ii[0]:ii[-1]+1,m:M+1,n:N+1].filled(np.nan)[ii-ii[0]]
                    for i,j in pts:raw[i,j]=z[:,i-m,j-n]
                mat=np.stack([np.mean([raw[p] for p in sorted(cells[g])],0) for g in G],axis=1)
                assert np.isfinite(mat).all()
                out[key]=mat.reshape(35,2,6).transpose(0,2,1).astype(float)
    return out
@cache
def land():
    d=site_data()
    soil=sum(d['swvl'+str(i+1)]*w for i,w in enumerate([.07,.21,.72]))
    f=flow()
    def region(k,b):
        return regionalmean(f['x'],f['y'],k.reshape(35,2,46,66),b)
    mv=convergence(f)
    loc=[]
    for g in G:
        p=s.meta.loc[list(s.ids[g])]
        x,y=p.longitude.mean(),p.latitude.mean()
        loc.append(region(mv,(x-5,y-3,x+5,y+3)))
    return soil,humidity()[1:],d['tp'],np.stack(loc,1),region(f['V'],(110,25,125,32)),d
def air():
    g=pairwind()
    def area(z,b):return box(z,g['x'],g['y'],b).reshape(35,2)
    return area(g['z'],(120,20,140,30)),area(curl(g),(125,20,150,35)),land()[4]
def pr(x,y,*cov):
    ans=[]
    for i in range(6):
        R=ols(np.column_stack([v[:,i] for v in cov]),cv=False)
        ans.append(metric(R@x[:,i],R@y[:,i]))
    return np.array(ans)
def analysis():
    S,H,P,M,V,d=land()
    st,D=data35()[:2];T=s.X.loc[1980:2014].values
    u,v=S.transpose(2,0,1);a,b=H.transpose(2,0,1);p,q=P.transpose(2,0,1);m,n=M.transpose(2,0,1)
    def gain(y,base,extra,L=5):
        def err(Z):
            return np.array([np.mean((ols(np.stack([z[:,i] for z in Z],axis=1),L=L)@y[:,i])**2) for i in range(6)])
        return 100*(1-err(base+extra)/err(base))
    return locals()
def report():
    z=analysis();u,v,a,b,p,q,m,n,T,D,st,gain=[z[k] for k in 'u v a b p q m n T D st gain'.split()]
    for x in [u,v,a,b,p,q,m,n]:
        print('composite',center(x)[D].mean(0),'neg',(center(x)[D]<0).sum(0),'tree',corr(x,T))
    print('soil vs tree partial',pr(u,T,a,p,b),pr(u,T,b),corr(detrend(u,axis=0),detrend(T,axis=0)))
    print('tree dry',st[D,:2]);print(np.round(np.column_stack([center(k)[D,:2] for k in [u,v,n,b]]),2))
    for L in [3,5,7]:
        for y,base,ex in [(b,[a,p],[u]),(b,[a,p,u],[n]),(T,[b],[u]),(T,[a,p,b],[u]),(T,[b],[n])]:
            print(L,gain(y,base,ex,L).round(1))
    print('no events',corr(u[~D],T[~D]),corr(n[~D],b[~D]))
    print('partial',pr(n,b,a,p,u),pr(n,T,a,p,u))
def robustness():
    z=analysis()
    u,T,n,b,D=[z[k] for k in 'u T n b D'.split()]
    rng=np.random.default_rng(637)
    for L in [3,5,7]:
        ids=((rng.integers(0,35,size=(5000,35//L+1,1))+np.arange(L))%35).reshape(5000,-1)[:,:35]
        r=corr(u[ids],T[ids])
        print('soil tree block',L,np.percentile(np.c_[r[:,:2],r[:,0]-r[:,1]],[2.5,97.5],axis=0))
    from modern_fields import transport
    f=transport()
    raw=f['M'].reshape(33,2,len(f['y']),len(f['x']))[1:]
    mm=[]
    for g in G:
        pt=s.meta.loc[list(s.ids[g])];x,y=pt.longitude.mean(),pt.latitude.mean()
        mm.append(regionalmean(f['x'],f['y'],raw,(x-5,y-3,x+5,y+3))[:,1])
    mm=np.array(mm).T
    print('ERA',corr(mm,n[:32]),corr(mm,b[:32]),corr(mm,T[:32]))

