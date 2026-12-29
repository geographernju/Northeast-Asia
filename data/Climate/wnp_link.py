"""All anomalies relative to 1980-2014. Regional masks and winter labels from Fig 12.
Z500 western flank and 5880 area are regional diagnostics, not an official index."""
from enso_stages import *
from wnp_grid import grid_data,sample
from scipy.signal import detrend
def an(v):
    return v-v.mean(0)
@cache
def tropics():
    with nc.Dataset(root/'SST.nc') as d:
        x,y=d['longitude'][:].data%360,d['latitude'][:].data
        j=np.argsort(x);x=x[j]
        ix=sample(d,'time')
        sea=d['sst'][ix.min()-3:ix.max()+1].filled(np.nan).astype(float)[:,:,j]
        sea[(sea<-2)|(sea>42)]=np.nan
        a=ix-ix.min()+3
        sst=sea[a];spring=(sea[a-3]+sea[a-2]+sea[a-1])/3.
    with nc.Dataset(base/'04_Hydroclimate/olr.mon.mean.nc') as d:
        lon,lat=d['lon'][:].data,d['lat'][:].data
        ix=sample(d,'time');olr=d['olr'][ix].filled(np.nan).astype(float)
    return x,y,sst,spring,lon,lat,olr
def meanbox(a,b):
    return box(a,grid_data()['x'],grid_data()['y'],b)
def curl(f):
    lat=np.radians(f['y']);lon=np.radians(f['x'])
    co=np.cos(lat[:,None])
    return 1e6*(np.gradient(f['v'],lon,axis=-1)-np.gradient(f['u']*co,lat,axis=-2))/(6371000*co)
def phase_diff(a):
    de,dc,d,o=eventsets()
    return sum((k&d).sum()/d.sum()*(a[k&d].mean(0)-a[k&o].mean(0)) for k in [de,dc])
@cache
def series():
    x,y,sst,spr,lon,lat,olr=tropics()
    f=grid_data();a=f['z'];u=f['u'];v=f['v']
    sea=lambda r:an(box(sst,x,y,r))
    io=(40,-20,100,20);npac=(190,-5,240,5)
    n=sea(npac);i=sea(io);si=an(box(spr,x,y,io))
    st,dry,wet,count,idx,h=data35()
    print('Nino match',metric(n,idx[:,0]));assert metric(n,idx[:,0])>.99
    j=(f['y']>=10)&(f['y']<=35);k=(f['x']>=110)&(f['x']<=160)
    area=meanbox((a>=5880).astype(float),(110,10,160,35))*100
    west=np.array([f['x'][k][(row[j][:,k]>=5880).any(0)].min(initial=161) for row in a])
    print('5880 edge',west)
    ivt=flow()
    gate=regionalmean(ivt['x'],ivt['y'],ivt['V'].reshape(35,2,46,66),(110,25,125,32))[:,0]
    gyre=(125,20,150,35)
    Z=meanbox(a,(120,20,140,30));c=meanbox(curl(f),gyre)
    cols=[n,i,si,n-i,sea((125,10,155,25)),box(olr,lon,lat,(160,-5,210,10)),box(olr,lon,lat,(120,10,150,25)),box(olr,lon,lat,gyre),Z,area,c,meanbox(v,(110,25,125,32)),gate,h.mean(1),count[:,0]]
    names=['N34','IO','IOspring','N-IO','WNP SST','OLR eq','OLR trop','OLR subtrop','H','A','curl','V850','IVT','RH','dry']
    arr=np.column_stack(cols)
    assert np.isfinite(arr).all()
    return pd.DataFrame(arr,index=years,columns=names)
def stats_wnp():
    df=series();dev,dec,hit,miss=eventsets()
    y=an(df.values);z=center(y)
    print(df.columns.tolist())
    print('raw diffs',phase_diff(y))
    stratified(z[:,:13])
    for k in [dev&hit,dev&miss,dec&hit,dec&miss]:
        print(years[k],z[k].mean(0))
    print('r targets H curl IVT dry',np.corrcoef(z.T)[:,[8,10,12,14]])
    print('by year',df.loc[dev|dec,['N34','IO','H','A','curl','IVT','dry']].round(2).to_string())
    for i in [0,1]:
        R=ols(z[:,[1-i]],False)
        print('partial',i,corr(R@z[:,i:i+1],R@z))


def evaluate_wnp():
    df=series();z=center(df.values)
    dev,dec,hit,miss=eventsets()
    obs=df.iloc[:,[0,1,5,8,10,12,14]]
    print('events anomalies',pd.DataFrame(an(obs.values),columns=obs.columns,index=years).loc[dev|dec].round(2))
    print('all annual mean',df.mean().values)
    # Compare held-out estimates of extent (number of dry regions) and cyclonic anomalies.
    models=[[0],[1],[0,1],[0,2],[5],[8],[10],[0,8],[0,10],[5,8],[5,10],[0,1,8],[0,1,10],[0,12]]
    for L in [3,5,7]:
        t=z[:,[14,10]]
        def loss(v):
            return ((ols(v,L=L)@t)**2).sum(0)
        ref=loss(np.empty((35,0)))
        v=100*(1-np.stack([loss(z[:,q]) for q in models])/ref)
        print('skill',L,v[:,0].round(1))
        if L==5:skills=v[:,0];print('curl pred',v[[0,1,2,3,4],1])
    print('correlations',np.corrcoef(z[:,[0,1,5,8,10,12,14]].T))
    print('ratios')
    for idx in [8,10,12]:
        a=z[:,0]>0;b=z[:,idx]>0
        for k in [a&b,a&~b,~a&b,~a&~b]:
            print(idx,k.sum(),hit[k].sum(),df.dry.values[k].mean())
    print('partials')
    for idx in [0,5,8,10]:
        r=ols(z[:,[idx]],False)
        print(idx,corr(r@z[:,14:15],r@z[:,[0,1,5,8,10,12]]))
    return skills

def checks():
    df=series();z=center(df.values)
    u=grid_data()
    groups=eventsets()
    print('columns June N34, IO,OLR, WPSH, area, cyclonic, IVT, count')
    for j in [0,1,5,8,9,10,12,14]:
        x=df.values[:,j]
        print(df.columns[j],phase_diff(x),[np.mean(an(x)[k]) for k in groups[2:]])
    for v in [z,detrend(z,axis=0)]:
        print('June warm vs cyclonic & IO vs extent',metric(v[:,0],v[:,10]),metric(v[:,1],v[:,-1]))
    for y in [nets[0],nets[1],nets[2]]:
        st,_=classify(y)
        out=(st[y.index>=1980]>0).sum(1)
        print('extent check',corr(out[:,None],z[:len(out),[0,1,5,8,10,12]]))
    for r in [(115,20,135,30),(120,20,140,30),(125,20,145,30)]:
        idx=meanbox(u['z'],r)
        print('height',r,phase_diff(idx),corr(idx[:,None],z[:,[10,12,14]]))
    x,y,sst,_,_,_,_=tropics()
    for r in [(40,-20,100,20),(50,-10,100,10),(50,0,100,20)]:
        idx=box(sst,x,y,r)
        print('IO',r,phase_diff(idx),corr(idx[:,None],z[:,[8,10,14]]))
    a,e=classify(nets[0])
    # Hold out one entire warm event, including multi-year 1986-1988 and 2014.
    for cols in [[0],[0,1],[0,8],[0,12]]:
        score=[];ref=[]
        for start,end in [(1982,1983),(1986,1988),(1991,1992),(1994,1995),(1997,1998),(2002,2003),(2004,2005),(2006,2007),(2009,2010),(2014,2014)]:
            train=(years<start-1)|(years>end+1)
            test=(years>=start)&(years<=end)&(groups[0]|groups[1])
            X=np.column_stack([np.ones(35),z[:,cols]])
            T=z[:,-1];pred=X[test]@np.linalg.pinv(X[train])@T[train]
            score.extend((T[test]-pred)**2);ref.extend((T[test]-T[train].mean())**2)
        print('warm event skill',cols,100*(1-sum(score)/sum(ref)))
