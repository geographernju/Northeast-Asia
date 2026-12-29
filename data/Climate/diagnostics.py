'''Within-region diagnostics for projected tree-ring PC1.'''
from hydroclimate import *

def fixed_series():
    observed=X.loc[1900:2005]
    anchor=composite(1900,2005,True)
    n=[len(z.loc[1900:2005,ids[g]].dropna(axis=1).columns) for g in G]
    return observed,anchor,n,(norm(observed)*norm(anchor)).mean(0)

def omissions():
    v=variables()
    res=[]
    for i,g in enumerate(G):
        a=z.loc[1970:2014,ids[g]]
        for k in ids[g]:
            short=project(a.drop(columns=k),loads[g]).dropna()
            ix=short.index-1970
            totals=[]
            for climate in ('RH','d18Op'):
                x=norm(v[climate][ix,i][:,None])[:,0]
                r1=x@norm(X.loc[short.index,g].values[:,None])[:,0]/len(ix)
                r2=x@norm(short.values[:,None])[:,0]/len(ix)
                totals.append((r1,r2))
            res.append((g,k,len(ix),*totals))
    return res

def byseason():
    raw=seasonal()
    out=[]
    for season in ['6–7','5–8','May–Sep']:
        x=norm(X.loc[1970:2014])
        vals=[x]
        for key in ['RH','d18Op']:
            t=raw[(raw.window==season)&(raw.variable==key)]
            vals.append(norm(t.pivot(index='year',columns='group',values='climate').loc[1970:2014,G]))
        m=metrics(np.stack(vals,-1))
        out.append(np.c_[m[:,:3],m[:,3],100*(m[:,0]**2+m[:,1]**2)-m[:,3]])
    return np.stack(out,axis=-1)

def coefficients():
    v=variables()
    a=np.stack([v[k] for k in ('Index','RH','d18Op')],axis=-1)
    def solve(arr):
        arr=standard(arr,1).swapaxes(1,2)
        y=arr[:,:,:,0:1];u=arr[:,:,:,1:]
        beta=(np.linalg.pinv(u)@y)[:,:,:,0]
        total=1-np.mean((y-u@beta[:,:,:,None])**2,axis=(2,3))
        marginal=(u*y).mean(2)**2
        lmg=.5*(marginal+total[:,:,None]-marginal[:,:,::-1])
        np.testing.assert_allclose(lmg.sum(-1),total,atol=1e-10)
        return np.concatenate([beta,lmg*100],axis=-1)
    return solve(a[None])[0],*np.percentile(solve(a[block(45,183,4000,4)]),[2.5,97.5],axis=0)

def crossval():
    # Contiguous test blocks, refitting the trend and coefficients in training data.
    # Input climate series are linearly detrended over the analysis period.
    # A training-only intercept and trend remove this affine transformation.
    v=variables()
    obs=X.loc[1970:2014,G].values
    n=len(obs);t=np.linspace(-1,1,n)
    testsets=np.array_split(np.arange(n),5)
    output=[]
    for keys_ in [[],['RH'],['d18Op'],['RH','d18Op'],['RH','d18Op','SPEI-1']]:
        fit=np.full_like(obs,np.nan)
        for j in range(6):
            design=np.column_stack([np.ones(n),t]+[v[k][:,j] for k in keys_])
            for test in testsets:
                train=np.setdiff1d(np.arange(n),test)
                fit[test,j]=design[test]@np.linalg.lstsq(design[train],obs[train,j],rcond=None)[0]
        assert np.isfinite(fit).all()
        output.append(fit)
    baseline=output[0]
    scale=(obs-baseline).std(0)
    skill=np.array([1-((obs-f)**2).sum(0)/((obs-baseline)**2).sum(0) for f in output[1:]])
    return (obs-baseline)/scale,(output[3]-baseline)/scale,skill

def longer():
    import met_reader as met
    months=pd.period_range('1950-01','2014-12',freq='M')
    old=met.MONTHS
    try:
        met.MONTHS=months
        raw,grid=met._read(CLIM,meta.loc[keys])
    finally:met.MONTHS=old
    idx=np.arange(65)[:,None]*12+np.arange(4,8)
    days=months.days_in_month.to_numpy()[idx]
    def sat(k):
        temp=raw[k][idx]-273.15
        return np.exp(17.27*temp/(237.3+temp))
    climate=[np.average(np.clip(100*sat('d2m')/sat('t2m'),0,100),axis=1,weights=days[:,:,None]*np.ones(len(keys))),
             (raw['tp'][idx]*1000*days[:,:,None]).sum(1),raw['SPEI1'][idx].mean(1)]
    results=np.empty((45,6,3))
    for i,g in enumerate(G):
        ix=np.array([keys.index(k) for k in ids[g]])
        for j,a in enumerate(climate):
            cells=np.array(grid['SPEI1' if j==2 else 'ERA'])[ix]
            use=ix[np.unique(cells,axis=0,return_index=True)[1]]
            y=standard(a[:,use]).mean(1)
            t=X.loc[1950:2014,g].values
            for p in range(45):
                results[p,i,j]=np.corrcoef(detrend(t[p:p+21]),detrend(y[p:p+21]))[0,1]
    return results

def transport(product='mean_flow',n=45):
    f=core.flow(product)
    ix=np.flatnonzero((f['years']>=1970)&(f['years']<1970+n))
    assert np.array_equal(f['years'][ix],np.arange(1970,1970+n))
    drivers=[]
    for g in G:
        pts=meta.loc[ids[g]]
        cells=np.unique(np.c_[np.abs(f['lat'][:,None]-pts.latitude.values).argmin(0),np.abs(f['lon'][:,None]-pts.longitude.values).argmin(0)],axis=0)
        drivers.append(np.stack([f[k][ix][:,cells[:,0],cells[:,1]].mean(1) for k in ['u','v','div']],axis=1))
    return standard(detrend(np.stack(drivers,axis=1),axis=0))

def adjusted(product='mean_flow',n=45):
    v=variables()
    y=detrend(np.stack([v[k][:n] for k in ['Index','RH','d18Op']],axis=-1),axis=0)
    x=transport(product,n)
    ids_=np.vstack([np.arange(n),block(n,505,3000,4)])
    results=[]
    for use in [[],[0],[1],[2],[0,1,2]]:
        values=[]
        for section in np.array_split(ids_,16):
            resp=y[section].swapaxes(1,2)
            resp=resp-resp.mean(2,keepdims=True)
            if use:
                z=x[section][...,use].swapaxes(1,2)
                z=z-z.mean(2,keepdims=True)
                resp=resp-z@(np.linalg.pinv(z)@resp)
            values.append(metrics(resp.swapaxes(1,2))[...,3])
        results.append(np.concatenate(values))
    tab=np.stack(results,-1)
    diff=tab[:, :, :1]-tab[:,:,1:]
    return tab[0],diff[0],*np.percentile(diff[1:],[2.5,97.5],axis=0)

def validation():
    a,b=transport('mean_flow',42),transport('reference',42)
    return a,b,(a*b).mean(axis=0)

def joint_states():
    v=variables()
    classes=2*(v['RH']<0).astype(int)+(v['d18Op']>=0).astype(int)
    return [[v['Index'][classes[:,i]==k,i] for k in (0,1,2,3)] for i in range(6)]
