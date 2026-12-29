"""June and July fields 1980-2014; no differencing or earlier climatology."""
from modern_fields import *
def sample(ds,k,mo=6):
    t=ds[k]
    time=pd.PeriodIndex([str(a)[:7] for a in nc.num2date(t[:],t.units)],freq='M')
    idx=time.get_indexer([f'{i}-{mo:02d}' for i in range(1980,2015)])
    assert min(idx)>=0
    return idx
def load():
    x=np.arange(85,181);y=np.arange(0,56)
    out={'x':x,'y':y}
    with nc.Dataset(root/'wind.nc') as d:
        ix=months2(d,1980,2014)
        X,Y=[d[k][:].data for k in ['longitude','latitude']]
        i=np.where((X>=84.5)&(X<=180.5))[0];j=np.where((Y>=-.5)&(Y<=55.5))[0]
        wy=coordinate_weights(Y[j],y,1,True);wx=coordinate_weights(X[i],x,1)
        for k,lev in [('z',500),('u',850),('v',850)]:
            a=d[k];blocks=ix//a.chunking()[0];z=[]
            for b in np.unique(blocks):
                t=ix[blocks==b]
                z.append(a[t[0]:t[-1]+1,list(d['pressure_level'][:]).index(lev),j[0]:j[-1]+1,i[0]:i[-1]+1].filled(np.nan)[t-t[0]])
            out[k]=coarse(np.concatenate(z),wy,wx).astype(float)/(9.80665 if k=='z' else 1)
            assert np.isfinite(out[k]).all()
    # ERA5-Land pressure mask for low-level maps only. Ocean cells remain valid.
    with nc.Dataset(inputs.clim/'ERA5/mixed.nc') as d:
        t=months2(d,1980,2014)
        X,Y=[d[k][:].data for k in ['longitude','latitude']]
        i=np.abs(X[:,None]-x).argmin(0);j=np.abs(Y[:,None]-y).argmin(0)
        mask=[]
        a=d['sp'];blocks=t//a.chunking()[0]
        for b in np.unique(blocks):
            q=t[blocks==b]
            m=a[q[0]:q[-1]+1,j.min():j.max()+1:10,i.min():i.max()+1:10].filled(np.nan)
            mask.append(m[q-q[0],::-1,:]<85000)
        out['bad']=np.concatenate(mask).any(0)
    return out
@cache
def pairwind():
    return inputs.expensive('JJ_WNP_1980_2014',[Path(__file__),root/'wind.nc',inputs.clim/'ERA5/mixed.nc'],load)


