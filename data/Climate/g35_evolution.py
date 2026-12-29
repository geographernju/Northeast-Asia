"""G5 Jun precipitation isotope vs G3 Jul RH. No meteorological fields before 1970."""
from pair_climate_1970 import *
from enso_pathways import fields,data
import pandas as pd
from regional_source import rawsource
from met_reader import CLIM,nc
from history_pc1 import nets
def rain():
    # Land precipitation centroid, fixed common mask, area-weighted 1-degree samples.
    with nc.Dataset(CLIM/'ERA5/mixed2.nc') as f:
        dates=pd.to_datetime(f['valid_time'][:].data,unit='s')
        ii=np.flatnonzero((dates.year>=1970)&(dates.year<=2014)&np.isin(dates.month,[6,7]))
        assert np.array_equal(dates.year[ii],yr.repeat(2)) and np.array_equal(dates.month[ii],[6,7]*45)
        lat,lon=[f[k][:].data for k in ['latitude','longitude']]
        def ix(x,a,b):return np.where((x>=a)&(x<=b))[0][::10]
        i,j=ix(lat,22,45),ix(lon,105,125)
        v=f['tp'];step=v.chunking()[0];out=[]
        for b in np.unique(ii//step):
            t=ii[ii//step==b]
            out.append(v[t[0]:t[-1]+1,i[0]:i[-1]+1:10,j[0]:j[-1]+1:10].filled(np.nan)[t-t[0]])
    p=np.concatenate(out).astype(float)
    wt=np.where(np.isfinite(p).all(0),np.maximum(p,0),0)*np.cos(np.deg2rad(lat[i,None]))
    return (np.sum(wt*lat[i,None],axis=(1,2))/wt.sum((1,2))).reshape(45,2)
@cache
def levels():
    x=make()
    z,v,m,*_=fields()
    a=pd.read_csv(data/'large scale/03_Monsoon/EASMI_LiJianping_monthly.csv',index_col='year').loc[1970:2014]
    assert np.array_equal(a.index,yr)
    q=[a[[k+'_Jun',k+'_Jul']].values for k in ['MVPI','DAI']]
    h,_,_,p=rawsource()
    # 0-4 tree5,tree3,iso5,RH3,ONI. 5-14 each June then July. 15-18 controls
    out=np.column_stack([x[:,4,6],x[:,2,6],x[:,4,5],x[:,2,4],x[:,2,0],z,v,*q,rain(),m[:,4,0],m[:,2,1],h[:,5,2],p[:,6,4]])
    assert np.isfinite(out).all() and out.shape==(45,19)
    return out
def partial(a,b,*xs):
    mat=np.stack([norm(x) for x in xs],-1)
    y=np.stack([norm(a),norm(b)],-1)
    e=y-mat@(np.linalg.pinv(mat)@y)
    return r(e[...,0],e[...,1])
def stats(d):
    q=np.moveaxis(d,-1,0)
    t,w,a,b,o=q[:5]
    out=[r(t,w),r(a,b),r(a,t),r(b,w),r(a,o),r(b,o)]
    for k in [5,7,9,11,13,15]:
        u,v=q[k:k+2]
        out.extend([r(a,u),r(u,v),r(v,b),r(a,v),r(u,b),r(a,v-u),r(b,v-u)])
    out.extend([partial(a,b,o),*[partial(a,b,*q[k:k+2]) for k in [5,7,9,11,13,15]],partial(a,b,*q[17:19]),partial(a,b,o,*q[7:9]),r(q[18],q[17])])
    return np.stack(out,-1)
def split(cut=1992,L=4,B=3999,level=False,calc=stats):
    x=levels();out=[]
    for n,k in enumerate([yr<cut,yr>=cut,np.ones(45,bool)]):
        d=x[k] if level else np.diff(x[k],axis=0)
        ids=s.block(len(d),671+n,B,L)
        out.append(np.vstack([calc(d)]+[calc(d[q]) for q in np.array_split(ids,10)]))
    a,b,c=out
    full=np.stack([a,b,b-a,c],1)
    return full[0],np.percentile(full[1:],[2.5,97.5],0)

def attribution(d):
    # Common projection of both variables onto same covariates, within epoch.
    # Fitted covariance + residual covariance = observed r, without restandardizing residuals.
    q=np.moveaxis(d,-1,0)
    a,b=norm(q[2]),norm(q[3])
    y=np.stack([a,b],-1)
    obs=(a*b).mean(-1)
    out=[obs]
    for keys in [[4],[13,14],[-1],[5,6],[7,8],[9,10],[11,12],[15,16],[4,7,8]]:
        x=np.stack([norm(q[k] if k!=-1 else q[14]-q[13]) for k in keys],-1)

        yhat=x@(np.linalg.pinv(x)@y)
        e=y-yhat
        fit=(yhat[...,0]*yhat[...,1]).mean(-1)
        np.testing.assert_allclose(fit+(e[...,0]*e[...,1]).mean(-1),obs,atol=1e-7)
        out.append(fit)
    return np.stack(out,-1)
def historical():
    rows=[]
    for f,l,h in [(nets[0],1800,2014),(nets[0],1925,2014),(nets[0],1934,2005),(nets[1],1934,2005),(nets[2],1934,2005)]:
        allr=[]
        for k,frame in enumerate([f.loc[l:1969],f.loc[1970:h]]):
            d=np.diff(frame[['G5','G3']].to_numpy(),axis=0)
            ix=np.vstack([np.arange(len(d)),s.block(len(d),311+k,4999,5)])
            allr.append(r(d[ix,0],d[ix,1]))
        a,b=allr
        rows.append(np.array([a[0],b[0],(b-a)[0],*np.percentile(b-a,[2.5,97.5])]))
    return np.stack(rows)

def simultaneous(L=4):

    # Simultaneous change intervals across the six July associations with RH
    def focus(d):
        q=np.moveaxis(d,-1,0)
        return np.stack([r(q[k],q[3]) for k in [6,8,10,12,14,16]]+[partial(q[8],q[3],q[4]),partial(q[10],q[3],q[4])],-1)

    out=[]
    for k,m in enumerate([yr<1992,yr>=1992]):
        d=np.diff(levels()[m],axis=0)
        out.append(np.vstack([focus(d),focus(d[s.block(len(d),671+k,4999,L)])]))
    v=out[1]-out[0]
    err=v[1:,:6]-v[0,:6]
    sd=err.std(0)
    print('ONI adjusted changes',v[0,6:],np.percentile(v[1:,6:],[2.5,97.5],0))
    return v[0,:6]+np.array([[-1],[1]])*sd*np.percentile(np.max(abs(err/sd),1),95)
if __name__=='__main__':
    print(historical())
    for l in (3,4,5):print(simultaneous(l))
    for cut in [1989,1992,1995]:
        print(cut,split(cut)[0])
    print('levels',split(level=True)[0])
    print('separate projections',split(calc=attribution))

