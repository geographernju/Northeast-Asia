from pathlib import Path
import numpy as np,pandas as pd,runpy
ROOT=Path(__file__).resolve().parents[2]
CALIBRATION=(1980,2003)

def calculate(folder):
    model=runpy.run_path(str(ROOT/'data/O/network.py'))
    assert model['CUT']==.40, 'Fig. 1 must use the 0.40 correlation cut.'
    meta,labels,_,_,membership=model['analyze'](folder,False,include_candidate=True)
    raw=pd.read_csv(folder/'O/4. d18O_series.csv').set_index('Year',verify_integrity=True).sort_index().loc[CALIBRATION[0]:CALIBRATION[1]]
    groups=sorted(set(membership.values())-{'Unassigned'})
    assert len(groups)==6 and sum(k!='Unassigned' for k in membership.values())==29
    result=[]
    for group in groups:
        keys=[k for k in labels if membership[k]==group]
        y=raw[keys]
        assert y.index.tolist()==list(range(CALIBRATION[0],CALIBRATION[1]+1))
        assert np.isfinite(y.to_numpy()).all() and meta.loc[keys,'site_id'].is_unique
        years=y.index.to_numpy(float)
        design=np.column_stack([np.ones(len(y)),years-years.mean()])
        resid=y.to_numpy()-design@np.linalg.lstsq(design,y.to_numpy(),rcond=None)[0]
        z=pd.DataFrame(resid,index=y.index,columns=keys)
        z=(z-z.mean())/z.std(ddof=1)
        u,s,v=np.linalg.svd(z.to_numpy(),full_matrices=False)
        pc=pd.Series(u[:,0]*s[0],index=z.index,name=group)
        if pc.corr(z.mean(axis=1))<0:pc=-pc
        pc=(pc-pc.mean())/pc.std(ddof=1)
        ev=s[0]**2/(s@s)
        load=z.corrwith(pc)
        # Independent correlation matrix checks for the eigenvalue and PC1 vector.
        vals,vecs=np.linalg.eigh(z.corr().values)
        assert np.isclose(ev,vals[-1]/len(keys)) and np.isclose(abs(pc.corr(z@vecs[:,-1])),1)
        assert np.isclose((load**2).mean(),ev) and (load>0).all()
        print(group,len(y),int(years.min()),int(years.max()),round(ev*100,2),load.round(3).to_dict(),round(z.abs().max().max(),2))
        result.append((group,model['COLORS'][group],z,pc,load,ev))
    return result

def project(standardized,load):
    # Least squares with the available subset of fixed calibration loadings.
    load=load.loc[standardized.columns]
    denom=standardized.notna().mul(load**2).sum(axis=1)
    return standardized.mul(load).sum(axis=1)/denom.where(denom>0)

def projections(folder,with_loadings=False):
    from scipy.signal import detrend
    groups=calculate(folder)
    d=pd.read_csv(folder/'O/4. d18O_series.csv',index_col='Year').sort_index().reindex(range(1800,2015))
    d.loc[:1950,'O2']=np.nan  # older Delingha values have a multi-year resolution
    for g,color,z,pc,load,ev in groups:
        y=d[z.columns]
        ref=y.loc[pc.index]
        # Center on each calibration mean and scale by the residual standard deviation.
        # No fitted modern trend is extrapolated into earlier centuries.
        standardized=(y-ref.mean())/detrend(ref.to_numpy(),axis=0).std(axis=0,ddof=1)
        n=y.count(axis=1)
        assert n.min()>=1
        # Least squares score for a one-component model using observed records only.
        score=project(standardized,load)
        np.testing.assert_allclose(detrend(score.loc[pc.index]),pc,atol=1e-10)
        sm=score.rolling(11,center=True,min_periods=11).mean()
        start,end=pc.index.min(),pc.index.max()
        row=(g,color,ev,standardized,score,sm,start,end)
        yield row+(load,) if with_loadings else row

