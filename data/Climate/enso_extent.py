"""Annual Wilson COA and TEL, never spliced with instrumental Niño 3.4.
Wilson et al., doi:10.1002/jqs.1297, NOAA 11749. December through November.
Region-specific thresholds over 1900–2014, identical to main Figures 2 and 4.
"""
from pc1_events import classify,s
import numpy as np
import pandas as pd
from pathlib import Path
root=Path(__file__).resolve().parents[1]/'large scale/01_Ocean'
extent=(classify(s.X)[0]>0).sum(1)
extent=pd.Series(extent,index=s.X.index)
indices=pd.read_csv(root/'enso-wilson2010-comp-noaa.txt',sep='\t',comment='#',index_col=0).loc[1800:1998,['coa','tel']]
assert np.array_equal(indices.index,np.arange(1800,1999)) and np.isfinite(indices.values).all()
sst=pd.read_csv(root/'Nino34_monthly.csv')
assert not sst.duplicated(['year','month']).any()
sst=sst.groupby(sst.year+(sst.month==12).astype(int)).Nino34.agg(['mean','size']).loc[1871:2014]
assert (sst['size']==12).all() and np.array_equal(sst.index,np.arange(1871,2015))
instrument=sst['mean']
def corr(a,b):
    a=a-a.mean(-1,keepdims=True)
    b=b-b.mean(-1,keepdims=True)
    return (a*b).sum(-1)/np.sqrt((a*a).sum(-1)*(b*b).sum(-1))
def period_test(series,B=19999,L=4):
    # Sample paired contiguous annual blocks independently in the two epochs.
    out=[]
    for v in (series.loc[:1969],series.loc[1970:]):
        x=v.to_numpy();n=extent.loc[v.index].to_numpy()
        idx=s.block(len(x),223+int(v.index[0]),B,L)
        boot=np.concatenate([corr(x[q],n[q]) for q in np.array_split(idx,20)])
        out.append(np.r_[corr(x,n),boot])
    p,q=out
    allr=np.stack([p,q,q-p])
    return np.column_stack([allr[:,0],np.nanpercentile(allr[:,1:],[2.5,97.5],axis=1).T])
def summary():
    stats=np.stack([period_test(v) for v in [indices.coa,indices.tel,instrument]])
    np.testing.assert_allclose(stats[:2,:2,0],[[.008659,.486517],[.036790,.617628]],atol=.000001)
    return stats
