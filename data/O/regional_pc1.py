'''Regional chronology diagnostics. No files are produced by this module.'''
from functools import cache

import numpy as np,pandas as pd
from scipy.signal import detrend

from pathlib import Path
DATA=Path(__file__).resolve().parents[1]
from network import analyze,inventory,COLORS
meta,labels,R,tree,mb=analyze(DATA,False,True)
sites=inventory(DATA/'O')
G=[f'G{i}' for i in range(1,7)]
ids={g:[k for k in labels if mb[k]==g] for g in G}
keys=sum(ids.values(),[])
assert len(keys)==29 and len(set(meta.loc[keys,'site_id']))==29
raw=pd.read_csv(DATA/'O/4. d18O_series.csv',index_col='Year').sort_index()
raw.loc[:1950,'O2']=np.nan
d=raw.loc[1800:2014,keys]
from pca import projections,project
rows=list(projections(DATA,with_loadings=True))
z=pd.concat([row[3] for row in rows],axis=1)
loads={row[0]:row[-1] for row in rows}
cnt=pd.DataFrame({g:z[ids[g]].count(axis=1) for g in G})
def composite(a=1800,b=2014,fixed=False):
    t=z.loc[a:b]
    if fixed:t=t.dropna(axis=1)
    x=pd.DataFrame({g:project(t[t.columns.intersection(ids[g])],loads[g]) for g in G})
    assert x.notna().all().all()
    return x
X=composite()
for g,_,_,members,score,*_ in rows:
    assert list(members)==ids[g]
    np.testing.assert_allclose(X[g],score)
def standard(x,axis=0):
    return (x-x.mean(axis,keepdims=True))/x.std(axis,keepdims=True)
def norm(x):
    return standard(detrend(np.asarray(x),axis=-2),-2)
def block(n,seed,B=5000,L=5):
    rng=np.random.default_rng(seed)
    return ((rng.integers(n,size=(B,(n+L-1)//L,1))+np.arange(L))%n).reshape(B,-1)[:,:n]

assert X.shape==(215,6)
