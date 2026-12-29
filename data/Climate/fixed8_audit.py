"""Audit Fig. S4b using a matched period and all possible substitution orders."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'O'))
import numpy as np
from math import comb
from dry_sync_path import s, classify, center, dry_parts, sample_steps

def masks(f):
    return classify(f)[1][:,0].astype(bool)

def scores(f):
    left,right=np.triu_indices(6,1)
    out=[]
    for frame in (f.loc[:1969],f.loc[1970:]):
        z=center(np.diff(frame,axis=0))
        out.append((z[:,left]*z[:,right]).mean(axis=1))
    return out

def share(sc,flags):
    rows=[]
    for z,ev in zip(sc,np.split(flags,[len(sc[0])+1])):
        hit=ev[:-1]|ev[1:]
        assert len(hit)==len(z) and hit.any() and not hit.all()
        rows.append([hit.mean(),z[hit].mean(),z[~hit].mean(),z.mean()])
    (p,x,y,t),(P,X,Y,T)=rows
    assert T>t
    return 100*((P-p)*(x+X-y-Y)+(p+P)*(X-x))/(2*(T-t))

def shapley(n,fn):
    # Average marginal changes over all n! orderings without enumerating permutations.
    idx=np.arange(2**n)
    bits=(idx[:,None]&(1<<np.arange(n)))>0
    values=np.array([fn(row) for row in bits])
    result=[]
    for k in range(n):
        subset=idx[~bits[:,k]]
        weights=np.array([1/(n*comb(n-1,int(h))) for h in bits[subset].sum(axis=1)])
        result.append((values[subset+2**k]-values[subset])@weights)
    np.testing.assert_allclose(sum(result),values[-1]-values[0],atol=1e-8)
    return np.array(result)

def audit():
    a=s.X.loc[:2005];b=s.composite(1800,2005,True)
    for frame in [s.X,a,b]:
        v=dry_parts(sample_steps(f=frame,end=frame.index[-1]))
        flags=masks(frame)
        np.testing.assert_allclose(share(scores(frame),flags),100*v[:2].sum()/v.sum())
        print(frame.index[-1],v,share(scores(frame),flags),frame.index[flags].tolist())
    sa,sb=scores(a),scores(b)
    ma,mb=masks(a),masks(b)
    table=np.array([[share(z,mask) for mask in (ma,mb)] for z in (sa,sb)])
    print('Rows scores, columns event labels',table)
    print('Score effect, label effect',np.diff(table,axis=0).mean(),np.diff(table,axis=1).mean())
    years=np.flatnonzero(ma!=mb)
    def event_change(bits):
        m=ma.copy()
        m[years[bits]]=mb[years[bits]]
        return (share(sa,m)+share(sb,m))/2
    ev=shapley(len(years),event_change)
    aa,bb=[classify(f)[0]>0 for f in [a,b]]
    for j,k in enumerate(years):
        print('event',a.index[k],np.flatnonzero(aa[k])+1,np.flatnonzero(bb[k])+1,round(ev[j],3))
    def replace(bits):
        v=a.copy()
        v.iloc[:,bits]=b.iloc[:,bits]
        return share(scores(v),masks(v))
    reg=shapley(6,replace)
    print('Region contributions (pp)',reg)
    print('G3 restored',replace(np.arange(6)!=2))
    for groups in [['G3'],['G5'],['G3','G5']]:
        frame=b.copy()
        frame[groups]=a[groups]
        print('Restored',groups,share(scores(frame),masks(frame)),frame.index[masks(frame)&(frame.index>=1970)].tolist())
    for group,ys in [('G3',[1992,1997]),('G5',[1978,1998])]:
        z=s.z.loc[:2005,s.ids[group]]
        print(group,z.loc[ys],z.loc[1900:].quantile(.75))
    for k,g in enumerate(s.G):
        print(g,list(s.z.loc[1800:2005,s.ids[g]].dropna(axis=1)),a[g].loc[1970:].corr(b[g].loc[1970:]))
    for year in [1978,1983,1992,1997,2004]:
        print(year,'margins above Q75',*[np.round((f.loc[year]-f.loc[1900:].quantile(.75)).values,3) for f in [a,b]])
if __name__=='__main__':audit()
