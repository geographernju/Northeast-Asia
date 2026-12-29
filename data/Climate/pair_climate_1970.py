"""1970–2014 only. Paired resampling of 44 within-period changes.
MJJ ONI, WNP Z500, gate northward IVT, local MFC, RH, precipitation isotope, tree PC1.
Each endpoint uses its own month (G5 June, others July)."""
from enso_pathways import make, maps, s, G, yr, standard
from functools import cache
import numpy as np
P=[(2,4),(1,5)]
@cache
def changes():
    assert np.array_equal(yr,np.arange(1970,2015))
    d=standard(np.diff(make(),axis=0))
    assert d.shape==(44,6,7) and np.isfinite(d).all()
    return d
def norm(z):
    return (z-z.mean(-1,keepdims=True))/z.std(-1,keepdims=True)
def r(a,b):
    return (norm(a)*norm(b)).mean(-1)
def remove(t,x):
    return norm(norm(t)-r(t,x)[...,None]*norm(x))
def assess(d):
    out=[]
    for a,b in P:
        u,v=[np.moveaxis(d[...,j,:],-1,0) for j in [a,b]]
        t,w=u[6],v[6]
        def partial(k,l):
            return r(remove(t,u[k]),remove(w,v[l]))
        raw=r(t,w)
        p=[partial(k,k) for k in [0,3,4,5]]
        # Contrast positive when isotope adjustment leaves less correlation.
        out.append(np.stack([raw,*p,partial(4,5),partial(5,4),p[2]-p[3],r(u[4],v[4]),r(u[5],v[5]),r(u[4],v[5]),r(u[5],v[4])],-1))
    return np.stack(out,-2)
def bootstrap(L=5,B=4999):
    d=changes()
    ids=s.block(len(d),9107,B,L)
    samples=np.concatenate([assess(d[q]) for q in np.array_split(ids,25)])
    v=assess(d)
    ci=np.percentile(samples,[2.5,97.5],0)
    diff=samples[:,0,7]-samples[:,1,7]
    print('contrast',L,v[0,7]-v[1,7],np.percentile(diff,[2.5,97.5]))
    print('pair contrasts',ci[:,:,7])
    return v,ci
def check():
    d=changes()
    for L in (3,5,7):
        v,ci=bootstrap(L)
    print('raw, ONI, MFC, RH, isotope, H-I, I-H, contrast, HH, II, HI, IH')
    print(v,ci)
    print('through 2011',assess(d[:-3]))
    for k in [0,3]:
        z=np.stack([remove(d[:,:,j].T,d[:,:,k].T).T if j!=k else d[:,:,j] for j in range(7)],-1)
        print('controlled',k,assess(z)[:,[0,3,4,5,6,7,8,9,10]])
    for j in [2,4,1,5]:
        v=d[:,j].T
        print(G[j], 'partial isotope RH',r(remove(v[5],v[4]),remove(v[6],v[4])),r(remove(v[4],v[5]),remove(v[6],v[5])))
    # Leave one calendar year out: omit BOTH differences involving that year.
    z=np.array([assess(d[(yr[1:]!=y)&(yr[:-1]!=y)]) for y in yr])
    print('range',z.min(0),z.max(0))
def circulation_checks():
    d=changes()
    for j,k in [(2,4),(4,5),(1,4),(5,4)]:
        t=d[:,j].T
        for l in [1,2,3]:
            print(G[j],k,l,r(remove(t[k],t[0]),remove(t[l],t[0])))
    for j,k,l,m in [(2,4,4,5),(1,4,5,4)]:
        u,v=d[:,j].T,d[:,l].T
        for ind in [0,1,2,3]:
            print(j,l,ind,r(remove(u[k],v[ind]),remove(v[m],v[ind])))
    for span in [3,4]:
        x=standard(np.diff(make(span),axis=0))
        print('MFC',span,(x[:,:,3]*x[:,:,4]).mean(0),(x[:,:,3]*x[:,:,5]).mean(0))
if __name__=='__main__':
    check()
    circulation_checks()
