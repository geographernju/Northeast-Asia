"""Regional tree PC1 events are proxy extremes, not measured droughts.
Annual states: fixed regional 1900-end quartiles. Four-region consensus
takes priority over a 4:2 split. For changes, allocate half to each endpoint.
No new differences are formed across gaps. Five-year paired circular blocks.
"""
from history_pc1 import *
from functools import cache
events=['Dry','Wet','Opposed','Other']
eras=['1800–1899','1900–1969','1970–2014']
def classify(f,q=.25,n=4,ref=1900):
    x=f.values
    lo,hi=np.quantile(f.loc[ref:].values,[q,1-q],axis=0)
    state=(x>=hi).astype(int)-(x<=lo).astype(int)
    d=(state>0).sum(1);w=(state<0).sum(1)
    k=np.select([d>=n,w>=n,(d>=2)&(w>=2)],[0,1,2],default=3)
    return state,np.eye(4)[k]
def sign_parts(d):
    z=center(d)
    a,b=np.maximum(z,0),np.minimum(z,0)
    def pair(v):return ((v.sum(-1)**2-(v*v).sum(-1))/30)
    v=pair(z);p=pair(a);m=pair(b)
    return np.stack([p,m,v-p-m],axis=-1)
def terms(d,e):
    a=sign_parts(d)
    total=a.sum(-1)
    out=np.concatenate([(total[...,None]*e).mean(-2),a.mean(-2),total.mean(-1)[...,None]],axis=-1)
    np.testing.assert_allclose(out[...,:4].sum(-1),sync(d),atol=1e-10)
    return out
def periods(f,q=.25,n=4,ref=1900,split=1970):
    state,c=classify(f,q,n,ref)
    for mask in [(f.index>=1900)&(f.index<split),f.index>=split]:
        y=f.values[mask];ev=c[mask]
        yield ev,np.diff(y,axis=0),.5*(ev[:-1]+ev[1:])
def estimate(f,q=.25,n=4,ref=1900,split=1970,B=3999):
    out=[]
    for j,(ev,d,e) in enumerate(periods(f,q,n,ref,split)):
        ix=np.vstack([np.arange(len(d)),s.block(len(d),861+j,B,5)])
        iy=np.vstack([np.arange(len(ev)),s.block(len(ev),334+j,B,5)])
        out.append(np.column_stack([ev[iy].mean(1)[:,:3]*100,terms(d[ix],e[ix])]))
    return np.array(out)
def removal(f):
    out=[]
    for ev,d,e in periods(f):
        out.append([sync(d),*[sync(d[e[:,j]==0]) for j in range(3)],sync(d[e[:,:2].sum(1)==0])])
    return np.array(out)
def variants():
    cases=[{},dict(q=.2),dict(q=.3),dict(n=5),dict(ref=1800),dict(split=1965),dict(split=1975),{},{}]
    return np.stack([np.diff(estimate(nets[max(0,i-6)],**kw,B=1)[:,0],axis=0)[0] for i,kw in enumerate(cases)])
def report():
    f=nets[0];st,e=classify(f)
    for a,b in [(1800,1899),(1900,1969),(1970,2014)]:
        k=(f.index>=a)&(f.index<=b)
        print(a,e[k].sum(0),[f.index[k&(e[:,j]>0)].tolist() for j in range(3)])
    v=estimate(f);delta=v[1]-v[0]
    print('counts pct; event contributions; sign contributions; total',v[:,0],delta[0],np.quantile(delta[1:],[.025,.975],axis=0))
    for j,k in [(0,1),(3,4),(7,8)]:
        z=delta[:,j]-delta[:,k];print('D-W',z[0],np.quantile(z[1:],[.025,.975]))
    print('removal',removal(f),'sensitivity',variants())
    return v



def within_period():
    out=[]
    for f in [nets[0].loc[1900:1969],nets[0].loc[1970:]]:
        st,e=classify(f)
        out.append(np.r_[e.mean(0)[:3]*100,terms(np.diff(f.values,axis=0),(e[1:]+e[:-1])/2)])
    return out[1]-out[0]
