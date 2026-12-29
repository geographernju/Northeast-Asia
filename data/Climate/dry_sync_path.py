"""Diagnostics for Figs. 4 and 6. No interpolation across years or changes across 1969/70."""
import numpy as np
from pc1_events import s, classify, center, sync
from pc1_transitions import sample_steps,components
from enso_extent import instrument,indices
from scipy.stats import fisher_exact
from functools import lru_cache

def ci(a):
    return np.stack([a[0],*np.nanpercentile(a[1:],[2.5,97.5],axis=0)],axis=-1)

def dry_parts(rows):
    # Either endpoint dry, including adjacent dry years and direct dry/wet switches.
    v=components(rows,((0,1,4,5),))
    return np.r_[v[0].sum(),v[1]]

def partition(B=9999,L=5):
    base=sample_steps()
    periods=[]
    for k,row in enumerate(base):
        d=row['d']
        a=row['e']
        flags=np.column_stack([np.ones(len(d),bool)]+[(a[:-1]!=i)&(a[1:]!=i) for i in range(3)])
        assert np.array_equal(~flags[:,1],row['m'][:,[0,1,4,5]].any(1))
        ar=np.vstack([np.arange(len(d)),s.block(len(d),723+k,B,L)])
        out=[]
        for ix in np.array_split(ar,40):
            u=d[ix]
            z=center(u)
            v=(z.sum(2)**2-(z*z).sum(2))/30
            h=flags[ix]
            p=(~h[:,:,1]).mean(1)
            def avg(mask):
                n=mask.sum(1)
                return np.divide((mask*v).sum(1),n,out=np.full(len(n),np.nan),where=n>0)
            def cor(mask):
                w=mask[:,:,None]
                r=(u-(u*w).sum(1,keepdims=True)/w.sum(1,keepdims=True))*w
                den=np.sqrt((r*r).sum(1,keepdims=True))
                q=r/den
                return ((q.sum(2)**2-(q*q).sum(2)).sum(1))/30
            out.append(np.column_stack([p,avg(~h[:,:,1]),avg(h[:,:,1])]+[cor(m) for m in h.transpose(2,0,1)]))
        result=np.vstack(out)
        np.testing.assert_allclose(result[0,3:],[sync(d[m]) for m in flags.T],atol=1e-10)
        print('Period',k,'linked / total',sum(~flags[:,1]),len(d),'frequency, scores, r',result[0])
        periods.append(result)
    a,b=periods
    p,x,y=a[:,:3].T
    P,X,Y=b[:,:3].T
    dec=np.column_stack([(P-p)*(x+X-y-Y)/2,(P+p)*(X-x)/2,(2-P-p)*(Y-y)/2])
    np.testing.assert_allclose(dec[0],dry_parts(base))
    keep=b[:,3:]-a[:,3:]
    valid=np.isfinite(dec).all(1)
    np.testing.assert_allclose(dec[valid].sum(1),keep[valid,0],atol=1e-10)
    print('Identifiable resamples',valid.sum()-1,'of',B)
    print('Midpoint components and combined dry terms',ci(np.c_[dec,dec[:,:2].sum(1)]))
    print('Removal estimates',ci(keep),'attenuation',ci(keep[:,0]-keep[:,1]))
    return ci(dec[valid]),ci(keep)

def annual(yrs):
    # A step's standardized pair product is shared equally between endpoints.
    # Rescale by n/(n-1) so the annual average exactly reproduces Fig. 2.
    frame=s.X.loc[yrs]
    assert (np.diff(yrs)==1).all()
    d=np.diff(frame,axis=0)
    z=center(d)
    i,j=np.triu_indices(6,1)
    score=z[:,i]*z[:,j]
    y=np.zeros((len(frame),15))
    y[1:]+=score/2
    y[:-1]+=score/2
    y*=len(frame)/(len(frame)-1)
    np.testing.assert_allclose(y.mean(0),np.corrcoef(d.T)[i,j],atol=1e-10)
    st=classify(s.X)[0][s.X.index.isin(yrs)]>0
    n=st.sum(1)[:,None]
    other=n-st[:,i]-st[:,j]
    # Main event uses 4/6, sensitivity excludes BOTH outcome regions (3/4).
    return np.column_stack([n>=4,other>=3]).astype(float),np.column_stack([y.mean(1),y])

def paths(x,m,y,idx):
    # OLS linear probability slope a; b from annual synchrony score ~ event + ENSO.
    # Product a*b is an association per SD, not a mediated share of the mean shift.
    # Fixed annual transforms and thresholds. Resample entire network jointly.
    # A constant event flag implies zero fitted pathway, not an estimable b.
    n=len(x)
    w=np.zeros((len(idx),n))
    np.add.at(w,(np.arange(len(idx))[:,None],idx),1/n)
    mx=w@x
    vx=w@(x*x)-mx*mx
    mm=w@m
    my=w@y
    xm=w@(x[:,None]*m)-mx[:,None]*mm
    xy=w@(x[:,None]*y)-mx[:,None]*my
    dy=w@(m*y)-mm*my
    a=xm/np.maximum(vx[:,None],1e-12)
    den=mm*(1-mm)-a*xm
    b=np.divide(dy-a*xy,den,out=np.zeros_like(den),where=den>1e-10)
    ab=a*b
    return np.column_stack([a[:,0],ab[:,0],ab[:,1:].mean(1),xy[:,0]/np.maximum(vx,1e-12)])

@lru_cache(None)
def pathway(B=9999,L=5,detrend=False):
    from scipy.signal import detrend as remove
    results=[]
    for name,u in [('COA',indices.coa),('TEL',indices.tel),('Nino',instrument)]:
        u=(u-u.mean())/u.std(ddof=0)
        estimates=[]
        valid=np.logical_and.reduce([annual(v.index)[0].std(0)>0 for v in [u.loc[:1969],u.loc[1970:]]])
        assert valid[0] and valid.sum()==15  # 14 informative pairs and the full network
        for k,v in enumerate([u.loc[:1969],u.loc[1970:]]):
            m,y=annual(v.index)
            m,y=m[:,valid],y[:,valid]
            x=v.to_numpy()
            if detrend:x=remove(x)
            ids=np.vstack([np.arange(len(v)),s.block(len(v),689+k,B,L)])
            arr=paths(x,m,y,ids)
            # Direct regression check for every informative pair
            ab_check=[]
            for j in range(m.shape[1]):
                if m[:,j].std()==0:continue
                a=np.linalg.lstsq(np.c_[np.ones(len(x)),x],m[:,j],rcond=None)[0][1]
                b=np.linalg.lstsq(np.c_[np.ones(len(x)),x,m[:,j]],y[:,j],rcond=None)[0][2]
                ab_check.append(a*b)
                if j==0:np.testing.assert_allclose(arr[0,:2],[a,a*b],atol=1e-10)
            np.testing.assert_allclose(arr[0,2],np.mean(ab_check[1:]),atol=1.e-10)
            estimates.append(arr)
        change=estimates[1]-estimates[0]
        print(name,'early, late, change (a, ab, other-four ab, total)',estimates[0][0],estimates[1][0],ci(change))
        results.append(ci(change))
    return np.array(results)

def phase_test(phases,dry):
    warm=~phases[-1]
    counts=np.array([[(m&dry).sum(),(m&~dry).sum()] for m in [warm,~warm]])
    contrasts=np.array([np.roll(dry,k)[warm].mean()-np.roll(dry,k)[~warm].mean() for k in range(len(dry))])
    print('Phase counts',counts,'two-sided Fisher',fisher_exact(counts).pvalue,'two-sided rotation',np.mean(abs(contrasts)>=abs(contrasts[0])-1e-10))

def matched_records():
    # Compare each fixed network against available records with the SAME dates
    # and a common 1900-2005 reference interval within each comparison.
    out=[]
    for start in [1800,1900]:
        for f in [s.X.loc[start:2005],s.composite(start,2005,True)]:
            rows=sample_steps(start=start,end=2005,f=f)
            v=dry_parts(rows)
            out.append(v[:2].sum()/v.sum()*100)
            print('Matched',start,2005,[(r['e']==0).sum() for r in rows],v,out[-1])
    return np.array(out).reshape(2,2)

def sensitivity():
    for kw in [dict(q=.20),dict(q=.30),dict(split=1965),dict(split=1975)]:
        v=dry_parts(sample_steps(**kw))
        print('Sensitivity',kw,v,v[:2].sum()/v.sum())
    for kw in [dict(L=3),dict(L=8),dict(detrend=True)]:
        print('ENSO sensitivity',kw,pathway(B=4999,**kw)[-1])
if __name__=='__main__':
    partition()
    matched_records()
    pathway()
    sensitivity()

