"""Disjoint annual steps, within-period standardization as in Fig. 2."""
from pc1_events import *
names=['Enter dry','Leave dry','Enter wet','Leave wet','Dry ↔ wet','Dry → dry','Wet → wet','Opposed, no dry/wet','Other → other']
def masks(c):
    a,b=c[:-1],c[1:]
    m=np.array([(a>=2)&(b==0),(a==0)&(b>=2),(a>=2)&(b==1),(a==1)&(b>=2),
        ((a==0)&(b==1))|((a==1)&(b==0)),(a==0)&(b==0),(a==1)&(b==1),
        (a>=2)&(b>=2)&((a==2)|(b==2)),(a==3)&(b==3)]).T
    assert (m.sum(1)==1).all()
    return m
def sample_steps(end=2014,split=1970,f=nets[0],n=4,q=.25,start=1800):
    assert f.index.min()<=start<split<=end<=f.index.max()
    st,E=classify(f,q=q,n=n)
    out=[]
    for lo,hi in [(start,split-1),(split,end)]:
        k=(f.index>=lo)&(f.index<=hi)
        assert (np.diff(f.index[k])==1).all()
        d=np.diff(f.values[k],axis=0)
        e=E[k].argmax(1);m=masks(e)
        i,j=np.triu_indices(6,1)
        z=center(d);score=(z[:,i]*z[:,j]).mean(1)
        same=(d[:,i]*d[:,j]>0).mean(1)
        aligned=np.maximum((d>0).sum(1),(d<0).sum(1))
        contrib=score@m/len(d)
        assert np.isclose(contrib.sum(),np.corrcoef(d.T)[i,j].mean())
        out.append(dict(d=d,m=m,score=score,same=same,aligned=aligned,contrib=contrib,e=e))
    return out
def components(rows,groups=((0,1),)):
    # Symmetric midpoint decomposition. No means imputed for absent strata.
    def factors(row):
        mask=np.array([row['m'][:,g].any(1) for g in groups])
        mask=np.vstack([mask,~mask.any(0)])
        assert (mask.sum(0)==1).all() and mask.sum(1).min()>0
        return mask.mean(1),mask@row['score']/mask.sum(1)
    p0,s0=factors(rows[0]);p1,s1=factors(rows[1])
    freq=(p1-p0)*(s1+s0)/2
    strength=(s1-s0)*(p1+p0)/2
    assert np.isclose((freq+strength).sum(),rows[1]['score'].mean()-rows[0]['score'].mean())
    return np.stack([freq,strength])
def blocks(rows,L=5,B=9999):
    ans=[]
    for k,row in enumerate(rows):
        idx=s.block(len(row['d']),110+k,B,L)
        z=center(row['d'][idx]);p=(z.sum(2)**2-(z*z).sum(2))/30
        ans.append(np.column_stack([np.einsum('bt,btk->bk',p,row['m'][idx])/p.shape[1],p.mean(1),row['same'][idx].mean(1),(row['aligned'][idx]>=5).mean(1)]))
    return ans[1]-ans[0]
def summary(rows):
    v=rows[1]['contrib']-rows[0]['contrib']
    for r in rows:
        k=r['m'][:,:2].any(1)
        print(r['m'].sum(0),r['contrib'],r['score'].mean(),r['score'][k].mean(),r['score'][~k].mean(),r['same'][k].mean(),r['same'][~k].mean(),np.bincount(r['aligned']))
    print('delta',v,v/v.sum())
    for g in [((0,1),),((0,),(1,),(2,),(3,)),((0,1),(2,3),(7,))]:
        w=components(rows,g);print(g,w,w.sum(1)/v.sum())
    boot=blocks(rows)
    print('CI',np.percentile(np.c_[boot[:,:2].sum(1),boot[:,9:]],[2.5,97.5],0))



