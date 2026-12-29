"""Regional first differences. Wilson et al. 2010, NOAA study 11749, doi:10.25921/17jb-fg08.
https://www.ncei.noaa.gov/pub/data/paleo/treering/reconstructions/enso-wilson2010-comp-noaa.txt
No splicing of reconstructed annual and observed June indices.
"""
from modern_jj import *
from history_pc1 import nets,sync
from scipy.signal import detrend
from itertools import combinations
pairs=list(combinations(range(6),2))
def roll(t,n=41):
    return np.lib.stride_tricks.sliding_window_view(t,n,axis=0).swapaxes(-1,-2)
def association(x):
    q=center(x)
    return (q[...,:,-1:]*q[...,:,:-1]).mean(-2)
def pairs_r(t):
    z=center(t)
    return np.stack([(z[...,i]*z[...,j]).mean(-1) for i,j in pairs],axis=-1)
def rotate(t,B,seed,shared=False):
    # Common phase preserves all cross-spectra under a stationary linear null.
    r=np.fft.rfft(t,axis=0);n=len(t)
    rng=np.random.default_rng(seed)
    p=np.exp(2j*np.pi*rng.random((B,len(r),1)))
    p[:,0]=1
    if n%2==0:p[:,-1]=rng.choice([-1,1],(B,1))
    return np.fft.irfft(r[None]*p,n=n,axis=1)
def modern():
    h=np.diff(humidity(),axis=0)
    h=np.column_stack([h[:,g,0 if g==4 else 1] for g in range(6)])
    t=tree(1979,2014)
    a=oceans()[-35:,1,0,None]
    d=transport()
    def regions(key):
        v=np.diff(d[key].reshape(33,2,len(d['y']),len(d['x'])),axis=0)
        out=[]
        for i,g in enumerate(G):
            p=s.meta.loc[list(s.ids[g])]
            x,y=p.longitude.mean(),p.latitude.mean()
            bounds=(x-5,y-3,x+5,y+3) if key=='M' else (x-5,y-7,x+5,y-4)
            out.append(regionalmean(d['x'],d['y'],v,bounds)[:,0 if i==4 else 1])
        return np.column_stack(out)
    u,m=regions('V'),regions('M')
    r=[];p=[]
    for v in [u,m,h,t]:
        n=len(v);o=corr(v,a[:n]);null=corr(v,rotate(a[:n],4999,72))
        p.append((1+(np.max(abs(null),axis=1)[:,None]>=abs(o)).sum(0))/5000)
        r.append(o)
    # Out-of-fold OLS, held-out blocks and adjacent differences excluded.
    H=np.zeros((35,35));X=np.column_stack([np.ones(35),a])
    for start in range(0,35,5):
        ii=np.arange(35);tr=(ii<start-1)|(ii>start+5)
        H[start:start+5,tr]=X[start:start+5]@np.linalg.pinv(X[tr])
    vals=[]
    for v in [h,t]:
        e=v-H@v
        ref=np.zeros_like(v)
        for i in range(0,len(t),5):
            k=np.arange(len(t));ref[i:i+5]=v[(k<i-1)|(k>i+5)].mean(0)
        skill=100*(1-(e*e).sum(0)/((v-ref)**2).sum(0))
        raw=pairs_r(v);res=pairs_r(e)
        # Single-index projection on standardized series: exact additive covariance partition
        b=corr(v,a);proj=np.array([b[i]*b[j] for i,j in pairs])
        print('skill',skill,'mean raw residual projection',raw.mean(),res.mean(),proj.mean())
        print('pairs raw residual shift projection',np.stack([raw,res,raw-res,proj]))
        vals.append((skill,raw,res,proj))
    print('regional',np.array(r),'P',np.array(p))
    print('local',corr(m,h[:32]),corr(h,t))
    return np.array(r),np.array(p),vals
def historical():
    f=inputs.data/'large scale/01_Ocean/enso-wilson2010-comp-noaa.txt'
    w=pd.read_csv(f,sep='\t',comment='#',index_col=0,encoding='latin1').loc[1800:1998,['coa','tel']]
    assert np.array_equal(w.index,np.arange(1800,1999)) and np.isfinite(w.values).all()
    return np.diff(w.values,axis=0)
def histstat():
    h=historical();t=tree(1800,1998)
    out=[]
    for j in range(2):
        x=np.column_stack([t,h[:,j]])
        r=association(roll(x))
        blocks=association(x.reshape(3,66,7))
        fixed=association(roll(np.column_stack([tree(1800,1998,nets[1]),h[:,j]])))
        print(j,'full',association(x),'blocks',blocks,'ranges',r.min(0),r.max(0))
        # Compare window ranges to joint stationary surrogates, allowing for window search.
        def amplitude(z):
            c=np.cumsum(z,axis=-2)
            return c[...,40:,:]-np.concatenate([np.zeros_like(c[...,:1,:]),c[...,:-41,:]],axis=-2)
        def stat(z):
            u=amplitude(z)
            v=amplitude(z*z)-u*u/41
            co=amplitude(z[...,:,:6]*z[...,:,6:])-u[...,:,:6]*u[...,:,6:]/41
            return np.ptp(co/np.sqrt(v[...,:,:6]*v[...,:,6:]),axis=-2)
        np.testing.assert_allclose(stat(x),np.ptp(r,axis=0))
        null=np.vstack([stat(rotate(x,100,450+i)) for i in range(40)])
        p=(1+(null.max(1)[:,None]>=stat(x)).sum(0))/4001
        print('range adj P',p,'fixed blocks',association(np.column_stack([tree(1800,1998,nets[1]),h[:,j]]).reshape(3,66,7)))
        out.append((r,blocks,fixed,p))
    print('proxy agreement',metric(h[:,0],h[:,1]),[metric(z[:,0],z[:,1]) for z in h.reshape(3,66,2)])
    return out


def history_pairs():
    # Express the effect in correlation units. Prediction excludes adjacent years.
    w=historical().reshape(3,66,2)
    def evaluate(t):
        rows=[];skill=[]
        for y,a in zip(t.reshape(3,66,6),w):
            r=[pairs_r(y)];local=[]
            for j in range(2):
                X=np.column_stack([np.ones(len(a)),a[:,j]])
                e=np.empty_like(y);b=e.copy()
                for k in range(0,66,5):
                    ii=np.arange(66);tr=(ii<k-1)|(ii>k+5)
                    e[k:k+5]=y[k:k+5]-X[k:k+5]@np.linalg.lstsq(X[tr],y[tr],rcond=None)[0]
                    b[k:k+5]=y[k:k+5]-y[tr].mean(0)
                local.append(100*(1-(e**2).sum(0)/(b**2).sum(0)))
                r.append(pairs_r(e))
            rows.append(r);skill.append(local)
        z=np.array(rows)
        return z[:,0:1]-z[:,1:],z.mean(-1),np.array(skill)
    result=evaluate(tree(1800,1998));fixed=evaluate(tree(1800,1998,nets[1]))
    print('sync raw & adjusted',result[1],'skill',result[2],'pairs',result[0],'fixed',fixed[0][-1])
    return result,fixed

def calendar_check():
    f=pd.read_csv(inputs.data/'large scale/01_Ocean/Nino34_monthly.csv')
    m=f.pivot(index='year',columns='month',values='Nino34')
    v=m.loc[1979:2014,1:11].values
    a=np.diff((v.sum(1)+m.loc[1978:2013,12].values)/12)
    assert np.isfinite(a).all()
    print('Dec-Nov check',corr(tree(1979,2014),a[:,None]),metric(a,oceans()[-35:,1,0]),corr(historical()[-19:],a[:19,None]))
