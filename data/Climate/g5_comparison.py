from humidity_check import *
@cache
def results():
    t,r=arrays()
    cj,w=cru(6)
    assert w[-65:,4].min()>0
    years=np.arange(1951,2015)
    B=3999
    ix=np.column_stack([s.block(19,457,B,5),np.full(B,19),20+s.block(44,458,B,5)])
    ix=np.vstack([np.arange(64),ix])
    def metrics(h):
        x,y=t[ix],h[ix]
        out=[]
        for test,train in [(years<1970,years>1970),(years>1970,years<1970)]:
            o=x[:,test];p=y[:,test]
            e=residual(x[:,train],y[:,train],o,p)
            skill=100*(1-(e[:,:,4]**2).sum(1)/((o[:,:,4]-x[:,train,4].mean(1,keepdims=True))**2).sum(1))
            def norm(a):
                a=a-a.mean(1,keepdims=True)
                return a/np.sqrt((a*a).sum(1,keepdims=True))
            u=norm(e)
            links=(u[:,:,4:5]*u[:,:,[0,1,2,3,5]]).sum(1).mean(1)
            out.append(np.stack([(norm(o)[:,:,4]*norm(p)[:,:,4]).sum(1),skill,sync(e),links],axis=1))
        return np.stack(out,axis=-1)
    rows=[]
    for base,jun in [(r[2],r[1,:,4]),(r[4],np.diff(cj[-65:,4]))]:
        pair=[]
        for h in [base,base.copy()]:
            if pair:h[:,4]=jun
            m=metrics(h)
            np.testing.assert_allclose(m[0,1],site_transfer(t,h)[:,4])
            np.testing.assert_allclose(m[0,2],experiment(t,h)[-2:])
            print('r, skill, residual, links',m[0], 'sync',compare(t,h,years))
            cal=(years>=1981)&(years<=2003)
            e=residual(t[cal],h[cal],t,h)
            print('outside', [sync(e[k]) for k in [years<1970,((years>=1971)&(years<=1979))|(years>=2005)]])
            pair.append(m)
        d=pair[1]-pair[0]
        print('skill gain CI',np.percentile(d[1:,1],[2.5,97.5],axis=0),'shift CI',np.percentile(d[1:,2:,1]-d[1:,2:,0],[2.5,97.5],axis=0))
        rows.append(pair)
    return np.array(rows)
