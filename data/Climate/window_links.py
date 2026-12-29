from regional_rh import *
others=[0,1,2,3,5]
def links(x):
    z=center(x)
    return (z[...,4:5]*z[...,others]).mean(-2)
def diagnose(t,h,q,j,m,b):
    def cross(x,y):
        return (x[...,4:5]*y[...,others]).mean(-2).mean(-1)
    def part(x):
        return (x-x.mean(-2,keepdims=True))/h.std(-2,keepdims=True)
    a,d=part(m),part(b)
    pieces=[cross(a,a),cross(d,d),cross(a,d)+cross(d,a)]
    np.testing.assert_allclose(sum(pieces),links(h).mean(-1),atol=1e-7)
    def partial(x,y,z):
        def res(u):return u-z*(u*z).mean(-2,keepdims=True)
        return corr(res(center(x)),res(center(y))).mean(-1)
    controls=[partial(h[...,4:5],h[...,others],center(j[...,4:5])),
        corr(h[...,4:5],j[...,4:5])[...,0]]
    g=[t,h,q]
    return np.stack([*[links(x).mean(-1) for x in g],*[sync(x[...,others]) for x in g],*pieces,*controls],axis=-1)
def link_test():
    t,r=regional();h,m,b,_,_=match_fields()
    vals=[t,h,r[5],r[2],m,b]
    z=[]
    for i,n in [(0,19),(20,44)]:
        ix=i+np.vstack([np.arange(n),s.block(n,457+int(i>0),3999,5)])
        z.append(diagnose(*[x[ix] for x in vals]))
    delta=z[1]-z[0]
    print('early late shift and CI',np.array([z[0][0],z[1][0],delta[0],*np.percentile(delta[1:],[2.5,97.5],axis=0)]).T.round(3))
    pairs=np.stack([links(x[k]) for x in vals[:3] for k in [slice(19),slice(20,None)]])
    for y in [1965,1970,1975,1980]:
        print(y,[(links(x[y-1950:]).mean()-links(x[:y-1951]).mean()).round(3) for x in vals[:3]])
    for f in nets:
        x=tree(1950,2005,f)
        print('network',links(x[:19]).mean(),links(x[20:]).mean())
    return pairs,z,delta
