from pathlib import Path
import numpy as np,pandas as pd,runpy
ROOT=Path(__file__).resolve().parents[2]
import itertools
CUT=.40
COLORS={'G1':'#1769A6','G2':'#C5530B','G3':'#24804B','G4':'#8246AC',
        'G5':'#BD3166','G6':'#007F89','G7':'#976420','Unassigned':'#727981'}
def analyze(folder,verbose,include_candidate=False,unresolved='O41b'):
    meta=pd.read_csv(folder/'O/3. d18O_sites.csv').set_index('map_label',verify_integrity=True)
    data=pd.read_csv(folder/'O/4. d18O_series.csv').set_index('Year',verify_integrity=True).sort_index().loc[1961:2021]
    labels=list(data)
    assert set(labels)==set(meta.index) and len(labels)==len(meta)
    # Use the full network only as a pilot for choosing one chronology per site.
    pilot=cluster(meta,data,False,cut=.40)[-1]
    selected=[]
    for site,block in meta.groupby('site_id',sort=False):
        keys=list(block.index)
        if len(keys)==1:
            selected.extend(keys)
            continue
        # Both candidates face the same reference set and years. Each peer site
        # receives equal weight regardless of how many species were measured.
        groups={pilot[k] for k in keys}-{'Unassigned'}
        peers=[k for k in labels if pilot[k] in groups and meta.at[k,'site_id']!=site]
        if not peers and site=='O41':
            # Neither record has a qualifying pilot group. Test both in the coverage audit.
            assert unresolved in keys
            selected.append(unresolved)
            continue
        q=data[keys+peers].dropna()
        assert len(q)>=30 and meta.loc[peers,'site_id'].nunique()>=2
        x=q.index.to_numpy(float)
        design=np.column_stack((np.ones(len(x)),x-x.mean()))
        y=q.to_numpy()
        residual=y-design@np.linalg.lstsq(design,y,rcond=None)[0]
        corr=pd.DataFrame(residual,columns=q.columns).corr()
        scores=corr.loc[peers,keys].groupby(meta.loc[peers,'site_id']).mean().mean()
        selected.append(scores.idxmax())
        if verbose:print(site, len(q), 'common years',peers, scores.round(5).to_dict(),selected[-1])
    assert len(selected)==meta.site_id.nunique() and meta.loc[selected,'site_id'].is_unique
    # Apply the geographic exclusion after clustering, keeping original distances.
    m,ids,R,tree,membership=cluster(meta.loc[selected],data[selected],verbose)
    if not include_candidate:
        membership={k:('Unassigned' if v=='G6' else v) for k,v in membership.items()}

    return m,ids,R,tree,membership

def cluster(meta,data,verbose,cut=CUT):
    labels=list(data)
    # On each actual overlap, remove intercept and linear trend against calendar year.
    n=len(labels)
    R=np.eye(n)
    for i,j in itertools.combinations(range(n),2):
        q=data.iloc[:,[i,j]].dropna()
        if len(q)<20:
            if verbose:print('Masked:',labels[i],labels[j],len(q))
            r=np.nan
        else:
            x=q.index.to_numpy(dtype=float)
            x=x-x.mean()
            y=q.to_numpy()-q.to_numpy().mean(axis=0)
            y-=np.outer(x,x@y/(x@x))
            r=np.corrcoef(y.T)[0,1]
        R[i,j]=R[j,i]=r
    # Average linkage over eligible cross-cluster pairs only. No zero imputation.
    active={k:[k] for k in range(n)}
    tree=[];clusters=None
    while len(active)>1:
        def candidates():
            for i,j in itertools.combinations(active,2):
                a=R[np.ix_(active[i],active[j])]
                a=a[np.isfinite(a)]
                if a.size:yield 1-a.mean(),i,j
        h,i,j=min(candidates())
        if h>1-cut and clusters is None:clusters=list(active.values())
        u,v=active.pop(i),active.pop(j)
        if min(u)>min(v):i,j,u,v=j,i,v,u
        active[n+len(tree)]=u+v
        tree.append([i,j,h,len(u+v)])
    assert np.all(np.diff(np.array(tree)[:,2])>=-1e-10)
    member=dict.fromkeys(labels,'Unassigned')
    # Stable G numbers in the order of the proposed regional groups.
    anchors=['O5','O11','O12','O26','O34','O22','O31']
    groups=[]
    for cluster in clusters:
        keys=[labels[k] for k in sorted(cluster)]
        if meta.loc[keys,'site_id'].nunique()>=3 and len(data[keys].dropna())>=30:
            groups.append(keys)
    groups.sort(key=lambda keys:min([i for i,a in enumerate(anchors) if a in set(meta.loc[keys,'site_id'])]+[99]))
    assert len(groups)<=7
    for i,g in enumerate(groups,1):
        member.update(dict.fromkeys(g,'G'+str(i)))
        if verbose:print('G'+str(i),g,len(data[g].dropna()),'shared years')
    if verbose:print('Unassigned:',[k for k in labels if member[k]=='Unassigned'])
    return meta,labels,R,tree,member


def inventory(DATA):
    sites=pd.read_csv(DATA/'3. d18O_sites.csv')
    values=pd.read_csv(DATA/'4. d18O_series.csv',index_col='Year')
    assert sites.map_label.is_unique and set(sites.map_label)==set(values.columns)
    assert values.notna().any().all() and sites[['longitude','latitude']].notna().all().all()
    return sites
