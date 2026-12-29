month=7
from pathlib import Path
import sys
sys.dont_write_bytecode=True
folder=Path(__file__).resolve().parents[0]
sys.path[:0]=[str(folder),str(folder.parent/'data/O'),str(folder.parent/'data/Climate')]
from theme import *
from enso_pathways import *
from matplotlib.patheffects import withStroke
from circulation_1970 import coordinate_weights,coarse,nc
def july_column():
    # ERA5 monthly means, single levels. Same native parameters as 1961-2011.
    root=data/'large scale/06_Moisture_transport'
    months=[]; chunks=[]
    for name in ('ERA5_column.nc','ERA5_column_2012_2014.nc'):
        with nc.Dataset(root/name) as ds:
            t=ds['valid_time']
            dates=nc.num2date(t[:],t.units)
            ix=[i for i,d in enumerate(dates) if 1970<=d.year<=2014 and d.month==month]
            months.extend([(dates[i].year,dates[i].month) for i in ix])
            xx,yy=[ds[k][:].data for k in ('longitude','latitude')]
            if chunks:
                np.testing.assert_array_equal(xo,xx);np.testing.assert_array_equal(yo,yy)
            xo,yo=xx,yy
            values=[]
            for key,pid in [('viwve',162071),('viwvn',162072),('vimdf',162084)]:
                a=ds[key]
                assert a.GRIB_paramId==pid and a.units==('kg m**-2 s**-1' if key=='vimdf' else 'kg m**-1 s**-1')
                values.append(a[:].filled(np.nan)[ix])
            chunks.append(np.stack(values))
    assert months==[(i,m) for i in range(1970,2015) for m in (month,)]
    raw=np.concatenate(chunks,axis=1);del chunks
    assert np.isfinite(raw).all()
    raw[2]*=86400  # 1 kg m^-2 = 1 mm liquid water
    x=np.arange(85,151);y=np.arange(15,61)
    wy=coordinate_weights(yo,y,1,True);wx=coordinate_weights(xo,x,1)
    U,V,D=[coarse(z,wy,wx).astype(float) for z in raw]
    return dict(x=x,y=y,U=U,V=V,D=D)
f=july_column()
assert np.array_equal(yr,np.arange(1970,2015)) and dry.sum()==7
# Each point is an input site. One label per regional PC1, no spatial interpolation.
sst=pd.read_csv(data/'large scale/01_Ocean/Nino34_monthly.csv')
sst=sst[sst.month==month].set_index('year').loc[yr,'Nino34']
np.testing.assert_array_equal(sst.index,yr)
sst=sst.to_numpy()-sst.mean()
obs=np.column_stack([X,sst])
rho=np.corrcoef(obs.T)[6:,:6]
assert np.isfinite(rho).all()
z=center(obs[s.block(len(yr),730,9999,5)])
lo,hi=np.percentile((z.transpose(0,2,1)@z/len(yr))[:,6:,:6],[2.5,97.5],axis=0)
fig=plt.figure(figsize=(19.4,13.4))
axs=np.array([[fig.add_axes([x,y,.431,.398]) for x in [.059,.54]] for y in [.554,.054]])
coords=[(99.9,30.7),(105.7,45.05),(105.15,27.45),(111.3,51.5),(135,30.1),(135.6,46.5)]
from matplotlib.patches import Ellipse
rings=[(98.75,36.3,6,3,-42),(106.4,39.1,14.2,5.25,8),(109.2,34.1,9,2.5,-6),(122.35,52.25,6.5,4.1,15),(132,35.85,14,3.55,-1),(125.5,42.65,9.25,4.65,19)]
tags=[(95,39),(107,43.4),(114.9,34.7),(116.6,52),(141,36),(132,44)]
def sites(ax,n):
    for k,group in enumerate(G):
        pts=s.meta.loc[list(s.ids[group])]
        x,y,w,h,t=rings[k]
        ring=Ellipse((x,y),w,h,angle=t,fill=False,ec=C[group],lw=2,ls=(0,(3,2)),zorder=6)
        ring.set_path_effects([withStroke(linewidth=3.8,foreground='white')])
        assert ring.get_path().contains_points(pts[['longitude','latitude']].values,transform=ring.get_patch_transform()).all(),group
        ax.add_patch(ring)
        ax.scatter(pts.longitude,pts.latitude,s=81,fc=C[group],ec='white',lw=1,zorder=7)
        p=pts[['longitude','latitude']].mean().to_numpy()
        if n==0:
            val=rho[0,k]
            label=group+'   '+('0.00' if abs(val)<.005 else ('%+.2f'%val).replace('-','−'))+(' *' if lo[0,k]>0 or hi[0,k]<0 else '')
        elif n in [1,2]:
            val=(mfc_sites if n==1 else vap_sites)[:,k].mean()
            label=group+'  '+('%+.2f'%val).replace('-','−')
        else:
            val=rh_sites[month-6,k]
            label=group+'  '+('0.0' if abs(val)<.05 else ('%+.1f'%val).replace('-','−'))
        ax.annotate(label,xy=p,xytext=coords[k],ha='center',va='center',
             arrowprops=dict(arrowstyle='-',color=C[group],lw=1.45,shrinkB=4),fontsize=18 if n==0 else 21,weight='bold',
             color=C[group],bbox=dict(fc='white',ec=C[group],lw=1.4,boxstyle='round,pad=.18'),zorder=9)
bounds=(92,16,145,55)
def map_grid(axis):
    axis.set_xlim(bounds[0],bounds[2])
    axis.set_ylim(bounds[1],bounds[3])
    xt=np.arange(100,141,10)
    yt=np.arange(20,51,5)
    axis.set_xticks(xt,[f'{i}°E' for i in xt])
    axis.set_yticks(yt,[f'{i}°N' for i in yt])
    axis.tick_params(labelleft=True,labelbottom=True,labelsize=15,pad=4)
ax=axs[0,0]
panel(ax,0)
geography(ax,bounds,True)
map_grid(ax)
sites(ax,0)
ax.text(.975,.055,'$r$ (PC1, July Niño 3.4 SST)',transform=ax.transAxes,ha='right',va='center',
        fontsize=15,bbox=dict(fc='white',ec='none',alpha=.94,pad=4),zorder=12)
c=axs[1,0]
panel(c,2)
from circulation_1970 import read_pair,inputs
# theme.geography caches land and coastline by extent only. Switch to coastline for both filled maps.
geography.cache.pop(bounds,None)
def clear_boundaries(axis):
    start=len(axis.collections)
    geography(axis,bounds)
    map_grid(axis)
    for k,linework in enumerate(list(axis.collections)[start:]):
        linework.set_zorder(3)
        linework.set_color('#304957' if k==0 else '#536571')
        linework.set_linewidth(1.05 if k==0 else .86)
        linework.set_path_effects([withStroke(linewidth=2.0,foreground=(1,1,1,.8))])
def inset_scale(axis,field,ticks,title,vector=None):
    # Use axes coordinates to keep the scale aligned across the two months.
    left=.58
    axis.add_patch(Rectangle((left,.017),.407,.164 if vector is None else .225,
        transform=axis.transAxes,facecolor='white',alpha=.94,edgecolor='none',zorder=10))
    cbax=axis.inset_axes([left+.026,.089,.355,.026],zorder=13)
    cb=fig.colorbar(field,cax=cbax,orientation='horizontal',ticks=ticks,extend='both')
    cb.ax.tick_params(labelsize=13.5,length=2.8,pad=2)
    cb.outline.set_visible(False)
    axis.text(left+.203,.148,title,transform=axis.transAxes,va='center',ha='center',fontsize=14.5,zorder=12)
    if vector is not None:
        key=axis.quiverkey(vector,left+.109,.207,80,'ΔIVT  80 kg m$^{-1}$ s$^{-1}$',coordinates='axes',labelpos='E',fontproperties={'size':14})
        key.set_zorder(14)
ax=axs[0,1]
panel(ax,1)
u,v=[contrast(f[q]) for q in ['U','V']]
# Verify both components against individual event deviations from phase-specific non-event means.
for key,field in [('U',u),('V',v)]:
    july=f[key]
    anomalies=np.concatenate([july[m&dry]-july[m&~dry].mean(0) for m in phases[:2]])
    assert len(anomalies)==7
    np.testing.assert_allclose(field,anomalies.mean(0),atol=1e-10)
from scipy.interpolate import RegularGridInterpolator
# The ERA5 divergence is supplied directly, not differentiated from a wind reconstruction.
mfc_all=-f['D']  # MFC = minus ERA5 vimdf, in mm/day
mfc_diff=contrast(mfc_all)
np.testing.assert_allclose(mfc_diff,-contrast(f['D']),atol=1e-10)
np.testing.assert_allclose(mfc_diff,np.concatenate([mfc_all[m&dry]-mfc_all[m&~dry].mean(0) for m in phases[:2]]).mean(0),atol=1e-9)
def event_deltas(a):
    delta=np.full_like(a,np.nan,dtype=float)
    for phase in phases[:2]:
        delta[phase]=a[phase]-a[phase&~dry].mean(0)
    return delta[dry]
def at_sites(arr):
    interp=RegularGridInterpolator((f['y'],f['x']),arr.transpose(1,2,0))
    return np.column_stack([interp(s.meta.loc[list(s.ids[group]),['latitude','longitude']].drop_duplicates().values).mean(0) for group in G])
mfc_sites=event_deltas(at_sites(mfc_all))
np.testing.assert_allclose(mfc_sites.mean(0),-contrast(at_sites(f['D'])),atol=1e-10)
print('July MFC differences (mm/day)',mfc_sites.mean(0),'positive counts',(mfc_sites>0).sum(0))
# Negative MFC anomalies in ochre, positive anomalies in teal.
moisture_colors=LinearSegmentedColormap.from_list('moisture_teal_ochre',[
    '#087d77','#32a799','#7ccbc0','#c4e9df','#fcfcf8',
    '#f7e8c6','#eac785','#d39a4e','#a56a2d'],N=256)
im=ax.contourf(f['x'],f['y'],mfc_diff,cmap=moisture_colors.reversed(),levels=np.arange(-4,4.01,.5),extend='both')
clear_boundaries(ax)
sites(ax,1)
x,y=np.meshgrid(f['x'],f['y'])
w=(x%3==0)&(y%3==0)&(x>92)&(y>=18)&(y<55)&(x<145)
w &= np.hypot(u,v)>=9  # Omit short vectors only. Shading retains all values.
qu=ax.quiver(x[w],y[w],u[w],v[w],color=ink,zorder=5,width=.0034,pivot='middle',scale=1360,minlength=0)
qu.set_path_effects([withStroke(linewidth=1.25,foreground='white')])
inset_scale(ax,im,np.arange(-4,5,2),'Δ MFC (mm d$^{-1}$)',qu)

with nc.Dataset(inputs.clim/'ERA5/mixed.nc') as ds:
    def sat(k):
        xh,yh,temp=read_pair(ds,k)
        temp=temp.astype(float)-273.15
        return xh,yh,np.exp(17.27*temp/(237.3+temp))
    xh,yh,ea=sat('d2m')
    _,_,es=sat('t2m')
    rh=np.clip(100*ea/es,0,100).reshape(45,2,len(yh),len(xh))
    actual=ea[month-6::2]*6.108  # July vapour pressure (hPa) from monthly mean dew point
    del ea,es
rhmap=contrast(rh)
rh_sites=[];near=[]
for g in G:
    pts=s.meta.loc[list(s.ids[g])]
    inds=np.unique([(np.argmin(abs(yh-pt.latitude)),np.argmin(abs(xh-pt.longitude))) for pt in pts.itertuples()],axis=0)
    near.append(actual[:,inds[:,0],inds[:,1]].mean(1))
    rh_sites.append(rh[:,:,inds[:,0],inds[:,1]].mean(2))
rh_sites=np.stack(rh_sites,axis=-1)
assert np.isfinite(rh_sites).all()
print('negative counts', (event_deltas(rh_sites)<0).sum(0))
rh_sites=contrast(rh_sites)
print('RH pp',rh_sites)

rhcolors=LinearSegmentedColormap.from_list('rh',['#ae5423','#df8744','#f5bc78','#fae5c7','#fffef9','#d7f1eb','#85cfc9','#3caaa6','#117878'])


vap_sites=event_deltas(np.column_stack(near))
assert np.isfinite(vap_sites).all()
np.testing.assert_allclose(vap_sites.mean(0),contrast(np.column_stack(near)),atol=1e-9)
print('July e differences',vap_sites.mean(0),'negative counts',(vap_sites<0).sum(0))
vapmap=contrast(actual)
c.set_facecolor('#edf2f7')
shade=c.pcolormesh(xh,yh,vapmap,cmap=rhcolors,vmin=-2,vmax=2,shading='auto',rasterized=True)
clear_boundaries(c)
sites(c,2)
inset_scale(c,shade,np.arange(-2,3),'Δ $e$ (hPa)')
a=axs[1,1]
panel(a,3)
a.set_facecolor('#edf2f7')
mesh=a.pcolormesh(xh,yh,rhmap[month-6],cmap=rhcolors,vmin=-6,vmax=6,shading='auto',rasterized=True)
clear_boundaries(a)
sites(a,3)
inset_scale(a,mesh,np.arange(-6,7,2),'Δ RH (percentage points)')
from matplotlib.text import Annotation
fig.canvas.draw()
for axis in axs.flat:
    labels=[t for t in axis.texts if isinstance(t,Annotation)]
    assert len(labels)==6 and all(t.get_text().startswith(g+' ') and '.' in t.get_text() for t,g in zip(labels,G))
    print('Labels:',[t.get_text() for t in labels])
    boxes=[t.get_bbox_patch().get_window_extent() for t in labels]
    assert all(axis.bbox.contains(*pt) for box in boxes for pt in box.get_points())
    assert not any(box.overlaps(other) for k,box in enumerate(boxes) for other in boxes[:k])
    np.testing.assert_allclose(axis.get_xlim(),bounds[::2])
    np.testing.assert_allclose(axis.get_ylim(),bounds[1::2])
finish(fig,'5')
