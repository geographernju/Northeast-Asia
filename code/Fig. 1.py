from pathlib import Path
import sys,os
sys.dont_write_bytecode=True
folder=Path(__file__).resolve().parents[0]
data=Path(os.getenv('NEA_DATA',folder.parent/'data'))
sys.path[:0]=[str(folder),str(data/'O'),str(data/'Climate')]
import regional_pc1 as s
from regional_pc1 import G
from theme import *
from scipy.cluster.hierarchy import dendrogram, fcluster
import cartopy.crs as ccrs
from cartopy.io.shapereader import natural_earth
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
import geopandas as gpd
import pandas as pd
from shapely.geometry import box

WATER='#bedceb'
CRS=ccrs.PlateCarree()
# Label offsets in typographic points. Markers stay at their recorded coordinates,
# except O10 (see nudge below, needed because O10 and O11 are only 0.22 deg apart).
OFFSETS={1: (-16, 10), 2: (-13, -13), 3: (1, 16), 4: (14, -12), 5: (8, 6), 6: (-27, 22), 7: (9, 5), 8: (8, 7), 9: (-11, 11), 10: (9, 13), 11: (-8, 36), 12: (-8, -10), 13: (8, -10), 14: (9, -8), 15: (9, -10), 16: (12, 8), 17: (-10, 9), 18: (9, 0), 19: (10, 10), 20: (-10, -11), 21: (-10, -9), 22: (9, -8), 23: (10, 7), 24: (10, 10), 25: (10, -12), 26: (-5, -19), 27: (-10, 2), 28: (-12, 12), 29: (-2, 47), 30: (14, 9), 31: (11, 4), 32: (-10, 12), 33: (-10, 9), 34: (10, 12), 35: (-13, 13), 36: (-13, -15), 37: (13, -15), 38: (-8, -9), 39: (10, 12), 40: (9, 7), 41: (-11, 8)}

fig=plt.figure(figsize=(15,22))
b=fig.add_axes([.075,.07,.260,.39])
c=fig.add_axes([.382,.07,.593,.39])
def draw_map():
    sites=s.sites.copy()
    site_group={s.meta.at[k,'site_id']:s.mb[k] for k in s.labels}
    # Marker nudges (deg, positive = east / north), applied only for legibility where
    # site markers would otherwise overlap. True positions stay in the CSV.
    # O10 is 0.22 deg from O11; the other entries separate dense site clusters.
    NUDGE={'O10':(0.80,-0.80),
           'O1':(-0.24,0.24),'O2':(0.16,-0.15),'O3':(0.29,0.27),'O4':(0.37,0.00),
           'O25':(0.25,0.00),
           'O30':(0.49,0.00),
           'O35':(-0.48,0.42),'O36':(0.00,-0.60)}
    for sid,(dlon,dlat) in NUDGE.items():
        m=sites.site_id==sid
        sites.loc[m,'longitude']+=dlon
        sites.loc[m,'latitude']+=dlat
    west=min(90,int(sites.longitude.min()-3))
    east=max(146,int(sites.longitude.max()+4))
    south=min(31,int(sites.latitude.min()-2))
    north=max(62,int(sites.latitude.max()+4))
    bounds=(west,south,east,north)
    frame=box(*bounds)

    ax=fig.add_axes([.075,.534,.9,.451],projection=CRS)
    panel(ax,0)
    ax.set_extent([west,east,south,north],crs=CRS)
    ax.set_aspect(1.34)
    ax.set_facecolor(WATER)
    def layer(name,face,edge,width,z,category='physical',rank=None):
        f=natural_earth('10m',category,name)
        df=gpd.read_file(f,bbox=bounds)
        if rank is not None:df=df[df.scalerank<=rank]
        geoms=df.geometry.intersection(frame.buffer(1))
        ax.add_geometries(geoms[~geoms.is_empty],CRS,facecolor=face,edgecolor=edge,lw=width,zorder=z)
    layer('land','#f2efe3','none',0,0)
    layer('rivers_lake_centerlines','none','#98c5da',.52,1,rank=5)
    layer('lakes',WATER,'#8cb9ce',.4,2)
    layer('coastline','none','#728c96',.55,3)
    layer('admin_0_boundary_lines_land','none','#918d80',.72,4,'cultural')
    xs=range(90,east+1,10);ys=range(35,north,5)
    ax.gridlines(xlocs=xs,ylocs=ys,color='#697a7d',alpha=.38,linestyle=':',linewidth=.65,zorder=6)
    ax.set_xticks(list(xs));ax.set_yticks(list(ys))
    ax.xaxis.set_major_formatter(LongitudeFormatter());ax.yaxis.set_major_formatter(LatitudeFormatter())
    ax.tick_params(labelsize=17.7,pad=5)
    for name,x,y in [('Russia',126,56.6),('Mongolia',105,46.1),('China',115.3,34.2),('Japan',140.4,37.5)]:
        ax.text(x,y,name,color='#666758',fontsize=19.9,ha='center',va='center',fontstyle='italic',zorder=7)
    # Place the country names offshore with pointers to the peninsula.
    for name,anchor,pos in [('North Korea',(127.4,40.36),(130.25,40.62)),
                            ('South Korea',(128.25,37.54),(130.25,38.12))]:
        ax.annotate(name,xy=anchor,xytext=pos,ha='left',va='center',
                    fontstyle='italic',fontsize=18.8,color='#505343',zorder=8,
                    arrowprops=dict(arrowstyle='-',color='#636653',lw=.85,shrinkA=4,shrinkB=0))
    def label(text,x,y,dx,dy,color,sz=15.5):
        ax.annotate(text,(x,y),xytext=(dx,dy),textcoords='offset points',ha='left' if dx>0 else 'right',
            va='center',fontsize=sz,color=color,fontweight='bold',zorder=14,
            bbox=dict(facecolor='white',edgecolor='none',alpha=.91,pad=.85),
            arrowprops=dict(arrowstyle='-',color=color,lw=.72,shrinkA=1,shrinkB=4.2))

    from matplotlib.patches import Ellipse
    for reg,x,y,w,h,ang,tx,ty in [
        ('G1',98.75,36.3,6.0,3.0,-42,96.5,34.6),
        ('G2',106.4,39.1,14.2,5.25,8,106.4,42.6),
        ('G3',109.2,34.1,9,2.5,-6,109,32.0),
        ('G4',122.35,52.25,6.5,4.1,15,126.65,52.4),
        ('G5',132,35.85,14,3.55,-1,133,33.0),
        ('G6',125.5,42.65,9.25,4.65,19,125.5,45.9)]:
        ax.add_patch(Ellipse((x,y),w,h,angle=ang,fill=False,lw=1.55,ls=(0,(4,2)),ec=C[reg],zorder=6))
        ax.text(tx,ty,reg,ha='center',va='center',fontsize=19,weight='bold',color=C[reg],zorder=9,
                bbox=dict(fc='white',ec='none',alpha=.86,pad=1))
    groups=sites.groupby('site_id',sort=False)
    for sid,g in groups:
        x,y=g[['longitude','latitude']].iloc[0]
        reg=site_group[sid]
        color=C[reg] if reg in G else slate
        if len(g)>1:
            ax.scatter(x,y,s=164,facecolor='white',edgecolor=color,lw=1.25,zorder=11)
        ax.scatter(x,y,s=66,facecolor=color if reg in G else 'white',
                   edgecolor='white' if reg in G else color,lw=1.35,zorder=12)
        label(', '.join(g.map_label),x,y,*OFFSETS[int(sid[1:])],color,14.6)
    capitals=[('Beijing',116.4074,39.9042,8,-6),
              ('Ulaanbaatar',106.917,47.918,9,1),
              ('Pyongyang',125.762,39.039,-10,1),
              ('Seoul',126.978,37.5665,-9,2),
              ('Tokyo',139.692,35.690,9,-3)]
    for name,x,y,dx,dy in capitals:
        ax.scatter(x,y,s=63,marker='o',facecolor='white',edgecolor='#393731',lw=1.15,zorder=11)
        ax.scatter(x,y,s=11,marker='o',facecolor='#393731',edgecolor='none',zorder=12)
        ax.annotate(name,(x,y),xytext=(dx,dy),textcoords='offset points',fontsize=15.5,
                    ha='left' if dx>0 else 'right',color='#292823',va='center',zorder=11,
                    bbox=dict(facecolor='white',edgecolor='none',alpha=.83,pad=.65))

    from matplotlib.legend_handler import HandlerTuple
    def dot(size,face,edge,width=1.25):
        return Line2D([],[],ls='none',marker='o',ms=size,mfc=face,mec=edge,mew=width)
    class Overlay(tuple):
        pass
    def multiple(col,assigned):
        return Overlay((dot(13,'white',col),dot(8,col if assigned else 'white','white' if assigned else col)))
    black='#393731'
    symbols=[tuple(dot(8,C[g],'white',.6) for g in G),
             dot(8,'white',slate),
             (multiple(C['G2'],True),multiple(C['G5'],True),multiple(slate,False)),
             Overlay((dot(8,'white',black),dot(3.3,black,black,0))),
             Line2D([],[],color=red,lw=1.4)]
    ax.legend(symbols,['G1–G6','Ungrouped site','Multiple records','National capital','Monsoon boundary'],
              handler_map={tuple:HandlerTuple(ndivide=None,pad=.15),Overlay:HandlerTuple(ndivide=1)},
              loc='upper right',fontsize=14,frameon=True,edgecolor='none',framealpha=.97,
              fancybox=False,borderpad=.6,labelspacing=.45,handlelength=4.1)
    # The locator frames the full displayed extent and leaves all sites visible.
    from matplotlib.patches import Rectangle
    fig.canvas.draw()
    pos=ax.get_position()
    width=pos.width*.30
    height=width*fig.get_figwidth()/fig.get_figheight()*75/137
    inset=fig.add_axes([pos.x0,pos.y1-height,width,height],projection=CRS)
    inset.set_extent([35,172,0,75],crs=CRS)
    inset.set_facecolor(WATER)
    land=gpd.read_file(natural_earth('50m','physical','land'),bbox=(35,0,172,75))
    inset.add_geometries(land.geometry,CRS,facecolor='#f2efe3',edgecolor='#839399',lw=.38)
    monsoon=gpd.read_file(data/'Map'/'monsoon.shp').to_crs(4326)
    assert not monsoon.empty
    inset.add_geometries(monsoon.geometry,CRS,facecolor='none',edgecolor=red,lw=1.35,zorder=3)
    inset.add_patch(Rectangle((west,south),east-west,north-south,edgecolor='#21364b',
        facecolor='none',lw=1.25,zorder=4))
    assert sites.site_id.nunique()==groups.ngroups==41 and len(sites)==45 and set(site_group)==set(groups.groups)

draw_map()
# Prune unassigned tips only after the full site clustering. Retain merge heights.
keep=[i for i,k in enumerate(s.labels) if k in s.keys]
n=len(keep)
nodes={i:(j,1,s.mb[s.labels[i]]) for j,i in enumerate(keep)}
links=[]
colors={}
for t,(u,v,h,_) in enumerate(s.tree,len(s.labels)):
    left,right=nodes.get(int(u)),nodes.get(int(v))
    if left is None or right is None:
        nodes[t]=left or right
        continue
    i,ni,gi=left
    j,nj,gj=right
    group=gi if gi==gj else None
    k=n+len(links)
    nodes[t]=(k,ni+nj,group)
    colors[k]=C.get(group,slate)
    links.append([i,j,h,ni+nj])
Z=np.asarray(links,float)
classes=fcluster(Z,.60,criterion='distance')
groups=np.array([s.mb[s.labels[i]] for i in keep])
assert np.array_equal(classes[:,None]==classes,groups[:,None]==groups)
# Display the forest below the cut so region order never implies new merges.
tree=dendrogram(Z,no_plot=True)
order=[]
pos={}
for g in G:
    for j in tree['leaves']:
        if groups[j]==g:
            pos[j]=(0.,len(order)+.5)
            order.append(keep[j])
labels=[s.labels[j] for j in order]
assert sorted(order)==sorted(keep)
assert [s.mb[k] for k in labels]==sorted(groups)
for k,(i,j,h,_) in enumerate(Z,n):
    if h>.60:
        continue
    x1,y1=pos[int(i)]
    x2,y2=pos[int(j)]
    b.plot([x1,h,h,x2],[y1,y1,y2,y2],color=colors[k],lw=2.1)
    pos[k]=(h,(y1+y2)/2)
roots=set(pos)-{int(v) for row in Z if row[2]<=.60 for v in row[:2]}
assert len(roots)==len(G)
for k in roots:
    x,y=pos[k]
    b.plot([x,.6],[y,y],color=colors[k],lw=2.1)
b.set_ylim(n,0)
b.axvline(.6,color=red,lw=1.7,ls='--')
b.set(xlabel='Distance (1 − $r$)',xticks=np.arange(0,.61,.1),xlim=(.665,0),yticks=[])
b.spines['left'].set_visible(False)
panel(b,1,offset=39)
b.text(.6,1.014,'$r$ = 0.40',transform=b.get_xaxis_transform(),ha='center',va='bottom',color=red,fontsize=15)

M=s.R[np.ix_(order,order)].copy()
np.fill_diagonal(M,np.nan)
im=matrix(c,M,labels,labels,1,annot=False)
c.tick_params(labelsize=14,length=0,pad=4)
c.tick_params(axis='x',rotation=90)
for ticks in (c.get_xticklabels(),c.get_yticklabels()):
    for k,t in zip(labels,ticks):
        t.set_color(C[s.mb[k]])
        t.set_weight('bold')
panel(c,2,offset=39)
for g in G:
    ix=[i for i,k in enumerate(labels) if s.mb[k]==g]
    assert len(ix)==max(ix)-min(ix)+1
    c.add_patch(Rectangle((ix[0]-.5,ix[0]-.5),len(ix),len(ix),lw=2.1,ec=C[g],fill=False,zorder=5,clip_on=False))
    b.text(.659,.5+np.mean(ix),g,color=C[g],weight='bold',ha='center',va='center',fontsize=16)
bar(fig,im,[.415,.043,.53,.011],'Detrended correlation ($r$), 1961–2021',[-1,-.5,0,.5,1])
finish(fig,'1')


