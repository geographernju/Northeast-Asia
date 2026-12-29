'''Visual conventions for the six-region figures.'''
from pathlib import Path
from string import ascii_lowercase
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap,ListedColormap
from matplotlib.patches import Rectangle,Patch
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from matplotlib.font_manager import findfont
from network import COLORS
C=COLORS
ink='#152e42'; slate='#526d80'; line='#d9e3ea';blue='#236695';red='#b2422f';gold='#b87b24';teal='#087a76'
cmap=LinearSegmentedColormap.from_list('synchrony',['#153f75','#468ac0','#acd3e7','#f8f7f0','#fac5a7','#d36547','#922638'],513)
cmap.set_bad('#e9eef1')
assert 'times' in findfont('Times New Roman',fallback_to_default=False).lower()
plt.rcParams.update({'font.family':'Times New Roman','font.size':16,'axes.labelsize':17,'axes.titlesize':19,'axes.titleweight':'bold','axes.titlelocation':'left','axes.titlepad':12,'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'axes.edgecolor':'#7590a1','axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.9,'mathtext.fontset':'stix','legend.frameon':False,'legend.fontsize':15,'xtick.labelsize':15,'ytick.labelsize':15,'lines.solid_capstyle':'round','savefig.facecolor':'white','figure.facecolor':'white','axes.unicode_minus':True})
def panel(ax,i,offset=6):
    # Place labels clear of data and outside the upper-left spine.
    from matplotlib.transforms import ScaledTranslation
    pos=ax.transAxes+ScaledTranslation(0,offset/72,ax.figure.dpi_scale_trans)
    return ax.text(0,1,'('+ascii_lowercase[i]+')',transform=pos,ha='left',va='bottom',
                   color=ink,weight='bold',fontsize=20,zorder=50,clip_on=False,gid='panel-letter')
def grid(ax,axis='y'):
    ax.set_axisbelow(True);ax.grid(axis=axis,color=line,lw=.8)
def zero(ax,v=False):
    (ax.axvline if v else ax.axhline)(0,color='#8697a3',lw=1.05,zorder=1,ls=(0,(4,3)))
def tint(labels):
    for t in labels:
        if t.get_text() in C:t.set_color(C[t.get_text()]);t.set_weight('bold')
def num(x,prec=2):
    return f'{x:.{prec}f}'.replace('-','−') if abs(x)>=.5*10**-prec else f'{0:.{prec}f}'
def matrix(ax,A,rows,cols,lim=.7,size=15,annot=True,palette=cmap,mask=None,ticks=True,stars=None):
    A=np.array(A,float)
    if mask is not None:A[mask]=np.nan
    im=ax.imshow(A,cmap=palette,vmin=-lim,vmax=lim,aspect='auto',interpolation='nearest')
    if annot:
        for (i,j),x in np.ndenumerate(A):
            if np.isfinite(x):
                txt=num(x)+(' *' if stars is not None and stars[i,j] else '')
                ax.text(j,i,txt,ha='center',va='center',fontsize=size,color='white' if abs(x)>.675*lim else ink)
    ax.set_xticks(range(len(cols)),cols);ax.set_yticks(range(len(rows)),rows)
    if ticks:ax.xaxis.tick_top()
    ax.tick_params(length=0,pad=6)
    tint(ax.get_xticklabels());tint(ax.get_yticklabels())
    ax.set_xticks(np.arange(A.shape[1]+1)-.5,minor=True)
    ax.set_yticks(np.arange(A.shape[0]+1)-.5,minor=True)
    ax.tick_params(which='minor',length=0)
    ax.grid(which='minor',color='white',linewidth=1.4)
    for sp in ax.spines.values():sp.set_visible(False)
    return im
def bar(fig,im,rect,label,ticks=None):
    cb=fig.colorbar(im,cax=fig.add_axes(rect),orientation='horizontal',ticks=ticks)
    cb.outline.set_visible(False);cb.ax.tick_params(labelsize=14,length=3);cb.set_label(label,fontsize=16,labelpad=4)
def handle(label,color,marker=None,ls='-',lw=2.6):
    return Line2D([],[],label=label,color=color,marker=marker,ls=ls,lw=lw,ms=8)
def legend(fig,items,y=.02,n=None,x=.5,size=15):
    fig.legend(handles=items,loc='lower center',bbox_to_anchor=(x,y),ncol=n or len(items),fontsize=size,handlelength=1.85,columnspacing=1.45,handletextpad=.55)
def finish(fig,key):
    dest=Path(__file__).resolve().parents[1]/'result'
    if key.startswith('S'):dest=dest/'01_Supplementary'
    dest.mkdir(exist_ok=True,parents=True)
    f=dest/f'Fig. {key}.png'
    tmp=f.with_suffix('.tmp.png')
    fig.savefig(tmp,dpi=300,bbox_inches='tight',pad_inches=.2)
    plt.close(fig);tmp.replace(f)
def geography(ax,bounds,land=False):
    import geopandas as gp
    from cartopy.io.shapereader import natural_earth
    from functools import lru_cache
    from shapely.geometry import box
    if bounds not in geography.cache:
        def read(c,k):
            shape=gp.read_file(natural_earth('10m',c,k),bbox=bounds).geometry
            geom=shape.intersection(box(*bounds).buffer(.5)).simplify(.045)
            return geom[~geom.is_empty]
        geography.cache[bounds]=[read('physical','land' if land else 'coastline'),read('cultural','admin_0_boundary_lines_land')]
    coast,border=geography.cache[bounds]
    if land:
        ax.set_facecolor('#dfedf3');coast.plot(ax=ax,facecolor='#f5f3ea',edgecolor='#7895a2',lw=.6,aspect=None)
    else:coast.plot(ax=ax,color='#314857',lw=.7,aspect=None)
    border.plot(ax=ax,color='#697e85',lw=.6,aspect=None)
    w,s,e,n=bounds
    ax.set(xlim=(w,e),ylim=(s,n),aspect='auto')
    ax.set_xticks([i for i in range(80,151,10 if land else 20) if w<i<e],[f'{i}°E' for i in range(80,151,10 if land else 20) if w<i<e])
    ax.set_yticks([i for i in range(10,61,5 if land else 10) if s<i<n],[f'{i}°N' for i in range(10,61,5 if land else 10) if s<i<n])
    for sp in ax.spines.values():sp.set_visible(True)
geography.cache={}

def synoptic(lon,lat,layers,upper):
    import regional_pc1 as s
    G=s.G
    fig,axs=plt.subplots(3,2,figsize=(16.9,15.5))
    fig.subplots_adjust(left=.069,right=.983,bottom=.131,top=.955,wspace=.137,hspace=.23)
    ref=5 if upper else 15
    for i,(g,ax) in enumerate(zip(G,axs.flat)):
        r,p,u,v=layers[i]
        im=ax.pcolormesh(lon,lat,r,cmap=cmap,vmin=-.65,vmax=.65,shading='nearest',rasterized=True)
        geography(ax,(70,16,149,59))
        a,b=np.where(p<.05)
        ax.scatter(lon[b],lat[a],s=4.2,color='#132d42',alpha=.68,lw=0,zorder=3)
        use=np.ix_(np.flatnonzero((lat>=18)&(lat<=57))[::4],np.flatnonzero((lon>=72)&(lon<=147))[::4])
        yy,xx=use
        q=ax.quiver(lon[xx.ravel()],lat[yy.ravel()],u[use],v[use],angles='uv',pivot='mid',scale_units='width',scale=ref*22,width=.00315,minlength=.15,headwidth=3.6,headlength=4.2,color='#172b3a',zorder=4)
        pts=s.meta.loc[s.ids[g]]
        ax.scatter(pts.longitude,pts.latitude,s=95,color=C[g],edgecolor='white',lw=1.35,zorder=5)
        panel(ax,i,g,21);ax._left_title.set_color(C[g])
        ax.set_title('May–August   ·   1970–2014',loc='right',fontsize=15,weight='normal',color=slate)
        ax.tick_params(labelbottom=i>=4,labelleft=i%2==0)
    bar(fig,im,[.086,.067,.42,.014],'PC1 vs. '+('Z500' if upper else 'moisture flux divergence')+' (r)',[-.6,-.3,0,.3,.6])
    ax.quiverkey(q,.593,.075,ref,'850 hPa   ·   5 g kg⁻¹ m s⁻¹ per SD' if upper else 'Surface–300 hPa   ·   15 kg m⁻¹ s⁻¹ per SD',coordinates='figure',labelpos='E',fontproperties={'size':15})
    fig.text(.755,.031,'•   Pointwise P < 0.05',ha='center',fontsize=16)
    return fig
def draw_mode_maps(detail,key):
    from region_modes import mode_maps, G,s
    rows=2 if detail else 3
    fig,axs=plt.subplots(rows,2,figsize=(17.9,rows*4.78+1.75))
    fig.subplots_adjust(left=.065,right=.984,top=.913 if detail else .936,bottom=.14 if detail else .105,hspace=.244,wspace=.108)
    for i,(name,years,x,y,R,lim,bounds) in enumerate(mode_maps(detail)):
        for j,a in enumerate(axs[i]):
            im=a.pcolormesh(x,y,R[j],cmap=cmap,vmin=-.8,vmax=.8,shading='nearest')
            geography(a,bounds)
            if detail and i==0:
                a.set_xticks([60,90,120,150,180],['60°E','90°E','120°E','150°E','180°'])
                a.set_yticks([-20,0,20,40,60],['20°S','0°','20°N','40°N','60°N'])
            else:
                for g in G:
                    pts=s.meta.loc[s.ids[g]]
                    a.scatter(pts.longitude,pts.latitude,s=54,fc=C[g],ec='white',lw=1,zorder=5)
            iy,ix=np.where(np.abs(R[j])>lim[j])
            print(name,j,lim[j],len(ix))
            a.scatter(x[ix],y[iy],s=6,color=ink,lw=0,zorder=4)
            panel(a,i*2+j,'Δ'+name,17)
            a.set_title(f'{years[0]+1}–{years[-1]}',loc='right',fontsize=15,weight='normal',color=slate)
    for a,name in zip(axs[0],['Common ΔPC1','East–west ΔPC1']):
        box=a.get_position()
        fig.text((box.x0+box.x1)/2,.985,name,va='top',ha='center',color=ink,weight='bold',fontsize=21)
    bar(fig,im,[.095,.071 if detail else .055,.38,.014],'Correlation of annual changes ($r$)',[-.8,-.4,0,.4,.8])
    fig.text(.744,.065 if detail else .05,'May–August     ·     Dots: field-adjusted $P$ < 0.05',ha='center',fontsize=16)
    finish(fig,key)

# Periods shared by the long-record and modern response figures.
EPOCHS=((1800,1969),(1970,2014))
EPOCH_NAMES=[f'{u}–{v}' for u,v in EPOCHS]
EPOCH_COLORS=[slate,teal]
def divides(ax,labels=False):
    for x in [1969.5]:ax.axvline(x,color=ink,lw=1.25,ls=(0,(4,3)),alpha=.72)
    if labels:
        for (l,r),lab in zip(EPOCHS,EPOCH_NAMES):
            ax.text((l+r)/2,1.023,lab,ha='center',va='bottom',transform=ax.get_xaxis_transform(),weight='bold',fontsize=15)
def bubble_field(ax,mat,xlabs,ylabs,sig=None,scale=900,top=False):
    n,m=mat.shape
    yy,xx=np.indices(mat.shape)
    ax.set(xticks=range(m),xticklabels=xlabs,yticks=range(n),yticklabels=ylabs,xlim=(-.5,m-.5),ylim=(n-.5,-.5))
    ax.set_xticks(np.arange(m-1)+.5,minor=True);ax.set_yticks(np.arange(n-1)+.5,minor=True)
    ax.grid(which='minor',color='#e2e9ec',lw=.85);ax.set_axisbelow(True)
    if top:ax.xaxis.tick_top()
    ax.tick_params(which='both',length=0,pad=6)
    for sp in ax.spines.values():sp.set_visible(False)
    if sig is None:sig=np.ones_like(mat,dtype=bool)
    for sign,col in [(True,red),(False,blue)]:
        for full in [False,True]:
            k=((mat>0)==sign)&(sig==full)
            ax.scatter(xx[k],yy[k],s=scale*np.abs(mat[k]),fc=col if full else 'white',ec=col,lw=1.45)
    tint(ax.get_xticklabels());tint(ax.get_yticklabels())
def bubble_key(scale,test=False):
    items=[Patch(color=red,label='Positive'),Patch(color=blue,label='Negative')]
    if test:items.extend([Line2D([],[],marker='o',lw=0,ms=10,mec=slate,mfc=fc,label=lab) for fc,lab in [(slate,'$P < 0.05$'),('white','$P ≥ 0.05$')]])
    return items+[Line2D([],[],marker='o',lw=0,ms=np.sqrt(scale*r),mfc='#e1e8ed',mec=slate,label=('$|r|$ = ' if r==.2 else '')+str(r)) for r in [.2,.4,.6]]


