from pathlib import Path
import sys
sys.dont_write_bytecode=True
folder=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(folder),str(folder.parent/'data/O'),str(folder.parent/'data/Climate')]
from theme import *
from enso_pathways import *

fig,(a,b)=plt.subplots(2,1,figsize=(16,9.6),gridspec_kw={'height_ratios':[.85,1.15]})
fig.subplots_adjust(left=.095,right=.967,top=.918,bottom=.074,hspace=.35)
panel(a,0)
time=yr[0]+np.arange(O.size)/12
for y in yr[dry]:
    a.axvspan(y,y+1,fc=gold,alpha=.205)
    if y==1983:continue
    a.text(1983 if y==1982 else y+.5,2.82,'1982–83' if y==1982 else str(y),ha='center',color=ink,fontsize=14,weight='bold')
for sign,col in [(1,red),(-1,blue)]:
    a.fill_between(time,0,O.ravel(),where=O.ravel()*sign>=0,color=col,alpha=.8,interpolate=True)
    a.axhline(sign*.5,color=col,ls=':',lw=1.1)
a.plot(time,O.ravel(),c=ink,lw=1.15)
a.axhline(0,c=slate,lw=1)
a.set(xlim=(1970,2015),ylim=(-2.45,3.36),xticks=[1970,1975,1980,1985,1990,1995,2000,2005,2010,2014],ylabel='ONI (°C)')
a.legend(handles=[Patch(fc=gold,alpha=.26,label='Concurrent dry years')],loc='lower center',bbox_to_anchor=(.5,1.015),borderaxespad=0,fontsize=15)
panel(b,1)
b.set_ylabel('ΔRH (percentage points)',fontsize=16,labelpad=10)
H=local()[1]
D=np.zeros_like(H)
for k in phases[:2]:D[k]=H[k]-H[k&~dry].mean(0)
np.testing.assert_allclose(D[dry].mean(0),contrast(H))
arr=np.vstack([D[dry],contrast(H)]).T
lim=np.ceil(abs(arr).max())
b.pcolormesh(np.arange(9),np.arange(7),arr,cmap=cmap.reversed(),vmin=-lim,vmax=lim,edgecolors='white',lw=1.5)
b.set(xticks=np.arange(8)+.5,xticklabels=[*yr[dry],'Mean'],yticks=np.arange(6)+.5,yticklabels=[g+('  Jun' if g=='G5' else '  Jul') for g in G],ylim=(6,0))
for tick,g in zip(b.get_yticklabels(),G):tick.set_color(C[g]);tick.set_weight('bold')
for spine in b.spines.values():spine.set_visible(False)
b.tick_params(length=0,pad=6,labelsize=16)
b.axvline(7,color=ink,lw=1.8)
for (i,j),v in np.ndenumerate(arr):
    b.text(j+.5,i+.5,num(v,1),ha='center',va='center',weight='bold' if j==7 else 'normal',fontsize=17,color='white' if abs(v)>.64*lim else ink)
print('RH mean',arr[:,-1],arr[:,-1].mean())
finish(fig,'S5')
