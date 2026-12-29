from pathlib import Path
import sys,os
sys.dont_write_bytecode=True
folder=Path(__file__).resolve().parents[1]
data=Path(os.getenv('NEA_DATA',folder.parent/'data'))
sys.path[:0]=[str(folder),str(data/'O'),str(data/'Climate')]
from theme import *
from pc1_events import *
i,j=np.triu_indices(6,1);f=nets[0]
yr=np.arange(1815,2000)
D=np.diff(f.to_numpy(),axis=0)
R=np.array([np.corrcoef(D[k:k+30].T)[i,j] for k in range(len(yr))])
np.testing.assert_allclose(R.mean(1),rolling(f,31,True).values)

Y=f.index.to_numpy()
st,E=classify(f)
cols=[red,blue,'#76518c']
np.testing.assert_array_equal(yr,Y[15:-15])
assert E.shape==(215,4) and (E.sum(axis=1)==1).all()

fig=plt.figure(figsize=(18.2,12.3))
gs=fig.add_gridspec(2,1,left=.076,right=.977,top=.901,bottom=.082,height_ratios=[1.48,1],hspace=.34)
a,b=fig.add_subplot(gs[0]),fig.add_subplot(gs[1])
panel(a,0)
im=a.imshow(R.T,cmap=cmap,vmin=-.8,vmax=.8,aspect='auto',interpolation='nearest',extent=(1814.5,1999.5,14.5,-.5))
a.set_yticks(range(15),[G[x]+'–'+G[y] for x,y in zip(i,j)])
a.tick_params(axis='y',length=0,labelsize=14)
for h in np.arange(.5,14):a.axhline(h,c='white',lw=1.05)
for h in [4.5,8.5,11.5,13.5]:a.axhline(h,c=slate,lw=.85)
divides(a,True)
# Align moving-window centers with the annual event chart. No extrapolation at the ends.
a.set_facecolor('#edf1f4')
a.set(xlim=(1799.5,2014.5),xticks=[1800,1825,1850,1875,1900,1925,1950,1970,1990,2014],xlabel='Center year')
cb=fig.colorbar(im,cax=fig.add_axes([.70,.965,.25,.012]),orientation='horizontal',ticks=[-.8,-.4,0,.4,.8],extend='both')
cb.outline.set_visible(False);cb.ax.xaxis.tick_top()
fig.text(.68,.971,'31-year $r$',ha='right',va='center',fontsize=16)
panel(b,1)
for k,(v,col,light) in enumerate([((st>0).sum(1),red,'#e7a493'),(-(st<0).sum(1),blue,'#89b6d8')]):
    b.bar(Y,v,width=.89,color=np.where(np.abs(v)>=4,col,light),lw=0)
    b.axhline(4*(-1)**k,ls='--',c=col,lw=1.35)
b.axhline(0,c=ink,lw=1)
b.set(ylim=(-6.35,6.35),xlim=(1799.5,2014.5),xticks=[1800,1825,1850,1875,1900,1925,1950,1970,1990,2014],yticks=np.arange(-6,7,2),yticklabels=[6,4,2,0,2,4,6],ylabel='Number of regions')
divides(b)
b.legend(handles=[Patch(fc=col,label=lab) for col,lab in zip(cols[:2],events[:2])]+[handle('4-region threshold',slate,ls='--',lw=1.6)],loc='lower center',bbox_to_anchor=(.5,1.015),borderaxespad=0,ncol=3,fontsize=15,handlelength=1.55,columnspacing=1.05,handletextpad=.4,frameon=False)

b.set_xlabel('Year')
assert a.get_xlim()==b.get_xlim()
finish(fig,'S3')
