from pathlib import Path
import sys,os
sys.dont_write_bytecode=True
folder=Path(__file__).resolve().parents[1]
data=Path(os.getenv('NEA_DATA',folder.parent/'data'))
sys.path[:0]=[str(folder),str(data/'O'),str(data/'Climate')]
import regional_pc1 as s
from regional_pc1 import G
from theme import *
fig=plt.figure(figsize=(16.4,13.5))
a=fig.add_axes([.066,.091,.475,.812])
gridr=fig.add_gridspec(6,1,left=.636,right=.975,bottom=.091,top=.903,hspace=.19)
panel(a,0)

keys=list(s.sites.map_label)
a.set_yticks(range(45),keys)
a.set_ylim(44.6,-.6);a.set_xlim(1797,2018)
a.set_xticks([1800,1850,1900,1950,2000])
a.tick_params(axis='y',labelsize=13,pad=5,length=0)
for j,(t,k) in enumerate(zip(a.get_yticklabels(),keys)):
    col=C[s.mb[k]] if k in s.keys else '#939faa'
    t.set_color(col)
    if k in s.keys:t.set_weight('bold')
    years=s.raw.loc[1800:2014,k].dropna().index.to_numpy()
    for piece in np.split(years,np.flatnonzero(np.diff(years)>1)+1):
        if len(piece):a.plot([piece[0]-.5,piece[-1]+.5],[j,j],lw=5,color=col,solid_capstyle='butt')
divides(a);a.set_xlabel('Year');a.set_xticks([1800,1850,1900,1950,1970,2000]);grid(a,'x')
for i,g in enumerate(G):
    b=fig.add_subplot(gridr[i]);x=s.cnt.index;y=s.cnt[g]
    b.step(x,y,where='mid',color=C[g],lw=2.5)
    b.fill_between(x,0,y,step='mid',color=C[g],alpha=.13)
    b.set(ylim=(0,6.5),xlim=(1799.5,2014.5),yticks=[0,2,4,6],xticks=[1800,1850,1900,1950,1970,2014])
    b.set_ylabel(g,color=C[g],fontsize=18,weight='bold',rotation=0,labelpad=21)
    divides(b);grid(b)
    if i==0:
        panel(b,1)
        b.text(.98,1.08,'Records ($n$)',ha='right',va='bottom',transform=b.transAxes,fontsize=15)
    if i<5:b.tick_params(labelbottom=False)
    else:b.set_xlabel('Year')
legend(fig,[handle(g,C[g],lw=5) for g in G]+[handle('Not in a regional index','#939faa',lw=5)],y=.935,x=.521)
finish(fig,'S1')
