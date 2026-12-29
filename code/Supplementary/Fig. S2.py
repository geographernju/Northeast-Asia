from pathlib import Path
import sys,os
sys.dont_write_bytecode=True
folder=Path(__file__).resolve().parents[1]
data=Path(os.getenv('NEA_DATA',folder.parent/'data'))
sys.path[:0]=[str(folder),str(data/'O'),str(data/'Climate')]
from pca import projections
from theme import *

rows=list(projections(data))
fig,axes=plt.subplots(3,2,figsize=(20.8,14.6))
fig.subplots_adjust(left=.061,right=.986,bottom=.074,top=.923,wspace=.083,hspace=.105)
grey='#a9b2bc'
shade='#e5edf3'
for i,(ax,row) in enumerate(zip(axes.flat,rows)):
    g,color,ev,records,score,sm,start,end=row
    assert score.notna().all() and score.index.tolist()==list(range(1800,2015))
    print(g,records.min().min(),records.max().max(),score.min(),score.max())
    ax.axvspan(start-.5,end+.5,color=shade,lw=0,zorder=0)
    ax.axhline(0,color='#687886',ls=(0,(4,3)),lw=.9,zorder=1)
    ax.plot(records.index,records,color=grey,alpha=.69,lw=.85,zorder=2)
    ax.plot(score.index,score,color=color,lw=1.2,alpha=.86,zorder=3)
    ax.plot(sm.index,sm,color=color,lw=3.15,zorder=4)
    ax.set(xlim=(1799,2015),ylim=(-6.2,8.7),yticks=[-6,-4,-2,0,2,4,6],
           xticks=[1800,1830,1860,1890,1920,1950,1980,2014])
    ax.tick_params(length=4,pad=4,labelsize=17.5)
    ax.tick_params(axis='x',bottom=True,labelbottom=i>=4)
    ax.tick_params(axis='y',left=True,labelleft=i%2==0)
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color('#697785')
    ax.set_axisbelow(True)
    ax.grid(axis='y',lw=.55,color='#dce2e8')
    style=dict(transform=ax.transAxes,va='top',color=color,weight='bold',zorder=6)
    ax.text(.018,.97,f'({chr(97+i)})',fontsize=20,**dict(style,color=ink))
    ax.text(.088,.97,g,fontsize=21,**style)
    ax.text(.982,.97,f'PC1  {ev:.2%}',ha='right',fontsize=19,**style)
    if i>=4:ax.set_xlabel('Year',fontsize=21)
fig.text(.009,.499,'Standardized tree-ring δ¹⁸O',rotation=90,va='center',fontsize=23)
legend(fig,[handle('Individual records',grey,lw=1.5),handle('Projected PC1',ink,lw=1.3),
            handle('11-year mean',ink,lw=3.5),Patch(facecolor=shade,label=f'PC1 calibration ({start}–{end})')],
       y=.937,x=.5235,size=19.5)
finish(fig,'S2')



