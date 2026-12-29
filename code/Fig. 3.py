from pathlib import Path
import sys
sys.dont_write_bytecode=True
folder=Path(__file__).resolve().parents[0]
data=folder.parent/'data'
sys.path[:0]=[str(folder),str(data/'O'),str(data/'Climate')]
from theme import *
from pair_sync import *
early,late,delta,band,reg,ci=compute()
strong=(band[0]>0)|(band[1]<0)
from matplotlib.patches import FancyArrowPatch
fig,axs=plt.subplots(2,2,figsize=(17.8,11.9))
fig.subplots_adjust(left=.066,right=.966,bottom=.088,top=.901,hspace=.277,wspace=.19)
xy=np.array([s.meta.loc[list(s.ids[g]),['longitude','latitude']].mean().values for g in G])
bends={0:.07,1:.04,2:-.13,3:.32,4:-.20,5:0,6:-.07,7:.08,8:-.06,9:.27,10:.06,11:.02,12:-.25,13:0,14:0}
width=lambda x:.55+10*abs(x)
for k,(ax,arr) in enumerate(zip(axs.flat,[early,late,delta])):
    geography(ax,(93,29,137,56),True)
    panel(ax,k)
    ax.text(.025,.955,['1800–1969','1970–2014','$Δr$'][k],transform=ax.transAxes,ha='left',va='top',fontsize=17,weight='bold',zorder=9,bbox=dict(fc='white',ec='none',alpha=.9,pad=2))
    for m in np.argsort(abs(arr)):
        value=arr[m]
        ax.add_patch(FancyArrowPatch(xy[i[m]],xy[j[m]],arrowstyle='-',connectionstyle=f'arc3,rad={bends[m]}',lw=width(value),color=red if value>0 else blue,alpha=min(.95,.25+1.45*abs(value)),zorder=3))
    for g,(x,y) in zip(G,xy):
        ax.scatter(x,y,s=1180,fc=C[g],ec='white',lw=2,zorder=5)
        ax.text(x,y,g,ha='center',va='center',color='white',weight='bold',fontsize=16,zorder=6)
    if k==2:
        for m in np.where(strong)[0]:
            u,v=ax.transData.transform(xy[[i[m],j[m]]])
            dx,dy=v-u
            x,y=ax.transData.inverted().transform((u+v)/2+bends[m]*np.array([dy,-dx])/2)
            ax.text(x,y,'+'+num(arr[m]) if arr[m]>0 else num(arr[m]),ha='center',va='center',bbox=dict(boxstyle='round,pad=.13',fc='white',ec='none'),color=ink,weight='bold',fontsize=16,zorder=7)
ax=axs[1,1]
panel(ax,3)
grid(ax,'x');zero(ax,True)
for n,g in enumerate(G):
    ax.errorbar(reg[n],n,xerr=[[reg[n]-ci[0,n]],[ci[1,n]-reg[n]]],fmt='o',ms=12,lw=3,capsize=6,capthick=2,color=C[g])
    ax.text(.585,n,'+'+num(reg[n]),va='center',ha='right',weight='bold',fontsize=17)
ax.set(ylim=(5.6,-.6),yticks=range(6),yticklabels=G,xlim=(-.21,.60),xticks=np.arange(-.2,.51,.1),xlabel='Mean $Δr$ across five pairs (95% CI)')
tint(ax.get_yticklabels())
legend(fig,[handle('Positive',red,lw=4),handle('Negative',blue,lw=4)]+[handle(('$|r|$ or $|Δr|$ = ' if u==.2 else '')+str(u),slate,lw=width(u)) for u in [.2,.4,.6]],x=.516,y=.932,size=16)
finish(fig,'3')

