from pathlib import Path
import sys,os
sys.dont_write_bytecode=True
folder=Path(__file__).resolve().parent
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
idx=s.block(30,2026,1999,5)
ci=np.stack([np.quantile(sync(D[k:k+30][idx]),[.025,.975]) for k in range(len(yr))])

fig=plt.figure(figsize=(18.4,10.9))
gs=fig.add_gridspec(2,2,left=.073,right=.978,bottom=.094,top=.938,
                    width_ratios=[1.62,1],hspace=.33,wspace=.225)
a,b,c,d=[fig.add_subplot(gs[i,j]) for i,j in [(0,0),(0,1),(1,0),(1,1)]]
panel(a,0)
a.fill_between(yr,*ci.T,color='#b8dbd9',alpha=.8,label='95% CI')
a.plot(yr,R.mean(1),color=teal,lw=2.8,label='15 pairs, 31-year window')
a.set_ylabel('Mean $r$')
zero(a)
a.legend(loc='lower center',bbox_to_anchor=(.5,1.015),borderaxespad=0,ncol=2,fontsize=15,handlelength=1.6,columnspacing=1.1)
panel(b,1)
for k,((lo,hi),col) in enumerate(zip(EPOCHS,EPOCH_COLORS)):
    arr=np.corrcoef(np.diff(f.loc[lo:hi],axis=0).T)[i,j]
    b.boxplot([arr],positions=[k],widths=.5,showfliers=False,patch_artist=True,boxprops=dict(facecolor=col,alpha=.18,edgecolor=col),medianprops=dict(color=ink,lw=2),whiskerprops=dict(color=col),capprops=dict(color=col))
    b.scatter(k+np.random.default_rng(k).uniform(-.185,.185,15),arr,c=col,s=49,ec='white',lw=.6,zorder=4)
    b.text(k,.642,'$\\bar{r}$ = '+num(arr.mean(),3),ha='center',fontsize=15,color=ink)
b.set(xticks=range(len(EPOCHS)),xticklabels=EPOCH_NAMES,ylabel='Pearson $r$',ylim=(-.48,.74));zero(b);grid(b)

panel(c,2)
panel(d,3)
for k,col in enumerate(cols):
    freq=np.convolve(E[:,k],np.ones(31)/31*100,'valid')
    np.testing.assert_allclose(freq,100*np.lib.stride_tricks.sliding_window_view(E[:,k],31).mean(axis=1))
    c.plot(yr,freq,color=col,lw=2.6,label=events[k])
    rates=[100*E[(Y>=l)&(Y<=h),k].mean() for l,h in EPOCHS]
    bars=d.bar(np.arange(2)+(k-1)*.26,rates,width=.24,color=col,label=events[k])
    d.bar_label(bars,fmt='%.1f',padding=4,fontsize=16)
    print(events[k],rates)
for ax in [a,c]:
    ax.set(xlim=(1815,1999),xticks=[1815,1850,1875,1900,1925,1950,1970,1999])
    divides(ax)
    grid(ax)
a.tick_params(labelbottom=False)
c.set(xlabel='Center year',ylabel='31-year frequency (%)',ylim=(0,42))
d.set(xticks=[0,1],xticklabels=EPOCH_NAMES,ylim=(0,24),ylabel='Frequency (%)')
grid(d)
for ax in [c,d]:
    ax.legend(loc='lower center',bbox_to_anchor=(.52,1.015),borderaxespad=0,ncol=3,fontsize=15,handlelength=1.45,columnspacing=1.1,handletextpad=.45)
assert len(fig.axes)==4
finish(fig,'2')
