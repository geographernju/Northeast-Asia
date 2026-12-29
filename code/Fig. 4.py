from pathlib import Path
import sys
sys.dont_write_bytecode=True
folder=Path(__file__).resolve().parent
sys.path[:0]=[str(folder),str(folder.parent/'data/O'),str(folder.parent/'data/Climate')]
from theme import *
from enso_pathways import *
from enso_extent import summary,extent,indices,corr,instrument
from scipy.stats import binomtest
np.testing.assert_array_equal(extent.loc[yr].values,count)
stats=summary()
fig=plt.figure(figsize=(17,10.7))
gs=fig.add_gridspec(2,2,left=.074,right=.978,top=.935,bottom=.10,wspace=.244,hspace=.425,height_ratios=[.86,1])
a,b,d=[fig.add_subplot(slot) for slot in (gs[0,:],gs[1,0],gs[1,1])]
panel(a,0)
slide=lambda z:np.lib.stride_tricks.sliding_window_view(z,31)
years=indices.index.to_numpy()
for key,co,ls in [('coa',red,'-'),('tel','#865592','--')]:
    curve=corr(slide(indices[key].values),slide(extent.loc[years].values))
    a.plot(years[15:-15],curve,c=co,lw=2.4,ls=ls,label=key.upper()+' reconstruction')
iy=instrument.index.to_numpy()
sst_r=corr(slide(instrument.to_numpy()),slide(extent.loc[iy].to_numpy()))
np.testing.assert_allclose(sst_r,instrument.rolling(31,center=True).corr(extent.loc[iy]).dropna().values)
a.plot(iy[15:-15],sst_r,c=teal,lw=2.6,label='Niño 3.4 SST')
a.set(xlim=(1815,1999),xticks=[1815,1840,1865,1890,1915,1940,1965,1983,1999],ylim=(-.59,.76),xlabel='Center year',ylabel='31-year Pearson $r$')
zero(a);grid(a)
a.set_ylabel('ENSO vs. dry-region count ($r$)',fontsize=16)
a.set_xlabel('Center year (31-year window)')
a.legend(loc='lower center',bbox_to_anchor=(.5,1.015),borderaxespad=0,ncol=3,fontsize=15)
panel(b,1)
for k,(lab,co) in enumerate([('Before 1970',slate),('1970 onward',teal)]):
    xx=np.arange(3)+(k-.5)*.33
    bars=b.bar(xx,stats[:,k,0],.305,color=co,label=lab)
    b.bar_label(bars,labels=[num(v,3) for v in stats[:,k,0]],fontsize=15,padding=3)
for j,(v,lo,hi) in enumerate(stats[:,2]):
    h=max(stats[j,:2,0])+.098
    b.plot([j-.175,j-.175,j+.175,j+.175],[h-.024,h,h,h-.024],color=ink,lw=1.3)
    b.text(j,h+.006,'+'+num(v,3)+(' *' if lo>0 or hi<0 else ''),ha='center',va='bottom',fontsize=15,weight='bold')
b.set(xticks=range(3),xticklabels=['COA\n1800–1998','TEL\n1800–1998','Niño 3.4 SST\n1871–2014'],ylim=(0,.99),yticks=np.arange(0,.9,.2),ylabel='Pearson $r$')
grid(b)
b.legend(loc='lower center',bbox_to_anchor=(.5,1.015),borderaxespad=0,ncol=2,fontsize=15,columnspacing=1.2,handlelength=1.5)
b.text(.98,.933,'* 95% CI excludes 0',ha='right',va='center',fontsize=13,transform=b.transAxes)
panel(d,2)
for k,(m,col) in enumerate(zip(phases,[red,blue,slate])):
    h=int(dry[m].sum());n=int(m.sum());p=100*h/n
    low,high=np.array(binomtest(h,n).proportion_ci(method='wilson'))*100
    d.bar(k,p,color=col,width=.55)
    d.errorbar(k,p,yerr=[[p-low],[high-p]],color=ink,fmt='none',capsize=6,lw=1.7)
    d.text(k,high+2,f'{p:.1f}%  ({h}/{n})',ha='center',weight='bold',fontsize=16,color=col)
d.set(xticks=range(3),xticklabels=['El Niño\ndevelopment','El Niño\ndecay','Remaining\nyears'],ylim=(0,70),xlim=(-.55,2.55),ylabel='Dry-year frequency (%)  ·  95% CI')
grid(d)
finish(fig,'4')
