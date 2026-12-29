"""Sensitivity of regional synchrony to sample depth and the historical comparison."""
from pathlib import Path
import sys,os
sys.dont_write_bytecode=True
folder=Path(__file__).resolve().parents[1]
data=Path(os.getenv('NEA_DATA',folder.parent/'data'))
sys.path[:0]=[str(folder),str(data/'O'),str(data/'Climate')]
from theme import *
from history_pc1 import *
estimates=[]
from pair_sync import compute,names
fig=plt.figure(figsize=(17.8,10.5))
gs=fig.add_gridspec(2,2,left=.132,right=.977,top=.935,bottom=.099,wspace=.31,hspace=.47,width_ratios=[1,1.04])
a,b,c=[fig.add_subplot(s) for s in (gs[0,0],gs[1,0],gs[:,1])]
panel(a,0)
specs=[('All available',1800,2014),('Fixed 8',1800,2005),('Fixed 17',1900,2005)]
for k,(lab,start,end) in enumerate(specs):
    _,_,est,lo,hi=contrast(nets[k],True,start=start,stop=end)
    estimates.append(est)
    col=ink if k==0 else teal
    a.errorbar(est,k,xerr=[[est-lo],[hi-est]],color=col,fmt='o',ms=12,capsize=6,lw=2.6,capthick=1.8)
    a.text(est,k-.18,f'{est:+.3f}',color=col,fontsize=16,va='bottom',ha='center',weight='bold')
a.set(yticks=range(3),yticklabels=[f'{lab}\n{start}–{end}' for lab,start,end in specs],ylim=(2.45,-.65),xlim=(-.018,.4),xticks=np.arange(0,.41,.1),xlabel='Change in mean $r$ after 1969 (95% CI)')
grid(a,'x');a.axvline(0,color=ink,lw=1.4)
panel(b,1)
from dry_sync_path import dry_parts,sample_steps
# Only the full network here. See fixed8_audit.py for coverage sensitivity.
parts=dry_parts(sample_steps(f=nets[0],start=1800,end=2014))
np.testing.assert_allclose(parts.sum(),estimates[0],atol=1e-10)
shares=100*parts/parts.sum()
assert (shares>0).all() and np.isclose(shares.sum(),100)
edges=np.r_[0.,np.cumsum(shares)]
total=edges[2]
b.set(xlim=(0,100),ylim=(0,1))
b.axis('off')
b.text(total/2,.86,f'{total:.1f}%',ha='center',va='center',fontsize=30,weight='bold',color='#a33325')
b.text(total/2,.68,'Transitions involving concurrent dry years',ha='center',va='center',fontsize=14,weight='bold',color='#a33325')
b.plot([.2,.2,total-.2,total-.2],[.525,.58,.58,.525],color=red,lw=2)
for j,(bg,fg,label) in enumerate([('#f4ad92','#642119','Higher frequency'),(red,'white','Stronger synchrony'),('#d5dee5',ink,'Other transitions')]):
    mid=(edges[j]+edges[j+1])/2
    b.barh(.35,shares[j],left=edges[j],height=.30,color=bg,ec='white',lw=2)
    b.text(mid,.35,f'{shares[j]:.1f}%',ha='center',va='center',color=fg,fontsize=20,weight='bold')
    b.text(mid,.106,label,ha='center',va='center',fontsize=13.5,weight='bold',color=ink if j==2 else '#963023')
b.text(50,-.122,'All available records  ·  1800–2014',ha='center',va='center',fontsize=16)
print('Full-network shares:',shares,total)
early,late,delta,band,reg,ci=compute()
strong=(band[0]>0)|(band[1]<0)
order=np.argsort(-delta)
panel(c,2)
c.set(yticks=range(15),yticklabels=np.array(names)[order],ylim=(14.5,-.5),xlim=(-.67,1.14),xticks=np.arange(-.6,1.1,.2),xlabel='$Δr$  (simultaneous 95% CI)')
grid(c,'x');c.axvline(0,color=ink,lw=1.4)
for n,m in enumerate(order):
    if n%2==0:c.axhspan(n-.5,n+.5,color='#f1f6f8',zorder=0)
    col=teal if strong[m] else slate
    c.errorbar(delta[m],n,xerr=[[delta[m]-band[0,m]],[band[1,m]-delta[m]]],fmt='o',color=col,capsize=4,ms=10 if strong[m] else 8,lw=2.8 if strong[m] else 1.7)
    if strong[m]:
        lab=c.get_yticklabels()[n];lab.set_weight('bold');lab.set_color(col)

finish(fig,'S4')
