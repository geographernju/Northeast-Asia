from pathlib import Path
import sys,os
sys.dont_write_bytecode=True
folder=Path(__file__).resolve().parents[1]
data=Path(os.getenv('NEA_DATA',folder.parent/'data'))
sys.path[:0]=[str(folder),str(data/'O'),str(data/'Climate')]
import regional_pc1 as s
from regional_pc1 import G
from theme import *
from hydroclimate import month_matrix,FIG3_WINDOWS
from hydroclimate import MONTHS
assert str(MONTHS[0])=='1970-01' and str(MONTHS[-1])=='2014-12' and len(MONTHS)==540
tab,p=month_matrix(level=True)
months=list(FIG3_WINDOWS)
assert tab.shape==p.shape==(6,6,len(months)) and np.isfinite(tab+p).all()
from regional_source import rawsource
from scipy.stats import t
from regional_pc1 import norm,standard
soil=rawsource()[2]
assert soil.shape==(45,12,6)
tree=standard(s.X.loc[1970:2014].values)
from regional_source import dataset
local=dataset(1970)
for k,key in [(3,'H'),(2,'I')]:
    observed=tab[np.arange(6),k,[2,2,2,2,1,2]]
    np.testing.assert_allclose(observed,(tree*standard(local[key])).mean(0),atol=1e-6)
soil_r=[];soil_p=[]
for inds in FIG3_WINDOWS.values():
    days=np.array([31,28,31,30,31,30,31,31,30,31,30,31])[inds]
    z=standard(np.average(soil[:,inds,:],axis=1,weights=days))
    r=(z*tree).mean(0)
    lag=lambda u:(standard(u[1:])*standard(u[:-1])).mean(0)
    prod=lag(z)*lag(tree)
    df=np.minimum(45,45*(1-prod)/(1+prod))-2
    soil_r.append(r);soil_p.append(2*t.sf(abs(r)*np.sqrt(df/(1-r*r)),df))
tab=np.concatenate((tab,np.array(soil_r).T[:,None,:]),axis=1)
p=np.concatenate((p,np.array(soil_p).T[:,None,:]),axis=1)
assert np.isfinite(tab+p).all()
print('RH',tab[:,3,:]);print('Soil',tab[:,-1,:])
print('Tests:',p.size,'significant:',(p<.05).sum(),'range:',tab.min(),tab.max())
fig,axs=plt.subplots(3,2,figsize=(16.8,16.4))
fig.subplots_adjust(left=.12,right=.974,top=.908,bottom=.06,wspace=.105,hspace=.24)
climate=['T2M','VPD','δ$^{18}$O$_p$','RH','TP','SPEI1','SW (0–1 m)']
for i,(ax,g) in enumerate(zip(axs.flat,G)):
    label=panel(ax,i)
    ax.text(.088,1,g,transform=label.get_transform(),color=C[g],weight='bold',fontsize=20,ha='left',va='bottom')
    bubble_field(ax,tab[i],months,climate,p[i]<.05,1400)
    for row,col in np.argwhere(p[i]<.05):
        ax.text(col,row,str(round(100*abs(tab[i,row,col]))),color='white',ha='center',va='center',fontsize=13.5,weight='bold')
    ax.axvline(3.5,color=slate,lw=1.2)
    ax.tick_params(axis='x',labelbottom=i>=4,labelsize=18)
    ax.tick_params(axis='y',labelleft=i%2==0,labelsize=17)
fig.text(.045,.973,"1970–2014",weight="bold",fontsize=17,va="center")
legend(fig,bubble_key(1400,True)[:4]+[Line2D([],[],lw=0,label='Values = 100 × $|r|$')],y=.949,size=16,x=.547)
finish(fig,'S6')
