from pathlib import Path
import numpy as np,pandas as pd,netCDF4 as nc
CLIM=Path('H:/Climatic data')
MONTHS=pd.period_range('1970-01','2014-12',freq='M')
def _read(src,sites,spei_scales=(1,3)):
    out={}
    grid={}
    for file,variables in [('ERA5/mixed.nc',['t2m','d2m']),('ERA5/mixed2.nc',['tp']),*((f'SPEI/spei{scale:02d}.nc',[f'SPEI{scale}']) for scale in spei_scales)]:
        with nc.Dataset(src/file) as ds:
            lat=ds['lat' if file.startswith('SPEI') else 'latitude'][:].data
            lon=ds['lon' if file.startswith('SPEI') else 'longitude'][:].data
            spei=file.startswith('SPEI')
            time=(pd.to_datetime([str(t)[:10] for t in nc.num2date(ds['time'][:],ds['time'].units)]) if spei else pd.to_datetime(ds['valid_time'][:].data,unit='s')).to_period('M')
            lo=time.get_loc(MONTHS[0]);hi=lo+len(MONTHS)
            assert time[lo:hi].equals(MONTHS)
            ij=[(int(np.argmin(abs(lat-row.latitude))),int(np.argmin(abs(lon-row.longitude)))) for row in sites.itertuples()]
            if spei:
                # Use a common complete grid cell when comparing SPEI timescales.
                a0,a1=min(i for i,j in ij)-1,max(i for i,j in ij)+2
                b0,b1=min(j for i,j in ij)-1,max(j for i,j in ij)+2
                block=ds['spei'][lo:hi,a0:a1,b0:b1].filled(np.nan).astype(float)
                valid_mask=np.isfinite(block).all(axis=0)
                for scale in spei_scales:
                    other=f'SPEI/spei{scale:02d}.nc'
                    if other==file:continue
                    with nc.Dataset(src/other) as alt:
                        assert np.array_equal(lat,alt['lat'][:]) and np.array_equal(lon,alt['lon'][:])
                        t2=pd.PeriodIndex([str(x)[:7] for x in nc.num2date(alt['time'][:],alt['time'].units)],freq='M')
                        j2=t2.get_loc(MONTHS[0])
                        assert t2[j2:j2+len(MONTHS)].equals(MONTHS)
                        valid_mask &= np.isfinite(alt['spei'][j2:j2+len(MONTHS),a0:a1,b0:b1].filled(np.nan)).all(axis=0)
                print('SPEI range',np.nanmin(block),np.nanmax(block))
                for k,(i,j) in enumerate(ij):
                    if not valid_mask[i-a0,j-b0]:
                        row=sites.iloc[k]
                        valid=[(ii,jj) for ii in range(i-1,i+2) for jj in range(j-1,j+2) if valid_mask[ii-a0,jj-b0]]
                        ij[k]=min(valid,key=lambda u:(lat[u[0]]-row.latitude)**2+((lon[u[1]]-row.longitude)*np.cos(np.deg2rad(row.latitude)))**2)
                        print('SPEI coastal fallback',row.name,lat[ij[k][0]],lon[ij[k][1]])
                out[variables[0]]=np.column_stack([block[:,i-a0,j-b0] for i,j in ij])
                grid[variables[0]]=ij
                continue
            if 'ERA' in grid:assert grid['ERA']==ij
            grid['ERA']=ij
            for v in variables:
                var=ds[v]
                _,a,b=var.chunking()
                series=np.empty((len(MONTHS),len(sites)))
                for u,w in sorted(set((i//a,j//b) for i,j in ij)):
                    sub=[(k,i,j) for k,(i,j) in enumerate(ij) if i//a==u and j//b==w]
                    i0,i1=min(i for k,i,j in sub),max(i for k,i,j in sub)+1
                    j0,j1=min(j for k,i,j in sub),max(j for k,i,j in sub)+1
                    chunk=var[lo:hi,i0:i1,j0:j1].filled(np.nan)
                    for k,i,j in sub:series[:,k]=chunk[:,i-i0,j-j0]
                print(v,np.nanmin(series),np.nanmax(series),sites.index[~np.isfinite(series).all(0)].tolist(),flush=True)
                out[v]=series
    return out,grid
WINDOWS=dict(zip('pSep pOct pNov pDec Jan Feb Mar Apr May Jun Jul Aug Sep Oct'.split(),[[i] for i in range(-4,10)]))
WINDOWS.update({'pSON':[-4,-3,-2],'DJF':[-1,0,1],'MAM':[2,3,4],'JJA':[5,6,7],
                'Apr–Sep':list(range(3,9)),'May–Sep':list(range(4,9)),'Apr–Oct':list(range(3,10))})

