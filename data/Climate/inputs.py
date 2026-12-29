from pathlib import Path
from functools import cache
import hashlib, os, runpy, tempfile, time
import numpy as np
here=Path(__file__).resolve().parent
root=here.parents[1]
clim=Path('H:/Climatic data')
data=root/'data'
def script(name):
    for folder in (here,data/'O',data/'large scale'):
        if (folder/name).is_file():
            return runpy.run_path(str(folder/name))
    raise FileNotFoundError(name)

def expensive(label, sources, build):
    # Only persist slow grid extraction. Validate inputs before reuse.
    key=hashlib.sha256(Path(__file__).read_bytes())
    for f in sources:
        info=f.stat()
        key.update(str((str(f.resolve()),info.st_size,info.st_mtime_ns)).encode())
        if f.suffix=='.py': key.update(f.read_bytes())
    token=key.hexdigest()
    target=data/'Cache'/(label+'.npz')
    if target.is_file() and not os.getenv('NEA_REFRESH'):
        from zipfile import BadZipFile
        try:
            with np.load(target,allow_pickle=False) as z:
                if str(z['signature'])==token:
                    return {k:z[k] for k in z.files if k!='signature'}
        except (OSError,ValueError,KeyError,BadZipFile,EOFError):
            pass
    start=time.monotonic()
    values=build()
    elapsed=time.monotonic()-start
    print(label,round(elapsed,1),'seconds',flush=True)
    if elapsed>=20 or target.exists():
        target.parent.mkdir(exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=target.parent,suffix='.npz',delete=False) as f:
            tmp=Path(f.name)
        try:
            np.savez_compressed(tmp,signature=token,**values)
            tmp.replace(target)
        finally:
            tmp.unlink(missing_ok=True)
    return values

@cache
def grids(label):
    module={'S2':'S2/fields.py','Fig10':'Fig10/fields.py','Fig11':'Fig11/integrate.py'}[label]
    files=[here/module,clim/'ERA5/mixed.nc']
    if label=='S2':
        files.extend([clim/'ERA5/mixed2.nc',data/'O/5. Global_Precip_d18O.nc'])
    elif label=='Fig10':
        files.extend(clim/'other'/n for n in ('specific humidity.nc','wind.nc','w.nc'))
    else:
        files.extend([here/'Fig10/fields.py',clim/'other/specific_humidity.nc',data/'large scale/06_Moisture_transport/ERA5_column.nc'])
    def build():
        obj=script(module)
        if label!='Fig11':return obj['build']()
        return {k+'_'+v:arr for k in ('mean_flow','reference') for v,arr in obj[k].items()}
    return expensive(label,files,build)

def flow(product):
    return {k.removeprefix(product+'_'):a for k,a in grids('Fig11').items() if k.startswith(product+'_')}
