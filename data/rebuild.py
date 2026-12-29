'''Draw all active figures independently.'''
from pathlib import Path
import os,sys,subprocess
if __name__=='__main__':
    code=Path(__file__).resolve().parents[1]/'code'
    env=dict(os.environ,OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2',PYTHONIOENCODING='utf8')
    if '--refresh' in sys.argv:env['NEA_REFRESH']='1'
    for folder,prefix in [(code,''),(code/'Supplementary','S')]:
        for n in sorted(int(p.stem[5+len(prefix):]) for p in folder.glob(f"Fig. {prefix}*.py") if p.stem[5+len(prefix):].isdigit()):
            f=folder/f'Fig. {prefix}{n}.py'
            print(f.name,flush=True)
            subprocess.run([sys.executable,'-B',str(f)],env=env,check=True)

