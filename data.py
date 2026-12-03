"""NASA PCoE C-MAPSS FD001 loader; no data is bundled."""
import argparse, hashlib, io, urllib.request, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
URL='https://zenodo.org/records/15346912/files/CMAPSSData.zip?download=1'
MD5='79a22f36e80606c69d0e9e4da5bb2b7a'
COLS=['unit','cycle']+[f'op{i}' for i in range(1,4)]+[f's{i}' for i in range(1,22)]
SENSORS=COLS[5:]
FILES=['train_FD001.txt','test_FD001.txt','RUL_FD001.txt']
def fetch(path, archive=None):
    path=Path(path); path.mkdir(parents=True,exist_ok=True)
    if archive: raw=Path(archive).read_bytes()
    else:
        with urllib.request.urlopen(URL,timeout=90) as r: raw=r.read()
    if hashlib.md5(raw).hexdigest()!=MD5: raise ValueError('Publisher checksum mismatch; stop.')
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        for name in FILES:
            matches=[n for n in z.namelist() if Path(n).name==name]
            if len(matches)!=1: raise ValueError(f'Expected exactly one {name}')
            (path/name).write_bytes(z.read(matches[0]))
    print('Verified publisher archive MD5',MD5)
def load(path):
    path=Path(path)
    def read(name):
        x=pd.read_csv(path/name,sep=r'\s+',header=None)
        if x.shape[1]!=len(COLS): raise ValueError('Unexpected column count')
        x.columns=COLS
        if x[['unit','cycle']].duplicated().any(): raise ValueError('Duplicate unit-cycle')
        if not np.isfinite(x.to_numpy()).all(): raise ValueError('Non-finite source value')
        for _,g in x.groupby('unit'):
            if not np.array_equal(np.sort(g.cycle),np.arange(1,len(g)+1)): raise ValueError('Non-contiguous cycles')
        return x.sort_values(['unit','cycle'])
    tr,te=read(FILES[0]),read(FILES[1]); truth=np.loadtxt(path/FILES[2],ndmin=1)
    if len(tr)!=20631 or len(te)!=13096: raise ValueError('Unexpected FD001 row counts')
    if len(tr.unit.unique())!=100 or len(te.unit.unique())!=100 or len(truth)!=100: raise ValueError('Unexpected FD001 unit counts')
    if list(sorted(te.unit.unique()))!=list(range(1,101)): raise ValueError('Unexpected test unit IDs')
    if not np.isfinite(truth).all() or (truth<0).any(): raise ValueError('Invalid RUL')
    tr['rul']=tr.groupby('unit').cycle.transform('max')-tr.cycle
    te['rul']=te.groupby('unit').cycle.transform('max')-te.cycle+te.unit.map(dict(zip(range(1,101),truth)))
    return tr,te

def fixture(seed=7):
    """Artificial data for plumbing checks ONLY, never a benchmark."""
    rng=np.random.default_rng(seed)
    def make(n, truncated):
        rows=[]
        for u in range(1,n+1):
            lifetime=int(rng.integers(45,81)); end=lifetime-int(rng.integers(5,30)) if truncated else lifetime
            offsets=rng.normal(0,.12,21); slopes=rng.uniform(.5,1.5,21)
            for t in range(1,end+1):
                sensors=offsets+slopes*t/lifetime+rng.normal(0,.06,21)
                rows.append([u,t,0,0,0,*sensors,lifetime-t])
        return pd.DataFrame(rows,columns=COLS+['rul'])
    return make(30,False),make(12,True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='data');p.add_argument("--archive");a=p.parse_args();fetch(a.out,a.archive)
