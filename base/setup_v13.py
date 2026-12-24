"""Read only the pinned AACBO dependencies. Never writes into the source checkout."""
import argparse, hashlib, os, subprocess, time
from pathlib import Path
from urllib.request import urlopen
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parent
REV='57e1f9e952edcff2387116dc65fadc408138c887'
URL='https://raw.githubusercontent.com/Luyi1235/AACBO/'+REV+'/'
def sha(b):return hashlib.sha256(b).hexdigest()
def prepare(repo,offline=False):
    manifest=[line.split('  ',1) for line in (ROOT/'V13.sha256').read_text().splitlines()]
    def one(pair):
        h,name=pair
        file=ROOT/name
        if not file.resolve().is_relative_to(ROOT):raise ValueError('Invalid path')
        if file.exists():
            if sha(file.read_bytes())!=h:raise RuntimeError('Existing file differs. Use a clean package: '+name)
            return
        if name.startswith('v13/') or name=='setup_v13.py':raise FileNotFoundError(name)
        data=None
        if repo is not None:
            path=repo/name
            if path.exists() and sha(path.read_bytes())==h:data=path.read_bytes()
            if data is None and (repo/'.git').exists():
                try:data=subprocess.check_output(['git','-C',str(repo),'show',REV+':'+name],stderr=subprocess.DEVNULL)
                except (FileNotFoundError,subprocess.CalledProcessError):pass
        if data is None:
            if offline:raise FileNotFoundError('Pinned file not available locally: '+name)
            for attempt in range(3):
                try:
                    with urlopen(URL+name,timeout=45) as reply:data=reply.read()
                    break
                except OSError:
                    if attempt==2:raise
                    time.sleep(2**attempt)
        if sha(data)!=h:raise RuntimeError('File checksum mismatch: '+name)
        file.parent.mkdir(parents=True,exist_ok=True)
        with file.open('xb') as dst:dst.write(data)
    with ThreadPoolExecutor(4) as pool:list(pool.map(one,manifest))
    print('Checked',len(manifest),'files. Pinned AACBO dependency commit',REV)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--source',type=Path,default=Path(os.environ.get('AACBO_SOURCE',ROOT.parent/'AACBO')))
    ap.add_argument('--offline',action='store_true')
    a=ap.parse_args()
    prepare(a.source.resolve(),a.offline)
