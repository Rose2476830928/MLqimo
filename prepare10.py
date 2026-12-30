"""Download only pinned public resources. No private file is sent. Standard library."""
from probe10 import ROOT,DATA,require,hashlib
from urllib.request import urlopen
from urllib.parse import quote
from pathlib import Path
import argparse

def setup(folder,all_files=False):
    folder.mkdir(parents=True,exist_ok=True)
    for doc in ('10-inputs.sha256','10-extra.sha256'):
        for line in (ROOT/'docs'/doc).read_text().splitlines():
            digest,rel=line.split();name=Path(rel).name
            if name=='pinyin.txt':ref='mozillazg/pinyin-data/5294a278fbb187bd8fe966b7e83151e0416f22b3/'
            elif all_files:ref='chinese-poetry/chinese-poetry/b8594f81a89752241442f2ce267d6f66f96704ee/'+quote('全唐诗')+'/'
            else:continue
            p=folder/name
            if p.exists():raw=p.read_bytes()
            else:
                with urlopen('https://raw.githubusercontent.com/'+ref+name,timeout=60) as response:
                    raw=response.read()
            require(hashlib.sha256(raw).hexdigest()==digest,'Digest mismatch: '+name)
            if not p.exists():
                with p.open('xb') as f:f.write(raw)
            print('OK',name)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--dir',type=Path,default=DATA)
    parser.add_argument('--all',action='store_true')
    opts=parser.parse_args()
    setup(opts.dir,opts.all)
