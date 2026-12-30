"""Unblind only after the 100 pairs are scored. Blank pairs mean NA."""
import argparse,csv,random,json,statistics
from pathlib import Path
from probe10 import require,read,sha
def grade(folder):
    with (folder/'blind.csv').open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
    key=read(folder/'blind_key_private.json')
    require(len(rows)==len(key)==100 and {r['id'] for r in rows}==set(key),'blind ids')
    res={}
    for dim in ('image','context','fluency','form'):
        values=[]
        for row in rows:
            a,b=[row[i+'_'+dim].strip() for i in 'AB']
            if not a and not b and dim in ('image','form'):continue
            require(a in list('12345') and b in list('12345'),'missing or invalid ratings')
            sign=1 if key[row['id']]['candidate']=='A' else -1
            values.append(sign*(int(a)-int(b)))
        if values:
            rng=random.Random(42)
            draws=sorted(statistics.mean(rng.choices(values,k=len(values))) for _ in range(2000))
            res[dim]=dict(n=len(values),mean_change=statistics.mean(values),ci95=[draws[49],draws[1949]])
        else:res[dim]=dict(n=0)
    main=[res[k] for k in ('context','fluency')]
    res['qualifies']=min(m['mean_change'] for m in main)>=0 and any(m['ci95'][0]>0 for m in main)
    res['ratings_sha']=sha(folder/'blind.csv')
    return res
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('folder',type=Path)
    print(json.dumps(grade(parser.parse_args().folder),indent=2))
