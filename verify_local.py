"""Audit saved predictions against the locked selection without retraining or tuning."""
import argparse, json
from pathlib import Path
from workflow import rows_from,stats,get,load_ck,SPECS
from corpus import digest,count_baseline
def overlap(rows,pred):
    """Table 6: corpus clipped match count, denominator and covered poems."""
    from collections import Counter
    out=[]
    for n in range(1,5):
        def grams(s):
            return Counter(s[i:i+n] for i in range(len(s)-n+1))
        counts=[sum((grams(x)&grams(y)).values()) for x,(_,y,_) in zip(pred,rows)]
        out.append([sum(counts),sum(max(0,len(x)-n+1) for x in pred),sum(h>0 for h in counts)])
    return out

def verify(root,data):
    s=get(root/'summary.json')
    lock=get(root/'lock.json')
    assert {k:v for k,v in s.items() if k!='test'}==lock
    assert s['signature']['zip_sha']==digest(data)
    checks=0
    for task,r in s['tasks'].items():
        tr=rows_from(data,task,'train')
        assert len(tr)==r['train']
        assert r['selected']==min((k for k in r['models'] if SPECS[k][1]),key=lambda k:r['models'][k]['best']['val'])
        for model,metrics in r['models'].items():
            p=root/model
            assert min(metrics['history'],key=lambda h:h['val'])==metrics['best']
            for h in metrics['history']:
                assert digest(p/('epoch%d.pt'%h['epoch']))==h['sha']
            assert load_ck(p/'last.pt')['hist']==metrics['history']
        for split in ('val','test'):
            rows=rows_from(data,task,split)
            part=r if split=='val' else s['test'][task]
            baseline=count_baseline(tr,rows)
            assert stats(rows,baseline,task)==part['B0']
            if split=='test' and task=='poetry':
                print('B0 (hits, total, poems)',overlap(rows,baseline))
            checks+=1
            if split=='test':
                assert part['lock']==digest(root/'lock.json') and part['name']==r['selected']
            for model,met in (r['models'].items() if split=='val' else [(r['selected'],part)]):
                for mode in (['free','length','block'] if split=='val' else ['free','block']):
                    file=('test_' if split=='test' else '')+mode+'_private.json'
                    pred=get(root/model/file)
                    assert stats(rows,pred,task)==met[mode], [task,model,mode]
                    if split=='test' and task=='poetry' and mode=='block':
                        print('GRU (hits, total, poems)',overlap(rows,pred))
                    if mode!='free':
                        assert all(len(x)==len(p) for (x,y,t),p in zip(rows,pred))
                    checks+=1
    print('OK:',checks,'saved metric groups verified; 12 epoch weights and 4 resume states verified')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--data',type=Path,required=True)
    a=p.parse_args()
    verify(a.out,a.data)
