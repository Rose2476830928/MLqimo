"""Recompute clipped overlaps independently and validate saved epochs and predictions."""
from pathlib import Path
import json,math,zipfile,hashlib,sys
from collections import Counter
sys.path.insert(0,str(Path('accepted').resolve()))
from corpus import chars
root=Path('runs/align08')
read=lambda p: json.loads((root/p).read_text('utf8'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert read('config.json')['driver']==sha(Path('code/cnn08.py'))
assert read('evaluation.json')['driver']==sha(Path('code/eval08.py'))
for h in read('history.json'):
    assert h['sha']==sha(root/('epoch%d.pt'%h['epoch']))
result={}
for task,n in [('poetry',4),('couplet',2)]:
    with zipfile.ZipFile('../MLqimo_AutoDL/poetry_full.zip') as z:
        refs=[chars(json.loads(l)['y']) for l in z.open(task+'/val.jsonl')]
    result[task]={}
    for key,metrics in read(task+'_metrics.json').items():
        pred=read(task+'_'+key+'_private.json')
        assert len(pred)==len(refs)==metrics['n'] and all(pred)
        def grams(s,g):
            return Counter(zip(*(s[k:] for k in range(g))))
        prec=[]
        for g in range(1,n+1):
            h=[sum((grams(x,g)&grams(y,g)).values()) for x,y in zip(pred,refs)]
            total=sum(max(len(s)+1-g,0) for s in pred)
            prec.append(sum(h)/total)
        bp=min(1,math.exp(1-sum(map(len,refs))/sum(map(len,pred))))
        assert round(100*bp*math.prod(prec)**(1/n),5)==metrics['bleu']
        assert round(100*bp*math.sqrt(prec[0]*prec[1]),5)==metrics['bleu2']
        result[task][key]=dict(metrics,hits=sum(h),denominator=total,covered=sum(x>0 for x in h))
        print(task,key,metrics['bleu'],sum(h),total,sum(x>0 for x in h))
    assert len(result[task])==(3 if n==4 else 7)
result.update(history=read('history.json'),config=read('config.json'),checks=read('checks.json'),evaluation=read('evaluation.json'))
(root/'metrics.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf8')
