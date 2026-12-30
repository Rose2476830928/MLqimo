"""Independent check of stage-09 validation; no model loading required."""
from pathlib import Path
from collections import Counter
from hashlib import file_digest
import json,zipfile,sys,math
sys.path.insert(0,str(Path('accepted').resolve()))
from corpus import chars
def read(path):return json.loads(path.read_text('utf8'))
def digest(path):
    with path.open('rb') as f:return file_digest(f,'sha256').hexdigest()
def check(pred,rows,s,n):
    assert len(pred)==len(rows)==s['n'] and not any(not a for a in pred)
    refs=[chars(r['y']) for r in rows]
    prec=[]
    for order in range(1,n+1):
        grams=lambda a:Counter(zip(*(a[i:] for i in range(order))))
        counts=[sum((grams(y)&grams(z)).values()) for y,z in zip(refs,pred)]
        den=sum(max(0,len(z)-order+1) for z in pred)
        prec.append(sum(counts)/den)
    bp=min(1,math.exp(1-sum(map(len,refs))/sum(map(len,pred))))
    assert round(100*bp*math.prod(prec)**(1/n),5)==s['bleu']
    assert round(100*bp*math.sqrt(prec[0]*prec[1]),5)==s['bleu2']
    assert sum(len(y)==len(z) for y,z in zip(refs,pred))/len(rows)==s['same_length']
    if n==2:
        a={(i,j) for i,y in enumerate(refs) for j in range(1,len(y)) if y[j]==y[j-1]}
        b={(i,j) for i,y in enumerate(pred) for j in range(1,len(y)) if y[j]==y[j-1]}
        assert abs(s['redup_f1']-2*len(a&b)/(len(a)+len(b)))<1e-10
    s.update(hits=sum(counts),total=den,covered=sum(x>0 for x in counts))
    print(n,s['bleu'],s['hits'],s['total'],s['covered'])
def validation(task):
    with zipfile.ZipFile('../MLqimo_AutoDL/poetry_full.zip') as z:
        return [json.loads(l) for l in z.open(task+'/val.jsonl')]
pr=Path('runs/poetry09')
cr=Path('runs/scale09')
poetry=read(pr/'scores.json')
rows=validation('poetry')
for key,s in poetry['results'].items():
    pred=read(pr/(key+'_private.json'))
    check(pred,rows,s,4)
    assert sum(abs(len(chars(r['y']))-len(a)) for r,a in zip(rows,pred))/len(pred)==s['length_mae']
def same(k):
    return {i for i,(a,r) in enumerate(zip(read(pr/(k+'_private.json')),rows)) if len(a)==len(chars(r['y']))}
a,b=same('copy'),same('predict')
poetry.update(original_correct=len(a),new_correct=len(b),corrected=len(b-a),lost=len(a-b))
print('Length',len(a),len(b),len(b-a),len(a-b))
if '--poetry' in sys.argv:sys.exit(0)
rows=validation('couplet')
couplet=read(cr/'scores.json')
for key,s in couplet.items():
    check(read(cr/(key+'_private.json')),rows,s,2)
hist=read(cr/'history.json')
for h in hist:assert digest(cr/('epoch%d.pt'%h['epoch']))==h['sha']
assert read(cr/'protocol.json')['driver']==digest(Path('code/scale09.py'))
assert read(pr/'config.json')['driver']==digest(Path('code/poetry09.py'))
assert read(cr/'protocol.json')['plan']==read(pr/'config.json')['plan']==digest(Path('code/docs/09-plan.md'))
assert read(cr/'config.json')['signature']['zip_sha']==digest(Path('../MLqimo_AutoDL/poetry_full.zip'))
previous=read(Path('runs/align08/metrics.json'))
m=dict(split='validation',poetry=poetry,couplet=couplet,history=hist,
   sample=read(cr/'sample.json'),checks=read(cr/'checks.json'),config=read(cr/'config.json'),
   protocol=read(cr/'protocol.json'),poetry_config=read(pr/'config.json'),
   baseline_30k=previous['couplet'],baseline_30k_fullprior=read(Path('runs/align08/extra.json')))
(cr/'metrics.json').write_text(json.dumps(m,ensure_ascii=False,indent=2),encoding='utf8')
print('VERIFIED')