from pathlib import Path
import json, hashlib
def read(p):
    return json.loads(p.read_text(encoding="utf8"))
def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
root=Path('runs/formal07')
lock=read(Path('runs/local01/lock.json'))
summary=read(root/'validation_summary.json')
result={'driver':sha(Path('code/formal07.py')),'split':'val','source':'local01','models':{}}
for t in ('poetry','couplet'):
    r=lock['tasks'][t]
    k=r['selected']
    before=r['models'][k]
    after=summary[t]
    cfg=read(root/k/'config.json')
    assert cfg['driver']==result['driver']
    h=after['history']
    assert h[:3]==before['history'] and after['best']==min(h,key=lambda x:x['val'])
    assert len(h)==8 or len(h)-after['best']['epoch']==2
    assert all(sha(root/k/('epoch%d.pt'%e['epoch']))==e['sha'] for e in h[2:])
    assert all(len(read(root/k/(mode+'_private.json')))==after[mode]['n']==r['val'] for mode in ('free','block'))
    result['models'][t]=dict(name=k,train=r['train'],val=r['val'],epochs=len(h),best=after['best']['epoch'],
        loss=[(round(e['train'],6),round(e['val'],6)) for e in h],seconds=round(sum(e['seconds'] for e in h[3:]),1),
        metrics={m:[q['bleu'],q['bleu2'],q['empty'],round(q['same_length'],5),round(q['repeated'],5),q['cap_hits']] for m,q in [('B0',r['B0']),('old',before['block']),('block',after['block']),('free',after['free']),('old_free',before['free'])]})
print(json.dumps(result))
