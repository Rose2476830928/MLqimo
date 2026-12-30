"""Stage 09. Retain the exact stage-08 CNN trainer, changing its data loader and output."""
from pathlib import Path
import random,hashlib,zipfile,gc
import cnn08 as core
from eval08 import fit_table, all_pairs, cnn_decode
from workflow import digest, get, atomic_json, vocab_of, chars, read_pairs, rows_from, sample, encode, stats
old=Path('runs/align08')
root=Path('runs/scale09')
root.mkdir(exist_ok=True)
core.root=root
assert digest(Path(core.__file__))==get(old/'config.json')['driver']
assert digest(Path('code/eval08.py'))==get(old/'evaluation.json')['driver']
core.freeze('protocol',dict(base='2650000',driver=digest(Path(__file__)),plan=digest(Path('code/docs/09-plan.md')),seed=42))

def nested(task):
    assert task=='couplet'
    small=sample(range(719195),30000)
    used=set(small)
    ids=small+random.Random(42).sample([i for i in range(719195) if i not in used],90000)
    keep=set(ids)
    assert len(keep)==120000
    with zipfile.ZipFile(core.data) as z,z.open('couplet/train.jsonl') as f:
        lines={i:line for i,line in enumerate(f) if i in keep}
    tr=[(chars(x),chars(y),s) for x,y,s in read_pairs((lines[i] for i in ids),'train')]
    del lines
    va=rows_from(core.data,task,'val')
    assert vocab_of(tr[:30000])==get(old/'vocab.json')
    assert core.count_baseline(tr[:30000],va)==get(old/'couplet_B0_private.json')
    tr=[r for r in tr if len(r[0])==len(r[1])]
    v=vocab_of(tr)
    core.freeze('sample',dict(indices_sha256=hashlib.sha256(str(ids).encode()).hexdigest(),
                               draws=len(ids),retained=len(tr),vocab=len(v),val=len(va)))
    print('NESTED',len(tr),len(va),len(v),flush=True)
    return tr,va,v

def evaluate():
    tr,va,v=nested('couplet')
    hist=get(root/'history.json')
    assert core.load_ck(root/'last.pt')['hist']==hist
    for h in hist:
        assert digest(root/('epoch%d.pt'%h['epoch']))==h['sha']
    best=min(hist,key=lambda h:h['val'])
    model=core.Tagger(len(v)+4)
    model.load_state_dict(core.load_ck(root/('epoch%d.pt'%best['epoch'])))
    result={}
    def record(k,pred):
        path=root/(k+'_private.json')
        atomic_json(path,pred)
        assert get(path)==pred and all(len(x)==len(y)==len(z) for (x,y,_),z in zip(va,pred))
        r=stats(va,pred,'couplet')
        tp=den=0
        for (_,y,_),z in zip(va,pred):
            for j in range(1,len(y)):
                a=y[j]==y[j-1]
                b=z[j]==z[j-1]
                tp+=int(a and b)
                den+=int(a)+int(b)
        r['redup_f1']=2*tp/max(1,den)
        r['shift_bleu']=stats(va,pred[-1:]+pred[:-1],'couplet')['bleu']
        result[k]=r
        print(k,r['bleu'],r['redup_f1'],flush=True)
    prior,base=fit_table(tr,v,va,len(tr))
    assert base==core.count_baseline(tr,va)
    record('B0',base)
    del tr
    gc.collect()
    ev=encode(va,v)
    raw,fused=cnn_decode(model,ev,v,prior)
    record('CNN',raw)
    record('CNN_prior',fused)
    full,b=fit_table(all_pairs(),v,va,719195)
    assert b==get(old/'couplet_B0_full_private.json')
    again,z=cnn_decode(model,ev,v,full)
    assert again==raw
    record('CNN_fullprior',z)
    atomic_json(root/'scores.json',result)

if __name__=='__main__':
    core.load=nested
    core.train()
    gc.collect()
    evaluate()
