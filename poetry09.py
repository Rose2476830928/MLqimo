"""Stage 09 poetry: frozen GRU, two decoding factors, validation only."""
import re, json, math, zipfile, sys
from collections import Counter,defaultdict
from pathlib import Path
sys.path.insert(0,str(Path('accepted').resolve()))
from workflow import (torch,digest,DATA_SHA,read_pairs,chars,rows_from,get,atomic_json,
    new_model,load_ck,stats,pad_sequence,check_pilot,git,BOS,EOS,UNK,PAD)

torch.set_num_threads(4)
torch.set_num_interop_threads(1)
data=Path('../MLqimo_AutoDL/poetry_full.zip')
out=Path('runs/poetry09')
out.mkdir(exist_ok=True)
assert __debug__ and digest(data)==DATA_SHA
assert git('rev-parse','HEAD')=='7458fe18f19ed7bfdc93de08a90c291a76f432a8'
check_pilot(Path('runs/formal07'),'cpu')
base=Path('runs/formal07/p3')
w=base/'epoch7.pt'
assert digest(w)==get(base/'validation.json')['best']['sha']
config=dict(driver=digest(Path(__file__)),sha=digest(w),data=DATA_SHA,seed=42,minimum=3,alpha=.5,top=32,plan=digest(Path('code/docs/09-plan.md')))
if (out/'config.json').exists(): assert get(out/'config.json')==config
else: atomic_json(out/'config.json',config)

def clauses(x):
    parts=list(filter(None,(chars(z) for z in re.split('[，。！？；,.!?;]+',x))))
    assert parts and ''.join(parts)==chars(x)
    return parts

def shape(x): return tuple(map(len,clauses(x)))
v=get(base/'vocab.json')
idx={a:i+4 for i,a in enumerate(v)}
def ids(s):return [idx.get(a,UNK) for a in s]
with zipfile.ZipFile(data) as z:
    train=read_pairs(z.open('poetry/train.jsonl'),'train')
    val=read_pairs(z.open('poetry/val.jsonl'),'val')
assert (len(train),len(val))==(6806,837)
targets=defaultdict(Counter)
counts=defaultdict(Counter)
for x,y,_ in train:
    targets[shape(x)][shape(y)]+=1
    for phrase in clauses(y):
        seq=[BOS]+ids(phrase)
        for a,b in zip(seq,seq[1:]):
            assert b>=4
            counts[a][b]+=1
mapping={a:min(c,key=lambda b:(-c[b],b)) for a,c in targets.items() if c.total()>=3}
cols=torch.zeros((len(v)+4,32),dtype=torch.long)
bias=torch.zeros_like(cols,dtype=torch.float)
for a,c in counts.items():
    for j,(b,n) in enumerate(c.most_common(32)):
        cols[a,j]=b
        bias[a,j]=.5*math.log1p(n)
shapes=[shape(x) for x,_,_ in val]
mapped=[mapping.get(a,a) for a in shapes]
inputs=[torch.tensor(ids(chars(x))+[EOS]) for x,_,_ in val]
model,_=new_model(v,True,.003,'cpu')
model.load_state_dict(load_ck(w))
model.eval()

@torch.inference_mode()
def decode(structures,language):
    # Supply only input token IDs and input-derived structure to the decoder.
    order=sorted(range(len(inputs)),key=lambda i:len(inputs[i]))
    result=['']*len(inputs)
    for start in range(0,len(order),128):
        batch=order[start:start+128]
        x=pad_sequence([inputs[i] for i in batch],batch_first=True)
        z,h,mask=model.encode(x)
        lens=[min(sum(structures[i]),256) for i in batch]
        limits=[{sum(structures[i][:j]) for j in range(len(structures[i]))} for i in batch]
        seq=[[] for i in batch]
        seen=[defaultdict(set) for i in batch]
        tok=torch.full((len(batch),1),BOS,dtype=torch.long)
        for t in range(max(lens)):
            logits,h=model.decode(tok,h,z,mask)
            scores=logits[:,0].contiguous()
            if language:
                condition=tok[:,0].clone()
                condition[[t in lim for lim in limits]]=BOS
                scores.scatter_add_(1,cols[condition],bias[condition])
            scores[:,:4]=-torch.inf
            ii,jj=[],[]
            if t:
                for i,s in enumerate(seq):
                    if t>=lens[i]:continue
                    blocked=seen[i][s[-1]]
                    if blocked:
                        ii.extend([i]*len(blocked))
                        jj.extend(blocked)
                if ii:scores[ii,jj]=-torch.inf
            tok=scores.argmax(-1,keepdim=True)
            for i,b in enumerate(tok[:,0].tolist()):
                if t>=lens[i]:continue
                if t:seen[i][seq[i][-1]].add(b)
                seq[i].append(b)
        for i,j in enumerate(batch):result[j]=''.join(v[a-4] for a in seq[i])
    return result
rows=rows_from(data,'poetry','val')
assert [chars(x) for x,_,_ in val]==[x for x,_,_ in rows]
summary=dict(signatures=len(mapping),supported=sum(x in mapping for x in shapes),
    changed=sum(a!=b for a,b in zip(shapes,mapped)),
    changed_length=sum(sum(a)!=sum(b) for a,b in zip(shapes,mapped)),results={})
for k,plan,language in [('copy',shapes,False),('predict',mapped,False),('phrase',shapes,True),('both',mapped,True)]:
    pred=decode(plan,language)
    assert all(len(a)==min(256,sum(b)) for a,b in zip(pred,plan))
    if k=='copy':
        prior=get(base/'block_private.json')
        assert pred==prior, sum(a!=b for a,b in zip(pred,prior))
    atomic_json(out/(k+'_private.json'),pred)
    s=stats(rows,pred,'poetry')
    s['length_mae']=sum(abs(len(a)-len(y)) for a,(_,y,_) in zip(pred,rows))/len(pred)
    s['shape_accuracy']=sum(a==shape(y) for a,(_,y,_) in zip(plan,val))/len(plan)
    summary['results'][k]=s
    print(k,s['bleu'],s['bleu2'],s['same_length'],s['length_mae'],flush=True)
atomic_json(out/'scores.json',summary)
