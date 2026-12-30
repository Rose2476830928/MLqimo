"""CPU validation, launch from MLqimo_local. No held-out data access."""
import sys, math, time, zipfile, random, json
from pathlib import Path
from collections import defaultdict, Counter
sys.path.insert(0,str(Path('accepted').resolve()))
from workflow import (torch, get, git, digest, atomic_json, DATA_SHA, sample, rows_from,
    read_pairs, chars, check_pilot, signature, vocab_of, new_model, encode, restore,
    state, load_ck, save_ck, groups, stats, count_baseline, F, pad_sequence)

nn=torch.nn
old=Path('runs/formal07')
root=Path('runs/align08')
data=Path('../MLqimo_AutoDL/poetry_full.zip')
root.mkdir(exist_ok=True)
torch.set_num_threads(6)
torch.set_num_interop_threads(1)
assert __debug__ and digest(data)==DATA_SHA
check_pilot(old,'cpu')
assert git('rev-parse','HEAD')=='7458fe18f19ed7bfdc93de08a90c291a76f432a8'

def freeze(name,d):
    p=root/(name+'.json')
    if p.exists(): assert d==get(p), 'Version mismatch'
    else: atomic_json(p,d)

def load(task):
    if task=='poetry':
        tr=rows_from(data,task,'train')
    else:
        ids=sample(range(719195),30000)
        keep=set(ids)
        with zipfile.ZipFile(data) as z, z.open('couplet/train.jsonl') as stream:
            lines={i:line for i,line in enumerate(stream) if i in keep}
        tr=[(chars(x),chars(y),s) for x,y,s in read_pairs((lines[i] for i in ids),'train')]
    va=rows_from(data,task,'val')
    v=vocab_of(tr)
    assert v==get(old/('c3' if task=='couplet' else 'p3')/'vocab.json')
    assert stats(va,count_baseline(tr,va),task)==get(Path('runs/local01/lock.json'))['tasks'][task]['B0']
    return tr,va,v

class Tagger(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.emb=nn.Embedding(n,64,padding_idx=0)
        self.conv1=nn.Conv1d(64,64,3,padding=1)
        self.conv2=nn.Conv1d(64,64,3,padding=1)
        self.drop=nn.Dropout(.2)
        self.proj=nn.Linear(128,n)
    def forward(self,x):
        e=self.emb(x)
        h=F.relu(self.conv1(e.transpose(1,2)))*x.ne(0).unsqueeze(1)
        h=F.relu(self.conv2(h)).transpose(1,2)
        return self.proj(self.drop(torch.cat([e,h],-1)[x.ne(0)]))

def create(n):
    torch.manual_seed(42)
    m=Tagger(n)
    return m,torch.optim.Adam(m.parameters(),lr=.003)
def pairs(rows,v):
    return [(x[:-1],y[1:-1]) for x,y in encode(rows,v)]
def batch(d,ids):
    x=pad_sequence([d[i][0] for i in ids],batch_first=True)
    y=torch.cat([d[i][1] for i in ids])
    return x,y
def update(m,o,x,y):
    m.train()
    o.zero_grad(set_to_none=True)
    loss=F.cross_entropy(m(x),y)
    loss.backward()
    nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
    o.step()
    return loss.item()*len(y)
def check(tr):
    tiny=sample([r for r in tr if len(r[0])==len(r[1])==7],8)
    v=vocab_of(tiny)
    x,y=batch(pairs(tiny,v),range(8))
    n=len(v)+4
    m,o=create(n)
    update(m,o,x,y)
    save_ck(root/'smoke.pt',state(m,o,'cpu'))
    update(m,o,x,y)
    b,p=create(n)
    restore(b,p,load_ck(root/'smoke.pt'))
    update(b,p,x,y)
    err=max((a-bb).abs().max().item() for a,bb in zip(m.parameters(),b.parameters()))
    for _ in range(148): update(b,p,x,y)
    b.eval()
    hits=int((b(x).argmax(-1)==y).view(8,7).all(1).sum())
    print('CHECK',hits,err,flush=True)
    assert hits>=6 and err<1e-5
    freeze('checks',dict(hits=hits,max_diff=err))

def train():
    tr,va,v=load('couplet')
    tr=[r for r in tr if len(r[0])==len(r[1])]
    assert all(len(x)==len(y) for x,y,_ in va)
    freeze('config',dict(train=len(tr),val=len(va),seed=42,batch=128,epochs=5,patience=2,
        lr=.003,clip=1,dropout=.2,signature=signature('cpu'),driver=digest(Path(__file__))))
    freeze('vocab',v)
    check(tr)
    d,e=pairs(tr,v),pairs(va,v)
    m,o=create(len(v)+4)
    f=root/'last.pt'
    hist=[]
    if f.exists():
        ck=load_ck(f)
        hist=ck['hist']
        restore(m,o,ck)
    for epoch in range(len(hist),5):
        if hist and len(hist)-min(hist,key=lambda r:r['val'])['epoch']>=2: break
        a=b=c=den=0
        start=time.perf_counter()
        for ids in groups(d,epoch,128):
            x,y=batch(d,ids)
            a+=update(m,o,x,y)
            b+=len(y)
        secs=time.perf_counter()-start
        m.eval()
        with torch.inference_mode():
            for ids in groups(e,bs=128):
                x,y=batch(e,ids)
                c+=F.cross_entropy(m(x),y,reduction='sum').item()
                den+=len(y)
        assert math.isfinite(c/den)
        w=root/f'epoch{epoch+1}.pt'
        save_ck(w,m.state_dict())
        hist.append(dict(epoch=epoch+1,train=a/b,val=c/den,seconds=round(secs,2),sha=digest(w)))
        save_ck(f,state(m,o,'cpu',hist=hist))
        print(hist[-1],flush=True)
    atomic_json(root/'history.json',hist)

if __name__=='__main__': train()
