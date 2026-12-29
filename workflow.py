"""Local, restartable experiment with training-only character vocabularies."""
import argparse, json, math, platform, random, statistics, time, os, hashlib, zipfile
from pathlib import Path
from collections import Counter, defaultdict
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from corpus import chars, digest, score, by_source, count_baseline, sample, read_pairs, EXPECTED
from gru_train import Model, PAD, BOS, EOS, UNK, DATA_SHA, atomic_json, git

SPECS = {'p3':('poetry',True,.003),'p1':('poetry',True,.001),
         'plain':('poetry',False,.003),'c3':('couplet',True,.003)}
MODES=('free','length','block')
D=96
BS=64

def get(path):
    return json.loads(path.read_text(encoding='utf8'))

def rows_from(data,task,split):
    # Only read test members in the locked final pass.
    with zipfile.ZipFile(data) as z:
        with z.open(f'{task}/{split}.jsonl') as f:
            rows=read_pairs(f,split)
    assert len(rows)==EXPECTED[task][('train','val','test').index(split)]
    if task=='couplet' and split=='train':
        rows=sample(rows,30000)
    return [(chars(x),chars(y),s) for x,y,s in rows]

def stats(rows,pred,task):
    n=4 if task=='poetry' else 2
    main=score(rows,pred,n)
    norm=list(map(chars,pred))
    lens=[len(s) for s in norm]
    pairs=[list(zip(s,s[1:])) for s in norm]
    main.update(bleu1=score(rows,pred,1)['bleu'],bleu2=score(rows,pred,2)['bleu'],
        unique=len(set(norm)),median_length=statistics.median(lens),
        ratio=statistics.median(len(s)/max(1,len(r[1])) for s,r in zip(norm,rows)),
        repeated=sum(len(a)-len(set(a)) for a in pairs)/max(1,sum(map(len,pairs))),
        cap_hits=sum(k==256 for k in lens))
    if task=='poetry':
        main['by_source']=by_source(rows,pred,n)
    return main

def vocab_of(rows):
    return sorted({c for x,y,_ in rows for c in x+y})

def encode(rows,vocab):
    idx={c:i+4 for i,c in enumerate(vocab)}
    def ids(s):
        return [idx.get(c,UNK) for c in s]
    return [(torch.tensor(ids(x)+[EOS]), torch.tensor([BOS]+ids(y)+[EOS])) for x,y,_ in rows]

def groups(data,epoch=None,bs=BS):
    order=sorted(range(len(data)),key=lambda i:max(len(data[i][0]),len(data[i][1])))
    blocks=[order[j:j+bs] for j in range(0,len(order),bs)]
    if epoch is not None:
        random.Random(42+epoch).shuffle(blocks)
    return blocks

def batch(data,ind,dev):
    return [pad_sequence([data[i][k] for i in ind],batch_first=True).to(dev) for k in (0,1)]

def loss(model,x,y):
    # Identical masked dot attention to Model.decode. Project only valid targets.
    z,h,mask=model.encode(x)
    q,_=model.dec(model.drop(model.emb(y[:,:-1])),h)
    if model.attention:
        sim=q @ z.transpose(1,2) * model.scale
        alpha=sim.masked_fill(~mask[:,None,:],-torch.inf).softmax(-1)
        q=torch.cat([q,alpha @ z],-1)
    target=y[:,1:]
    alive=target.ne(PAD)
    logits=model.proj(model.drop(q[alive]))
    return F.cross_entropy(logits,target[alive]),len(logits)

@torch.inference_mode()
def infer(model,data,vocab,mode,dev):
    model.eval()
    out=['']*len(data)
    for ind in groups(data,bs=128):
        x=pad_sequence([data[i][0] for i in ind],batch_first=True).to(dev)
        z,h,mask=model.encode(x)
        steps=(mask.sum(1)-1).tolist()
        tok=torch.full((len(ind),1),BOS,device=dev,dtype=torch.long)
        seq=[[] for i in ind]
        seen=[defaultdict(set) for i in ind]
        done=set()
        for t in range(256 if mode=='free' else max(steps)):
            logits,h=model.decode(tok,h,z,mask)
            scores=logits[:,0]
            scores[:,[PAD,BOS,UNK]]=-torch.inf
            if mode!='free':
                scores[:,EOS]=-torch.inf
            if mode=='block' and t:
                ii,jj=[],[]
                for i,s in enumerate(seq):
                    if i not in done:
                        avoid=seen[i][s[-1]]
                        if 0<len(avoid)<len(vocab):
                            ii.extend([i]*len(avoid))
                            jj.extend(avoid)
                if ii:
                    scores[ii,jj]=-torch.inf
            tok=scores.argmax(-1,keepdim=True)
            for i,a in enumerate(tok[:,0].tolist()):
                if i in done:
                    continue
                if a==EOS:
                    done.add(i)
                    continue
                if seq[i] and mode=='block':
                    seen[i][seq[i][-1]].add(a)
                seq[i].append(a)
                if mode!='free' and len(seq[i])>=steps[i]:
                    done.add(i)
            if len(done)==len(ind):
                break
        for i,s in zip(ind,seq):
            out[i]=''.join(vocab[k-4] for k in s)
    return out

def new_model(vocab,att,lr,dev):
    torch.manual_seed(42)
    m=Model(len(vocab)+4,D,att).to(dev)
    return m,torch.optim.Adam(m.parameters(),lr=lr)

def update(model,opt,x,y):
    model.train()
    opt.zero_grad(set_to_none=True)
    val,n=loss(model,x,y)
    if not torch.isfinite(val):
        raise ValueError('nonfinite loss')
    val.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    return val.item()*n,n

def save_ck(p,obj):
    tmp=p.with_suffix('.tmp')
    torch.save(obj,tmp)
    os.replace(tmp,p)

def load_ck(p):
    return torch.load(p,map_location='cpu',weights_only=True)

def state(m,opt,dev,**kw):
    return dict(weights=m.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state() if dev=='cuda' else None,**kw)

def restore(m,opt,s):
    m.load_state_dict(s['weights'])
    opt.load_state_dict(s['optimizer'])
    torch.set_rng_state(s['rng'])
    if s['cuda'] is not None:
        torch.cuda.set_rng_state(s['cuda'])

def preflight(data,root,dev):
    # Training-only fit and exact interrupted-vs-uninterrupted check.
    run=root/'preflight'
    run.mkdir(exist_ok=True)
    train=rows_from(data,'poetry','train')
    rows=sample([r for r in train if len(r[0])==len(r[1])==10],8)
    assert len(rows)==8
    v=vocab_of(rows)
    d=encode(rows,v)
    m,opt=new_model(v,True,.003,dev)
    x,y=batch(d,range(len(d)),dev)
    m.eval()
    with torch.no_grad():
        l0=F.cross_entropy(m(x,y[:,:-1]).flatten(0,1),y[:,1:].flatten(),ignore_index=PAD)
        assert torch.allclose(l0,loss(m,x,y)[0],atol=1e-5)
    update(m,opt,x,y)
    save_ck(run/'resume.pt',state(m,opt,dev))
    update(m,opt,x,y)
    m2,o2=new_model(v,True,.003,dev)
    restore(m2,o2,load_ck(run/'resume.pt'))
    update(m2,o2,x,y)
    error=max((a-b).abs().max().item() for a,b in zip(m.parameters(),m2.parameters()))
    assert error < 1e-5
    for _ in range(98):
        update(m,opt,x,y)
    pred=infer(m,d,v,'free',dev)
    hits=sum(r[1]==s for r,s in zip(rows,pred))
    assert hits>=6, hits
    # Real split smoke checks reconstruction and output shape, not quality.
    checks={}
    for task in ('poetry','couplet'):
        tr=sample(train if task=='poetry' else rows_from(data,task,'train'),256)
        va=sample(rows_from(data,task,'val'),32)
        v=vocab_of(tr)
        m,opt=new_model(v,True,.003,dev)
        enc=encode(tr,v)
        for idx in groups(enc,0):
            update(m,opt,*batch(enc,idx,dev))
        pred=infer(m,encode(va,v),v,'block',dev)
        sc=stats(va,pred,task)
        assert sc['n']==32 and not sc['empty'] and all(len(a)==len(r[0]) for a,r in zip(pred,va))
        checks[task]=sc
    out=dict(resume_max_abs=error,memorized=hits,n=8,checks=checks,signature=signature(dev))
    atomic_json(run/'checks.json',out)
    print('PREFLIGHT',out,flush=True)

def signature(dev):
    return dict(zip_sha=DATA_SHA,torch=str(torch.__version__),device=dev,python=platform.python_version(),
                files={f:digest(Path(__file__).with_name(f)) for f in ('workflow.py','corpus.py','gru_train.py')})

def fit(root,name,tr,va,dev):
    task,att,lr=SPECS[name]
    run=root/name
    run.mkdir(exist_ok=True)
    cfg=dict(signature=signature(dev),name=name,task=task,attention=att,dim=D,batch=BS,lr=lr,
        train=len(tr),validation=len(va),epochs=3,seed=42,threads=torch.get_num_threads(),
        drop=.2,optimizer="Adam",clip=1.0,precision="fp32",decode=list(MODES))
    vocab=vocab_of(tr)
    m,opt=new_model(vocab,att,lr,dev)
    if (run/'config.json').exists():
        if cfg!=get(run/'config.json') or get(run/'vocab.json')!=vocab:
            raise ValueError("Version drift, choose a new output folder")
    else:
        atomic_json(run/'vocab.json',vocab)
        atomic_json(run/'config.json',cfg)
    if (run/'validation.json').exists():
        return get(run/'validation.json')
    data=encode(tr,vocab)
    valid=encode(va,vocab)
    last=run/'last.pt'
    hist=[]
    offset=0
    total=tokens=elapsed=0
    if last.exists():
        s=load_ck(last)
        assert s['cfg']==cfg
        restore(m,opt,s)
        hist,offset,total,tokens,elapsed=[s[k] for k in ('hist','offset','total','tokens','elapsed')]
        print('RESUME',name,len(hist),offset,flush=True)
    def checkpoint():
        save_ck(last,state(m,opt,dev,cfg=cfg,hist=hist,offset=offset,total=total,tokens=tokens,elapsed=elapsed))
    for epoch in range(len(hist),3):
        blocks=groups(data,epoch)
        for step in range(offset,len(blocks)):
            start=time.perf_counter()
            l,n=update(m,opt,*batch(data,blocks[step],dev))
            elapsed+=time.perf_counter()-start
            total+=l
            tokens+=n
            offset=step+1
            if offset==1 or offset%50==0:
                checkpoint()
                print(name,epoch+1,offset,len(blocks),round(total/tokens,4),round(elapsed,2),flush=True)
        m.eval()
        vs=vn=0
        with torch.no_grad():
            for block in groups(valid):
                l,n=loss(m,*batch(valid,block,dev))
                vs+=l.item()*n
                vn+=n
        assert math.isfinite(vs/vn)
        w=run/f'epoch{epoch+1}.pt'
        save_ck(w,m.state_dict())
        hist.append(dict(epoch=epoch+1,train=total/tokens,val=vs/vn,sha=digest(w),seconds=elapsed))
        print(name,hist[-1],flush=True)
        atomic_json(run/'history.json',hist)
        total=tokens=offset=elapsed=0
        checkpoint()
    best=min(hist,key=lambda row:row['val'])
    weight=run/f"epoch{best['epoch']}.pt"
    assert digest(weight)==best['sha']
    m.load_state_dict(load_ck(weight))
    result=dict(best=best,params=sum(p.numel() for p in m.parameters()),history=hist,
                unk_input=sum(int((x==UNK).sum()) for x,y in valid),unk_target=sum(int((y==UNK).sum()) for x,y in valid))
    for mode in MODES:
        pred=infer(m,valid,vocab,mode,dev)
        result[mode]=stats(va,pred,task)
        atomic_json(run/f'{mode}_private.json',pred)
        print(name,mode,result[mode]['bleu'],result[mode]['same_length'],flush=True)
    atomic_json(run/'validation.json',result)
    return result

def check_pilot(root,dev):
    p=get(root/'preflight'/'checks.json')
    if p['signature']!=signature(dev) or p['memorized']<6 or p['resume_max_abs']>=1e-5:
        raise ValueError('preflight mismatch')
    for v in p['checks'].values():
        if v['empty']/v['n']>.05 or not .5<=v['ratio']<=1.5:
            raise ValueError("preflight generation failed")
    if git('branch','--show-current')!='stable' or git('status','--porcelain')!='':
        raise ValueError('Use a clean, locally accepted stable checkout')

def train(data,root,dev):
    check_pilot(root,dev)
    res={'signature':signature(dev),'commit':git('rev-parse','HEAD'),'tasks':{}}
    for task in ('poetry','couplet'):
        tr=rows_from(data,task,'train')
        va=rows_from(data,task,'val')
        assert all(x and y for x,y,s in tr+va)
        out=dict(train=len(tr),val=len(va),B0=stats(va,count_baseline(tr,va),task),models={})
        for name,(target,att,lr) in SPECS.items():
            if target==task:
                out['models'][name]=fit(root,name,tr,va,dev)
        out['selected']=min((k for k in out['models'] if SPECS[k][1]),key=lambda k:out['models'][k]['best']['val'])
        res['tasks'][task]=out
        atomic_json(root/(task+'_val.json'),out)
    p=root/'lock.json'
    if p.exists() and get(p)!=res:
        raise ValueError('Do not change a locked protocol')
    if not p.exists():
        atomic_json(p,res)
    print('LOCKED',digest(p))

def test(data,root,dev):
    check_pilot(root,dev)
    res=get(root/'lock.json')
    assert res['signature']==signature(dev) and res['commit']==git('rev-parse','HEAD')
    for task,out in res['tasks'].items():
        path=root/(task+'_test.json')
        if path.exists():
            assert get(path)['lock']==digest(root/'lock.json')
            continue
        name=out['selected']
        best=out['models'][name]['best']
        weight=root/name/f"epoch{best['epoch']}.pt"
        assert digest(weight)==best['sha']
        tr=rows_from(data,task,'train')
        v=vocab_of(tr)
        assert v==get(root/name/'vocab.json')
        model,_=new_model(v,True,SPECS[name][2],dev)
        model.load_state_dict(load_ck(weight))
        rows=rows_from(data,task,'test')
        te=encode(rows,v)
        results={'lock':digest(root/'lock.json'),'name':name,'B0':stats(rows,count_baseline(tr,rows),task)}
        for mode in ('free','block'):
            pred=infer(model,te,v,mode,dev)
            results[mode]=stats(rows,pred,task)
            atomic_json(root/name/f'test_{mode}_private.json',pred)
        atomic_json(path,results)
        print('TEST',task,results,flush=True)
    summary=dict(res,test={task:get(root/(task+'_test.json')) for task in res['tasks']})
    atomic_json(root/'summary.json',summary)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('action',choices=['check','train','test','all'])
    ap.add_argument('--data',required=True,type=Path)
    ap.add_argument('--out',required=True,type=Path)
    ap.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    ap.add_argument('--threads',type=int,default=6)
    a=ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    if digest(a.data)!=DATA_SHA:
        raise ValueError('Unexpected dataset ZIP')
    a.out.mkdir(exist_ok=True,parents=True)
    if a.action=='check' or (a.action=='all' and not (a.out/'preflight'/'checks.json').exists()):
        preflight(a.data,a.out,a.device)
    if a.action in ('train','all'):
        train(a.data,a.out,a.device)
    if a.action in ('test','all'):
        test(a.data,a.out,a.device)
