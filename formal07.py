"""Continue the pinned local01 GRUs on train/val only. Execute from MLqimo_local."""
import sys, time, math, zipfile, shutil, gc
from pathlib import Path
sys.path.insert(0,str(Path('accepted').resolve()))
from workflow import (torch, get, git, digest, atomic_json, DATA_SHA, SPECS, MODES, D, BS,
    sample, rows_from, read_pairs, chars, check_pilot, signature, vocab_of, new_model,
    encode, restore, state, load_ck, save_ck, groups, update, batch, loss, infer, stats, UNK)

old=Path('runs/local01')
root=Path('runs/formal07')
datafile=Path('../MLqimo_AutoDL/poetry_full.zip')
torch.set_num_threads(6)
torch.set_num_interop_threads(1)
assert __debug__ and digest(datafile)==DATA_SHA
check_pilot(root,'cpu')
assert git('rev-parse','HEAD')=='7458fe18f19ed7bfdc93de08a90c291a76f432a8'
locked=get(old/'lock.json')
assert locked['signature']==signature('cpu')
assert digest(old/'lock.json')=='c2b5a1170088cf399d18225870f6f5eddae69f03c6dc03c06f8af3d1532c033b'

def training(task):
    if task=='poetry':
        return rows_from(datafile,task,'train')
    ids=sample(range(719195),30000)
    keep=set(ids)
    with zipfile.ZipFile(datafile) as z, z.open('couplet/train.jsonl') as stream:
        lines={i:line for i,line in enumerate(stream) if i in keep}
    return [(chars(x),chars(y),t) for x,y,t in read_pairs((lines[i] for i in ids),'train')]

def fit(root,name,tr,va,dev):
    task,att,lr=SPECS[name]
    run=root/name
    run.mkdir(exist_ok=True)
    cfg=dict(signature=signature(dev),name=name,task=task,attention=att,dim=D,batch=BS,lr=lr,
        train=len(tr),validation=len(va),epochs=8,patience=2,driver=digest(Path(__file__)),seed=42,threads=torch.get_num_threads(),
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
    if not last.exists():
        parent=old/name
        assert vocab==get(parent/'vocab.json')
        prior=load_ck(parent/'last.pt')
        assert prior['hist']==locked['tasks'][task]['models'][name]['history']
        assert prior['offset']==0 and len(prior['hist'])==3
        weight=parent/'epoch3.pt'
        assert digest(weight)==prior['hist'][-1]['sha']
        assert all(torch.equal(prior['weights'][k],v) for k,v in load_ck(weight).items())
        shutil.copyfile(weight,run/'epoch3.pt')
        prior['cfg']=cfg
        save_ck(last,prior)
        del prior
    if last.exists():
        s=load_ck(last)
        assert s['cfg']==cfg
        restore(m,opt,s)
        hist,offset,total,tokens,elapsed=[s[k] for k in ('hist','offset','total','tokens','elapsed')]
        print('RESUME',name,len(hist),offset,flush=True)
    def checkpoint():
        save_ck(last,state(m,opt,dev,cfg=cfg,hist=hist,offset=offset,total=total,tokens=tokens,elapsed=elapsed))
    m.eval()
    with torch.no_grad():
        a=b=0
        for block in groups(valid):
            val,n=loss(m,*batch(valid,block,dev))
            a+=val.item()*n
            b+=n
        if offset==0:
            assert abs(a/b-hist[-1]['val'])<1e-5
        print(name,'RESTORED',a/b,flush=True)
    for epoch in range(len(hist),8):
        if len(hist)-min(hist,key=lambda h:h['val'])['epoch']>=2:
            break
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
    for mode in ('block','free'):
        pred=infer(m,valid,vocab,mode,dev)
        result[mode]=stats(va,pred,task)
        atomic_json(run/f'{mode}_private.json',pred)
        assert stats(va,get(run/f'{mode}_private.json'),task)==result[mode]
        print(name,mode,result[mode]['bleu'],result[mode]['same_length'],flush=True)
    atomic_json(run/'validation.json',result)
    return result


summary={}
for task in ('poetry','couplet'):
    name=locked['tasks'][task]['selected']
    tr=training(task)
    va=rows_from(datafile,task,'val')
    assert (len(tr),len(va))==((6806,837) if task=='poetry' else (30000,37742))
    result=fit(root,name,tr,va,'cpu')
    for h in result['history'][2:]:
        assert digest(root/name/('epoch%d.pt'%h['epoch']))==h['sha']
    assert load_ck(root/name/'last.pt')['hist']==result['history']
    summary[task]=result
    del tr,va
    gc.collect()
atomic_json(root/'validation_summary.json',summary)
print('VERIFIED',flush=True)
