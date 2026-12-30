"""CPU only. Default to a small gate. Explicit restart, never overwrite an old run."""
import argparse
import math
import platform
import random
import subprocess
import time
from pathlib import Path

import torch
from torch.nn.utils import clip_grad_norm_

from evaluate11 import (ZIP_SHA, BASE, load_data, sample, score, summary, compare,
                        require, read, dump, sha, phonetics)
from transformer11 import chars, Model, Data, ARMS, batch, generate, PAD


def groups(rows, epoch=None):
    order = sorted(range(len(rows)), key=lambda i:max(rows[i][0].numel(),rows[i][1].numel()))
    blocks = [order[i:i+32] for i in range(0,len(order),32)]
    if epoch is not None:
        random.Random(42+epoch).shuffle(blocks)
    for ids in blocks:
        yield batch([rows[i] for i in ids])


def setup(data):
    torch.manual_seed(42)
    model = Model(len(data.vocab)+4)
    return model, torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.01)


def update(model,opt,b,arm):
    model.train()
    opt.zero_grad(set_to_none=True)
    ce,(c,nc),(o,no) = model(*b)
    a,d = ARMS[arm]
    total = ce + a*c + d*o
    require(torch.isfinite(total),'nonfinite loss')
    total.backward()
    clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    return [(float(ce.detach()),int(b[1][:,1:].ne(PAD).sum())),
            (float(c.detach()),nc),(float(o.detach()),no)]


@torch.inference_mode()
def validation(model,data,rows):
    model.eval()
    total = n = 0
    encoded = [(data.x(x),data.y(y),None) for x,y,_ in rows]
    for b in groups(encoded):
        k = int(b[1][:,1:].ne(PAD).sum())
        total += float(model(*b)[0])*k
        n += k
    require(n and math.isfinite(total),'invalid validation CE')
    return total/n


def save(path,model,opt,config,history):
    # Write a new version. Never replace an existing checkpoint.
    require(not path.exists(),'existing checkpoint')
    tmp = path.with_suffix('.partial')
    with tmp.open('xb') as f:
        torch.save(dict(config=config,model=model.state_dict(),opt=opt.state_dict(),
                        rng=torch.get_rng_state(),history=history),f)
    tmp.rename(path)
    dump(path.with_suffix('.json'),{'sha':sha(path)})


def restore(path,model,opt,config):
    require(sha(path)==read(path.with_suffix('.json'))['sha'],'checkpoint digest')
    obj = torch.load(path,map_location='cpu',weights_only=True)
    require(config==obj['config'],'incompatible run')
    model.load_state_dict(obj['model'])
    opt.load_state_dict(obj['opt'])
    torch.set_rng_state(obj['rng'])
    return obj['history']


def gate(rows,task,root,cfg):
    # Only the eight-sample memorization check requires feasible targets.
    # All real train and validation rows remain in the main experiment.
    def feasible(row):
        x,y = map(chars,row[:2])
        pairs = list(zip(y,y[1:]))
        return len(x)==len(y)<=64 and (task=='couplet' or len(set(pairs))==len(pairs))
    subset = sample([r for r in rows if feasible(r)],8)
    require(len(subset)==8,'insufficient feasible smoke examples')
    data = Data(task,subset)
    model,opt = setup(data)
    b = batch(data.train)
    update(model,opt,b,'T3')
    ck = root/'first.pt'
    save(ck,model,opt,cfg,[])
    update(model,opt,b,'T3')
    copy,other = setup(data)
    restore(ck,copy,other,cfg)
    update(copy,other,b,'T3')
    diff = max((a-b).abs().max().item() for a,b in zip(model.parameters(),copy.parameters()))
    require(diff<1e-5,'restart mismatch')
    for _ in range(198):
        update(model,opt,b,'T3')
    # Teacher-forced generation is not used for the memorization test.
    pred = generate(model,data,[x for x,_,_ in subset])
    hits = sum(p==pair[1] for p,pair in zip(pred,data.pairs))
    result = dict(config=cfg,maximum_difference=diff,exact=hits,passed=hits>=6)
    dump(root/'gate.json',result)
    print('smoke',hits,'/8','resume maximum difference',diff)
    require(result['passed'],'inspect lengths, block constraints and losses before continuing')


def fit(data,val,arm,root,cfg,phones,resume=False,epochs=8):
    model,opt = setup(data)
    hist = []
    if resume:
        require(read(root/'config.json')==cfg,'configuration mismatch')
        checkpoints = sorted(root.glob('epoch-*.json'))
        require(checkpoints,'no complete checkpoint')
        hist = restore(checkpoints[-1].with_suffix('.pt'),model,opt,cfg)
    else:
        root.mkdir(parents=True,exist_ok=False)
        dump(root/'config.json',cfg)
        dump(root/'vocab_private.json',data.vocab)
    monitor = sample(val,32)
    def best():
        return min(hist,key=lambda row:row['val_loss'])['epoch']
    for ep in range(len(hist)+1,epochs+1):
        if hist and len(hist)-best()>=2:
            break
        start = time.perf_counter()
        sums,counts = [0.]*3,[0]*3
        for step,b in enumerate(groups(data.train,ep),1):
            for i,(v,k) in enumerate(update(model,opt,b,arm)):
                sums[i] += v*k
                counts[i] += k
        elapsed = time.perf_counter()-start
        loss = validation(model,data,val)
        pred = generate(model,data,[x for x,_,_ in monitor])
        ce,c,o = [v/max(k,1) for v,k in zip(sums,counts)]
        record = dict(epoch=ep,steps=ep*step,train_loss=ce,context=c,local=o,
                      valid_counts=counts,val_loss=loss,train_seconds=elapsed,
                      monitor=score(data.task,monitor,pred,phones))
        print(arm,record,flush=True)
        hist.append(record)
        save(root/f'epoch-{ep:02}.pt',model,opt,cfg,hist)
    restore(root/f'epoch-{best():02}.pt',model,opt,cfg)
    preds = generate(model,data,[x for x,_,_ in val])
    return dict(history=hist,best_epoch=best(),parameters=sum(p.numel() for p in model.parameters())),preds


def main(args):
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    src = Path(__file__).resolve().parent
    paths = ['train11.py','evaluate11.py','transformer11.py','corpus.py','probe10.py',
             'replay10.py','review11.py','order10.py','docs/11-protocol.md']
    commit = subprocess.check_output(['git','-C',str(src),'rev-parse','HEAD'],text=True).strip()
    subprocess.run(['git','-C',str(src),'diff','--exit-code','HEAD','--',*paths],check=True)
    work,task = args.work.resolve(),args.task
    path = work.parent/'MLqimo_AutoDL/poetry_full.zip'
    train,val = load_data(path,task)
    phones = phonetics(work/'models/metrics10/pinyin.txt')
    cfg = dict(task=task,data=ZIP_SHA,commit=commit,files={p:sha(src/p) for p in paths},
               seed=42,torch=str(torch.__version__),python=platform.python_version(),threads=4)
    if args.action=='smoke':
        args.out.mkdir(parents=True,exist_ok=False)
        gate(train,task,args.out,cfg)
        return
    branch = subprocess.check_output(['git','-C',str(src),'branch','--show-current'],text=True).strip()
    require(branch=='stable','formal run requires accepted stable checkout')
    require(args.arm and args.gate,'supply --arm and --gate')
    gate_info = read(args.gate/'gate.json')
    require(gate_info['config']==cfg and gate_info['passed'],'need matching smoke')
    folder = work/'runs'/('poetry09' if task=='poetry' else 'scale09')
    base_file = folder/(BASE[task]+'_private.json')
    baseline = read(base_file)
    compare(task,val,baseline,baseline,phones)
    data = Data(task,train)
    cfg.update(arm=args.arm,weights=list(ARMS[args.arm]),baseline_sha=sha(base_file),
               train_n=len(train),val_n=len(val),batch=32,lr=.0003,epochs=8,patience=2)
    require(not (args.out/'metrics.json').exists(),'already complete')
    result,pred = fit(data,val,args.arm,args.out,cfg,phones,resume=args.action=='resume')
    private = args.out/'validation_private.json'
    if private.exists():
        require(read(private)==pred,'prediction mismatch')
    else:
        dump(private,pred)
    try:
        import psutil
        mem = psutil.Process().memory_info()
        result['rss_bytes'] = mem.rss
        result['peak_wset_bytes'] = getattr(mem,'peak_wset',None)
    except ImportError:
        result['rss_bytes'] = None
    result.update(config=cfg,split='validation',metrics=summary(path,task,val,pred,phones),
                  screen=compare(task,val,pred,baseline,phones))
    dump(args.out/'metrics.json',result)
    print(args.arm,result['screen'])


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('action',choices=['smoke','train','resume'],nargs='?',default='smoke')
    p.add_argument('--work',type=Path,default=Path.cwd())
    p.add_argument('--task',choices=list(BASE),required=True)
    p.add_argument('--arm',choices=list(ARMS))
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--gate',type=Path)
    main(p.parse_args())
