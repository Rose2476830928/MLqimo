"""Independent CPU/GPU GRU experiment; uses stable corpus.py for identical scoring."""
import argparse
import hashlib
import json
import math
import os
import platform
import random
import statistics
import re
import subprocess
import time
from collections import Counter
from pathlib import Path

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence, pad_packed_sequence
from corpus import load, score, by_source, count_baseline, sample, digest, chars

PAD, BOS, EOS, UNK = range(4)
DATA_SHA = "bc0e57b781050dd2d59f6d57bd2eeeb58e93b095581cf530c6e4d0283b8be53c"

def atomic_json(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf8")
    os.replace(temp, path)

def git(*args):
    try:
        return subprocess.check_output(["git", *args], cwd=Path(__file__).parent,
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None

class Model(nn.Module):
    def __init__(self, vocab, dim, attention=True, dropout=.2):
        super().__init__()
        self.attention = attention
        self.emb = nn.Embedding(vocab, dim, padding_idx=PAD)
        self.drop = nn.Dropout(dropout)
        self.enc = nn.GRU(dim, dim, batch_first=True)
        self.dec = nn.GRU(dim, dim, batch_first=True)
        self.proj = nn.Linear(dim * (2 if attention else 1), vocab)
        self.scale = dim ** -.5

    def encode(self, x):
        mask = x.ne(PAD)
        packed = pack_padded_sequence(self.drop(self.emb(x)), mask.sum(1).cpu(),
                                      batch_first=True, enforce_sorted=False)
        z, h = self.enc(packed)
        z, _ = pad_packed_sequence(z, batch_first=True, total_length=x.size(1))
        return z, h, mask

    def decode(self, y, h, z, mask):
        q, h = self.dec(self.drop(self.emb(y)), h)
        if self.attention:
            a = (q @ z.transpose(1, 2) * self.scale).masked_fill(~mask[:, None, :], -torch.inf)
            q = torch.cat([q, a.softmax(-1) @ z], -1)
        return self.proj(self.drop(q)), h

    def forward(self, x, y):
        z, h, mask = self.encode(x)
        return self.decode(y, h, z, mask)[0]

    @torch.no_grad()
    def generate(self, x, limit):
        z, h, mask = self.encode(x)
        token = torch.full((len(x), 1), BOS, device=x.device, dtype=torch.long)
        done = torch.zeros(len(x), dtype=torch.bool, device=x.device)
        outputs = []
        for _ in range(limit):
            l, h = self.decode(token, h, z, mask)
            l = l[:, 0]
            l[:, [PAD, BOS]] = -torch.inf
            nxt = l.argmax(-1)
            nxt = torch.where(done, EOS, nxt)
            outputs.append(nxt.cpu())
            done |= nxt.eq(EOS)
            token = nxt[:, None]
            if done.all():
                break
        return torch.stack(outputs, 1).tolist()

def run(a):
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", a.run):
        raise ValueError("invalid RUN name")
    if not a.data.is_file() or digest(a.data) != DATA_SHA:
        raise ValueError("Frozen ZIP hash mismatch; do not silently replace data.")
    if a.mode == "full" and (git("branch", "--show-current") != "stable" or git("status", "--porcelain") != ""):
        raise ValueError("Full/test requires a clean, accepted stable checkout.")
    if a.action == "test" and a.mode != "full":
        raise ValueError("No test in smoke or diagnostic.")
    if a.pause and (a.action != "train" or a.mode != "smoke"):
        raise ValueError("pause only for fresh smoke")
    if min(a.batch, a.dim, a.epochs, a.limit, a.threads) < 1 or a.limit < 3 or a.lr <= 0 or a.train_size < 0:
        raise ValueError("invalid configuration")
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(2)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable")
    torch.manual_seed(42)
    random.seed(42)
    if device == "cuda":
        torch.cuda.manual_seed_all(42)
    ds, info = load(a.data, a.task)
    if a.task == "poetry" and any(any(v.values()) for v in info["common_fragments"].values()):
        raise ValueError("Unexpected normalized fragment overlap")
    if a.mode == "diagnostic":
        if a.task != "poetry" or a.train_size:
            raise ValueError("Diagnostic is frozen to poetry 1024 train / 128 val")
        train, val = sample(ds["train"], 1024), sample(ds["val"], 128)
    else:
        train = sample(ds["train"], 256) if a.mode == "smoke" else (sample(ds["train"], a.train_size) if a.train_size else ds["train"])
        val = sample(ds["val"], 32) if a.mode == "smoke" else ds["val"]
        if a.mode == "smoke" and a.train_size:
            raise ValueError("Smoke has fixed 256 train / 32 validation")
    vocab = sorted(set(c for x,y,_ in train for c in x+y))
    stoi = {c:i+4 for i,c in enumerate(vocab)}
    def ids(s, target=False):
        return ([BOS] if target else []) + [stoi.get(c, UNK) for c in s[:a.limit-(2 if target else 1)]] + [EOS]
    def batch(rows):
        x = pad_sequence([torch.tensor(ids(r[0])) for r in rows], batch_first=True, padding_value=PAD).to(device)
        y = pad_sequence([torch.tensor(ids(r[1], True)) for r in rows], batch_first=True, padding_value=PAD).to(device)
        return x,y
    def decode(seq):
        out = []
        for t in seq:
            if t == EOS: break
            out.append(vocab[t-4] if t>=4 else "�")
        return "".join(out)

    root = a.out / a.run
    cfg = dict(task=a.task,mode=a.mode,model=a.model,device=device,precision="fp32",seed=42,
               batch=a.batch,dim=a.dim,epochs=a.epochs,limit=a.limit,lr=a.lr,threads=a.threads,
               train_size=len(train),val_size=len(val),data=info,zip_sha=DATA_SHA,dropout=.2,
               optimizer="Adam",clip=1.0,decode="greedy",torch=str(torch.__version__),
               python=platform.python_version(),hardware=torch.cuda.get_device_name() if device=="cuda" else platform.processor(),
               code_sha=digest(Path(__file__)),corpus_sha=digest(Path(__file__).with_name("corpus.py")))
    if a.mode == "diagnostic":
        cfg["subset_sha256"] = {name:hashlib.sha256(json.dumps(rows,ensure_ascii=False,separators=(",",":")).encode("utf8")).hexdigest() for name,rows in (("train",train),("val",val))}
    model = Model(len(vocab)+4,a.dim,a.model=="gru-attn").to(device)
    opt = torch.optim.Adam(model.parameters(),lr=a.lr)
    loss_fn = nn.CrossEntropyLoss(ignore_index=PAD,reduction="sum")
    order_n = 4 if a.task=="poetry" else 2
    epoch = offset = step = tokens = 0
    total = train_sec = 0.
    history = []
    rss = None
    try:
        import psutil
        proc = psutil.Process()
    except ImportError:
        proc = None
    def monitor():
        nonlocal rss
        if proc:
            rss = max(rss or 0, proc.memory_info().rss)
    def sync():
        if device=="cuda": torch.cuda.synchronize()
    def save():
        state = dict(config=cfg,model=model.state_dict(),opt=opt.state_dict(),epoch=epoch,offset=offset,
                     step=step,tokens=tokens,total=total,train_sec=train_sec,history=history,
                     cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state() if device=="cuda" else None,
                     python_rng=random.getstate())
        tmp=root/"last.tmp"
        torch.save(state,tmp)
        os.replace(tmp,root/"last.pt")
        atomic_json(root/"progress.json",dict(epoch=epoch,offset=offset,step=step))
    def loss_batch(rows):
        x,y=batch(rows)
        l=model(x,y[:,:-1])
        target=y[:,1:]
        return loss_fn(l.reshape(-1,l.size(-1)),target.reshape(-1)),int(target.ne(PAD).sum())
    @torch.no_grad()
    def evaluate(rows,generate=False):
        model.eval()
        sums=nt=0
        preds=[]
        for i in range(0,len(rows),a.batch):
            part=rows[i:i+a.batch]
            lo,n=loss_batch(part)
            sums+=float(lo); nt+=n
            if generate:
                x,_=batch(part)
                preds.extend(decode(seq) for seq in model.generate(x,a.limit-1))
            monitor()
        if not math.isfinite(sums/nt): raise ValueError("nonfinite validation")
        return sums/nt,preds
    def diagnostic_stats(rows,preds):
        norm = [chars(p) for p in preds]
        ref = [chars(r[1]) for r in rows]
        ratios = [len(p)/max(1,len(r)) for p,r in zip(norm,ref)]
        bigrams = [Counter(zip(p,p[1:])) for p in norm]
        return dict(unique_outputs=len(set(norm)),median_length_ratio=statistics.median(ratios),
                    median_pred_chars=statistics.median(map(len,norm)),median_ref_chars=statistics.median(map(len,ref)),
                    empty_output_rate=sum(not p for p in norm)/len(norm),
                    repeated_bigram_share=sum(sum(c-1 for c in counts.values()) for counts in bigrams)/max(1,sum(max(0,len(p)-1) for p in norm)),
                    unknown_output_chars=sum(p.count("�") for p in norm))
    def report(split,rows):
        best=min(history,key=lambda h:h["val_loss"])
        model.load_state_dict(torch.load(root/best["file"],map_location=device,weights_only=True))
        start=time.perf_counter()
        loss,preds=evaluate(rows,True)
        metrics=dict(**score(rows,preds,order_n),loss=loss,best_epoch=best["epoch"],
                     evaluation_sec=time.perf_counter()-start,params=sum(p.numel() for p in model.parameters()),
                     sampled_peak_rss_bytes=rss,train_step_sec=train_sec,
                     train_samples_per_sec=(len(train)*len(history)/train_sec if train_sec else None))
        if a.task=="poetry": metrics["by_source"]=by_source(rows,preds,order_n)
        if a.mode=="diagnostic": metrics["generation_diagnostics"]=diagnostic_stats(rows,preds)
        if device=="cuda": metrics["peak_cuda_allocated_bytes"]=torch.cuda.max_memory_allocated()
        atomic_json(root/(split+"_private.json"),[dict(x=r[0],y=r[1],pred=p,sources=r[2]) for r,p in zip(rows,preds)])
        atomic_json(root/(split+".json"),metrics)
        print(json.dumps(metrics,ensure_ascii=True),flush=True)
    if a.action=="train":
        root.mkdir(parents=True,exist_ok=False)
        atomic_json(root/"config.json",cfg)
        atomic_json(root/"vocab.json",vocab)
        trunc={}
        for name,rows in (("train",train),("val",val)):
            for j,l in ((0,a.limit-1),(1,a.limit-2)):
                trunc[f"{name}_{j}"]=dict(truncated=sum(len(r[j])>l for r in rows),unknown=sum(c not in stoi for r in rows for c in r[j]))
        atomic_json(root/"truncation.json",trunc)
        bp=count_baseline(train,val)
        bm=score(val,bp,order_n)
        if a.task=="poetry": bm["by_source"]=by_source(val,bp,order_n)
        if a.mode=="diagnostic": bm["generation_diagnostics"]=diagnostic_stats(val,bp)
        atomic_json(root/"b0_validation.json",bm)
    else:
        if json.loads((root/"config.json").read_text(encoding="utf8"))!=cfg:
            raise ValueError("Config/data/code/environment mismatch")
        st=torch.load(root/"last.pt",map_location="cpu",weights_only=True)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"])
        epoch,offset,step,tokens,total,train_sec,history=(st[k] for k in ("epoch","offset","step","tokens","total","train_sec","history"))
        torch.set_rng_state(st["cpu_rng"]); random.setstate(st["python_rng"])
        if device=="cuda": torch.cuda.set_rng_state(st["cuda_rng"])
        print("resumed",epoch,offset,step,flush=True)
        if a.action=="resume":
            if (root/"validation.json").exists(): raise ValueError("Already completed")
            atomic_json(root/"restored.json",dict(epoch=epoch,offset=offset,step=step))
        else:
            if not (root/"validation.json").exists() or (root/"test.json").exists() or epoch!=a.epochs:
                raise ValueError("Test needs completed locked full run and no prior test")
            report("test",ds["test"]); return
    last=time.monotonic()
    while epoch<a.epochs:
        order=list(range(len(train)))
        random.Random(42+epoch).shuffle(order)
        model.train()
        while offset<len(train):
            rows=[train[j] for j in order[offset:offset+a.batch]]
            sync(); start=time.perf_counter()
            opt.zero_grad(set_to_none=True)
            lo,n=loss_batch(rows)
            if not torch.isfinite(lo): raise ValueError("Nonfinite loss")
            (lo/n).backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step(); sync()
            train_sec+=time.perf_counter()-start
            total+=float(lo.detach()); tokens+=n; offset+=len(rows); step+=1
            monitor()
            print(f"epoch={epoch+1} step={step} offset={offset} loss={float(lo.detach())/n:.5f}",flush=True)
            if a.pause or step==1 or time.monotonic()-last>60:
                save(); last=time.monotonic()
                if a.pause: return
        vl,_=evaluate(val)
        file=f"epoch{epoch+1}.pt"
        torch.save(model.state_dict(),root/file)
        history.append(dict(epoch=epoch+1,step=step,train_loss=total/tokens,val_loss=vl,file=file))
        atomic_json(root/"history.json",history)
        print(history[-1],flush=True)
        epoch+=1; offset=tokens=0; total=0.
        save()
    report("validation",val)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["train","resume","test"])
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--run",required=True)
    p.add_argument("--task",choices=["poetry","couplet"],default="poetry")
    p.add_argument("--mode",choices=["smoke","diagnostic","full"],default="smoke")
    p.add_argument("--device",choices=["auto","cpu","cuda"],default="auto")
    p.add_argument("--model",choices=["gru-attn","gru"],default="gru-attn")
    p.add_argument("--batch",type=int,default=16)
    p.add_argument("--dim",type=int,default=256)
    p.add_argument("--epochs",type=int,default=1)
    p.add_argument("--limit",type=int,default=128)
    p.add_argument("--lr",type=float,default=.001)
    p.add_argument("--threads",type=int,default=10)
    p.add_argument("--train-size",type=int,default=0)
    p.add_argument("--pause",action="store_true")
    run(p.parse_args())
