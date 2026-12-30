"""Shared validation only. T5 adapter verifies order against the signed package."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

from corpus import read_pairs, sample, EXPECTED, POETRY_SOURCES
from replay10 import (evaluate, chars, require, read, sha, RES, phonetics, Probe,
                      Bigram, lines, dump, images)
from review11 import diagnostics, failures

ZIP_SHA = 'bc0e57b781050dd2d59f6d57bd2eeeb58e93b095581cf530c6e4d0283b8be53c'
BASE = {'poetry':'predict','couplet':'CNN_prior'}


def load_data(path, task):
    require(sha(path)==ZIP_SHA, 'wrong course archive')
    with ZipFile(path) as z:
        with z.open(task+'/val.jsonl') as f:
            val = read_pairs(f,'val')
        with z.open(task+'/train.jsonl') as f:
            if task == 'couplet':
                indices = sample(range(719195),30000)
                keep = set(indices)
                buf = {i:v for i,v in enumerate(f) if i in keep}
                train = read_pairs((buf[i] for i in indices),'train')
            else:
                train = read_pairs(f,'train')
    require(len(train)==(30000 if task=='couplet' else 6806)
            and len(val)==EXPECTED[task][1], 'unexpected size')
    for x,y,_ in train+val:
        require(chars(x) and chars(y), 'empty row')
    return train,val


def score(task, rows, pred, phones):
    require(len(rows)==len(pred)>0, 'prediction alignment')
    pred = [chars(p) for p in pred]
    bad = sum(not p for p in pred)
    if bad:
        return dict(n=len(rows),empty=bad,eligible=False,reason='empty output')
    m = evaluate(task,[(x,y) for x,y,_ in rows],pred,phones)
    pairs = [list(zip(p,p[1:])) for p in pred]
    m.update(empty=0,repeated=sum(len(a)-len(set(a)) for a in pairs) /
             max(1,sum(map(len,pairs))))
    return m


def summary(path,task,rows,pred,phones):
    pred = [chars(s) for s in pred]
    m = score(task,rows,pred,phones)
    if m['empty']:
        return m
    with ZipFile(path) as z:
        def stream():
            for x,y in lines(z,task,'train'):
                yield chars(x),chars(y)
        model = Probe(stream(),phones)
        require(model.lex.n == EXPECTED[task][0], 'evaluation pool size')
        m['diagnostics'] = diagnostics(task,[(x,y) for x,y,_ in rows],pred,model,Bigram(stream()))
    if task=='poetry':
        m['by_source'] = {}
        for name in POETRY_SOURCES:
            ids = [i for i,r in enumerate(rows) if name in r[2]]
            if ids:
                m['by_source'][name] = score(task,[rows[i] for i in ids],[pred[i] for i in ids],phones)
    return m


def compare(task,rows,pred,baseline,phones):
    ref = read(RES/'09-cpu/metrics.json')[task]
    ref = (ref['results'] if task=='poetry' else ref)[BASE[task]]
    base = score(task,rows,baseline,phones)
    for key in ('n','bleu2','same_length','length_mae' if task=='poetry' else 'redup_f1'):
        require(abs(ref[key]-base[key])<1e-8,'baseline mismatch '+key)
    new = score(task,rows,pred,phones)
    if new['empty']:
        return dict(failed=['empty'],qualified=False)
    bad = failures(task,new,base)
    changed = sum(chars(x)!=chars(y) for x,y in zip(pred,baseline,strict=True))
    if not changed:
        bad.append('unchanged')
    if new['image_f1']<=base['image_f1']:
        bad.append('image_f1')
    delta = {k:v-base[k] for k,v in new.items() if v is not None and base[k] is not None}
    return dict(reference=BASE[task],changed=changed,delta=delta,failed=bad,qualified=not bad)


def t5(args):
    _,val = load_data(args.zip,'poetry')
    cfg = read(args.run/'config.json')
    require(cfg['task']=='poetry' and cfg['mode'] in ('smoke','full') and
            cfg['commit']=='3abee30dd6bcbc1b19b6fbb61b670e6b083cfe7a', 'T5 version')
    smoke = cfg['mode']=='smoke'
    rows = sample(val,8) if smoke else val
    saved = read(args.run/'validation_private.json')
    require([(r['x'],r['y']) for r in saved]==[(x,y) for x,y,_ in rows], 'order or input mismatch')
    pred = [r['pred'] for r in saved]
    ph = phonetics(args.phones)
    metrics = summary(args.zip,'poetry',rows,pred,ph)
    old = read(args.run/'validation.json')
    require(metrics['n']==old['n'] and metrics['empty']==old['empty'],'T5 count mismatch')
    if not metrics['empty']:
        require(metrics['bleu4']==old['bleu'] and metrics['same_length']==old['same_length'],
                'T5 metrics mismatch')
    result = dict(model=cfg['model'],revision=cfg['revision'],commit=cfg['commit'],mode=cfg['mode'],
                  split='validation',data=ZIP_SHA,epoch=old['best_epoch'],metrics=metrics)
    if args.baseline:
        require(not smoke,'no selection on smoke')
        result['screen'] = compare('poetry',rows,pred,read(args.baseline),ph)
    if args.out.exists():
        require(read(args.out)==result,'output exists and differs')
    else:
        dump(args.out,result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ('zip','phones','run','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--baseline',type=Path)
    t5(p.parse_args())
