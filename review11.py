"""Stage 11A. Screen archived summaries, optionally rescore saved validation predictions.
No model fitting beyond train-only text statistics. No change to the stage 10 pool.
"""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

from replay10 import (ROOT, RES, Bigram, Probe, chars, dump, evaluate, history,
                      lines, phonetics, read, require, sha, width)


def archive():
    probe = read(RES / '10-eval/probe.json')
    for path, digest in probe['signatures'].items():
        require(sha(ROOT / path) == digest, 'Check LF and version: ' + path)
    path = RES / '08-cpu/metrics.json'
    require(sha(path) == 'f95e68900c46eb389673e218cfbb953fa5b72cbabf95ecad057d52dd0caf9273',
            'Check phase 08 metrics and LF')
    a, b = read(path), read(RES / '09-cpu/metrics.json')
    pack = b['config']['signature']['zip_sha']
    require(pack == a['config']['signature']['zip_sha'] == b['poetry_config']['data'], 'package')
    require(history() == probe['history'], 'baseline selection')
    require(a['couplet'] == b['baseline_30k'] and
            a['exploratory_full_prior'] == b['baseline_30k_fullprior'], '08/09 mismatch')
    old = {t:dict(a[t]) for t in ('couplet', 'poetry')}
    old['couplet']['CNN_fullprior'] = a['exploratory_full_prior']
    return pack, old, {'couplet':b['couplet'], 'poetry':b['poetry']['results']}


def failures(task, row, base):
    reasons = []
    if row['empty']:
        reasons.append('empty')
    if row['bleu2'] < 0.95 * base['bleu2']:
        reasons.append('bleu2')
    if row['same_length'] < base['same_length']:
        reasons.append('same_length')
    if task == 'couplet' and row['redup_f1'] < base['redup_f1']:
        reasons.append('redup_f1')
    if task == 'poetry' and 'length_mae' in row and row['length_mae'] > base['length_mae']:
        reasons.append('length_mae')
    return reasons


def screen(task, rows, baseline):
    base = rows[baseline]
    result = {}
    for k, m in rows.items():
        require(m['n'] == (37742 if task == 'couplet' else 837), k)
        bad = failures(task, m, base)
        status = 'baseline' if k == baseline else ('excluded' if bad else 'needs_review')
        result[k] = dict(status=status, failed=bad, bleu2=m['bleu2'],
                         same_length=m['same_length'], redup_f1=m.get('redup_f1'),
                         length_mae=m.get('length_mae'))
    return result


def diagnostics(task, records, predictions, model, lm):
    totals, counts = {}, {}
    for (raw, _), y in zip(records, predictions, strict=True):
        x = chars(raw)
        scores = model.scores(x, y, width(raw) if task == 'poetry' else 0)
        if task == 'poetry' and len(x) != len(y):
            scores['rhyme'] = None
        scores['lm'] = lm.score(y)
        for name, value in scores.items():
            counts.setdefault(name, 0)
            if value is not None:
                totals[name] = totals.get(name, 0.0) + value
                counts[name] += 1
    return {k:dict(valid=n, mean=totals[k]/n if n else None) for k,n in counts.items()}


def rescore(task, z, phones, runs, rows, baseline):
    records = list(lines(z, task, 'val'))
    files, missing = {}, []
    for k in rows:
        stage, name = k.split('/', 1)
        if stage == '08':
            file = 'extra' if k == '08/CNN_fullprior' else task + '_' + name
            path = runs / 'align08' / (file + '_private.json')
        else:
            path = runs / ('scale09' if task == 'couplet' else 'poetry09') / (name + '_private.json')
        if stage == '08' and not path.is_file():
            missing.append(k)
            continue
        require(path.is_file(), 'Missing phase 09 prediction ' + k)
        files[k] = path
    pred, metrics = {}, {}
    for k, path in files.items():
        pred[k] = read(path)
        require(isinstance(pred[k], list) and all(isinstance(s, str) for s in pred[k]), k)
        m = metrics[k] = evaluate(task, records, pred[k], phones)
        ref = rows[k]
        for f in ('n', 'bleu2', 'same_length', 'redup_f1', 'length_mae'):
            if f in ref:
                require(abs(m[f]-ref[f]) < 1e-8, k+' '+f)
        if task == 'poetry':
            require(m['bleu4'] == ref['bleu'] and m['covered4'] == ref['covered'], k)
        m['changed'] = sum(x != y for x,y in zip(pred[k], pred[baseline], strict=True))
    if task == 'poetry' and '08/GRU7' in pred:
        require(pred['08/GRU7'] == pred['09/copy'], 'GRU replay differs from copy')
    def train():
        for x,y in lines(z, task, 'train'):
            yield chars(x), chars(y)
    model = Probe(train(), phones)
    require(model.lex.n == (719195 if task == 'couplet' else 6806), 'train size')
    lm = Bigram(train())
    for k, m in metrics.items():
        m['diagnostics'] = diagnostics(task, records, pred[k], model, lm)
    return dict(missing08=missing, validation=metrics)


def run(args):
    digest, old, new = archive()
    out = dict(scope='retrospective_summary', split='validation')
    baselines = {'couplet':'09/CNN_prior', 'poetry':'09/predict'}
    rows = {}
    for t,b in baselines.items():
        rows[t] = {'09/'+k:v for k,v in new[t].items()}
        rows[t].update({'08/'+k:v for k,v in old[t].items()})
        out[t] = screen(t, rows[t], b)
    if args.work:
        work = args.work.resolve()
        path = args.pack or work.parent / 'MLqimo_AutoDL/poetry_full.zip'
        require(sha(path) == digest, 'wrong course zip')
        phones = phonetics(args.phones or work / 'models/metrics10/pinyin.txt')
        with ZipFile(path) as z:
            out['rescored'] = {t:rescore(t,z,phones,work/'runs',rows[t],b)
                               for t,b in baselines.items()}
        out['scope'] = 'validation_diagnostics_only'
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, help='Opt into local validation rescoring')
    parser.add_argument('--zip', dest='pack', type=Path)
    parser.add_argument('--phones', type=Path)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    if not args.work and (args.pack or args.phones):
        parser.error('--zip and --phones require --work')
    if args.out and args.out.exists():
        parser.error('Choose a new file')
    data = run(args)
    if args.out:
        dump(args.out, data)
    else:
        print(json.dumps(data, indent=2))
