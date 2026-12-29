"""Summarize each new run. Only export the reviewed write-up with its original evidence."""
from pathlib import Path
import argparse, hashlib, json, os, zipfile
from xml.etree import ElementTree as ET

ap=argparse.ArgumentParser()
ap.add_argument('--home',type=Path,required=True)
ap.add_argument('--data',type=Path,required=True)
ap.add_argument('--series',default='local01')
a=ap.parse_args()
home=a.home
out=home/'reports'
out.mkdir(exist_ok=True)
root=home/'runs'/a.series
def read(p): return json.loads(p.read_text(encoding='utf8'))
s=read(root/'summary.json')
lock=read(root/'lock.json')
assert lock=={k:v for k,v in s.items() if k!='test'}
assert hashlib.sha256(a.data.read_bytes()).hexdigest()==s['signature']['zip_sha']
t=s['tasks']
tests=s['test']
models={k:v for r in t.values() for k,v in r['models'].items()}
def pct(x):return f'{x:.2%}'
def val(x):return f'{x:.5f}'
lines=['# '+a.series+' 实验结果','',f"运行环境为 {s['signature']['device']}，PyTorch {s['signature']['torch']}，训练提交 {s['commit']}。",'',
       '|任务|模型|分区|样本|BLEU-1|BLEU-2|主指标|等长率|空输出|重复率|','|---|---|---|---:|---:|---:|---:|---:|---:|---:|']
def record(k,name,split,q):
    lines.append(f"|{k}|{name}|{split}|{q['n']}|{val(q['bleu1'])}|{val(q['bleu2'])}|{val(q['bleu'])}|{pct(q['same_length'])}|{q['empty']}|{pct(q['repeated'])}|")
for k,r in t.items():
    record(k,'B0','val',r['B0'])
    for name,v in r['models'].items():
        for mode in ('free','length','block'): record(k,name+' '+mode,'val',v[mode])
    for mode in ('B0','free','block'):record(k,mode if mode=='B0' else r['selected']+' '+mode,'test',tests[k][mode])
lines+=['','诗词主指标为 BLEU-4，对联为 BLEU-2。分数采用 0–100 标度，未平滑。等长率相对参考答案，重复率按输出内部重复字对的总占比计算。','',
        '|模型|参数量|轮次|训练交叉熵|验证交叉熵|训练秒数|','|---|---:|---:|---:|---:|---:|']
for k,m in models.items():
    for h in m['history']:
        lines.append(f"|{k}|{m['params']}|{h['epoch']}|{val(h['train'])}|{val(h['val'])}|{h['seconds']:.2f}|")
md=out/f'{a.series}_实验结果汇总.md'
for k,display in [('poetry','诗词 BLEU-4'),('couplet','对联 BLEU-2')]:
    b=tests[k]['B0']['bleu']
    g=tests[k]['block']['bleu']
    lines+=['',f'{display} 的 B0 为 {b:.5f}，等长防重 GRU 为 {g:.5f}，差值（GRU 减 B0）为 {g-b:+.5f}。']
probe=home/'runs'/('t5probe01' if a.series=='local01' else 't5_'+a.series)/'summary.json'
if probe.is_file():
    q=read(probe)
    lines+=['',f"孟子 T5 小样验证损失从 {q['before']:.5f} 变为 {q['after']:.5f}，空输出 {q['validation']['empty']}/{q['validation']['n']}。训练量和分词不同，不纳入排名。"]
md.write_text('\n'.join(lines)+'\n',encoding='utf8')
print(md)
repo=Path(__file__).resolve().parent
archive=read(repo/'results/06-local/metrics.json')
if not (a.series=='local01' and all(archive[k]==v for k,v in s.items())
        and probe.is_file() and read(probe)==archive['t5_probe']):
    print("This is a different run or lacks the T5 probe. Use the new metrics above, not the archived conclusions.")
    raise SystemExit()
source=repo/'drafts'/'course-report-local01.docx'
with zipfile.ZipFile(source) as doc:
    assert doc.testzip() is None
    for name in doc.namelist():
        if name.endswith(('.xml','.rels')):
            ET.fromstring(doc.read(name))
    ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
    body=ET.fromstring(doc.read('word/document.xml'))
    assert len(body.findall('.//w:tbl',ns))==7
    assert len(body.findall('.//w:footnoteReference',ns))==6
    full_text=''.join(body.itertext())
    for k in ('poetry','couplet'):
        for mode in ('B0','block'):
            assert val(tests[k][mode]['bleu']) in full_text
for suffix in ('.docx','.md'):
    dest=out/('诗词续写与对联生成_课程实验报告'+suffix)
    data=source.with_suffix(suffix).read_bytes()
    if dest.exists():
        print('Already exported' if dest.read_bytes()==data else 'Local edits preserved, not overwritten',dest)
    else:
        with dest.open('xb') as f:
            f.write(data)
        print('Exported',dest)
