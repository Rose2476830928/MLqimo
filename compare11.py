"""Compare only complete, matched CPU runs. No private generations exported."""
import argparse
from pathlib import Path
from evaluate11 import read, require, dump, ZIP_SHA, EXPECTED


def compare_runs(runs):
    items, rows, curves = {}, [], []
    base = None
    for i,run in enumerate(runs):
        cfg = dict(run['config'])
        name = 'T'+str(i)
        require(cfg.pop('arm')==name and cfg.pop('weights')==[.1*(i%2),.1*(i//2)], 'order/weights')
        require(run['split']=='validation' and cfg['data']==ZIP_SHA,'wrong split or package')
        if base is None:
            base = cfg
        require(cfg==base, 'unmatched configurations')
        m = run['metrics']
        require(m['n']==EXPECTED[cfg['task']][1] and not m['empty'],'incomplete generation')
        h = run['history']
        best = min(h,key=lambda r:r['val_loss'])
        require(best['epoch']==run['best_epoch'],'wrong checkpoint')
        rows.append(f"| {name} | {best['epoch']} | {best['val_loss']:.5f} | {m['bleu2']:.5f} | "
                    f"{m['image_f1']:.5f} | {m['same_length']:.2%} | {m['repeated']:.2%} | "
                    f"{', '.join(run['screen']['failed']) or '通过'} |")
        items[name] = {k:v for k,v in m.items() if isinstance(v,(float,int))}
        items[name].update({k:v['mean'] for k,v in m['diagnostics'].items() if v['mean'] is not None})
        curves.append([(r['epoch'],r['train_loss'],r['val_loss']) for r in h])
    require(len(items)==4,'need all four groups')
    effects = {}
    for k in sorted(set.intersection(*(set(d) for d in items.values()))):
        a,b,c,d = [m[k] for m in items.values()]
        effects[k] = dict(T1_T0=b-a,T2_T0=c-a,T3_T2=d-c,T3_T1=d-b,interaction=d-b-c+a)
    return rows, effects, curves


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path,help='parent of T0, T1, T2, T3')
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    runs=[read(args.root/f'T{i}/metrics.json') for i in range(4)]
    rows,effects,curves=compare_runs(runs)
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(9,6),sharex=True,sharey=True,layout='constrained')
    for i,(ax,curve) in enumerate(zip(axes.flat,curves)):
        x,tr,va=zip(*curve)
        ax.plot(x,tr,'o-',label='train')
        ax.plot(x,va,'s-',label='validation')
        ax.set(title=f'T{i}',xticks=x,xlabel='Epoch',ylabel='Generation CE')
        ax.legend()
    args.out.mkdir(parents=True,exist_ok=False)
    fig.savefig(args.out/'loss.png',dpi=160)
    dump(args.out/'effects.json',dict(config=runs[0]['config'],effects=effects))
    task=runs[0]['config']['task']
    report=[f'# {task} · 阶段十一验证结果','',
            '| 组别 | 轮次 | 验证交叉熵 | BLEU-2 | 意象微 F1 | 等长率 | 重复率 | 自动筛查 |',
            '|---|---:|---:|---:|---:|---:|---:|---|',*rows,'',
            '![生成交叉熵](loss.png)','',
            '单种子探索。自动筛查通过仅表示满足数值门槛。按各组原始汇总同时检查覆盖率，人工结论另报。']
    (args.out/'report.md').write_text('\n'.join(report)+'\n',encoding='utf8')
