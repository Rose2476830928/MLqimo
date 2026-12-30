"""Render phase 09 as a short Word section and Markdown from the same records."""
from pathlib import Path
import json
from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt,Cm,RGBColor
def read(f):return json.loads(Path(f).read_text(encoding='utf8'))
d=read('runs/scale09/metrics.json')
c=d['couplet']
old=d['baseline_30k']
p=d['poetry']
h=d['history']
best=min(h,key=lambda r:r['val'])
doc=Document()
s=doc.sections[0]
s.page_height=Cm(29.7);s.page_width=Cm(21)
s.left_margin=s.right_margin=Cm(2.4);s.top_margin=s.bottom_margin=Cm(2.25)
s.header_distance=s.footer_distance=Cm(1.1)
doc.core_properties.title='对联训练规模与诗词分句信息的影响'
doc.core_properties.author=''
def style(r,n=14,z='宋体'):
    r.font.name='Times New Roman';r.font.size=Pt(n)
    r.font.bold=False;r.font.color.rgb=RGBColor.from_string('000000')
    r._element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'),z)
def fmt(a,line,pre=0,post=0,al=0):
    a.alignment=al
    f=a.paragraph_format
    f.space_before=Pt(pre);f.space_after=Pt(post);f.line_spacing=Pt(line)
    return a
style(doc.styles['Normal'])
style(fmt(s.header.paragraphs[0],15,al=2).add_run('Python 机器学习    /    生成模型验证实验    09'),10)
a=fmt(s.footer.paragraphs[0],15,al=1)
f=OxmlElement('w:fldSimple');f.set(qn('w:instr'),'PAGE');a._p.append(f)
md=['# 对联训练规模与诗词分句信息的影响']
def head(txt,page=False):
    a=fmt(doc.add_paragraph(style='Heading 1' if page else 'Heading 2'),29 if page else 24,0 if page else 5,8 if page else 3)
    if page and len(md)>1:a.paragraph_format.page_break_before=True
    style(a.add_run(txt),18 if page else 15,'黑体')
    md.append(('## ' if page else '### ')+txt)
def body(txt):
    a=fmt(doc.add_paragraph(),21,3,4,3)
    a.paragraph_format.first_line_indent=Pt(28)
    style(a.add_run(txt))
    md.append(txt)
def note(txt):
    style(fmt(doc.add_paragraph(),17,5,5).add_run(txt),12)
    md.append('> '+txt)
def tab(cap,rows,widths):
    style(fmt(doc.add_paragraph(),20,6,6,1).add_run(cap))
    tb=doc.add_table(rows=0,cols=len(widths));tb.alignment=1;tb.autofit=False
    for col,w in zip(tb.columns,widths):col.width=Cm(w)
    for j,row in enumerate(rows):
        tr=tb.add_row()
        for a,w,txt in zip(tr.cells,widths,row):
            a.width=Cm(w);a.vertical_alignment=1
            style(fmt(a.paragraphs[0],19,3,3,1).add_run(str(txt)))
            b=OxmlElement('w:tcBorders')
            for pos,sz in [('top',10 if j==0 else 0),('bottom',6 if j==0 else 10 if j==len(rows)-1 else 0)]:
                if not sz:continue
                e=OxmlElement('w:'+pos)
                for k,v in [('val','single'),('sz',str(sz)),('color','111111')]:e.set(qn('w:'+k),v)
                b.append(e)
            a._tc.get_or_add_tcPr().append(b)
    md.extend(['**'+cap+'**','\n'.join('| '+' | '.join(map(str,r))+' |' for r in [rows[0],['---']*len(widths)]+rows[1:])])
def val(q):return '%.5f'%q
def pct(q):return '%.2f%%'%(q*100)
def pred(k):return read('runs/scale09/'+k+'_private.json')
head('一、扩大对联训练规模的实验设计',True)
body('本轮考察两个问题。第一，在相同的卷积网络和训练规则下，增加对联样本能否提高下联的字词匹配与叠字位置准确性？第二，保持诗词模型权重不变，仅利用前半篇的分句信息，能否改善后半篇的字数预测和内容衔接？全部比较使用验证集，测试集保留原有记录。')
head('样本与控制条件')
body('对联训练沿用前一轮的 30,000 对样本，固定随机种子 42，从剩余训练池无放回补抽 90,000 对。去掉标点和空白后有 1 对上下联长度不一致，实际保留 119,999 对。两组均在相同的 37,742 对验证样本上评价。')
body('每个输入字经 64 维嵌入和两层宽度为 3 的卷积编码，结合该字自身的向量，逐位置预测下联。两组均使用 Adam，学习率 0.003，批量 128，随机失活率 0.2，梯度范数上限为 1。验证交叉熵连续两轮未下降则停止，最多训练五轮。')
head('优化过程')
a=fmt(doc.add_paragraph(),19,4,2,1)
a.paragraph_format.line_spacing=1.0
a.add_run().add_picture('reports/09-loss.png',width=Cm(15.4))
style(fmt(doc.add_paragraph(),19,3,4,1).add_run('图 1　两种训练规模下的字符交叉熵'),13)
md.append('![两种训练规模下的字符交叉熵](09-loss.png)')
body(f"扩样组第 1 轮验证损失为 {h[0]['val']:.4f}，第 {best['epoch']} 轮最低，为 {best['val']:.4f}。训练批次累计用时 {sum(t['seconds'] for t in h):.1f} 秒，不含验证与生成。扩样后每轮更新从 235 次增至 938 次。词表也随样本重建，因此无法单独估计样本数的影响。")
head('二、对联生成的模型比较',True)
body('统计基线 B0 直接选取上联每个字在对应位置最常搭配的下联字。融合模型则在卷积网络的输出得分上，对频次最高的 32 个候选字分别增加 0.6 × ln(1 + 同位配对次数)。同规模表只统计本组训练样本，全量表使用训练池中的 719,195 对。')
tab('表 1　不同训练规模与字频表下的对联验证结果',
[['方法','3 万分数','约 12 万分数','3 万 F1','约 12 万 F1']]+
[[label,val(a['bleu']),val(b['bleu']),f"{a['redup_f1']:.4f}",f"{b['redup_f1']:.4f}"] for label,a,b in [
('B0',old['B0'],c['B0']),('CNN',old['CNN'],c['CNN']),('CNN＋同规模表',old['CNN_prior'],c['CNN_prior']),('CNN＋全量表',d['baseline_30k_fullprior'],c['CNN_fullprior'])]],[4.4,2.8,3.4,2.4,3.1])
note('分数为无平滑字符级 BLEU-2。F1 衡量模型能否在参考下联的相同位置写出叠字。全量表只扩大搭配统计范围。3 万组的全量融合成绩来自前一轮补充实验。')
a,b=c['CNN_prior'],c['CNN_fullprior']
body(f"按预定的同规模融合方案，扩样后 BLEU-2 提高 {a['bleu']-old['CNN_prior']['bleu']:.5f} 分，叠字 F1 却从 0.4378 降至 0.4105。在扩样组内，与纯 CNN 相比，同规模融合将叠字 F1 从 0.3237 提至 0.4105，BLEU-2 略降 0.00630 分。换用全量表后，BLEU-2 达到本组最高值 {val(b['bleu'])}，叠字 F1 降至 0.3914。")
head('从具体下联看模型的取舍')
import zipfile
with zipfile.ZipFile('../MLqimo_AutoDL/poetry_full.zip') as z:
    examples=[json.loads(x) for x in z.open('couplet/val.jsonl')]
tab('表 2　对联验证样例（同规模融合）',[['上联','参考下联','3 万组','约 12 万组']]+[[examples[i]['x'],examples[i]['y'],read('runs/align08/couplet_CNN_prior_private.json')[i],pred('CNN_prior')[i]] for i in (0,2,4)],[4,4,4,4])
body('首例两组模型都在第 4、5 字保留了叠字，但扩样后的句尾与前面的花景衔接生硬。第三例扩样后换了一个字，反而使意象更难理解。平均分上升仍可能伴随个别作品退步。')
head('三、诗词续写的分句与长度消融',True)
body('前半篇和后半篇的字数并不总是相等。为分离长度控制和字词选择的影响，固定第 7 轮注意力 GRU，利用 6,806 首训练作品拟合两种规则，在同一批 837 首验证作品上进行四组对照。')
head('两项改动怎样起作用')
body('第一项改动按标点划分分句，记录各句字数。若前半篇的句长序列在训练集中出现至少三次，选择与其配对最频繁的后半篇句长序列，否则沿用前半篇结构。验证集中 653 首可匹配训练规律，103 首的生成总字数发生变化。')
body('第二项改动分别统计句首用字和句内相邻字搭配。句首按首字频次打分，句中根据上一个生成字查询候选，给前 32 个候选字加上 0.5 × ln(1 + 频次)。不同设置均禁止重复字对，生成时不读取参考长度。')
r=p['results']
tab('表 3　验证集上的诗词结构与内容匹配',
[['设置','等长率','字数误差','BLEU-2','BLEU-4']]+[[label,pct(r[k]['same_length']),f"{r[k]['length_mae']:.3f}",val(r[k]['bleu2']),val(r[k]['bleu'])] for label,k in [('沿用前半篇','copy'),('仅预测长度','predict'),('仅加句内字频','phrase'),('两项同时使用','both')]],[4.35,2.7,3.05,3.0,3.0])
note('等长率相对参考后半篇计算。字数误差为生成与参考字数之差的绝对值均值，以字为单位。评分时去掉标点和空白。')
head('字数更接近，语意仍有偏差')
example=read('runs/poetry09/both_private.json')[68]
body(f'预测长度使 94 首作品由字数不符变为相符，同时有 1 首由相符变为不符。字数正确的作品从 566 首增至 659 首，增加 11.11 个百分点。以第 69 条为例，前半篇 17 字，参考后半篇 16 字。两项同时使用时生成“{example}”，字数正确，却未能延续泛舟的情境。')
body('加入句内字频后，两组都只在第 196 条命中同一处四字片段。两组 BLEU-4 的微小差异与低阶匹配率及生成长度有关。四字命中没有扩展到更多作品，因此本轮可以确认长度控制有所改善，仍需单独检验意象承接和语句通顺度。')
file=Path('reports/阶段09_对联扩样与诗词分句实验.docx')
doc.save(file)
Path('reports/09-results.md').write_text('\n\n'.join(md)+'\n',encoding='utf8')
print(file)
