from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
font=FontProperties(fname=r'C:\Windows\Fonts\simsun.ttc',size=12)
fig,ax=plt.subplots(figsize=(7.4,3.0),dpi=215)
pairs=[]
for d,col,mark in [('align08','#7b5540','s'),('scale09','#075967','o')]:
    rows=json.loads((Path('runs')/d/'history.json').read_text())
    tag='3 万' if d=='align08' else '约 12 万'
    for val,kind,ls in [('train','训练','--'),('val','验证','-')]:
        ax.plot([h['epoch'] for h in rows],[h[val] for h in rows],ls,lw=1.8,color=col,label=tag+' · '+kind,marker=mark,ms=5,mfc=col if val=='val' else 'white')
ax.spines[['right','top','left']].set_visible(False)
ax.set_xticks(range(1,6),['第 %s 轮'%i for i in range(1,6)],fontproperties=font)
ax.tick_params(axis='both',length=0,pad=6)
ax.grid(axis='y',alpha=.28)
ax.set_axisbelow(True)
ax.legend(loc='upper center',bbox_to_anchor=(.5,1.24),frameon=False,ncol=4,prop=font,columnspacing=.9,handlelength=1.5)
fig.subplots_adjust(top=.79,left=.075,bottom=.15,right=.98)
fig.savefig('reports/09-loss.png')
