"""Stage 10A/B. Python 3.11+, no external packages. See docs/10-plan.md."""
from collections import Counter,defaultdict
from pathlib import Path
import re,json,hashlib,random,math,unicodedata as ud
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'inputs'
RES=ROOT/'results'
def read(p):return json.loads(p.read_text(encoding='utf8'))
def require(ok,msg):
    if not ok:raise ValueError(msg)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def check(p):
    sums={Path(key).name:h for h,key in (s.split() for s in (ROOT/'docs/10-inputs.sha256').read_text().splitlines())}
    require(sha(p)==sums[p.name],str(p))
def history():
    d=read(RES/'09-cpu/metrics.json')
    c,p=d['couplet'],d['poetry']['results']
    require(d['split']=='validation' and all(v['n']==37742 for v in c.values()) and all(v['n']==837 for v in p.values()),'size')
    ok={k:v for k,v in c.items() if v['same_length']==1 and not v['empty']}
    best=max(v['bleu2'] for v in ok.values())
    out={}
    for pct in (95,98,99,100):
        pool=[k for k,v in ok.items() if v['bleu2']>=best*pct/100]
        out[str(pct)]=dict(pool=pool,pick=max(pool,key=lambda k:(c[k]['redup_f1'],c[k]['bleu2'])))
    def key(k):
        v=p[k]
        return v['same_length'],-v['length_mae'],v['bleu'] if v['covered']>=10 else 0,-dict(copy=0,predict=1,phrase=1,both=2)[k]
    return dict(couplet=out,poetry=max((k for k in p if not p[k]['empty']),key=key),
                coverage={k:v['covered']/v['n'] for k,v in c.items()})
# One character = one cue, not a POS tagger. Both scripts covered for frequent forms.
SCENES='日月星辰霞光晖暉阳陽曙 云雲风風雨雪雷霜露雾霧烟煙虹冰 山岳峰岭嶺岩石崖谷丘林泉 江河湖海溪潭波水潮浪洲池岸瀑 柳松竹梅花草树樹荷莲蓮桃杏菊兰蘭柏叶葉柳枝芳枝梧桐 燕雁鹤鶴鸟鳥莺鶯鸥鷗雀鸿鴻鴉鸦凤鳳 马馬牛羊鹿鱼魚蝶蝉蟬猿虫蟲龙龍 舟船帆车車桨槳桥橋路道 城楼樓台臺殿亭宫宮塔门門阁閣窗庭村家寺 琴笛箫簫钟鐘鼓歌曲 酒杯茶壶壺灯燈烛燭剑劍书書 春夏秋冬朝暮夜晨夕晚岁歲年时時'.split()
EXTRA='一二三四五六七八九十百千万萬两兩双雙千半 上下内內外左右东西東西南北中前后後远遠近 高低深浅淺长長短大小寒暖冷热熱清明暗新旧舊白青红紅黄黃绿綠碧黑 来來去归歸行走飞飛落起生开開入出到过過度流随隨回看望见見听聽闻聞思忆憶笑语語鸣鳴摇搖照映吹寄送动動摇 人君客友子翁僧王帝女郎谁誰我尔爾 不無无有未何为為如似于於对對与與同共还還更又亦'.split()
CATEGORY={ch:i for i,g in enumerate(SCENES+EXTRA) for ch in g}
def images(s):return {CATEGORY[c] for c in s if c in CATEGORY and CATEGORY[c]<len(SCENES)}
def chars(s):return ''.join(c for c in s if not c.isspace() and not ud.category(c).startswith('P'))
def rep(s):return {i for i in range(1,len(s)) if s[i]==s[i-1]}
def parse(py):
    token=ud.normalize('NFD',py.lower())
    tone='P' if any(x in token for x in '\u0304\u0301') else 'Z' if any(x in token for x in '\u030c\u0300') else None
    v=ud.normalize('NFC',''.join(c for c in token if c not in '\u0304\u0301\u030c\u0300'))
    # Approximate modern rhyme families. No historical rhyme inference.
    if v in ('zi','ci','si','zhi','chi','shi','ri'):return tone,'apical'
    if re.match('^[jqxy]u',v):v=v[0]+'ü'+v[2:]
    v=re.sub('^(zh|ch|sh|[bpmfdtnlgkhjqxrzcsyw])','',v)
    groups=['a ia ua','o e uo','ie üe ê','ai uai','ei ui uei','ao iao','ou iu iou','an ian uan üan','en in un ün uen','ang iang uang','eng ing ong iong ueng','i ü','u','er']
    return tone,next((i for i,g in enumerate(groups) if v in g.split()),None)
def phonetics(p):
    check(p);out={}
    for line in p.read_text(encoding='utf8').splitlines():
        if not line.startswith('U+'):continue
        code,syllables=line.split('#')[0].strip().split(':')
        variants=list(map(parse,syllables.strip().split(',')))
        out[chr(int(code[2:],16))]=tuple(a[0] if len(set(a))==1 else None for a in zip(*variants))
    return out
class Assoc:
    def __init__(self):
        self.n=0;self.x=Counter();self.y=Counter();self.xy=Counter()
    def fit(self,a,b):
        self.n+=1;self.x.update(a);self.y.update(b)
        self.xy.update((i,j) for i in a for j in b)
    def score(self,a,b):
        if not a or not b:return None
        return math.fsum(math.log((self.xy[i,j]+5)/(self.x[i]*self.y[j]/self.n+5)) for i in a for j in b)/(len(a)*len(b))
class Probe:
    def __init__(self,training,phones):
        self.lex=Assoc();self.img=Assoc();self.ph=phones
        for x,y in training:
            self.lex.fit(set(x),set(y));self.img.fit(images(x),images(y))
        require(self.lex.n>0,'empty fit')
    def scores(self,x,y,w=0):
        s={'image':self.img.score(images(x),images(y)),'context':self.lex.score(set(x),set(y))}
        if w:
            a=self.ph.get(x[-1],(None,None))[1]
            b=self.ph.get(y[2*w-1],(None,None))[1] if w>0 and len(y)>=2*w else None
            s['rhyme']=None if a is None or b is None else int(a==b)
        else:
            a=self.ph.get(x[-1],(None,None))[0];b=self.ph.get(y[-1],(None,None))[0]
            s['tone']=None if a is None or b is None else int(a!=b)
            s['parallel']=sum(i in CATEGORY and CATEGORY[i]==CATEGORY.get(j) for i,j in zip(x,y))/len(x)
        return s
def works():
    seen=set()
    for i in range(6):
        p=DATA/f'poet.tang.{1000*i}.json';check(p)
        for r in read(p):
            lines=[a for a in re.split('[，。！？；、,.!?;]', ''.join(r['paragraphs'])) if a]
            if len(lines) not in (4,8) or len(lines[0]) not in (5,7):continue
            if not all(len(l)==len(lines[0]) and re.fullmatch('[\u3400-\u9fff]+',l) for l in lines):continue
            if tuple(lines) in seen:continue
            seen.add(tuple(lines));yield i<4,lines
def match(task):
    groups=defaultdict(list);tr=[];X=set();Y=set()
    for fit,ls in works():
        if task=='couplet':
            if len(ls)!=8:continue
            x,y=ls[2:4]
        else:
            x,y=''.join(ls[:len(ls)//2]),''.join(ls[len(ls)//2:])
        if fit:tr.append((x,y))
        elif x in X or y in Y:continue
        else:groups[len(ls),len(ls[0])].append((x,y))
        X.add(x);Y.add(y)
    rng=random.Random(42);pairs=[]
    for (_,w),g in sorted(groups.items()):
        rng.shuffle(g)
        pairs.extend((a,b,w if task=='poetry' else 0) for a,b in zip(g[::2],g[1::2]))
    return tr,pairs
def summary(vals):
    n=len(vals);rng=random.Random(42)
    require(n>0,'no pairs')
    def win(a,b):return .5 if None in (a,b) or a==b else int(a>b)
    pair=[sum(win(*p) for p in v)/2 for v in vals]
    valid=[p for v in vals for p in v if None not in p]
    cov=len(valid)/(2*n)
    draws=sorted(sum(rng.choices(pair,k=n))/n for i in range(2000))
    return dict(n_pairs=n,rate=sum(pair)/n,ci95=[draws[49],draws[1949]],coverage=cov,
                ties=sum(x==y for x,y in valid),wins=sum(x>y for x,y in valid),losses=sum(x<y for x,y in valid),
                eligible=n>=50 and cov>=.5 and draws[49]>.5)
def run(task,ph):
    tr,pairs=match(task);model=Probe(tr,ph)
    grouped=defaultdict(list);rng=random.Random(42)
    for a,b,w in pairs:
        two=defaultdict(list)
        for (x,y),(_,z) in ((a,b),(b,a)):
            alt=''.join(''.join(rng.sample(y[i:i+(w or len(y))],w or len(y))) for i in range(0,len(y),w or len(y)))
            orig=model.scores(x,y,w)
            for label,t in [('swap',z),('shuffle',alt)]:
                other=model.scores(x,t,w)
                for k in orig:two[label,k].append((orig[k],other[k]))
        for k,v in two.items():grouped[k].append(v)
    out={'fit':len(tr)}
    for (lab,k),v in grouped.items():
        out.setdefault(lab,{})[k]=summary(v)
        if lab=='shuffle':out[lab][k].pop('eligible')
    return out
if __name__=='__main__':
    ph=phonetics(DATA/'pinyin.txt')
    res={'history':history(),**{t:run(t,ph) for t in ['couplet','poetry']}}
    res['signatures']={f:sha(ROOT/f) for f in ['probe10.py','docs/10-plan.md','docs/10-inputs.sha256','results/09-cpu/metrics.json']}
    print(json.dumps(res,indent=2))
