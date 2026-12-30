"""Separate ordering experiment. The original probe is imported unchanged."""
from probe10 import *
from statistics import mean

class Bigram:
    def __init__(self,rows):
        self.a=Counter();self.ab=Counter();chars_seen=set()
        for _,y in rows:
            chars_seen.update(y)
            for a,b in zip(y,y[1:]):
                self.a[a]+=1;self.ab[a,b]+=1
        self.v=len(chars_seen)+1
    def score(self,y):
        return math.fsum(math.log((self.ab[a,b]+.1)/(self.a[a]+.1*self.v)) for a,b in zip(y,y[1:]))/max(1,len(y)-1)

def held(task):
    x0=set();y0=set()
    def extract(lines):
        if task=='couplet':return lines[2:4]
        return ''.join(lines[:len(lines)//2]),''.join(lines[len(lines)//2:])
    for _,lines in works():
        if task=='couplet' and len(lines)!=8:continue
        x,y=extract(lines)
        x0.add(x);y0.add(y)
    g=defaultdict(list)
    for row in (ROOT/'docs/10-extra.sha256').read_text().splitlines():
        digest,p=row.split();p=ROOT/p;require(sha(p)==digest,'external input changed')
        for r in read(p):
            ls=[a for a in re.split('[，。！？；、,.!?;]', ''.join(r['paragraphs'])) if a]
            if len(ls) not in (4,8) or len(ls[0]) not in (5,7) or (task=='couplet' and len(ls)!=8):continue
            if not all(len(l)==len(ls[0]) and re.fullmatch('[\u3400-\u9fff]+',l) for l in ls):continue
            x,y=extract(ls)
            if x in x0 or y in y0:continue
            x0.add(x);y0.add(y)
            g[len(ls),len(ls[0])].append((x,y))
    rng=random.Random(42);gen=random.Random(43)
    for (_,w),rows in sorted(g.items()):
        rng.shuffle(rows)
        for a,b in zip(rows[::2],rows[1::2]):
            pair=[]
            for (x,y),(_,z) in ((a,b),(b,a)):
                perm=''.join(''.join(gen.sample(y[i:i+w],w)) for i in range(0,len(y),w))
                if perm in (y,z):break
                pair.append((x,[y,z,perm],w if task=='poetry' else 0))
            if len(pair)==2:yield pair

def compare(a,b):
    if a is None or b is None:return 0
    return int(a>b)-int(a<b)
def rank(scores,keys):
    return [sum(compare(a[k],b[k]) for k in keys for b in scores) for a in scores]
def trial(task,ph):
    train,_=match(task)
    p=Probe(train,ph);lm=Bigram(train)
    use=[k for k,v in read(RES/'10-eval/probe.json')[task]['swap'].items() if v['eligible']]
    arms={'context':['context'],'lm':['lm'],'fusion':use,'plus':use+['lm']}
    rows=defaultdict(list)
    for pair in held(task):
        results=defaultdict(list)
        for x,candidates,w in pair:
            scores=[dict(p.scores(x,y,w),lm=lm.score(y)) for y in candidates]
            for name,attrs in arms.items():
                values=rank(scores,attrs)
                top=int(values[0]==max(values))/values.count(max(values))
                binary=[]
                for d in (1,2):
                    left,right=rank([scores[0],scores[d]],attrs)
                    binary.append((1+compare(left,right))/2)
                results[name].append((top,*binary))
        for name,values in results.items():rows[name].append(tuple(map(mean,zip(*values))))
    stats={n:dict(zip(('top','swap','shuffle'),map(mean,zip(*v)))) for n,v in rows.items()}
    rng=random.Random(42)
    delta=[a[0]-b[0] for a,b in zip(rows['plus'],rows['fusion'])]
    draws=sorted(sum(rng.choices(delta,k=len(delta)))/len(delta) for _ in range(2000))
    return dict(n_pairs=len(delta),arms=arms,stats=stats,delta=mean(delta),ci95=[draws[49],draws[1949]])
if __name__=='__main__':
    ph=phonetics(DATA/'pinyin.txt')
    print(json.dumps({t:trial(t,ph) for t in ('couplet','poetry')},indent=2))
