"""Private CPU-only validation reranking. Run from MLqimo_local. No torch required."""
from order10 import rank,Bigram
from probe10 import *
import argparse,csv,zipfile

def lines(z,task,split):
    require(split in ('train','val'),'validation only')
    with z.open(task+'/'+split+'.jsonl') as stream:
        for line in stream:
            r=json.loads(line)
            yield r['x'],r['y']

def width(x):
    parts=[chars(p) for p in re.split('[，。！？；,.!?;]+',x) if chars(p)]
    if len(parts) in (2,4) and len(parts[0]) in (5,7) and all(len(l)==len(parts[0]) for l in parts):
        return len(parts[0])
    return -1

def evaluate(task,records,pred,ph):
    n=len(records);require(n==len(pred)>0,'prediction count')
    counts=Counter();hits=[0]*4;tot=[0]*4
    for (raw,ref),p in zip(records,pred):
        x,y=chars(raw),chars(ref)
        require(p and p==chars(p) and y and x,'expected normalized nonempty strings')
        counts.update(dict(same=int(len(p)==len(y)),error=abs(len(p)-len(y)),pred=len(p),ref=len(y)))
        for m in range(1,5):
            def grams(s):return Counter(s[i:i+m] for i in range(len(s)-m+1))
            hit=sum((grams(p)&grams(y)).values())
            hits[m-1]+=hit;tot[m-1]+=max(0,len(p)-m+1)
            if m==4:counts['covered4']+=int(hit>0)
        a,b=images(p),images(y)
        counts['imgref']+=bool(b);counts['imghits']+=len(a&b);counts['imgden']+=len(a)+len(b)
        if task=='couplet':
            require(len(x)==len(p),'unaligned output')
            counts['rhits']+=len(rep(p)&rep(y));counts['rden']+=len(rep(p))+len(rep(y))
            a=ph.get(x[-1],(None,None))[0];b=ph.get(p[-1],(None,None))[0]
            if a and b:
                counts['tone']+=a!=b;counts['strict']+=(a,b)==('Z','P');counts['ntone']+=1
        else:
            w=width(raw)
            if w<0 or len(p)!=len(x):continue
            a=ph.get(x[-1],(None,None))[1];b=ph.get(p[2*w-1],(None,None))[1]
            if a is not None and b is not None:
                counts['rhyme']+=a==b;counts['nrhyme']+=1
    bp=min(1,math.exp(1-counts['ref']/counts['pred']))
    def bleu(m):return round(100*bp*math.prod(h/max(1,d) for h,d in zip(hits[:m],tot[:m]))**(1/m),5)
    def ratio(a,b):return counts[a]/counts[b] if counts[b] else None
    result=dict(n=n,bleu2=bleu(2),bleu4=bleu(4),covered4=counts['covered4'],same_length=counts['same']/n,
                length_mae=counts['error']/n,image_ref_coverage=counts['imgref']/n,
                image_f1=2*counts['imghits']/max(1,counts['imgden']))
    if task=='couplet':
        result.update(redup_f1=2*counts['rhits']/max(1,counts['rden']),tone=ratio('tone','ntone'),
                      strict=ratio('strict','ntone'),tone_coverage=counts['ntone']/n)
    else:result.update(rhyme=ratio('rhyme','nrhyme'),rhyme_coverage=counts['nrhyme']/n)
    return result

def choose(x,options,model,lm,arms,task):
    # No y or reference features enter the ranker. Keep the baseline if tied.
    s=chars(x);w=width(x) if task=='poetry' else 0
    table=[]
    for t in options:
        r=model.scores(s,t,w)
        if task=='poetry' and len(s)!=len(t):r['rhyme']=None
        r['lm']=lm.score(t);table.append(r)
    out={}
    for k,features in arms.items():
        if len(features)==1 and table[0][features[0]] is None:out[k]=options[0];continue
        scores=rank(table,features)
        out[k]=options[scores.index(max(scores))]
    return out

def blind(dest,records,base,trial):
    rng=random.Random(42);keys={}
    with (dest/'blind.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['id','input','A','B']+[tag+'_'+dim for tag in 'AB' for dim in ['image','context','fluency','form']])
        for num,i in enumerate(rng.sample(range(len(base)),min(100,len(base))),1):
            flip=rng.choice([True,False]);keys[num]=dict(index=i,candidate='A' if flip else 'B')
            a,b=(trial[i],base[i]) if flip else (base[i],trial[i])
            w.writerow([num,records[i][0],a,b]+['']*8)
    dump(dest/'blind_key_private.json',keys)

def dump(path,obj):
    with path.open('x',encoding='utf8') as f:json.dump(obj,f,ensure_ascii=False,indent=2)

def task_run(task,z,ph,work,dest,ref,public):
    dest.mkdir(parents=True,exist_ok=False)
    rows=list(lines(z,task,'val'))
    folder=work/'runs'/('scale09' if task=='couplet' else 'poetry09')
    old=ref['couplet'] if task=='couplet' else ref['poetry']['results']
    key=history()['couplet']['95']['pick'] if task=='couplet' else history()['poetry']
    pools={};earlier={};digests={}
    for k in [key]+sorted(set(old)-{key}):
        path=folder/(k+'_private.json')
        digests[k]=sha(path)
        pools[k]=read(path);r=earlier[k]=evaluate(task,rows,pools[k],ph)
        for f in ['n','same_length','bleu2']+(['redup_f1'] if task=='couplet' else ['length_mae']):
            require(abs(r[f]-old[k][f])<1e-8,'mismatch '+k+' '+f)
        if task=='poetry':require(r['bleu4']==old[k]['bleu'] and r['covered4']==old[k]['covered'],k)
    def train():
        for x,y in lines(z,task,'train'):yield chars(x),chars(y)
    model=Probe(train(),ph)
    require(model.lex.n==(719195 if task=='couplet' else 6806),'training size')
    lm=Bigram(train())
    keys=[k for k,r in public[task]['swap'].items() if r['eligible']]
    arms={k:[k] for k in keys}
    arms.update(fusion=keys,explore_plus=keys+['lm'])
    results={k:[] for k in arms};varied=0
    for i,(x,_) in enumerate(rows):
        opts=list(dict.fromkeys(v[i] for v in pools.values()))
        varied+=len(opts)>1
        for k,p in choose(x,opts,model,lm,arms,task).items():results[k].append(p)
    base=earlier[key];metrics={};eligible=[]
    for k,p in results.items():
        m=metrics[k]=evaluate(task,rows,p,ph)
        m['changed']=sum(t!=y for t,y in zip(p,pools[key]))
        safe=m['same_length']>=base['same_length'] and m['bleu2']>=.95*base['bleu2']
        safe &= m['redup_f1']>=base['redup_f1'] if task=='couplet' else m['length_mae']<=base['length_mae']
        if safe and m['changed'] and k!='explore_plus' and m['image_f1']>base['image_f1']:eligible.append(k)
        dump(dest/(k+'_private.json'),p)
    pick=max(eligible,key=lambda k:metrics[k]['image_f1']) if eligible else None
    if pick:blind(dest,rows,pools[key],results[pick])
    dump(dest/'metrics.json',dict(task=task,split='validation',prediction_sha=digests,baseline=key,previous=earlier,
         varied=varied,arms=arms,validation=metrics,blind_candidate=pick,final_selection=None))

def main():
    a=argparse.ArgumentParser()
    a.add_argument('--work',type=Path,default=Path.cwd())
    a.add_argument('--zip',type=Path);a.add_argument('--phones',type=Path,default=DATA/'pinyin.txt')
    a.add_argument('--out',type=Path);a.add_argument('--check',action='store_true')
    args=a.parse_args();work=args.work.resolve()
    pack=args.zip or work.parent/'MLqimo_AutoDL/poetry_full.zip'
    out=args.out or work/'runs/metrics10'
    ref=read(RES/'09-cpu/metrics.json');pub=read(RES/'10-eval/probe.json')
    for f,h in pub['signatures'].items():require(sha(ROOT/f)==h,'Use LF checkout: '+f)
    paths=[pack,args.phones]+[work/'runs'/d/(k+'_private.json') for d,keys in [('scale09',ref['couplet']),('poetry09',ref['poetry']['results'])] for k in keys]
    missing=[str(p) for p in paths if not p.is_file()]
    require(not missing,'Missing inputs:\n'+'\n'.join(missing))
    require(sha(pack)==ref['config']['signature']['zip_sha'],'wrong data package')
    ph=phonetics(args.phones)
    with zipfile.ZipFile(pack) as z:
        for t in ('couplet','poetry'):
            rows=list(lines(z,t,'val'));n=37742 if t=='couplet' else 837
            require(len(rows)==n,t)
            for p in paths[2:]:
                if p.parent.name==('scale09' if t=='couplet' else 'poetry09'):require(len(read(p))==n,p.name)
        print('Preflight OK. Check mode only verifies dependencies, versions and row counts.',flush=True)
        if args.check:return
        out.mkdir(parents=True,exist_ok=False)
        for task in ['poetry','couplet']:
            task_run(task,z,ph,work,out/task,ref,pub)
            print(task,'verified',out/task/'metrics.json',flush=True)
if __name__=='__main__':main()
