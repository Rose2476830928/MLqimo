"""Validate the frozen ablations. Directly compute priors without opening test files."""
from cnn08 import (data,root,old,get,freeze,load,torch,digest,encode,Tagger,create,
    new_model,load_ck,stats,chars,zipfile,Counter,defaultdict,math,json,groups,pad_sequence,Path,
    time,atomic_json)
from workflow import PAD,BOS,EOS,UNK

def all_pairs():
    with zipfile.ZipFile(data) as z,z.open('couplet/train.jsonl') as stream:
        for line in stream:
            item=json.loads(line)
            yield chars(item['x']),chars(item['y']),()

def fit_table(rows,v,va,expected):
    start=time.perf_counter()
    counts=defaultdict(Counter)
    fallback=Counter()
    for i,(x,y,_) in enumerate(rows,1):
        for a,b in zip(x,y):
            counts[a][b]+=1
            fallback[b]+=1
    assert i==expected
    mapping={x:c.most_common(1)[0][0] for x,c in counts.items()}
    default=fallback.most_common(1)[0][0]
    baseline=[''.join(mapping.get(c,default) for c in x) for x,_,_ in va]
    idx={c:j+4 for j,c in enumerate(v)}
    cols=torch.zeros((len(v)+4,32),dtype=torch.long)
    bias=torch.zeros_like(cols,dtype=torch.float)
    for a,count in counts.items():
        if a not in idx: continue
        for j,(b,n) in enumerate(count.most_common(32)):
            if b in idx:
                cols[idx[a],j]=idx[b]
                bias[idx[a],j]=.6*math.log1p(n)
    print('TABLE',i,len(counts),round(time.perf_counter()-start,2),flush=True)
    return (cols,bias),baseline

def add_prior(scores,source,prior):
    if prior is not None:
        idx,s=prior
        scores.scatter_add_(1,idx[source],s[source])
    return scores

@torch.inference_mode()
def infer(model,data,vocab,mode,dev,prior):
    model.eval()
    out=['']*len(data)
    for ind in groups(data,bs=128):
        x=pad_sequence([data[i][0] for i in ind],batch_first=True).to(dev)
        z,h,mask=model.encode(x)
        steps=(mask.sum(1)-1).tolist()
        tok=torch.full((len(ind),1),BOS,device=dev,dtype=torch.long)
        seq=[[] for i in ind]
        seen=[defaultdict(set) for i in ind]
        done=set()
        for t in range(256 if mode=='free' else max(steps)):
            logits,h=model.decode(tok,h,z,mask)
            scores=add_prior(logits[:,0].contiguous(),x[:,t],prior)
            scores[:,[PAD,BOS,UNK]]=-torch.inf
            if mode!='free':
                scores[:,EOS]=-torch.inf
            if mode=='block' and t:
                ii,jj=[],[]
                for i,s in enumerate(seq):
                    if i not in done:
                        avoid=seen[i][s[-1]]
                        if 0<len(avoid)<len(vocab):
                            ii.extend([i]*len(avoid))
                            jj.extend(avoid)
                if ii:
                    scores[ii,jj]=-torch.inf
            tok=scores.argmax(-1,keepdim=True)
            for i,a in enumerate(tok[:,0].tolist()):
                if i in done:
                    continue
                if a==EOS:
                    done.add(i)
                    continue
                if seq[i] and mode=='block':
                    seen[i][seq[i][-1]].add(a)
                seq[i].append(a)
                if mode!='free' and len(seq[i])>=steps[i]:
                    done.add(i)
            if len(done)==len(ind):
                break
        for i,s in zip(ind,seq):
            out[i]=''.join(vocab[k-4] for k in s)
    return out


@torch.inference_mode()
def cnn_decode(m,encoded,v,pr):
    m.eval()
    out=[['']*len(encoded) for _ in range(2)]
    for ids in groups(encoded,bs=128):
        x=pad_sequence([encoded[i][0][:-1] for i in ids],batch_first=True)
        src=x[x.ne(0)]
        scores=m(x)
        scores[:,:4]=-torch.inf
        for j,prior in enumerate((None,pr)):
            ans=add_prior(scores,src,prior).argmax(1).tolist()
            pos=0
            for i in ids:
                n=len(encoded[i][0])-1
                out[j][i]=''.join(v[c-4] for c in ans[pos:pos+n])
                pos+=n
            assert pos==len(ans)
    return out

def evaluate(task):
    tr,va,v=load(task)
    name='c3' if task=='couplet' else 'p3'
    result={}
    def report(key,pred):
        path=root/(task+'_'+key+'_private.json')
        atomic_json(path,pred)
        assert pred==get(path)
        assert all(len(x)==len(y) for (x,_,_),y in zip(va,pred))
        s=stats(va,pred,task)
        s['shift_bleu']=stats(va,pred[-1:]+pred[:-1],task)['bleu']
        s['copy']=sum(a==b for (x,_,_),z in zip(va,pred) for a,b in zip(x,z))/sum(map(len,pred))
        if task=='couplet':
            tp=den=0
            for (_,y,_),z in zip(va,pred):
                for j in range(1,len(y)):
                    a=y[j]==y[j-1]
                    b=z[j]==z[j-1]
                    tp+=int(a and b)
                    den+=int(a)+int(b)
            s['redup_f1']=2*tp/max(1,den)
        result[key]=s
        print(task,key,s['bleu'],s['bleu2'],flush=True)
    pr,base=fit_table(tr,v,va,len(tr))
    assert stats(va,base,task)==get(Path('runs/local01/lock.json'))['tasks'][task]['B0']
    report('B0',base)
    weight=old/name/'epoch7.pt'
    assert digest(weight)==get(old/name/'validation.json')['best']['sha']
    m,_=new_model(v,True,.003,'cpu')
    m.load_state_dict(load_ck(weight))
    e=encode(va,v)
    prior_pred=get(old/name/'block_private.json')
    assert stats(va,prior_pred,task)==get(old/name/'validation.json')['block']
    assert infer(m,e,v,'block','cpu',None)==prior_pred
    report('GRU7',prior_pred)
    report('GRU7_prior',infer(m,e,v,'block','cpu',pr))
    if task=='couplet':
        hist=get(root/'history.json')
        best=min(hist,key=lambda h:h['val'])
        w=root/f"epoch{best['epoch']}.pt"
        assert digest(w)==best['sha'] and get(root/'vocab.json')==v
        cnn=Tagger(len(v)+4)
        cnn.load_state_dict(load_ck(w))
        for k,p in zip(('CNN','CNN_prior'),cnn_decode(cnn,e,v,pr)):
            report(k,p)
        full,b=fit_table(all_pairs(),v,va,719195)
        report('B0_full',b)
        report('GRU7_fullprior',infer(m,e,v,'block','cpu',full))
    atomic_json(root/(task+'_metrics.json'),result)

if __name__=='__main__':
    freeze('evaluation',dict(driver=digest(Path(__file__)),cnn=digest(Path('code/cnn08.py')),top=32,alpha=.6))
    for task in ['poetry','couplet']:
        if not (root/(task+'_metrics.json')).exists(): evaluate(task)
