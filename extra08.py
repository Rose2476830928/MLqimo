"""Exploratory check after phase 08. Only prior training size changes."""
from eval08 import (root,get,digest,Path,load,fit_table,all_pairs,Tagger,load_ck,encode,
    cnn_decode,atomic_json,stats,Counter,math,freeze)
freeze('extra_plan',dict(exploratory=True,epoch=5,alpha=.6,top=32,prior=719195,driver=digest(Path(__file__))))
tr,va,v=load('couplet')
base=get(root/'metrics.json')
assert digest(Path('code/eval08.py'))==base['evaluation']['driver']
best=min(base['history'],key=lambda h:h['val'])
assert best['epoch']==5 and digest(root/'epoch5.pt')==best['sha']
model=Tagger(len(v)+4)
model.load_state_dict(load_ck(root/'epoch5.pt'))
prior,b=fit_table(all_pairs(),v,va,719195)
assert b==get(root/'couplet_B0_full_private.json')
original,pred=cnn_decode(model,encode(va,v),v,prior)
assert original==get(root/'couplet_CNN_private.json')
atomic_json(root/'extra_private.json',pred)
assert pred==get(root/'extra_private.json')
s=stats(va,pred,'couplet')
s['shift_bleu']=stats(va,pred[-1:]+pred[:-1],'couplet')['bleu']
s['copy']=sum(a==b for (x,_,_),z in zip(va,pred) for a,b in zip(x,z))/sum(map(len,pred))
tp=den=0
for (_,y,_),z in zip(va,pred):
    for j in range(1,len(y)):
        a=y[j]==y[j-1]
        b=z[j]==z[j-1]
        tp+=int(a and b)
        den+=int(a)+int(b)
s['redup_f1']=2*tp/max(1,den)
precision=[]
for g in (1,2):
    grams=lambda x:Counter(zip(*(x[i:] for i in range(g))))
    hits=[sum((grams(y)&grams(z)).values()) for (_,y,_),z in zip(va,pred)]
    n=sum(len(z)+1-g for z in pred)
    precision.append(sum(hits)/n)
assert all(len(y)==len(z) for (_,y,_),z in zip(va,pred))
assert round(100*math.sqrt(math.prod(precision)),5)==s['bleu']
s.update(hits=sum(hits),denominator=n,covered=sum(h>0 for h in hits))
atomic_json(root/'extra.json',s)
print(s)
