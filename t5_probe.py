"""Pinned Mengzi-T5 CPU smoke fine-tune. No network or test split."""
import argparse,os,time,zipfile,json
from pathlib import Path
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
import sentencepiece as sp
import torch,transformers
from transformers import T5ForConditionalGeneration
from corpus import read_pairs,sample,digest,score
from gru_train import DATA_SHA,atomic_json

def main():
    p=argparse.ArgumentParser()
    for arg in ('data','folder','out'):
        p.add_argument('--'+arg,required=True,type=Path)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    a=p.parse_args()
    torch.set_num_threads(3)
    torch.manual_seed(42)
    f=a.folder/'weights'
    manifest=json.loads((a.folder/'files.json').read_text())
    assert manifest['revision']=='6616a21ba6f42867e2c14ef4c84ef44e22af3248'
    assert digest(a.data)==DATA_SHA
    for k,h in {'model.safetensors':'009dccd3434f57793b1784296bf0d73c9d75d1ae118f44fc0ae3b2dd8736cb98',
                'config.json':'dca513b27692b67beec47cff0296e34207d44a1272c8279d0854af30416874d3',
                'spiece.model':'e0dc796e4a3d83ccbeb33b35ce905c5821b427f19343e1bdad7d0b47a3317cac'}.items():
        assert digest(f/k)==h==manifest['files'][k]
    with zipfile.ZipFile(a.data) as z:
        train,val=[sample(read_pairs(z.open('poetry/'+k+'.jsonl'),k),n) for k,n in [('train',32),('val',8)]]
    tok=sp.SentencePieceProcessor(model_file=str(f/'spiece.model'))
    assert (tok.pad_id(),tok.eos_id(),tok.unk_id())==(0,1,2)
    model=T5ForConditionalGeneration.from_pretrained(str(f),local_files_only=True,use_safetensors=True).to(a.device)
    model.requires_grad_(False)
    layer=model.decoder.block[-1]
    layer.requires_grad_(True)
    opt=torch.optim.AdamW(layer.parameters(),lr=5e-5,weight_decay=.01)
    cfg=dict(revision=manifest['revision'],data=DATA_SHA,train=32,val=8,seed=42,limit=256,
        lr=5e-5,weight_decay=.01,batch=8,micro=2,epochs=1,device=a.device,
        total=sum(t.numel() for t in model.parameters()),trainable=sum(t.numel() for t in layer.parameters()),
        train_layer='decoder.block[-1]',torch=str(torch.__version__),transformers=transformers.__version__,
        sentencepiece=sp.__version__,decode='greedy',max_new_tokens=64,
        truncation=sum(len(tok.encode(r[j]))>255 for r in train+val for j in (0,1)))
    a.out.mkdir(parents=True,exist_ok=False)
    atomic_json(a.out/'config.json',cfg)
    print(cfg,flush=True)
    def batches(rows):
        for i in range(0,len(rows),2):
            x,y=[torch.nn.utils.rnn.pad_sequence([torch.tensor(tok.encode(r[j])[:255]+[1]) for r in rows[i:i+2]],batch_first=True,padding_value=(0,-100)[j]).to(a.device) for j in (0,1)]
            yield dict(input_ids=x,attention_mask=x.ne(0).long()),y,int(y.ne(-100).sum())
    @torch.no_grad()
    def evaluate(generate):
        model.eval()
        total=n=0
        pred=[]
        for x,y,k in batches(val):
            total+=model(**x,labels=y,use_cache=False).loss.item()*k
            n+=k
            if generate:
                seq=model.generate(**x,max_new_tokens=64,num_beams=1,do_sample=False)
                pred.extend(tok.decode([j for j in s if 1<j<tok.vocab_size()]) for s in seq.tolist())
        return total/n,pred
    before,_=evaluate(False)
    orig=next(layer.parameters()).detach().clone()
    start=time.perf_counter()
    logs=[]
    model.eval()
    layer.train()
    for i in range(0,32,8):
        parts=list(batches(train[i:i+8]))
        total=sum(k for x,y,k in parts)
        opt.zero_grad(set_to_none=True)
        loss=0.
        for x,y,k in parts:
            l=model(**x,labels=y,use_cache=False).loss*k/total
            assert torch.isfinite(l)
            l.backward()
            loss+=l.item()
        torch.nn.utils.clip_grad_norm_(layer.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        logs.append(loss)
        print(len(logs),loss,flush=True)
    elapsed=time.perf_counter()-start
    delta=(orig-next(layer.parameters()).detach()).abs().max().item()
    assert delta>0
    torch.save(layer.state_dict(),a.out/'decoder_last.pt')
    after,pred=evaluate(True)
    out=dict(config=cfg,step_loss=logs,seconds=elapsed,before=before,after=after,delta=delta,
             validation=score(val,pred,4))
    atomic_json(a.out/'pred_private.json',pred)
    atomic_json(a.out/'summary.json',out)
    print(out)
if __name__=='__main__':
    main()
