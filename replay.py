"""Optional: replay the previous punctuation-preserving GRU with its actual local weights."""
import argparse,json,statistics
from pathlib import Path
import torch
from corpus import score,chars,digest
from gru_train import Model,atomic_json,EOS,BOS
from workflow import stats,get,load_ck

@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('old',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    torch.set_num_threads(3)
    root=args.old
    cfg=get(root/'config.json')
    vocab=get(root/'vocab.json')
    idx={c:i+4 for i,c in enumerate(vocab)}
    w=root/'epoch5.pt'
    assert digest(w)=='a723a7ad12552570428962b13c38582d1c09c4ab189649e4a3622dc0f88c8f23'
    model=Model(len(vocab)+4,cfg['dim'])
    model.load_state_dict(load_ck(w))
    model.eval()
    raw=get(root/'validation_private.json')
    rows=[(r['x'],r['y'],r['sources']) for r in raw]
    out={}
    for mode in ('free','length','block'):
        preds=[]
        eos=0
        for j in range(0,len(rows),16):
            inputs=[r[0] for r in rows[j:j+16]]
            xx=torch.nn.utils.rnn.pad_sequence([torch.tensor([idx.get(c,3) for c in s]+[EOS]) for s in inputs],batch_first=True)
            if mode=='free':
                ids=model.generate(xx,256)
                eos+=sum(EOS in seq for seq in ids)
                for seq in ids:
                    seq=seq[:seq.index(EOS)] if EOS in seq else seq
                    preds.append(''.join(vocab[t-4] if t>=4 else '�' for t in seq))
            else:
                z,h,m=model.encode(xx)
                target=[len(chars(s)) for s in inputs]
                tok=torch.full((len(inputs),1),BOS)
                seqs=['']*len(inputs)
                done=set()
                for step in range(256):
                    scores,h=model.decode(tok,h,z,m)
                    scores=scores[:,0]
                    scores[:,:4]=-torch.inf
                    if mode=='block':
                        for i,seq in enumerate(seqs):
                            if seq and i not in done:
                                for t,s in enumerate(seq[:-1]):
                                    if s==seq[-1]:
                                        scores[i,idx[seq[t+1]]]=-torch.inf
                    tok=scores.argmax(1,keepdim=True)
                    for i,t in enumerate(tok.flatten().tolist()):
                        if i not in done:
                            seqs[i]+=vocab[t-4]
                            if len(chars(seqs[i]))>=target[i]:
                                done.add(i)
                    if len(done)==len(inputs):
                        break
                preds.extend(seqs)
        if mode=='free':
            assert preds==[r['pred'] for r in raw]
            out['exact_replay']=len(rows)
            out['natural_eos']=eos
        out[mode]=stats(rows,preds,'poetry')
    atomic_json(args.output,out)
    print(out)
if __name__=='__main__':
    main()
