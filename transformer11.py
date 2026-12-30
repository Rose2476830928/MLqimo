"""Paired CPU ablations. Positions are zero-based, the first decoder key is BOS."""
import math
from collections import Counter, defaultdict

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from probe10 import Assoc, chars, re, require

PAD, BOS, EOS, UNK = range(4)
ARMS = {"T0": (0., 0.), "T1": (.1, 0.), "T2": (0., .1), "T3": (.1, .1)}
D, H = 128, 4


def shape(x):
    return tuple(len(s) for p in re.split('[，。！？；,.!?;]+', x) if (s := chars(p)))


def length_table(rows):
    counts = defaultdict(Counter)
    for x, y, _ in rows:
        counts[shape(x)][shape(y)] += 1
    return {x: min(c, key=lambda y: (-c[y], y)) for x, c in counts.items() if c.total() >= 3}


def context(x, y, stats):
    # x,y are the normalized sides of this training example, counted ONCE
    # per distinct symbol in stats. Remove this work before computing lift.
    if stats is None:
        require(len(x) == len(y), "unaligned train pair")
        return torch.eye(len(x))
    n = stats.n - 1
    if not n:
        return torch.zeros(len(y), len(x))
    q = torch.tensor([[max(0., math.log((stats.xy[a,b] - 1 + 5) /
                       ((stats.x[a]-1)*(stats.y[b]-1)/n + 5))) for a in x] for b in y])
    return q / q.sum(1, keepdim=True).clamp_min(1e-30)


class Data:
    def __init__(self, task, train):
        self.task = task
        self.pairs = [(chars(x), chars(y)) for x,y,_ in train]
        self.vocab = sorted({a for x,y in self.pairs for a in x+y})
        self.ids = {a:i+4 for i,a in enumerate(self.vocab)}
        self.lengths = {}
        lex = None
        if task == 'poetry':
            self.lengths = length_table(train)
            lex = Assoc()
            for x,y in self.pairs:
                lex.fit(set(x), set(y))
        self.train = [(self.x(x), self.y(y), context(x,y,lex)) for x,y in self.pairs]

    def x(self, x):
        return torch.tensor([self.ids.get(a,UNK) for a in chars(x)])

    def y(self, y):
        return torch.tensor([BOS]+[self.ids.get(a,UNK) for a in chars(y)]+[EOS])

    def length(self, x):
        if self.task == 'couplet':
            return len(chars(x))
        s = shape(x)
        return min(256, sum(self.lengths.get(s,s)))


def batch(rows):
    x = pad_sequence([r[0] for r in rows], batch_first=True)
    y = pad_sequence([r[1] for r in rows], batch_first=True)
    q = None
    if rows[0][2] is not None:
        q = torch.zeros(len(rows), y.size(1)-1, x.size(1))
        for i,(_,_,a) in enumerate(rows):
            q[i,:a.size(0),:a.size(1)] = a
    return x, y, q


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.q, self.k, self.v, self.out = [nn.Linear(D,D) for _ in range(4)]
        self.drop = nn.Dropout(.1)

    def forward(self, x, memory, mask, head):
        def split(t):
            return t.reshape(t.size(0),-1,H,D//H).transpose(1,2)
        q,k,v = split(self.q(x)), split(self.k(memory)), split(self.v(memory))
        z = q @ k.transpose(-1,-2) / math.sqrt(D//H)
        log_a = z.masked_fill(mask, -1e9).log_softmax(-1)
        out = self.drop(log_a.exp()) @ v
        return self.out(out.transpose(1,2).reshape_as(x)), log_a[:,head]


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.local, self.cross = Attention(), Attention()
        self.ff = nn.Sequential(nn.Linear(D,256),nn.GELU(),nn.Dropout(.1),nn.Linear(256,D))
        self.n1, self.n2, self.n3 = [nn.LayerNorm(D) for _ in range(3)]
        self.drop = nn.Dropout(.1)

    def forward(self, y, memory, causal, padding):
        a, local = self.local(y,y,causal,1)
        y = self.n1(y+self.drop(a))
        a, cross = self.cross(y,memory,padding,0)
        y = self.n2(y+self.drop(a))
        return self.n3(y+self.drop(self.ff(y))), cross, local


class Model(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.emb = nn.Embedding(size,D,padding_idx=PAD)
        self.drop = nn.Dropout(.1)
        self.enc = nn.ModuleList(nn.TransformerEncoderLayer(
            D,H,256,.1,activation='gelu',batch_first=True) for _ in range(2))
        self.dec = nn.ModuleList(Layer() for _ in range(2))
        self.proj = nn.Linear(D,size)

    def embed(self, ids):
        t = torch.arange(ids.size(1))[:,None]
        phase = t * (10000. ** (-torch.arange(0,D,2)/D))
        return self.drop(self.emb(ids) + torch.stack([phase.sin(),phase.cos()],-1).flatten(1))

    def encode(self, x):
        z, mask = self.embed(x), x.eq(PAD)
        for layer in self.enc:
            z = layer(z,src_key_padding_mask=mask)
        return z, mask[:,None,None,:]

    def decode(self, memory, mask, prefix):
        y = self.embed(prefix)
        t = torch.arange(prefix.size(1))
        causal = (t[None,:] > t[:,None]) | prefix.eq(PAD)[:,None,None,:]
        for layer in self.dec:
            y, cross, local = layer(y,memory,causal,mask)
        return y, cross, local

    def forward(self,x,y,q=None):
        h, c, o = self.decode(*self.encode(x), y[:,:-1])
        gold = y[:,1:]
        valid = gold.ne(PAD)
        ce = F.cross_entropy(self.proj(h[valid]), gold[valid])
        if q is None:
            return ce, None, None
        return ce, divergence(q,c), divergence(neighbors(gold),o)


def neighbors(gold):
    t = torch.arange(gold.size(1))
    delta = t[:,None] - t[None,:]
    # Decoder key j>0 represents y_j. Query i predicts y_(i+1).
    active = (gold != PAD) & (gold != EOS)
    q = ((delta >= 0) & (delta < 2) & (t > 0)) & active[:,:,None]
    return q.float() / q.sum(-1,keepdim=True).clamp_min(1)


def divergence(q,log_a):
    n = (q.sum(-1)>0).sum()
    return (q*(q.clamp_min(1e-30).log()-log_a)).sum()/n.clamp_min(1), n.item()


@torch.inference_mode()
def generate(model, data, inputs):
    model.eval()
    out = ['']*len(inputs)
    order = sorted(range(len(inputs)),key=lambda i:data.length(inputs[i]))
    for start in range(0,len(inputs),32):
        ids = order[start:start+32]
        lengths = [data.length(inputs[i]) for i in ids]
        x = pad_sequence([data.x(inputs[i]) for i in ids],batch_first=True)
        z = model.encode(x)
        prefix = torch.full((len(ids),1),BOS)
        seen = [defaultdict(set) for _ in ids]
        for t in range(max(lengths)):
            h,_,_ = model.decode(*z,prefix)
            scores = model.proj(h[:,-1])
            scores[:,:4] = -torch.inf
            if t and data.task == 'poetry':
                for j,last in enumerate(prefix[:,-1].tolist()):
                    scores[j,list(seen[j][last])] = -torch.inf
            require(torch.isfinite(scores.max(-1).values).all(), 'no legal token')
            next_id = scores.argmax(-1,keepdim=True)
            if t and data.task == 'poetry':
                for j,last in enumerate(prefix[:,-1].tolist()):
                    seen[j][last].add(next_id[j,0].item())
            prefix = torch.cat([prefix,next_id],dim=1)
        for i,row,n in zip(ids,prefix.tolist(),lengths):
            out[i] = ''.join(data.vocab[a-4] for a in row[1:n+1])
    return out
