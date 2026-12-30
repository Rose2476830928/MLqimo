"""Synthetic, no course files, no model downloads."""
import tempfile
import unittest
from pathlib import Path

import torch
from transformer11 import Data, Model, ARMS, context, batch, generate, neighbors, Assoc, divergence
from train11 import gate, setup, update, fit
from evaluate11 import score

ROWS = [(x,y,()) for x,y in zip('春夏秋冬江河山海','花月星风流水云雨')]
ROWS = [(x+'天',y+'明',()) for x,y,_ in ROWS]


class TestAttention(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_leave_one_out(self):
        a = Assoc()
        a.fit(set('春秋'),set('风'))
        a.fit(set('秋'),set('月'))
        self.assertEqual(context('春秋','风',a).sum(),0)
        a.fit(set('春'),set('风'))
        self.assertEqual(context('春秋','风',a).tolist(),[[1.,0.]])
        self.assertEqual(context('春秋','风月',None).tolist(),[[1.,0.],[0.,1.]])

    def test_local(self):
        q = neighbors(torch.tensor([[4,5,6,2,0]]))
        self.assertEqual(q[0].tolist(),[[0]*5,[0,1,0,0,0],[0,.5,.5,0,0],[0]*5,[0]*5])
        self.assertEqual(divergence(q*0, q)[0],0.)
        self.assertAlmostEqual(divergence(q,q.clamp_min(1e-15).log())[0].item(),0.)

    def test_masks(self):
        model = Model(16).eval()
        z = model.encode(torch.tensor([[4,5,0]]))
        h,c,o = model.decode(*z,torch.tensor([[1,8,9]]))
        h2,_,_ = model.decode(*z,torch.tensor([[1,8,10]]))
        torch.testing.assert_close(h[:,:2],h2[:,:2],atol=0,rtol=0)
        self.assertEqual(c.exp()[:,:,2].sum(),0)
        self.assertEqual(o.exp().triu(1).sum(),0)

    def test_gradients(self):
        data = Data('couplet',ROWS)
        b = batch(data.train)
        changes = []
        for arm in ARMS:
            model,opt = setup(data)
            update(model,opt,b,arm)
            changes.append(model.dec[1].cross.q.weight.grad.clone())
        self.assertFalse(torch.equal(changes[0],changes[1]))
        self.assertTrue(all(torch.isfinite(g).all() for g in changes))
        model,opt = setup(data)
        model(*b)[0].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        torch.testing.assert_close(model.dec[1].cross.q.weight.grad,changes[0])

    def test_resume_and_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gate(ROWS,'poetry',root,{})
            data = Data('poetry',ROWS)
            cfg = {'arm':'T3'}
            fit(data,ROWS,'T3',root/'a',cfg,{},epochs=1)
            a,p = fit(data,ROWS,'T3',root/'a',cfg,{},True,epochs=2)
            b,q = fit(data,ROWS,'T3',root/'b',cfg,{},epochs=2)
            self.assertEqual(a['history'][1]['val_loss'],b['history'][1]['val_loss'])
            self.assertEqual(p,q)
            with self.assertRaises(ValueError):
                fit(data,ROWS,'T3',root/'a',{}, {},True,epochs=2)

    def test_scores(self):
        self.assertEqual(score('poetry',ROWS,['']*8,{})['empty'],8)
        p = [y for _,y,_ in ROWS]
        self.assertEqual(score('couplet',ROWS,p,{})['bleu2'],100.)


if __name__=='__main__':
    unittest.main()
