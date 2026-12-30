"""End-to-end synthetic T5 evaluation and four-way matched reporting."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile
import json

import evaluate11 as ev
from compare11 import compare_runs
from test_attention11 import ROWS


class Bridge(unittest.TestCase):
    def test_t5(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = SimpleNamespace(zip=root/'toy.zip',run=root,out=root/'result.json',
                                   phones=root/'phones',baseline=None)
            with ZipFile(args.zip,'x') as z:
                s = '\n'.join(json.dumps(dict(x=x,y=y)) for x,y,_ in ROWS)
                for split in ['train','val']:
                    z.writestr('poetry/'+split+'.jsonl',s)
            ev.dump(root/'config.json',dict(task='poetry',mode='smoke',revision='toy',
                    model='toy',commit='3abee30dd6bcbc1b19b6fbb61b670e6b083cfe7a'))
            ev.dump(root/'validation.json',dict(n=8,empty=0,bleu=0.,same_length=1,best_epoch=1))
            saved = [dict(x=x,y=y,pred=y) for x,y,_ in ev.sample(ROWS,8)]
            private = root/'validation_private.json'
            ev.dump(private,saved)
            with patch.object(ev,'load_data',return_value=(ROWS,ROWS)), \
                    patch.object(ev,'phonetics',return_value={}), \
                    patch.object(ev,'EXPECTED',{'poetry':(8,8,0)}):
                ev.t5(args)
                self.assertEqual(ev.read(args.out)['metrics']['bleu2'],100.)
                private.unlink()
                ev.dump(private,saved[::-1])
                with self.assertRaises(ValueError):
                    ev.t5(args)

    def test_compare(self):
        runs = []
        for i in range(4):
            cfg = dict(arm=f'T{i}',weights=[.1*(i%2),.1*(i//2)],data=ev.ZIP_SHA,task='poetry')
            m = dict(n=837,empty=0,diagnostics={},bleu2=float(i*i),image_f1=.1,
                     same_length=1.,repeated=0.)
            runs.append(dict(config=cfg,metrics=m,history=[dict(epoch=1,val_loss=2.,train_loss=1.)],
                             split='validation',best_epoch=1,screen=dict(failed=[])))
        self.assertEqual(compare_runs(runs)[1]['bleu2']['interaction'],4.)
        runs[-1]['config']['seed']=123
        with self.assertRaises(ValueError):
            compare_runs(runs)
