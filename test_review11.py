"""Checks on archived aggregates and temporary synthetic records only."""
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from review11 import archive, dump, evaluate, failures, rescore, screen


class Review(unittest.TestCase):
    def test_history(self):
        _, old, new = archive()
        for task, base, n, pending in [('poetry', 'predict', 7, ['09/both']),
                                        ('couplet', 'CNN_prior', 12, [])]:
            data = {'09/'+k:v for k,v in new[task].items()}
            data.update({'08/'+k:v for k,v in old[task].items()})
            result = screen(task, data, '09/'+base)
            self.assertEqual(len(result), n)
            self.assertEqual([k for k,v in result.items() if v['status']=='needs_review'], pending)

    def test_threshold(self):
        base = dict(empty=0, bleu2=4, same_length=1, redup_f1=.5)
        self.assertFalse(failures('couplet', dict(base, bleu2=3.8), base))
        self.assertEqual(failures('couplet', dict(base, bleu2=3.79999), base), ['bleu2'])

    def test_local(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs = Path(tmp)
            for task, sub, name, count in [('poetry','poetry09','predict',6806),
                                            ('couplet','scale09','CNN_prior',719195)]:
                rows = [('春风', '秋雨'), ('江水', '山云')]
                outputs = ['秋雨','山云']
                m = evaluate(task, rows, outputs, {})
                m.update(bleu=m['bleu4'], covered=m['covered4'])
                (runs/sub).mkdir()
                dump(runs/sub/(name+'_private.json'), outputs)
                base = '09/'+name
                refs = {base:m,'08/B0':m}
                # A short synthetic stream with a mocked train count avoids fitting real text.
                from unittest.mock import patch
                from review11 import Probe
                def synthetic_probe(stream, phones):
                    model = Probe(stream, phones)
                    model.lex.n = count
                    return model
                with ZipFile(runs/(task+'.zip'), 'x') as z:
                    for split in ('train','val'):
                        z.writestr(task+'/'+split+'.jsonl',
                                   '{"x":"春风","y":"秋雨"}\n{"x":"江水","y":"山云"}\n')
                    with patch('review11.Probe', synthetic_probe):
                        result = rescore(task,z,{},runs,refs,base)
                        self.assertEqual(result['missing08'], ['08/B0'])
                        self.assertEqual(result['validation'][base]['changed'], 0)
                        self.assertEqual(result['validation'][base]['diagnostics']['context']['valid'],2)
                        with self.assertRaises(ValueError):
                            rescore(task,z,{},runs,{base:dict(m,bleu2=0)},base)


if __name__ == '__main__':
    unittest.main()
