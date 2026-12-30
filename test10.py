"""No course data required. Synthetic checks never enter results."""
import unittest,tempfile
from replay10 import *
class Tests(unittest.TestCase):
    def test_tone_and_shape(self):
        self.assertEqual(parse("hóng")[0],"P")
        self.assertEqual(parse("shù")[0],"Z")
        self.assertEqual(parse("huā")[1],parse("jiā")[1])
        self.assertEqual(width("山中有孤舟，江上有明月。"),5)
        self.assertEqual(width("春江水，故人归。"),-1)
    def test_metrics(self):
        r=evaluate('couplet',[('风吹树树','雨落花花')],['雨落花花'],{'树':('Z',None),'花':('P',None)})
        for k,v in [('bleu2',100),('bleu4',100),('image_f1',1),('strict',1),('redup_f1',1)]:self.assertEqual(r[k],v)
        p=evaluate('poetry',[('溪亭日暮','争渡争渡')],['争渡争渡'],{})
        self.assertIsNone(p['rhyme']);self.assertEqual(p['covered4'],1)
        with self.assertRaises(ValueError):evaluate('poetry',[('溪','亭')],[''],{})
    def test_no_imputation(self):
        rows=[('山','水'),('云','雨')]
        result=choose('山',['水','雨'],Probe(rows,{}),Bigram(rows),{'tone':['tone']},'couplet')
        self.assertEqual(result['tone'],'水')
    def test_ties_and_shuffles(self):
        rows=[('江山','月明'),('江水','明月')]
        a=Probe(rows,{});b=Bigram(rows)
        self.assertEqual(choose('江山',['明月','月明'],a,b,{'c':['context']},'couplet')['c'],'明月')
        self.assertEqual(history()['poetry'],'predict')
        self.assertEqual(history()['couplet']['95']['pick'],'CNN_prior')
    def test_blind(self):
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory)
            blind(folder,[('月','花')]*120,['甲']*120,['乙']*120)
            key=read(folder/'blind_key_private.json')
            with (folder/'blind.csv').open(encoding='utf-8-sig') as f:
                rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),100)
            self.assertTrue(all(r[key[r['id']]['candidate']]=='乙' for r in rows))
if __name__=='__main__':unittest.main()
