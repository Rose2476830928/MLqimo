import json
import unittest
import tempfile
import zipfile
import subprocess
from unittest.mock import patch
from pathlib import Path

from baseline import check_branch
from corpus import count_baseline, score, load, read_pairs
from publish import export
from state import save, latest, put


class Workflow(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_zip_and_filter(self):
        p = self.root / "data.zip"
        with zipfile.ZipFile(p,"w") as z:
            for split, pairs in {"train":[("甲乙丙丁","天地玄黄"),("乙","月")],
                                 "val":[("甲乙丙丁","月")], "test":[("春","山")]}.items():
                z.writestr("pkg/poetry/"+split+".jsonl",
                           "\n".join(json.dumps(dict(x=x,y=y)) for x,y in pairs))
            z.writestr("train_colab.py", "raise AssertionError")
        ds, info = load(p,"poetry",strict=False)
        self.assertEqual(info["removed"],1)
        self.assertEqual(count_baseline(ds["train"],ds["val"]),["天地玄黄"])
        with self.assertRaises(ValueError):
            load(p,"poetry")

    def test_overlap(self):
        p = self.root / "couplet"
        p.mkdir()
        for s in ("train","val","test"):
            (p/(s+".jsonl")).write_text(json.dumps({"x":"甲","y":s}))
        with self.assertRaisesRegex(ValueError,"leakage"):
            load(self.root,"couplet",strict=False)

    def test_schema(self):
        with self.assertRaises(ValueError):
            read_pairs(['{"instruction":"诗","output":"标签"}'],"train")

    def test_metrics(self):
        r = [("春","山河日月。",())]
        self.assertEqual(score(r, ["山 河日月"],4)["bleu"],100)
        self.assertEqual(score(r, [""],4)["bleu"],0)
        self.assertEqual(score(r, ["山河"],2)["same_length"],0)

    def test_recovery(self):
        with self.assertRaises(RuntimeError):
            latest(self.root)
        for i in range(1,4):
            save(self.root,i,lambda p:p.write_bytes(str(i).encode()))
        serial, p = latest(self.root)
        self.assertEqual(serial,3)
        p.write_bytes(b"interrupted")
        self.assertEqual(latest(self.root)[0],2)

    def test_policy(self):
        for b,m in (("main","smoke"),("develop","full"),("exp/test","full")):
            with self.assertRaises(ValueError):
                check_branch(b,m)
        check_branch("stable","full")
        check_branch("exp/01","smoke")

    def test_publish(self):
        root = self.root / "smoke01"
        root.mkdir()
        cfg = dict(run=root.name, branch="exp/test", commit="f"*40, revision="b"*40,
                   data={"sha256":dict.fromkeys(["train","val","test"],"c"*64)},
                   task="poetry",mode="smoke",batch=8,micro=2,epochs=1,seed=42,lr=0.1,limit=4)
        put(root/"config.json",cfg)
        put(root/"history.json",[dict(epoch=1,step=4,train_loss=5,val_loss=6)])
        metrics = dict(split="validation",n=8,loss=6,best_epoch=1,bleu_order=4,bleu=0,
                       same_length=0,empty=0,comment="private")
        put(root/"validation.json",metrics)
        with patch("publish.git", side_effect=["exp/test","f"*40]):
            export(root,"validation",self.root)
        self.assertNotIn("private",(self.root/"smoke01-validation/metrics.json").read_text())
        metrics["loss"] = "private"
        put(root/"validation.json",metrics)
        with patch("publish.git", side_effect=["exp/test","f"*40]), self.assertRaises(ValueError):
            export(root,"validation",self.root)

    def test_notebook(self):
        nb = json.loads(Path("notebooks/colab_baseline.ipynb").read_text(encoding="utf-8"))
        for c in nb["cells"]:
            if c["cell_type"] == "code":
                self.assertFalse(c["outputs"])
                compile("".join(c["source"]),"<cell>","exec")
        source = "".join(nb["cells"][2]["source"])
        self.assertNotIn("github.com/@",source)
        self.assertNotIn("git config",source)
        self.assertIn('userdata.get("GITHUB_TOKEN")',source)

    def test_git_ignore(self):
        for path in ("data/a","checkpoints/last.pt","test.bin","m.safetensors",
                     "results/id/m.jsonl","data.zip",".env","logs/trace","poetry/train.jsonl"):
            self.assertEqual(subprocess.call(["git","check-ignore","-q",path]),0)
        self.assertEqual(subprocess.call(["git","check-ignore","-q","results/id/metrics.json"]),1)
