"""Offline integration test. Never loads course text, external weights or a GPU."""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import baseline
from gate import verify
from corpus import POETRY_SOURCES as TAGS, inspect_poetry, discover, by_source


def toy(n, prefix):
    return [(prefix+"春风"+str(i), "秋月"+str(i), (TAGS[i % 3],)) for i in range(n)]


class Checks(unittest.TestCase):
    def test_sources(self):
        data = {name:toy(6, name) for name in ("train","val","test")}
        self.assertEqual(inspect_poetry(data)["sources"]["train"][TAGS[0]], 2)
        data["val"][0] = ("train春风0。","秋月0",(TAGS[0],))
        with self.assertRaisesRegex(ValueError, "normalized"):
            inspect_poetry(data)
        data["val"][0] = ("春","风",())
        with self.assertRaisesRegex(ValueError, "missing"):
            inspect_poetry(data)

    def test_overlapping(self):
        r = [("春","秋月山风", TAGS[:2])]
        scores = by_source(r, ["秋月山风"], 4)
        self.assertEqual([v["bleu"] for v in scores.values()], [100,100])

    def test_discover(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for sub in ("one","two"):
                p = root/sub/"poetry"
                p.mkdir(parents=True)
                for split in ("train","test","val"):
                    (p/(split+".jsonl")).touch()
                if sub == "one":
                    self.assertEqual(discover(root), p.parent)
            with self.assertRaisesRegex(ValueError,"candidates"):
                discover(root)


@unittest.skipUnless(all(importlib.util.find_spec(m) for m in ("torch","transformers","sentencepiece")),
                     "Optional offline tiny T5 check")
class TinyT5(unittest.TestCase):
    def test_checkpoint_equivalence(self):
        import torch
        import sentencepiece as sp
        from transformers import T5Config, T5ForConditionalGeneration, T5Tokenizer
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            model_dir = folder/"model"
            model_dir.mkdir()
            sp.SentencePieceTrainer.train(sentence_iterator=iter(["春风秋月山水0123456789"]*5),
                    model_prefix=str(model_dir/"spiece"), model_type="char", vocab_size=32,
                    hard_vocab_limit=False, pad_id=0, eos_id=1, unk_id=2, bos_id=-1, minloglevel=2)
            tok = T5Tokenizer(str(model_dir/"spiece.model"), extra_ids=0, legacy=True)
            tok.save_pretrained(model_dir)
            torch.manual_seed(9)
            net = T5ForConditionalGeneration(T5Config(vocab_size=len(tok), d_model=16, d_ff=32,
                    num_layers=1, num_heads=2, d_kv=8, decoder_start_token_id=0))
            net.generation_config.forced_bos_token_id = tok.convert_tokens_to_ids("春")
            net.generation_config.forced_eos_token_id = 1
            net.generation_config.forced_decoder_ids = None
            net.save_pretrained(model_dir)
            ds = {"train":toy(33,"春"), "val":toy(8,"秋")}
            opts = SimpleNamespace(out=folder,run="trial",action="train",mode="smoke",
                    task="poetry",pause=True,revision="b"*40)
            def run():
                branch = "stable" if opts.mode == "full" else "exp/offline"
                baseline.execute(opts, branch, ds, {}, 4, "cpu")
            def read(name):
                return json.loads((folder/opts.run/(name+".json")).read_text())
            old_threads = torch.get_num_threads()
            self.addCleanup(torch.set_num_threads,old_threads)
            torch.set_num_threads(1)
            # Use real training, weights_only checkpoint reload, validation and generation.
            original = T5ForConditionalGeneration.generate
            def fast_generate(self, *args, **kwargs):
                kwargs["max_new_tokens"] = 5
                return original(self, *args, **kwargs)
            with patch.object(baseline, "MODEL", str(model_dir)), patch.object(
                    baseline, "git", return_value="a"*40), patch.object(
                    T5ForConditionalGeneration, "generate", fast_generate):
                run()
                self.assertEqual(read("progress")["offset"], 8)
                opts.pause, opts.action = False, "resume"
                run()
                verify(folder/opts.run, "a"*40, {})
                with self.assertRaises(ValueError):
                    verify(folder/opts.run, "a"*40, {"changed":True})
                first = read("history")[0]
                preds = read("validation_private")
                opts.action, opts.run = "train", "control"
                run()
                self.assertEqual(read("history")[0]["train_loss"], first["train_loss"])
                self.assertEqual(read("validation_private"), preds)
                def weights(run_id):
                    return torch.load(folder/run_id/"epoch1.pt", map_location="cpu",weights_only=True)
                lhs, rhs = weights("trial"), weights("control")
                self.assertTrue(all(torch.equal(lhs[k],rhs[k]) for k in lhs))
                opts.mode, opts.run = "full","long"
                # Interrupt after final generation batch but before writing the metrics.
                real_put = baseline.put
                def fail_once(path, obj):
                    if path.name == "validation_private.json":
                        raise InterruptedError("simulated disconnect")
                    real_put(path, obj)
                with patch.object(baseline, "put", side_effect=fail_once):
                    with self.assertRaises(InterruptedError):
                        run()
                opts.action = "resume"
                with patch.object(T5ForConditionalGeneration, "generate",
                                  side_effect=AssertionError("already cached")):
                    run()
                self.assertEqual([e["step"] for e in read("history")],[2,4,6])
                self.assertEqual(read("validation")["best_epoch"],
                                 min(read("history"),key=lambda r:r["val_loss"])["epoch"])
