"""CLI for the first T5 baseline. Run from repository root."""
import argparse
import json
import math
import platform
import random
import re
import subprocess
import time
from importlib.metadata import version
from pathlib import Path

from corpus import load, sample, score, count_baseline, digest, by_source
from state import latest, put, save

MODEL = "Langboat/mengzi-t5-base"


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def check_branch(branch, mode):
    if branch != "stable" and not (mode == "smoke" and
            (branch == "develop" or branch.startswith("exp/"))):
        raise ValueError("Use exp/* or develop for smoke and stable for full/test")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["audit", "train", "resume", "test"])
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--revision", help="full Hugging Face SHA for a new run")
    p.add_argument("--task", choices=["poetry", "couplet"], default="poetry")
    p.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    p.add_argument("--pause", action="store_true", help="exit after first smoke update")
    p.add_argument("--smoke-run", type=Path, help="Validated smoke folder for fresh full training")
    a = p.parse_args()
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,47}", a.run):
        p.error("invalid run")
    if a.pause and (a.action != "train" or a.mode != "smoke"):
        p.error("pause is for fresh smoke only")
    smoke = a.mode == "smoke"
    if a.action == "test" and smoke:
        p.error("test is disabled during smoke")
    if a.action != "audit":
        branch = git("branch", "--show-current")
        check_branch(branch, a.mode)
        if git("status", "--porcelain"):
            p.error("Use a clean checkout")
        if not smoke and a.task == "couplet":
            p.error("This stage covers couplet smoke only. Measure throughput before full.")
    ds, info = load(a.data, a.task)
    n = 4 if a.task == "poetry" else 2
    if a.action == "audit":
        rows = sample(ds["val"], 8) if smoke else ds["val"]
        train = sample(ds["train"], 32) if smoke else ds["train"]
        print("B0 validation", score(rows, count_baseline(train, rows), n))
        print(info)
        return

    import torch
    if not torch.cuda.is_available():
        p.error("Select a hosted GPU runtime")
    if not smoke and a.action == "train":
        from gate import verify
        if not a.smoke_run:
            p.error("Supply --smoke-run to start full training")
        smoke_cfg = verify(a.smoke_run, git("rev-parse", "HEAD"), info)
        if a.revision and a.revision != smoke_cfg["revision"]:
            p.error("Model revision differs from smoke")
        a.revision = smoke_cfg["revision"]
    execute(a, branch, ds, info, n, "cuda")


def execute(a, branch, ds, info, n, device):
    """CLI uses CUDA. Tests can exercise this loop on a tiny offline CPU model."""
    import torch
    from huggingface_hub import model_info
    from transformers import T5Tokenizer, T5ForConditionalGeneration
    smoke = a.mode == "smoke"
    root = a.out.resolve() / a.run
    fresh = a.action == "train"
    if fresh and root.exists():
        raise ValueError("RUN exists. Use resume or a new name")
    old = {} if fresh else json.loads((root / "config.json").read_text())
    revision = (a.revision or model_info(MODEL).sha) if fresh else old["revision"]
    if not re.fullmatch("[0-9a-f]{40}", revision or ""):
        raise ValueError("No exact model revision")
    seed, micro, batch, epochs = 42, 2, (8 if smoke else 32), (1 if smoke else 3)
    limit, lr = 256, 5e-5
    cfg = dict(run=a.run, mode=a.mode, task=a.task, branch=branch, commit=git("rev-parse", "HEAD"),
               model=MODEL, revision=revision, seed=seed, micro=micro, batch=batch,
               epochs=epochs, limit=limit, lr=lr, optimizer="AdamW", weight_decay=0.01,
               clip=1.0, decode="greedy", data=info, python=platform.python_version(),
               gpu=torch.cuda.get_device_name() if device == "cuda" else "cpu", cuda=torch.version.cuda,
               packages={x:version(x) for x in ("torch","transformers","sentencepiece",
                                                  "tokenizers","protobuf","huggingface-hub")})
    if fresh and not smoke and getattr(a, "smoke_run", None):
        previous = json.loads((a.smoke_run / "config.json").read_text())
        if any(previous[k] != cfg[k] for k in ("model","revision","python","packages","cuda")):
            raise ValueError("Smoke and full environments differ. Verify versions before training.")
    if not fresh and cfg != old:
        raise ValueError(f"Run mismatch: {[k for k in cfg if cfg[k] != old.get(k)]}")
    if a.action == "resume" and (root / "validation.json").exists():
        raise ValueError("Already finished, read validation.json")
    random.seed(seed)
    torch.manual_seed(seed)
    tokenizer = T5Tokenizer.from_pretrained(MODEL, revision=revision, legacy=True)
    model = T5ForConditionalGeneration.from_pretrained(MODEL, revision=revision).to(device)
    train = sample(ds["train"], 32) if smoke else ds["train"]
    val = sample(ds["val"], 8) if smoke else ds["val"]

    def tensors(rows):
        def encode(i):
            return tokenizer([r[i] for r in rows], padding=True, truncation=True,
                             max_length=limit, return_tensors="pt").to(device)
        x, y = encode(0), encode(1)
        labels = y.input_ids.masked_fill(y.attention_mask == 0, -100)
        return x, labels, int(y.attention_mask.sum())

    @torch.no_grad()
    def evaluate(rows, generate=False, cache=None, best_sha=None):
        model.eval()
        total = tokens = 0
        preds = []
        start = 0
        if cache and cache.exists():
            saved = json.loads(cache.read_text())
            if saved["weight"] == best_sha:
                preds, total, tokens = saved["preds"], saved["total"], saved["tokens"]
                start = len(preds)
                print("Resuming generation at", start, flush=True)
        for i in range(start, len(rows), micro):
            x, y, count = tensors(rows[i:i+micro])
            total += model(**x, labels=y).loss.item() * count
            tokens += count
            if generate:
                ids = model.generate(**x, max_new_tokens=limit, do_sample=False, num_beams=1)
                preds.extend(tokenizer.batch_decode(ids, skip_special_tokens=True))
                if cache and (len(preds) % 32 == 0 or len(preds) == len(rows)):
                    put(cache, dict(weight=best_sha, preds=preds, total=total, tokens=tokens))
                    print("generated", len(preds), "/", len(rows), flush=True)
        return total/tokens, preds

    def finish(split, rows, history):
        best = min(history, key=lambda h: h["val_loss"])
        path = root / best["file"]
        if digest(path) != best["sha256"]:
            raise RuntimeError("Best weights incomplete")
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        cache = root / (split + "_partial.json")
        loss, preds = evaluate(rows, True, cache, best["sha256"])
        metrics = dict(split=split, loss=loss, best_epoch=best["epoch"], **score(rows, preds, n))
        if a.task == "poetry":
            metrics["by_source"] = by_source(rows, preds, n)
        put(root / (split + "_private.json"),
            [dict(x=r[0], y=r[1], pred=v, sources=r[2]) for r, v in zip(rows, preds)])
        put(root / (split + ".json"), metrics)
        cache.unlink(missing_ok=True)
        print(metrics, flush=True)

    if a.action == "test":
        if not (root / "validation.json").exists() or (root / "test.json").exists():
            raise ValueError("Requires completed validation and no prior test")
        finish("test", ds["test"], json.loads((root / "history.json").read_text()))
        return

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    epoch = offset = step = serial = epoch_tokens = 0
    epoch_sum = 0.0
    history = []
    if fresh:
        cut_counts = {}
        root.mkdir(parents=True, exist_ok=False)
        put(root / "config.json", cfg)
        if a.task == "poetry":
            b0 = count_baseline(ds["train"], ds["val"])
            put(root / "b0_validation.json", dict(
                **score(ds["val"], b0, n), by_source=by_source(ds["val"], b0, n)))
        for name, rows in [("train", train), ("val", val)]:
            for j in (0, 1):
                encoded = [tokenizer.encode(r[j], verbose=False) for r in rows]
                sizes = [len(t) for t in encoded]
                key = name + ("_input", "_target")[j]
                cut_counts[key] = sum(s > limit for s in sizes)
                cut_counts[key+"_unk"] = sum(t.count(tokenizer.unk_token_id) for t in encoded)
                print(key, "truncated", cut_counts[key], "unknown", cut_counts[key+"_unk"])
        put(root / "truncation.json", cut_counts)
    else:
        serial, ck = latest(root)
        st = torch.load(ck, map_location="cpu", weights_only=True)
        if st["config"] != cfg:
            raise ValueError("Checkpoint mismatch")
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["optimizer"])
        torch.set_rng_state(st["cpu_rng"])
        if device == "cuda":
            torch.cuda.set_rng_state(st["gpu_rng"])
        random.setstate(st["python_rng"])
        epoch, offset, step, epoch_sum, epoch_tokens, history = st["cursor"]
        del st
        # Remove uncommitted records if recovery fell back to an older checkpoint.
        path = root / "loss.jsonl"
        if path.exists():
            valid = []
            for line in path.read_text().splitlines():
                try:
                    if json.loads(line)["step"] <= step:
                        valid.append(line)
                except json.JSONDecodeError:
                    continue
            path.write_text("".join(v+"\n" for v in valid))
        if not (root / "restored.json").exists():
            put(root / "restored.json", [epoch, offset, step])
        print("resumed", epoch, offset, step, flush=True)

    def snapshot():
        nonlocal serial
        serial += 1
        state = dict(config=cfg, model=model.state_dict(), optimizer=opt.state_dict(),
                     python_rng=random.getstate(), cpu_rng=torch.get_rng_state(),
                     gpu_rng=torch.cuda.get_rng_state() if device == "cuda" else None,
                     cursor=(epoch, offset, step, epoch_sum, epoch_tokens, history))
        save(root, serial, lambda path: torch.save(state, path))
        put(root / "progress.json", dict(epochs_complete=epoch, offset=offset, step=step))

    last = time.monotonic()
    while epoch < epochs:
        order = list(range(len(train)))
        random.Random(seed + epoch).shuffle(order)
        model.train()
        while offset < len(train):
            batch_rows = [train[i] for i in order[offset:offset+batch]]
            opt.zero_grad(set_to_none=True)
            parts = [tensors(batch_rows[j:j+micro]) for j in range(0, len(batch_rows), micro)]
            tokens = sum(part[2] for part in parts)
            loss_sum = 0.0
            for x, y, count in parts:
                loss = model(**x, labels=y).loss
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite loss")
                (loss * (count/tokens)).backward()
                loss_sum += loss.item() * count
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            offset += len(batch_rows)
            step += 1
            epoch_sum += loss_sum
            epoch_tokens += tokens
            if smoke or step == 1 or step % 10 == 0:
                record = dict(epoch=epoch+1, step=step, offset=offset, batch_loss=loss_sum/tokens)
                with (root / "loss.jsonl").open("a") as log:
                    print(json.dumps(record), file=log)
                print("epoch, step, offset, batch_loss", epoch+1, step, offset, loss_sum/tokens,
                      flush=True)
            if a.pause or (not smoke and (step == 1 or time.monotonic()-last >= 600 or offset == len(train))):
                snapshot()
                last = time.monotonic()
                if a.pause:
                    return
        val_loss, _ = evaluate(val)
        if not math.isfinite(val_loss):
            raise RuntimeError("Invalid validation loss")
        w = root / f"epoch{epoch+1}.pt"
        torch.save(model.state_dict(), w)
        history.append(dict(epoch=epoch+1, step=step, train_loss=epoch_sum/epoch_tokens,
                            val_loss=val_loss, file=w.name, sha256=digest(w)))
        print(history[-1], flush=True)
        epoch += 1
        offset = epoch_tokens = 0
        epoch_sum = 0.0
        put(root / "history.json", history)
        if not smoke:
            snapshot()
        last = time.monotonic()
    del opt
    model.zero_grad(set_to_none=True)
    if device == "cuda":
        torch.cuda.empty_cache()
    finish("validation", val, history)


if __name__ == "__main__":
    main()
