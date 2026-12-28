"""Allowlist only aggregate metrics. No source text, logs, paths or credentials."""
import argparse
import math
import re
from pathlib import Path
import json

from baseline import git, check_branch
from state import put
from corpus import POETRY_SOURCES


def export(root, split, dest):
    cfg = json.loads((root / "config.json").read_text())
    scores = json.loads((root / (split + ".json")).read_text())
    hist = json.loads((root / "history.json").read_text())
    branch = git("branch", "--show-current")
    check_branch(branch, cfg["mode"])
    if (cfg["branch"] != branch or cfg["commit"] != git("rev-parse", "HEAD")
            or cfg["run"] != root.name or cfg["mode"] not in ("full","smoke")
            or cfg["task"] not in ("poetry","couplet") or split != scores["split"]
            or not re.fullmatch("[a-z0-9][a-z0-9_-]{0,47}", root.name)):
        raise ValueError("Check branch, commit and run")
    def numeric(row, keys):
        out = {k:row[k] for k in keys}
        if not all(type(v) in (int,float) and math.isfinite(v) for v in out.values()):
            raise ValueError("Only finite numbers accepted")
        return out
    def sha(s, n):
        if not re.fullmatch("[a-f0-9]{%d}" % n, s):
            raise ValueError("invalid hash")
        return s
    out = {k: cfg[k] for k in ("run","task","mode","commit")}
    out.update(revision=sha(cfg["revision"],40),
               data={k:sha(cfg["data"]["sha256"][k],64) for k in ("train","val","test")},
               params=numeric(cfg, ["batch","micro","epochs","seed","lr","limit"]),
               history=[numeric(v,["epoch","step","train_loss","val_loss"]) for v in hist],
               split=split, metrics=numeric(scores,["n","loss","best_epoch","bleu_order","bleu",
                                                   "same_length","empty"]))
    fields = ["n","bleu_order","bleu","same_length","empty"]
    def groups(row):
        return {tag:numeric(row["by_source"][tag],fields) for tag in POETRY_SOURCES
                if tag in row.get("by_source",{})}
    if cfg["task"] == "poetry":
        out["by_source"] = groups(scores)
        if split == "validation" and (root / "b0_validation.json").exists():
            b0 = json.loads((root / "b0_validation.json").read_text())
            out["b0_all_validation"] = dict(**numeric(b0,fields), by_source=groups(b0))
    target = dest / (root.name+"-"+split) / "metrics.json"
    if target.is_file() and json.loads(target.read_text()) == out:
        print("Verified existing summary", target)
        return
    if target.exists() or len(json.dumps(out)) > 16000:
        raise ValueError("Existing result or too large")
    target.parent.mkdir(parents=True, exist_ok=True)
    put(target, out)
    print(target, json.dumps(out, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--split", choices=["validation","test"], default="validation")
    p.add_argument("--dest",type=Path,default=Path("results"))
    a = p.parse_args()
    export(a.root, a.split, a.dest)
