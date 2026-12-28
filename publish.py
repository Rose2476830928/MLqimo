"""Allowlist only aggregate metrics. No source text, logs, paths or credentials."""
import argparse
import math
import re
from pathlib import Path
import json

from baseline import git, check_branch
from state import put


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
    target = dest / (root.name+"-"+split) / "metrics.json"
    if target.exists() or len(json.dumps(out)) > 16000:
        raise ValueError("Existing result or too large")
    target.parent.mkdir(parents=True, exist_ok=True)
    put(target, out)
    print(target, json.dumps(out, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--split", choices=["validation","test"], default="validation")
    a = p.parse_args()
    export(a.root, a.split, Path("results"))
