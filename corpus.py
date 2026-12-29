"""Read only the requested JSONL members. Never execute code stored in the ZIP."""
import hashlib
import json
import math
import random
import unicodedata
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

SPLITS = ("train", "val", "test")
EXPECTED = {"poetry": (6806, 837, 824), "couplet": (719195, 37742, 4000)}


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_pairs(lines, split):
    rows = []
    for i, line in enumerate(lines, 1):
        obj = json.loads(line)
        # No fallback to instruction/output labels.
        x, y = obj.get("x"), obj.get("y")
        if not all(isinstance(s, str) and s.strip() for s in (x, y)):
            raise ValueError(f"{split} line {i}: expected nonempty x,y strings")
        sources = obj.get("sources", obj.get("source", []))
        if isinstance(sources, str):
            sources = [sources]
        if not isinstance(sources, list) or not all(isinstance(s, str) for s in sources):
            raise ValueError(f"{split} line {i}: invalid sources")
        rows.append((x.strip(), y.strip(), tuple(sorted({s.strip().replace("Sematic Interpretation", "Semantic Interpretation") for s in sources}))))
    if not rows:
        raise ValueError(f"{split} is empty")
    return rows


def load(path, task, strict=True):
    path = Path(path)
    ds, hashes = {}, {}
    if path.is_dir():
        for name in SPLITS:
            file = (path if path.name == task else path / task) / (name + ".jsonl")
            hashes[name] = digest(file)
            with file.open("rb") as f:
                ds[name] = read_pairs(f, name)
    else:
        with zipfile.ZipFile(path) as z:
            if task == "poetry":
                groups = zip_groups(z)
                if len(groups) != 1:
                    raise ValueError(f"Expected one poetry folder with all three JSONL files, got {groups}")
            for name in SPLITS:
                key = f"{task}/{name}.jsonl"
                choices = [m for m in z.infolist() if (m.filename.replace(chr(92), "/").casefold() == groups[0]+name+".jsonl"
                               if task == "poetry" else ("/"+m.filename).endswith("/"+key))]
                if len(choices) != 1:
                    raise ValueError(f"{key}: expected one member, got {len(choices)}")
                with z.open(choices[0]) as f:
                    h = hashlib.sha256()

                    def tracked():
                        for line in f:
                            h.update(line)
                            yield line
                    ds[name] = read_pairs(tracked(), name)
                    hashes[name] = h.hexdigest()
    before = len(ds["train"])
    if task == "poetry":
        held = {y for part in ("val", "test") for _, y, _ in ds[part]}
        ds["train"] = [r for r in ds["train"] if r[1] not in held]
    counts = tuple(len(ds[s]) for s in SPLITS)
    print("raw train / removed / final train,val,test", before, before-counts[0], counts)
    if strict and (counts != EXPECTED[task] or
                   (task == "poetry" and before not in (6828, 6806))):
        raise ValueError("Unexpected split sizes. Verify data version and filtering before training.")
    if not all(counts):
        raise ValueError("Empty split after filtering")
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        def key(row):
            return row[0] if task == "couplet" else row[0] + row[1]
        keys = {key(row) for row in ds[b]}
        overlap = sum(key(row) in keys for row in ds[a])
        print(a, b, "shared prompts (couplet) or full poems", overlap)
        if overlap:
            raise ValueError("Check split leakage before training")
    if task == "poetry":
        for s in SPLITS:
            print(s, "source counts (overlapping)", Counter(v for _, _, tags in ds[s] for v in tags))
    info = dict(sha256=hashes, sizes=dict(zip(SPLITS, counts)), removed=before-counts[0])
    if task == "poetry" and strict:
        info.update(inspect_poetry(ds))
    return ds, info


def sample(rows, size):
    return random.Random(42).sample(rows, min(size, len(rows)))


def chars(s):
    return "".join(c for c in s if not c.isspace() and not unicodedata.category(c).startswith("P"))


def score(rows, preds, n):
    """Single reference corpus BLEU on characters, unsmoothed, 0..100."""
    if not rows or len(rows) != len(preds):
        raise ValueError("Incomplete predictions")
    hits, totals = [0]*n, [0]*n
    ref_len = pred_len = equal = empty = 0
    for (_, ref, _), pred in zip(rows, preds):
        r, p = chars(ref), chars(pred)
        ref_len += len(r)
        pred_len += len(p)
        equal += len(r) == len(p)
        empty += not p
        for i in range(n):
            def grams(s):
                return Counter(s[j:j+i+1] for j in range(len(s)-i))
            a, b = grams(p), grams(r)
            hits[i] += sum((a & b).values())
            totals[i] += sum(a.values())
    bleu = 0.0
    if all(hits):
        bleu = 100 * math.exp(min(0, 1-ref_len/pred_len) +
                              sum(math.log(a/b) for a, b in zip(hits, totals))/n)
    return {"n": len(rows), "bleu_order": n, "bleu": round(bleu, 5),
            "same_length": equal / len(rows), "empty": empty}


def count_baseline(train, rows):
    """Cheap diagnostic. Predict a character at each source position from train counts."""
    by_char, fallback = defaultdict(Counter), Counter()
    for x, y, _ in train:
        for a, b in zip(chars(x), chars(y)):
            by_char[a][b] += 1
            fallback[b] += 1
    default = fallback.most_common(1)[0][0]
    lookup = {a: c.most_common(1)[0][0] for a, c in by_char.items()}
    return ["".join(lookup.get(c, default) for c in chars(x)) for x, _, _ in rows]


POETRY_SOURCES = ("Emotional Inference", "Semantic Interpretation", "Term Interpretation")


def inspect_poetry(ds):
    """Stricter than raw string matching. Shared fragments alone are diagnostic."""
    from itertools import combinations
    result = {"sources": {}, "common_fragments": {}}
    keys = {}
    for split, rows in ds.items():
        counts = Counter(tag for _, _, tags in rows for tag in tags)
        missing = sum(not tags for _, _, tags in rows)
        if missing or set(counts) != set(POETRY_SOURCES):
            raise ValueError(f"{split}: missing sources={missing}, found={list(counts)[:8]}. "
                             "Check sources against the three CCPotery datasets.")
        result["sources"][split] = dict(counts)
        pairs = [(chars(x), chars(y)) for x, y, _ in rows]
        if any(not x or not y for x, y in pairs):
            raise ValueError(f"{split}: empty after removing punctuation")
        keys[split] = [{x for x, y in pairs}, {y for x, y in pairs}, {x+y for x, y in pairs}]
    for a, b in combinations(SPLITS, 2):
        nx, ny, both = [len(x & y) for x, y in zip(keys[a], keys[b])]
        if both:
            raise ValueError(f"{a}/{b}: {both} shared normalized poems; inspect splits")
        result["common_fragments"][f"{a}/{b}"] = dict(x=nx, y=ny)
    print("Shared normalized fragment counts", result["common_fragments"])
    return result


def by_source(rows, preds, n):
    results = {}
    for tag in POETRY_SOURCES:
        indices = [i for i, row in enumerate(rows) if tag in row[2]]
        if indices:
            results[tag] = score([rows[i] for i in indices], [preds[i] for i in indices], n)
    return results


def zip_groups(z):
    names = Counter(i.filename.replace(chr(92), "/").casefold() for i in z.infolist()
                    if "__macosx/" not in i.filename.lower())
    return sorted({n[:-11] for n in names if n.endswith("train.jsonl")
                   and (n=="train.jsonl" or ("/"+n).endswith("/poetry/train.jsonl"))
                   and all(names[n[:-11]+s+".jsonl"] == 1 for s in SPLITS)})


def discover(root):
    """Read directory names and ZIP indexes only. Do not run or extract archive code."""
    import os
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"请核对挂载和 BASE/DATA 路径 {root}")
    found, notes = [], []
    def inspect(p):
        try:
            with zipfile.ZipFile(p) as z:
                groups = zip_groups(z)
                if len(groups) == 1:
                    found.append(p)
                else:
                    files = [f for f in z.namelist() if f.lower().endswith((".jsonl",".json",".zip",".csv"))]
                    notes.append(f"{p.name} 完整分组 {groups[:4]}，内部文件示例 {files[:8]}")
        except (zipfile.BadZipFile,OSError) as e:
            notes.append(f"{p.name} 无法读取 {e}")
    if root.is_file():
        inspect(root)
    else:
        def error(exc):
            raise exc
        for base, dirs, files in os.walk(root,onerror=error):
            dirs[:] = [d for d in dirs if d not in {"experiments","runs_v2","runs_v3","checkpoints","weights","models","__MACOSX"} and not d.startswith(".")]
            folder = Path(base)
            if folder.name=="poetry" and all(s+".jsonl" in files for s in SPLITS):
                found.append(folder.parent)
            for f in files:
                if f.lower().endswith(".zip"):
                    inspect(folder/f)
                elif f.lower().endswith((".json",".jsonl",".csv")) and len(notes)<15:
                    notes.append(str((folder/f).relative_to(root)))
    if len(found)!=1:
        raise ValueError(f"候选数量 {len(found)} (candidates)，需要同一 poetry 目录下 train.jsonl、val.jsonl、test.jsonl。"
                         f" 多个候选请指定 DATA。\n候选 {list(map(str,found[:10]))}\n文件结构 {notes[:15]}")
    return found[0]
