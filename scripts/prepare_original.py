"""Run from project root. Without --full only synthetic data are used."""
from pathlib import Path
import argparse, ast, hashlib, html, json, re, zipfile
from contextlib import ExitStack
from collections import Counter

RAW = Path("data/raw")
SPLITS = ("train","val","test")


def group(x):
    return int(hashlib.sha256(("42:"+x).encode()).hexdigest()[:8],16) % 100


def key(x):
    return re.sub(r"[，。！？；、：,.!?;\s]", "", x)


def clean(c):
    # The source places version labels AFTER each version.
    version = re.search(r"[（(]版本一[^()（）]*[)）]", c)
    if version and re.search(r"[（(]版本二[^()（）]*[)）]", c[version.end():]):
        c = c[:version.start()]
    c = re.sub(r"[（(][^()（）]*(?:一作|通|同|另版本|选自|出自|争议：|原作：|旧注：|一和：)[^()（）]*[)）]", "", c)
    return re.sub(r"\[(?:\d+|一作李白诗|通“事”)\]|[（(]《[^》]+》[)）]", "", c)


def cut_poem(c):
    ends = [m.end() for m in re.finditer(r"[，。！？；,.!?;]+[”’」』）)]*", c) if m.end()<len(c)]
    if not ends:
        raise ValueError("Review missing boundary: "+c[:30])
    n = len(ends)+1
    def size(t):
        return len(re.findall(r"[\u3400-\u9fff]", t))
    pos = ends[n//2-1] if n%2==0 else min(ends, key=lambda i: abs(2*size(c[:i])-size(c)))
    return c[:pos], c[pos:], n


def poems(audit=None):
    books = {}
    files = sorted(RAW.glob("CCPotery/*/*/train.json"))
    if len(files) != 3:
        raise ValueError(files)
    for f in files:
        for i,row in enumerate(json.loads(f.read_text("utf8")),1):
            if row["input"] != "":
                raise ValueError((f,i))
            s = row["instruction"].split("这是我的数据：")[-1].strip()
            item = ast.literal_eval(s[:s.rfind("}")+1])
            c = re.sub(r"\s+", "", re.sub("<[^>]*>", "", html.unescape(item["content"])))
            corrected = clean(c)
            k = key(corrected)
            books.setdefault(k, (corrected,set()))[1].add(f.parent.name)
            if audit is not None:
                audit(f.parent.name,i,item,c,k)
    # Keep identical inputs together even if one has a parenthetical aside.
    # Connect near-identical full works without deleting uncertain variants.
    parent = {}
    def find(a):
        while parent.setdefault(a,a) != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    def loose(t):
        return re.sub(r"[^\u3400-\u9fff]", "", re.sub(r"[（(][^()（）]*[)）]", "", t))
    rows = []
    # One Han character inserted, deleted or replaced. Only co-locate,
    # never choose which reading of a work is authentic.
    variants = {}
    halves = {}
    for c, sources in books.values():
        x,y,_ = cut_poem(c)
        if not loose(x) or not loose(y):
            raise ValueError(c)
        a = "x"+key(x)
        for other in ("i"+loose(x), "w"+loose(c)):
            parent[find(other)] = find(a)
        t = loose(c)
        if t not in variants:
            variants[t] = a
            for j,h in enumerate((t[:len(t)//2], t[len(t)//2:])):
                bucket = halves.setdefault((len(t),j,h), [])
                for u in bucket:
                    if sum(l!=r for l,r in zip(t,u)) == 1:
                        parent[find(variants[u])] = find(a)
                bucket.append(t)
        rows.append((a,x,y,sources))
    for t,a in variants.items():
        for i in range(len(t)):
            u = t[:i]+t[i+1:]
            if u in variants:
                parent[find(variants[u])] = find(a)
    for a,x,y,sources in rows:
        b = group(find(a)[1:])
        yield SPLITS[0 if b<80 else 1 if b<90 else 2], x,y,sorted(sources)


def pairs(part):
    folder = RAW/"couplet"/part
    with (folder/"in.txt").open(encoding="utf8") as a, (folder/"out.txt").open(encoding="utf8") as b:
        for x,y in zip(a,b,strict=True):
            yield "".join(x.split()), "".join(y.split())


def couplets():
    test = list(pairs("test"))
    exclude = {key(x) for x,y in test}
    for x,y in test:
        yield "test",x,y,["couplet"]
    seen = set()
    for x,y in pairs("train"):
        if key(x) in exclude or (x,y) in seen:
            continue
        seen.add((x,y))
        yield "train" if group(key(x))<95 else "val",x,y,["couplet"]


def build(full):
    name = "poetry_full" if full else "poetry_demo"
    base = Path("artifacts/processed")/name
    counts = Counter()
    for task, rows in [("poetry",poems),("couplet",couplets)]:
        folder = base/task
        folder.mkdir(parents=True,exist_ok=True)
        demo = zip(SPLITS,["春山","秋水","夏雨"],["花开","月明","风清"],[["demo"]]*3)
        with ExitStack() as stack:
            handles = {s:stack.enter_context((folder/(s+".jsonl")).open("w",encoding="utf8")) for s in SPLITS}
            for split,x,y,sources in (rows() if full else demo):
                if not x or not y:
                    raise ValueError((x,y))
                counts[task+"/"+split]+=1
                for source in sources:
                    counts[task+"/"+source+"/"+split]+=1
                print(json.dumps(dict(x=x,y=y,sources=sources),ensure_ascii=False),file=handles[split])
    target = base.with_suffix(".zip")
    hashes = {}
    with zipfile.ZipFile(target,"w",zipfile.ZIP_DEFLATED) as z:
        for f in [Path("src/train_colab.py"), *(base/task/(s+".jsonl") for task in ("couplet","poetry") for s in SPLITS)]:
            path = f.name if f.suffix==".py" else f.relative_to(base).as_posix()
            data = f.read_bytes()
            hashes[path] = hashlib.sha256(data).hexdigest()
            z.writestr(path,data)
        z.writestr("manifest.json",json.dumps(dict(full=full,seed=42,counts=counts,hashes=hashes)))
    with zipfile.ZipFile(target) as z:
        assert len(hashes)==7 and z.testzip() is None
    print(target, target.stat().st_size, counts)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full",action="store_true")
    build(parser.parse_args().full)

