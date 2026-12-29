import importlib.util, os, json, hashlib, zipfile, tempfile
from collections import Counter
from pathlib import Path
root = Path(os.environ["ML_SOURCE"])
out = Path(__file__).parent
spec = importlib.util.spec_from_file_location("prep", out/"prepare_original.py")
p = importlib.util.module_from_spec(spec); spec.loader.exec_module(p)
p.RAW = root/"data/raw"
hashes, counts, sources, raw_inputs = {}, {}, {}, {}
for f in sorted(p.RAW.glob("CCPotery/*/*/train.json")) + sorted(p.RAW.glob("couplet/*/*.txt")):
    raw_inputs[f.relative_to(p.RAW).as_posix()] = hashlib.file_digest(f.open("rb"), "sha256").hexdigest()
target = out/"poetry_full_rebuilt_v1.zip"
with tempfile.TemporaryDirectory(dir=out) as tmp:
    tmp = Path(tmp)
    for task, rows in [("poetry", p.poems), ("couplet", p.couplets)]:
        folder = tmp/task; folder.mkdir()
        from contextlib import ExitStack
        with ExitStack() as stack:
            fs = {s:stack.enter_context((folder/(s+".jsonl")).open("w",encoding="utf8",newline="\n")) for s in p.SPLITS}
            for split,x,y,tags in rows():
                assert x and y
                k=task+"/"+split
                counts[k]=counts.get(k,0)+1
                for tag in tags:
                    sources.setdefault(k,Counter())[tag]+=1
                fs[split].write(json.dumps(dict(x=x,y=y,sources=tags),ensure_ascii=False,separators=(",",":"))+"\n")
        print(task, {k:v for k,v in counts.items() if k.startswith(task)}, flush=True)
    with zipfile.ZipFile(target,"w",zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for f in sorted(tmp.rglob("*.jsonl")):
            name=f.relative_to(tmp).as_posix()
            hashes[name]=hashlib.file_digest(f.open("rb"),"sha256").hexdigest()
            zi=zipfile.ZipInfo(name,date_time=(2026,12,29,0,0,0)); zi.compress_type=zipfile.ZIP_DEFLATED
            with f.open("rb") as src, z.open(zi,"w") as dst:
                import shutil; shutil.copyfileobj(src,dst)
        manifest=dict(version="rebuilt-v1",seed=42,counts=counts,sources=sources,member_sha256=hashes,raw_input_sha256=raw_inputs,preprocessor_sha256=hashlib.sha256((out/"prepare_original.py").read_bytes()).hexdigest(),note="Original group split and cleansing; no rows discarded just to match former 6806. Poetry target-overlap filter is applied by corpus.load.")
        zi=zipfile.ZipInfo("manifest.json",date_time=(2026,12,29,0,0,0)); zi.compress_type=zipfile.ZIP_DEFLATED
        z.writestr(zi,json.dumps(manifest,ensure_ascii=False,indent=2))
with zipfile.ZipFile(target) as z:
    assert z.testzip() is None
manifest["zip_sha256"]=hashlib.file_digest(target.open("rb"),"sha256").hexdigest()
manifest["zip_bytes"]=target.stat().st_size
(out/"data_manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf8")
print(json.dumps(manifest,ensure_ascii=False,indent=2))
