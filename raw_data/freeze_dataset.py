import json, hashlib, zipfile, sys, shutil
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent/"baseline_check"))
import corpus
base = Path(__file__).parent
source=base/"poetry_full_rebuilt_v1.zip"
target=base/"poetry_full.zip"
with zipfile.ZipFile(source) as a:
    rows=lambda split:[json.loads(line) for line in a.read("poetry/"+split+".jsonl").splitlines()]
    tr,va,te=map(rows,("train","val","test"))
    held={r["y"] for r in va+te}
    normalized={corpus.chars(y) for y in held}
    kept=[r for r in tr if corpus.chars(r["y"]) not in normalized]
    removed=[r for r in tr if corpus.chars(r["y"]) in normalized]
    exact=sum(r["y"] in held for r in removed)
    assert (len(tr),len(kept),exact,len(removed)-exact)==(6828,6806,17,5)
    manifest=json.loads(a.read("manifest.json"))
    manifest.update(version="poetry-normalized-target-v1",note="Rebuild from raw with original grouped split, then remove TRAIN rows whose punctuation/whitespace-stripped target occurs in validation or test. No validation/test rows modified. 17 exact + 5 normalized-only = 22. Not proof of byte-identical historical data.",poetry_filter={"raw_train":len(tr),"removed_exact":exact,"removed_normalized_only":len(removed)-exact,"final_train":len(kept)})
    from collections import Counter
    manifest["counts"]["poetry/train"]=len(kept)
    manifest["sources"]["poetry/train"]=dict(Counter(t for r in kept for t in r["sources"]))
    with zipfile.ZipFile(target,"w",zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for name in sorted(n for n in a.namelist() if n!="manifest.json"):
            zi=zipfile.ZipInfo(name,date_time=(2026,12,29,0,0,0)); zi.compress_type=zipfile.ZIP_DEFLATED
            if name=="poetry/train.jsonl":
                b="".join(json.dumps(r,ensure_ascii=False,separators=(",",":"))+"\n" for r in kept).encode()
                manifest["member_sha256"][name]=hashlib.sha256(b).hexdigest()
                z.writestr(zi,b)
            else:
                with a.open(name) as src,z.open(zi,"w") as dst: shutil.copyfileobj(src,dst)
        zi=zipfile.ZipInfo("manifest.json",date_time=(2026,12,29,0,0,0));zi.compress_type=zipfile.ZIP_DEFLATED
        z.writestr(zi,json.dumps(manifest,ensure_ascii=False,indent=2))
with zipfile.ZipFile(target) as z:
    assert z.testzip() is None
    for name,expected in manifest["member_sha256"].items():
        with z.open(name) as f:
            h=hashlib.sha256()
            for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
            assert h.hexdigest()==expected,name
manifest["zip_sha256"]=hashlib.file_digest(target.open("rb"),"sha256").hexdigest()
manifest["zip_bytes"]=target.stat().st_size
(base/"data_manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf8")
print("ZIP",manifest["zip_bytes"],manifest["zip_sha256"])
ds,info=corpus.load(target,"poetry")
assert all(v=={"x":0,"y":0} for v in info["common_fragments"].values())
info["b0_validation"]=corpus.score(ds["val"],corpus.count_baseline(ds["train"],ds["val"]),4)
del ds
couplet,ci=corpus.load(target,"couplet")
result={"poetry":info,"couplet":ci,"prepack_removed":manifest["poetry_filter"]}
(base/"audit_result.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf8")
print(json.dumps(result,ensure_ascii=False,indent=2))
