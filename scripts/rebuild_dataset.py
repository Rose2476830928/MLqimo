"""Build data-only ZIP from instructor-provided raw data; no intermediate dataset survives.
Run: python scripts/rebuild_dataset.py --raw /path/to/data/raw --output /outside/repo/poetry_full.zip
Expected data-member hashes are in docs/data_manifest.json. ZIP container bytes can differ
due to platform/encoder metadata; deployment accepts only the released canonical ZIP hash.
"""
import argparse, hashlib, json, shutil, sys, tempfile, zipfile
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
import prepare_original as prep
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from corpus import chars, load, score, count_baseline

def sha(path):
    with path.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()

def build(raw, target):
    prep.RAW=raw.resolve()
    target=target.resolve()
    if target.exists(): raise FileExistsError(target)
    target.parent.mkdir(parents=True,exist_ok=True)
    inputs=sorted(raw.glob("CCPotery/*/*/train.json"))+sorted(raw.glob("couplet/*/*.txt"))
    manifest={"version":"poetry-normalized-target-v1","seed":42,"counts":{},"sources":{},"member_sha256":{},
              "raw_input_sha256":{p.relative_to(raw).as_posix():sha(p) for p in inputs},
              "preprocessor_sha256":sha(Path(prep.__file__))}
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        tmp=Path(tmp)
        for task,rows in (("poetry",prep.poems),("couplet",prep.couplets)):
            folder=tmp/task; folder.mkdir()
            with ExitStack() as stack:
                fs={s:stack.enter_context((folder/(s+".jsonl")).open("w",encoding="utf8",newline="\n")) for s in prep.SPLITS}
                for split,x,y,tags in rows():
                    if not x or not y: raise ValueError("empty pair")
                    fs[split].write(json.dumps(dict(x=x,y=y,sources=tags),ensure_ascii=False,separators=(",",":"))+"\n")
        train=tmp/"poetry/train.jsonl"
        def read(path):
            with path.open(encoding="utf8") as f: return [json.loads(line) for line in f]
        tr=read(train); held={r["y"] for split in ("val","test") for r in read(tmp/f"poetry/{split}.jsonl")}
        norm={chars(y) for y in held}
        keep=[r for r in tr if chars(r["y"]) not in norm]
        excluded=[r for r in tr if chars(r["y"]) in norm]
        exact=sum(r["y"] in held for r in excluded)
        assert (len(tr),len(keep),exact,len(excluded)-exact)==(6828,6806,17,5)
        train.write_text("".join(json.dumps(r,ensure_ascii=False,separators=(",",":"))+"\n" for r in keep),encoding="utf8",newline="\n")
        manifest["poetry_filter"]=dict(raw_train=len(tr),removed_exact=exact,removed_normalized_only=len(excluded)-exact,final_train=len(keep))
        for f in sorted(tmp.rglob("*.jsonl")):
            key=f.relative_to(tmp).as_posix()
            manifest["member_sha256"][key]=sha(f)
            counts=Counter();n=0
            with f.open(encoding="utf8") as stream:
                for line in stream:
                    n+=1; counts.update(json.loads(line)["sources"])
            manifest["counts"][key.removesuffix(".jsonl")]=n
            manifest["sources"][key.removesuffix(".jsonl")]=dict(counts)
        expected=json.loads((Path(__file__).resolve().parents[1]/"docs/data_manifest.json").read_text(encoding="utf8"))
        assert manifest["member_sha256"]==expected["member_sha256"], "Rebuilt content differs from frozen data"
        manifest["note"]="Raw group split; train normalized-target overlap filter (17 exact + 5 normalized-only); validation/test unchanged."
        with zipfile.ZipFile(target,"w",zipfile.ZIP_DEFLATED) as z:
            for f in sorted(tmp.rglob("*.jsonl")):
                zi=zipfile.ZipInfo(f.relative_to(tmp).as_posix(),date_time=(2026,12,29,0,0,0)); zi.compress_type=zipfile.ZIP_DEFLATED
                with f.open("rb") as src,z.open(zi,"w") as dst: shutil.copyfileobj(src,dst)
            zi=zipfile.ZipInfo("manifest.json",date_time=(2026,12,29,0,0,0));zi.compress_type=zipfile.ZIP_DEFLATED
            z.writestr(zi,json.dumps(manifest,ensure_ascii=False,indent=2))
    with zipfile.ZipFile(target) as z: assert z.testzip() is None
    ds,info=load(target,"poetry"); assert all(v=={"x":0,"y":0} for v in info["common_fragments"].values())
    print("B0 validation",score(ds["val"],count_baseline(ds["train"],ds["val"]),4))
    del ds
    load(target,"couplet")
    print("ZIP SHA256",sha(target))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--raw",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();build(a.raw,a.output)
