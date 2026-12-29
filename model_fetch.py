"""Pin the exact public base model. Do not execute code from the model repo."""
import argparse, json, os, hashlib
from pathlib import Path
def fetch(folder, revision=None):
    os.environ.setdefault("HF_HOME",str(Path(folder).resolve().parent/"hf"))
    os.environ.setdefault("HF_HUB_DISABLE_XET","1")
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT","60")
    from huggingface_hub import HfApi, snapshot_download
    repo = "Langboat/mengzi-t5-base"
    dest = Path(folder)
    dest.mkdir(exist_ok=True, parents=True)
    pin = dest/"revision.txt"
    if pin.is_file():
        frozen = pin.read_text().strip()
        if revision and revision != frozen:
            raise ValueError("Different revision. Use another model folder.")
        revision = frozen
    if not revision:
        revision = HfApi().model_info(repo, timeout=18, token=False).sha
    import re
    if not re.fullmatch("[a-f0-9]{40}", revision):
        raise ValueError("Use full HF commit SHA")
    pin.write_text(revision+"\n")
    p = Path(snapshot_download(repo, revision=revision, token=False, max_workers=2,
                allow_patterns=["config.json","spiece.model","model.safetensors"],
                local_dir=dest/"weights"))
    if not (p/"config.json").exists() or not any([*p.glob("*.safetensors"),*p.glob("pytorch_model*.bin")]):
        raise ValueError("Missing configuration or model weights")
    hashes={}
    for f in sorted(p.glob("*")):
        if f.is_file():
            with f.open("rb") as handle:
                hashes[f.name]=hashlib.file_digest(handle,"sha256").hexdigest()
    (dest/"files.json").write_text(json.dumps(dict(repo=repo,revision=revision,files=hashes),indent=2))
    print("weights ready", revision)
if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("--folder",default="../models/mengzi")
    a.add_argument("--revision",default="6616a21ba6f42867e2c14ef4c84ef44e22af3248")
    opt=a.parse_args()
    try:
        fetch(opt.folder,opt.revision)
    except Exception as e:
        print("Model unavailable:",type(e).__name__,str(e)[:240])
        raise SystemExit(2)
