"""Two recoverable slots on Drive. Only load your own training files."""
import json
import os
from pathlib import Path

from corpus import digest


def put(path, data):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                   encoding="utf-8")
    os.replace(tmp, path)


def slots(root):
    for slot in (0, 1):
        p = root / f"last{slot}.pt"
        meta = p.with_suffix(".json")
        if meta.exists() and p.exists():
            try:
                tag = json.loads(meta.read_text(encoding="utf-8"))
                if digest(p) == tag["sha256"]:
                    yield tag["serial"], p
            except (OSError, KeyError, ValueError):
                continue


def save(root, serial, writer):
    p = root / f"last{serial % 2}.pt"
    tmp = p.with_suffix(".part")
    writer(tmp)
    checksum = digest(tmp)
    os.replace(tmp, p)
    put(p.with_suffix(".json"), {"serial": serial, "sha256": checksum})
    print("saved", p.name, serial, flush=True)


def latest(root):
    valid = list(slots(root))
    if not valid:
        raise RuntimeError("No verified checkpoint. Check Drive, never silently restart.")
    return max(valid)
