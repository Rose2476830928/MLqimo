"""Receipt checks before the user promotes a successful smoke run."""
import json
import math
from pathlib import Path
from corpus import chars


def verify(root, commit, info):
    root = Path(root)
    def read(name):
        return json.loads((root / (name + ".json")).read_text(encoding="utf-8"))
    cfg, cursor, hist = read("config"), read("restored"), read("history")
    scores, outputs = read("validation"), read("validation_private")
    if (cfg["mode"], cfg["task"], cfg["commit"], cfg["data"]) != ("smoke", "poetry", commit, info):
        raise ValueError("Smoke run code or corpus differs")
    if (cursor != [0, 8, 1] or len(hist) != 1 or hist[0]["step"] != 4
            or hist[0]["epoch"] != 1 or scores["n"] != 8 or len(outputs) != 8):
        raise ValueError("Expected a 1 -> 4 step restart and 8 validation predictions")
    if not all(math.isfinite(v) for v in [scores["loss"], hist[0]["train_loss"], hist[0]["val_loss"]]):
        raise ValueError("Invalid training or validation loss")
    predictions = {chars(v["pred"]) for v in outputs} - {""}
    if not predictions:
        raise ValueError("All outputs are empty. Check tokenization and generation before full training.")
    print("Smoke OK: restored at step 1, finished 4, n=8. Distinct nonempty outputs:", len(predictions))
    if len(predictions) == 1 or scores["empty"]:
        print("Review repeated or empty predictions before continuing.")
    return cfg
