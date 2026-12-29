#!/usr/bin/env bash
# Run outside the clean training checkout. Bash on AutoDL, Python >=3.11.
set -euo pipefail
ROOT=/root/autodl-tmp/MLqimo
CODE=$ROOT/code
DATA=$ROOT/data/poetry_full.zip
OUT=$ROOT/runs_v3
LOG=$ROOT/logs
PYENV=/root/autodl-tmp/venv/t5
COMMIT=3abee30dd6bcbc1b19b6fbb61b670e6b083cfe7a
DATA_SHA=bc0e57b781050dd2d59f6d57bd2eeeb58e93b095581cf530c6e4d0283b8be53c
SERIES=${SERIES:-01}
SMOKE=t5_poetry_smoke_$SERIES
FULL=t5_poetry_full_$SERIES
export HF_HOME=/root/autodl-tmp/cache/huggingface
export TORCH_HOME=/root/autodl-tmp/cache/torch
export TMPDIR=/root/autodl-tmp/tmp
export PIP_CACHE_DIR=/root/autodl-tmp/cache/pip
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
mkdir -p "$ROOT/data" "$LOG" "$OUT" "$HF_HOME" "$TORCH_HOME" "$TMPDIR" "$PIP_CACHE_DIR"
action=${1:-}
if [[ ! "$SERIES" =~ ^[0-9]{2}$ ]]; then echo "Use SERIES=01,02,..."; exit 1; fi
check() {
  [[ "$(git -C "$CODE" branch --show-current)" == stable ]]
  [[ "$(git -C "$CODE" rev-parse HEAD)" == "$COMMIT" ]]
  [[ -z "$(git -C "$CODE" status --porcelain)" ]]
  printf '%s  %s\n' "$DATA_SHA" "$DATA" | sha256sum -c -
  cd "$CODE"
}
activate() {
  source "$PYENV/bin/activate"
}
offline() {
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
}
gpu() {
  nvidia-smi
  python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0),torch.version.cuda)'
}
gate() {
  python - "$OUT/$SMOKE" "$DATA" "$COMMIT" <<'PY'
import sys
from corpus import load
from gate import verify
verify(sys.argv[1],sys.argv[3],load(sys.argv[2],"poetry")[1])
PY
}
case "$action" in
prepare)
  check
  if [[ ! -x "$PYENV/bin/python" ]]; then python -m venv --system-site-packages "$PYENV"; fi
  activate
  python -m pip install -r requirements.txt
  python -c 'import torch; print(torch.__version__,torch.version.cuda); assert torch.version.cuda is not None'
  python -u baseline.py audit --mode full --task poetry --data "$DATA" --out "$OUT" --run audit01 | tee "$LOG/audit.log"
  python - "$ROOT/model_revision.txt" <<'PY'
import sys
from pathlib import Path
from huggingface_hub import model_info,snapshot_download
repo="Langboat/mengzi-t5-base"
p=Path(sys.argv[1])
revision=p.read_text().strip() if p.exists() else model_info(repo).sha
assert len(revision)==40
snapshot_download(repo,revision=revision,max_workers=1)
p.write_text(revision+"\n")
print("MODEL REVISION",revision)
print("OFFLINE CACHE",snapshot_download(repo,revision=revision,local_files_only=True))
PY
  python -m pip freeze > "$LOG/pip-freeze.txt"
  echo "PREPARE OK. Power off and restart in GPU mode."
  ;;
smoke)
  check; activate; offline; gpu
  exec 9>"$ROOT/training.lock"; flock -n 9
  python -m unittest discover -s tests -v 2>&1 | tee "$LOG/tests_$SERIES.log"
  grep -q 'Ran 13 tests' "$LOG/tests_$SERIES.log"
  if grep -qi 'skipped' "$LOG/tests_$SERIES.log"; then echo "Test skipped: fix environment"; exit 1; fi
  if [[ ! -e "$OUT/$SMOKE" ]]; then
    python -u baseline.py train --task poetry --mode smoke --data "$DATA" --out "$OUT" --run "$SMOKE" --revision "$(cat "$ROOT/model_revision.txt")" --pause 2>&1 | tee "$LOG/smoke_${SERIES}_pause.log"
  fi
  if [[ ! -f "$OUT/$SMOKE/validation.json" ]]; then
    python - "$OUT/$SMOKE" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1])
assert json.loads((p/"progress.json").read_text()) == {"epochs_complete":0,"offset":8,"step":1}
PY
    python -u baseline.py resume --task poetry --mode smoke --data "$DATA" --out "$OUT" --run "$SMOKE" 2>&1 | tee "$LOG/smoke_${SERIES}_resume.log"
  fi
  gate
  python - "$OUT/$SMOKE/validation_private.json" <<'PY'
import json,sys
rows=json.load(open(sys.argv[1]))
for r in rows[:5]: print(json.dumps(r,ensure_ascii=False))
PY
  echo "SMOKE OK. Review samples before starting train."
  ;;
train)
  check; activate; offline; gpu
  exec 9>"$ROOT/training.lock"; flock -n 9
  gate
  if [[ -f "$OUT/$FULL/validation.json" ]]; then echo "Already completed. Use report."; exit 0; fi
  if [[ -e "$OUT/$FULL" ]]; then echo "Existing run. Use resume; do not overwrite."; exit 1; fi
  python -u baseline.py train --task poetry --mode full --data "$DATA" --out "$OUT" --run "$FULL" --smoke-run "$OUT/$SMOKE"
  ;;
resume)
  check; activate; offline; gpu
  exec 9>"$ROOT/training.lock"; flock -n 9
  [[ -f "$OUT/$FULL/progress.json" ]]
  [[ ! -f "$OUT/$FULL/validation.json" ]]
  python -u baseline.py resume --task poetry --mode full --data "$DATA" --out "$OUT" --run "$FULL"
  ;;
report)
  check; activate
  [[ -f "$OUT/$FULL/validation.json" ]]
  python - "$OUT/$FULL" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1])
hist=json.loads((p/"history.json").read_text()); v=json.loads((p/"validation.json").read_text())
assert [r["step"] for r in hist]==[213,426,639]
assert v["n"]==837 and v["bleu_order"]==4
assert v["best_epoch"]==min(hist,key=lambda r:r["val_loss"])["epoch"]
print(json.dumps(v,ensure_ascii=False,indent=2))
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for name in ("train_loss","val_loss"): plt.plot([r["epoch"] for r in hist],[r[name] for r in hist],marker="o",label=name)
    plt.xticks([1,2,3]);plt.xlabel("Epoch");plt.ylabel("Loss");plt.legend();plt.tight_layout()
    plt.savefig(p/"loss.png",dpi=160);plt.close()
except ImportError:
    print("No matplotlib. Install it after training and run report again.")
PY
  python publish.py "$OUT/$FULL" --dest "$OUT/summaries"
  echo "Aggregate metrics: $OUT/summaries/$FULL-validation/metrics.json"
  echo "Private checkpoints and samples remain in $OUT/$FULL"
  ;;
*) echo "Usage: bash autodl.sh prepare|smoke|train|resume|report"; exit 2;;
esac
