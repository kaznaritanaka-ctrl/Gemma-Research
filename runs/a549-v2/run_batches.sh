#!/usr/bin/env bash
set -euo pipefail
r="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
source "$r/../../activate.sh"
session=cg-a549-v2
limit="${1:-4}"
done_count=0
for batch in "$r"/batches/*_cell0.json "$r"/batches/*_cell1.json; do
    id="$(basename "$batch" .json)"
    dest="$r/batches/$id"
    [[ -s "$dest/COMPLETE" ]] && continue
    mkdir -p "$dest"
    remote="/content/exp/out/$id"
    echo "$(date -Is) START $id"
    timeout 65s colab upload -s "$session" "$batch" /content/exp/batch.json
    if ! timeout 380s colab exec -s "$session" --timeout 350 -f "$r/predict_batch.py"; then
        echo "$(date -Is) INTERRUPTED $id; testing for finished remote checkpoint"
    fi
    for file in meta.json prediction.csv residual.txt; do
        if ! timeout 65s colab download -s "$session" "$remote/$file" "$dest/$file.partial"; then
            echo "$(date -Is) NO COMPLETE CHECKPOINT $id"
            exit 4
        fi
    done
    python3 - "$dest" "$id" <<'PY'
import csv,json,sys
from pathlib import Path
p=Path(sys.argv[1])
m=json.loads((p/"meta.json.partial").read_text())
assert m["id"]==sys.argv[2]
with (p/"prediction.csv.partial").open() as f:
    d=csv.DictReader(f)
    assert d.fieldnames==["gene","control","mean_shift","predicted_delta"]
    assert sum(1 for _ in d)==m["genes"]
assert (p/"residual.txt.partial").stat().st_size>0
for f in ("meta.json","prediction.csv","residual.txt"):
    (p/(f+".partial")).replace(p/f)
(p/"COMPLETE").write_text("validated\n")
PY
    "$CELLGEMMA_HOME/tools/analysis-venv/bin/python" "$r/score.py"
    echo "$(date -Is) CHECKPOINT_OK $id"
    done_count=$((done_count+1))
    if [[ "$done_count" -ge "$limit" ]]; then break; fi
done
