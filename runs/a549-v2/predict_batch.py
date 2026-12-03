"""Run exactly one prediction using the warmed Colab kernel."""
import csv
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch
sys.path.insert(0,"/content/exp")
import runner
P=Path("/content/exp")
b=json.loads((P/"batch.json").read_text())
if not torch.cuda.is_available(): raise RuntimeError("No CUDA GPU")
assert runner.controls_all["tahoe"]["cells"][b["cell_idx"]]["cell_id"]==b["cell_id"]
torch.manual_seed(b["seed"])
torch.cuda.manual_seed_all(b["seed"])
decoder,mean=runner.load_decoder(b["dataset"])
genes,ctrl,baseline=runner.load_control_cell(b["dataset"],b["cell_idx"],mean)
p=runner.build_perturbation_text({**b,"type":"drug"},None)
prompt=runner.build_prompt(p,genes,ctrl,baseline)
t=time.monotonic()
raw=runner.generate(prompt,max_new_tokens=b["max_new_tokens"])
up,down=runner.parse_genes(raw,{g:i for i,g in enumerate(genes)})
if not up and not down: raise RuntimeError("No recognized model output genes")
pr,delta=runner.reconstruct(raw,genes,ctrl,baseline,decoder)
if not np.isfinite(delta).all(): raise RuntimeError("Non-finite scores")
out=P/"out"/b["id"]
out.mkdir(parents=True,exist_ok=True)
(out/"residual.txt").write_text(raw+"\n")
with (out/"prediction.csv").open("w",newline="") as f:
    w=csv.writer(f)
    w.writerow(["gene","control","mean_shift","predicted_delta"])
    w.writerows(zip(genes,ctrl,baseline-ctrl,delta))
meta={**b,"model":runner.MODEL_ID,"revision":getattr(runner.model.config,"_commit_hash",None),
      "gpu":torch.cuda.get_device_name(0),"elapsed_seconds":round(time.monotonic()-t,2),
      "genes":len(genes),"residual_up":len(up),"residual_down":len(down)}
(out/"meta.json").write_text(json.dumps(meta,indent=2)+"\n")
print("BATCH_DONE",b["id"],meta["elapsed_seconds"],len(genes),flush=True)
