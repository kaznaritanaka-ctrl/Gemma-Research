from pathlib import Path
import json
import numpy as np
import pandas as pd
R=Path(__file__).resolve().parent
out=[]
for f in sorted((R/"batches").glob("*/prediction.csv")):
    m=json.loads((f.parent/"meta.json").read_text())
    p=pd.read_csv(f)
    obs=pd.read_csv(R/"observed"/(m["condition"]+".csv"))
    d=p.merge(obs,on="gene",validate="one_to_one")
    d=d[d.vehicle_mean>=1].copy()
    top=d.assign(abs_change=d.observed_log2_ratio.abs()).sort_values(["abs_change","gene"],ascending=[False,True]).head(50)
    entry={"id":m["id"],"condition":m["condition"],"n_genes":len(d),"elapsed_seconds":m["elapsed_seconds"]}
    for name in ("mean_shift","predicted_delta"):
        entry[name+"_spearman"]=float(d[name].corr(d.observed_log2_ratio,method="spearman"))
        entry[name+"_top50_direction"]=int((np.sign(top[name])==np.sign(top.observed_log2_ratio)).sum())
    out.append(entry)
if not out: raise SystemExit("No validated predictions to score")
(R/"scores.json").write_text(json.dumps(out,indent=2)+"\n")
print(pd.DataFrame(out).to_string(index=False))
