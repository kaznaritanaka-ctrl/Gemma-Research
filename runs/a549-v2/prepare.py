from pathlib import Path
import hashlib
import json
import h5py
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
R = Path(__file__).resolve().parent
D = R.parents[1] / "data"
O = R / "observed"
O.mkdir(exist_ok=True)
def gene_frame(genes, control, drug, pseudocount):
    a = pd.DataFrame({"gene":np.char.upper(np.asarray(genes,dtype=str)),
                      "vehicle_mean":control,"treated_mean":drug})
    a = a[a.gene.ne("")].groupby("gene",as_index=False).sum()
    a["observed_log2_ratio"] = np.log2((a.treated_mean+pseudocount)/(a.vehicle_mean+pseudocount))
    return a
with h5py.File(D/"sciplex2.h5ad") as h:
    x=h["X"]
    m=csr_matrix((x["data"][:],x["indices"][:],x["indptr"][:]),shape=tuple(x.attrs["shape"]))
    def col(k):
        g=h["obs"][k]
        return g["categories"].asstr()[:][g["codes"][:]]
    p,d,w=map(col,("perturbation","dose_value","well"))
    genes=h["var"]["gene_symbol"].asstr()[:]
    def wells(dose):
        mask=(p=="SAHA")&(d==dose)
        vectors=[]
        wellids=sorted(set(w[mask]))
        for well in wellids:
            counts=np.asarray(m[mask&(w==well)].sum(axis=0)).ravel().astype(float)
            vectors.append(counts*1e6/counts.sum())
        assert len(vectors)==6
        return np.mean(vectors,axis=0),wellids
    v,vw=wells("0"); t,tw=wells("1")
    gene_frame(genes,v,t,1.0).to_csv(O/"vorinostat_1uM.csv",index=False)
ctr=pd.read_csv(D/"trametinib.fpkm.tsv.gz",sep="\t")
tx=pd.read_csv(D/"trametinib.treated.fpkm.tsv.gz",sep="\t")
tr=ctr.merge(tx[["gene_id","A549 trame 1","A549 trame 2","A549 trame 3"]],on="gene_id",validate="one_to_one")
gene_frame(tr.gene_name.fillna("").to_numpy(),tr[["A549 1","A549 2","A549 3"]].mean(axis=1),tr[["A549 trame 1","A549 trame 2","A549 trame 3"]].mean(axis=1),0.1).to_csv(O/"trametinib_0p1uM.csv",index=False)
a=json.loads((D/"hf/controls_sample.json").read_text())["tahoe"]
assert a["cell_line"]=="A549" and a["cell_line_id"]=="CVCL_0023"
samples=[0,1]
def smiles(cid, name):
    p=json.loads((D/f"cid-{cid}.json").read_text())["PropertyTable"]["Properties"][0]
    assert p["Title"].lower()==name.lower()
    return p["SMILES"]
batches=[]
for key, drug, dose, cid in [
    ("vorinostat_1uM","Vorinostat",1.0,5311),
    ("trametinib_0p1uM","Trametinib",0.1,11707110)
]:
    for idx in samples:
        batches.append(dict(id=f"{key}_cell{idx}",condition=key,name=drug,
            concentration_uM=dose,smiles=smiles(cid,drug),pubchem_cid=cid,dataset="tahoe",
            cell_idx=idx,cell_id=a["cells"][idx]["cell_id"],seed=20261203+idx,max_new_tokens=8192))
manifest=dict(scope="retrospective cross-assay known-response concordance, not a holdout benchmark",
    cell_line="A549",predictions="official Tahoe A549 control profiles 0 and 1; Tahoe decoder; fixed seeds",
    conditions={
        "vorinostat_1uM":{"series":"GSE139944 / sci-Plex 2","time_h":24,
            "observed":"mean well-level CPM contrast, log2 ratio with +1",
            "vehicle_wells":vw,"drug_wells":tw},
        "trametinib_0p1uM":{"series":"GSE197555","time_h":24,
            "observed":"mean 3 bulk RNA-seq FPKM replicates per arm, log2 ratio with +0.1",
            "vehicle":["GSM5920523","GSM5920524","GSM5920525"],
            "treated":["GSM5920526","GSM5920527","GSM5920528"]}
    },batches=batches,
    scoring="Spearman across expressed overlapping genes; direction agreement among top 50 measured genes, versus mean shift baseline",
    scoring_filter="vehicle_mean >=1 in its observed units; do not read scores as magnitude agreement")
(R/"spec.json").write_text(json.dumps(manifest,indent=2)+"\n")
for b in batches: (R/"batches"/(b["id"]+".json")).write_text(json.dumps(b)+"\n")
print(f"Prepared {len(batches)} batches; SAHA wells: {vw} / {tw}")
