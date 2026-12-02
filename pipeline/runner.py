#!/usr/bin/env python3
"""CellGemma runner (Colab side).

Reads a spec JSON (list of perturbations) from /content/exp/spec.json,
runs CellGemma prediction for each, and writes:
  /content/exp/out/results_long.csv  (perturbation_id, dataset, gene, ctrl_expr, predicted_expr, lfc)
  /content/exp/out/texts/<id>.txt    (raw model text output per perturbation)
  /content/exp/out/meta.json         (GPU, per-run seconds, model id)
Prints progress lines so `colab exec --timeout 0` watchers see activity.
"""
import csv, json, os, sys, time
import numpy as np
import torch

EXP = "/content/exp"
OUT = os.path.join(EXP, "out")
os.makedirs(os.path.join(OUT, "texts"), exist_ok=True)


import json
from huggingface_hub import hf_hub_download
import numpy as np
import safetensors.torch
import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_ID = "google/cellgemma-e4b"
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, device_map="auto", dtype=torch.bfloat16
).eval()


def load_hf_json(filename: str):
    """Download a JSON file from the CellGemma Hub repo."""
    with open(hf_hub_download(MODEL_ID, filename), encoding="utf-8") as f:
        return json.load(f)


class ExpressionDecoder(nn.Module):
    """MLP decoder that predicts the expression change relative to baseline."""
    def __init__(self, input_dim, hidden_dims, max_exp_arg=88.0):
        super().__init__()
        self.input_dim = input_dim
        self.max_exp_arg = max_exp_arg
        self.bn0 = nn.BatchNorm1d(input_dim + 1)
        layers, d = [self.bn0], input_dim + 1
        for h in hidden_dims:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        self.mlp = nn.Sequential(*layers, nn.Linear(d, 1))

    def forward(self, features, control_expression):
        eps, ctrl = 1e-6, control_expression.view(-1, 1)
        x = self.mlp(torch.cat([features, ctrl], dim=1))
        ctrl_safe = ctrl - torch.where(x >= 0, eps, -eps)
        exp_term = (x / ctrl_safe).clamp(max=self.max_exp_arg)
        neg_delta = ctrl_safe * (torch.exp(exp_term) - 1.0)
        return torch.where(x > 0, x, neg_delta) + eps


def load_decoder(name: str):
    """Load the named ExpressionDecoder and its global mean deltas."""
    cfg = load_hf_json(f"decoders/{name}/config.json")
    decoder = ExpressionDecoder(cfg["input_dim"], cfg["hidden_dims"])
    weights = hf_hub_download(MODEL_ID, f"decoders/{name}/model.safetensors")
    decoder.load_state_dict(safetensors.torch.load_file(weights))
    mean_deltas = load_hf_json(f"decoders/{name}/mean_delta_global.json")
    return decoder.eval(), mean_deltas



PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)

controls_all = load_hf_json("controls_sample.json")

def load_control_cell(dataset: str, cell_idx: int, mean_deltas: dict):
    """Returns genes, control expression and mean-shift baseline."""
    controls = controls_all[dataset]
    genes = [g.upper() for g in controls["genes"]]
    cell = controls["cells"][cell_idx]
    ctrl_expr = np.array(cell["expression"], dtype=np.float32)
    mean_deltas = {k.upper(): float(v) for k, v in mean_deltas.items()}
    mean_vec = np.array([mean_deltas[g] for g in genes], dtype=np.float32)
    baseline = np.maximum(0.0, ctrl_expr + mean_vec)
    return genes, ctrl_expr, baseline

def top_genes(v: np.ndarray, genes: list[str], k: int = 1000) -> str:
    """Formats the top-k expressed genes, highest first, as a sentence."""
    ranked = [genes[i] for i in np.argsort(v)[::-1] if v[i] > 0]
    return " ".join(ranked[:k])

def build_prompt(perturbation_text, genes, ctrl_expr, baseline) -> str:
    return (
        f"{PREAMBLE}\n\n{perturbation_text}\n\n"
        f"Source: {top_genes(ctrl_expr, genes)}\n\n"
        f"Mean Global prediction: {top_genes(baseline, genes)}\n"
        "Target: "
    )

def generate(
    prompt: str, temperature: float = 0.7, max_new_tokens: int = 8192
) -> str:
    """Generates ranked residual DEGs (+GENE / -GENE) with CellGemma."""
    inputs = tokenizer(
        f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n",
        return_tensors="pt",
        add_special_tokens=False,
    ).to(model.device)
    eot_id = tokenizer.convert_tokens_to_ids("<turn|>")
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=[tokenizer.eos_token_id, eot_id],
        )
    return tokenizer.decode(
        outputs[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True
    ).strip()

def parse_genes(text: str, gene_to_idx: dict) -> tuple[list, list]:
    """Splits model output into known upregulated and downregulated genes."""
    tokens = text.split()
    up = [t[1:].upper() for t in tokens if t.startswith("+")]
    down = [t[1:].upper() for t in tokens if t.startswith("-")]
    up = [g for g in up if g in gene_to_idx]
    down = [g for g in down if g in gene_to_idx]
    return up, down

def reconstruct(text, genes, ctrl_expr, baseline, decoder):
    """Returns (predicted_expr, predicted_lfc) using the ExpressionDecoder."""
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    up, down = parse_genes(text, gene_to_idx)
    residual_vec = np.zeros_like(baseline)
    if up or down:
        task_oh = [0.0] * 7 + [1.0]  # mean_global residual task
        feats, ctrl_vals, idxs = [], [], []
        for is_up, g_list in ((1.0, up), (0.0, down)):
            for rank, g in enumerate(g_list):
                idx = gene_to_idx[g]
                feats.append(
                    [is_up, float(rank), float(len(up)), float(len(down))]
                    + task_oh
                )
                ctrl_vals.append(baseline[idx])
                idxs.append(idx)
        with torch.no_grad():
            deltas = decoder(torch.tensor(feats), torch.tensor(ctrl_vals))
        residual_vec[idxs] = deltas.cpu().numpy().flatten()
    predicted_expr = baseline + residual_vec
    return predicted_expr, predicted_expr - ctrl_expr

def predict(
    dataset: str,
    perturbation_text: str,
    cell_idx: int = 0,
    max_new_tokens: int = 8192,
):
    """Returns (text_output, predicted_expr, predicted_lfc) for one cell."""
    decoder, mean_deltas = load_decoder(dataset)
    genes, ctrl_expr, baseline = load_control_cell(
        dataset, cell_idx, mean_deltas
    )
    prompt = build_prompt(perturbation_text, genes, ctrl_expr, baseline)
    text = generate(prompt, max_new_tokens=max_new_tokens)
    predicted_expr, predicted_lfc = reconstruct(
        text, genes, ctrl_expr, baseline, decoder
    )
    return text, predicted_expr, predicted_lfc


def build_perturbation_text(p, kg):
    if p["type"] == "drug":
        return (f"Drug name: {p['name']}\n"
                f"Drug SMILES: {p['smiles']}\n"
                f"Concentration: {p['concentration_uM']} uM")
    if p["type"] == "knockdown":
        gene = p["gene"].upper()
        sentence = kg[gene].strip()
        return f"Gene knockdown: {sentence}"
    raise ValueError(f"unknown perturbation type: {p['type']}")


def main():
    t0 = time.time()
    meta = {"model": MODEL_ID,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "runs": []}
    print("[runner] loading kg sentences...", flush=True)
    kg = load_hf_json("kg_sentences.json")
    with open(os.path.join(EXP, "spec.json")) as f:
        spec = json.load(f)
    rows = []
    for p in spec["perturbations"]:
        pid = p["id"]; dataset = p["dataset"]
        text_in = build_perturbation_text(p, kg)
        print(f"[runner] {pid}: predicting ({dataset}) ...", flush=True)
        ts = time.time()
        text_out, expr, lfc = predict(dataset, text_in, cell_idx=p.get("cell_idx", 0))
        secs = round(time.time() - ts, 1)
        decoder, mean_deltas = load_decoder(dataset)
        genes, ctrl_expr, _ = load_control_cell(dataset, p.get("cell_idx", 0), mean_deltas)
        for g, c, e, l in zip(genes, ctrl_expr, expr, lfc):
            rows.append((pid, dataset, g, float(c), float(e), float(l)))
        with open(os.path.join(OUT, "texts", f"{pid}.txt"), "w") as f:
            f.write(text_out)
        meta["runs"].append({"id": pid, "dataset": dataset, "seconds": secs,
                             "n_genes": len(genes)})
        print(f"[runner] {pid}: done in {secs}s", flush=True)
    with open(os.path.join(OUT, "results_long.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["perturbation_id", "dataset", "gene", "ctrl_expr", "predicted_expr", "lfc"])
        w.writerows(rows)
    meta["total_seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(OUT, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print("[runner] ALL_DONE", meta, flush=True)


if __name__ == "__main__":
    main()
