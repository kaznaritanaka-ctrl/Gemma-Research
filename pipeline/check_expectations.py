#!/usr/bin/env python3
"""Compare a run's predictions against pre-registered expectations.

Usage: python3 check_expectations.py <run_dir> [expectations.json]
Writes <run_dir>/diff.md: for each perturbation, which expected marker
genes appear in the predicted top-50 up/down lists (hit), which appear
on the opposite side (contradiction), and which are absent (miss).
A miss is a model-generalisation signal, NOT a biology refutation
(unseen-perturbation accuracy ~ Pearson delta 0.56, model card).
"""
import csv, json, os, sys
from collections import defaultdict

TOPK = 50


def main():
    run_dir = sys.argv[1]
    exp_path = sys.argv[2] if len(sys.argv) > 2 else os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "expectations.example.json")
    expectations = json.load(open(exp_path))
    rows = defaultdict(list)
    with open(os.path.join(run_dir, "results_long.csv")) as f:
        for r in csv.DictReader(f):
            rows[r["perturbation_id"]].append((r["gene"], float(r["lfc"])))

    out = ["# 期待との相違（diff）", "",
           f"判定: 予測の上位/下位 {TOPK} 遺伝子にマーカーが入るかで照合。"
           "入らない・逆に出る場合は「相違」として記録する。"
           "相違は生物学の反証ではなく、モデルの汎化限界の候補として読む。", ""]
    for pid, exp in expectations.items():
        if pid not in rows:
            out += [f"## {pid}", "", "結果なし（未実行）", ""]
            continue
        vals = sorted(rows[pid], key=lambda x: x[1])
        down50 = [g for g, _ in vals[:TOPK]]
        up50 = [g for g, _ in vals[-TOPK:]]
        rank = {g: i for i, (g, _) in enumerate(
            sorted(rows[pid], key=lambda x: -x[1]))}
        out += [f"## {pid}", "", f"期待の出典: {exp.get('source', '-')}", ""]
        for side, genes in (("up", exp.get("up", [])), ("down", exp.get("down", []))):
            hit_list = up50 if side == "up" else down50
            opp_list = down50 if side == "up" else up50
            for g in genes:
                if g in hit_list:
                    verdict = f"一致（{side} 上位{TOPK}内、順位 {rank[g]+1}）"
                elif g in opp_list:
                    verdict = f"**相違：逆側（{ 'down' if side=='up' else 'up'}）に出た**"
                elif g in rank:
                    verdict = f"相違：圏外（順位 {rank[g]+1}、{side} 方向には出ず）"
                else:
                    verdict = "相違：予測対象の遺伝子集合に含まれない"
                out.append(f"- {g}（{side}期待）: {verdict}")
        for fam in exp.get("down_families", []) + exp.get("up_families", []):
            side = "down" if fam in exp.get("down_families", []) else "up"
            lst = down50 if side == "down" else up50
            hits = [g for g in lst if g.startswith(fam)]
            out.append(f"- ファミリー {fam}（{side}期待）: 上位{TOPK}内に {len(hits)} 件"
                       + (f"（{' '.join(hits[:10])}）" if hits else " — **相違：0件**"))
        if exp.get("note"):
            out.append(f"- 注記: {exp['note']}")
        out.append("")
    path = os.path.join(run_dir, "diff.md")
    open(path, "w").write("\n".join(out))
    print("[diff] wrote", path)


if __name__ == "__main__":
    main()
