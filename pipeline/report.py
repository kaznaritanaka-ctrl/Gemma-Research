#!/usr/bin/env python3
"""VM-side report generator: results_long.csv -> charts + summary.md.

Usage: python3 report.py <run_dir>
Creates in <run_dir>:
  charts/<perturbation_id>_top.png   (top-20 up / top-20 down bar chart)
  summary.md                         (top gene lists per perturbation)
Note: 'lfc' is (predicted_expr - ctrl_expr) on the model's expression
scale, NOT a true log2 fold change. Use it for ranking only.
"""
import csv, json, os, sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    run_dir = sys.argv[1]
    rows = defaultdict(list)
    with open(os.path.join(run_dir, "results_long.csv")) as f:
        for r in csv.DictReader(f):
            rows[r["perturbation_id"]].append(
                (r["gene"], float(r["lfc"])))
    meta = {}
    mp = os.path.join(run_dir, "meta.json")
    if os.path.exists(mp):
        meta = json.load(open(mp))
    os.makedirs(os.path.join(run_dir, "charts"), exist_ok=True)

    lines = ["# 実験結果サマリ", ""]
    if meta:
        lines += [f"- モデル: {meta.get('model')} / GPU: {meta.get('gpu')} "
                  f"/ 総実行時間: {meta.get('total_seconds')} 秒", ""]
    for pid, vals in rows.items():
        vals.sort(key=lambda x: x[1])
        down, up = vals[:25], vals[-25:][::-1]
        fig, axes = plt.subplots(1, 2, figsize=(13, 7))
        for ax, subset, title in (
            (axes[0], up[:20][::-1], "predicted UP (top 20)"),
            (axes[1], down[:20], "predicted DOWN (top 20)"),
        ):
            ax.barh([g for g, _ in subset], [v for _, v in subset])
            ax.set_title(title)
            ax.tick_params(labelsize=8)
        fig.suptitle(pid)
        fig.tight_layout()
        fig.savefig(os.path.join(run_dir, "charts", f"{pid}_top.png"), dpi=110)
        plt.close(fig)
        lines += [f"## {pid}", "",
                  "**上がる予測（上位25）**: " + " ".join(g for g, _ in up), "",
                  "**下がる予測（上位25）**: " + " ".join(g for g, _ in down), ""]
    with open(os.path.join(run_dir, "summary.md"), "w") as f:
        f.write("\n".join(lines))
    print("[report] wrote", os.path.join(run_dir, "summary.md"))


if __name__ == "__main__":
    main()
