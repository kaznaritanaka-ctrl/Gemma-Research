# Gemma-Research

CellGemma（google/cellgemma-e4b）を使った実験パイプラインと、その実行記録。

流れ: **自然言語／論文 → 実験spec（JSON）→ Colab GPUでシミュレーション → データ出力 → 自然言語＋グラフで報告**

- 設計: [docs/pipeline-design.md](docs/pipeline-design.md)
- 入力規則（自然言語／論文 → spec）: [pipeline/intake.md](pipeline/intake.md)
- 実行: `pipeline/orchestrate.py`（Colab CLI 経由で T4 セッションを自動運用）
- 報告: `pipeline/report.py`（結果CSV → グラフ＋サマリ）
- 大きなデータセットや生出力のアーカイブ: Google Drive「Gemma-Research」フォルダ

読み方の注意: `lfc` はモデル発現スケール上の差分で真の log2 fold change ではない（順位付け専用）。
未見の摂動に対する予測精度は Pearson Δ 0.56 程度（モデルカード）。研究用途限定で、臨床判断には使わない。
