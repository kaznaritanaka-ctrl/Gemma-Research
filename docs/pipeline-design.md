# CellGemma 実験パイプライン設計（2026-12-02）

田中さんの流れをそのまま実装する:
**自然言語／論文 → 実験spec → CellGemma実行（Colab GPU）→ データ出力 → 自然言語＋グラフで報告**

## 構成（`files/pipeline/`）

| 段 | 担い手 | 実装 |
|---|---|---|
| 1. 入力 | Muse / agy（Gemini） | 自然言語の実験計画、または docling で Markdown 化した論文から、摂動・濃度・細胞を抽出して `spec.json` 化。規則は `intake.md`（SMILESはPubChem照合必須、推測で埋めない、未対応条件は未対応と返す） |
| 2. 実行 | Colab CLI + `runner.py` | spec を Colab の T4 セッションへ送り、モデル（google/cellgemma-e4b）を1回だけ読み込んで全摂動を連続実行。`orchestrate.py` がセッション作成→依存解決（1回のコマンドで同時指定）→実行→回収→停止を担う |
| 3. データ出力 | runner | `results_long.csv`（遺伝子ごとの ctrl / predicted / lfc）、摂動ごとの生テキスト、`meta.json`（GPU・実行時間） |
| 4. 報告 | `report.py` + Muse | 摂動ごとに上位/下位遺伝子の棒グラフ（PNG）と `summary.md` を生成。自然言語の解釈（既知の生物学・論文の主張との照合、モデルの汎化限界の切り分け）は Muse が summary を読んで書く |

## 保管（田中さんの想定に合わせて 2026-12-02 修正）

主置き場は **GitHub + Google Drive** とする（当初案の GCS/BigQuery は規模が育った時の選択肢に後退）。

- **GitHub**：コード、spec、summary、グラフ、results_long.csv。
  1 run の CSV は数 MB 級なので Git に載る。実験の履歴がそのまま版管理になる。
- **Google Drive**：データセットの実物、モデルの生出力など Git に載せない大きなもの。
  note のハンドオーバー保管と同じ流儀。
- v1 の実走中は VM ローカル（`runs/<run_name>/`）に置き、確定した run から
  GitHub / Drive へ上げる。
- GCS / BigQuery は「実験が何百本にもなり、横断クエリが要る」段階で再検討する。
  CSV で残しておけば、その時点で無損失に取り込める。
- Kaggle はデータセット調達口（Perturb-seq 等）として、spec の入力材料を引く経路。

## 固定の読み方（intake.md と同じ）

- lfc はモデル発現スケール上の差分で真の log2FC ではない（順位付け専用）。
- 未見摂動の精度は Pearson Δ 0.56 程度。期待外れは生物学の反証ではなく汎化の限界候補。
- 研究用途限定。臨床判断には使わない。

## コスト感（実測ベース）

- T4 は 1.24 CU/時（AI Plus 80 CU）。モデル読み込み約9GB＋摂動3本でも
  1〜2 CU 程度の見込み。実行ごとに CU 消費を meta と併せて記録する。
