[English](README.md) | [繁體中文](README.zh-TW.md) | [简体中文](README.zh-CN.md) | [日本語](README.ja.md)

# ARC-AGI-2 — 152位 / 3,543チーム（銀メダル、`v13-progsynth`）

ARC Prize 2026（`arc-prize-2026-arc-agi-2`）向けの整理済みコードと参戦メモです。主力に選んだ `v13-progsynth-v2` が Private 29.17（Public 32.22、未選択の決定論的再実行 `v2 r2` は Private 30.00）、第 2 枠の `v8-4b-v2` が Private 20.00 で、**152位 / 3,543チーム（上位 4.29%、銀メダル）** となりました。1 か月の計算資源は GCP L4 トライアルクレジット $37.89 と Kaggle 無料枠 20 ラン計 75.1 GPU 時間です（独自学習クラスタ費用 $0）。

- Kaggle 投稿用 Writeup（英語）：[`docs/KAGGLE_WRITEUP_EN.md`](docs/KAGGLE_WRITEUP_EN.md)
- 詳細参戦メモ（4言語）：[English](docs/TECH_ARTICLE_EN.md) | [繁體中文](docs/TECH_ARTICLE_ZH_TW.md) | [简体中文](docs/TECH_ARTICLE_ZH_CN.md) | [日本語](docs/TECH_ARTICLE_JA.md)

## Private LB で差がついた理由

4B NVARC 単体の 7 本は Public 28.89〜30.97 に対して Private では 20.00〜25.42 まで落ちました。一方、`ARC_V8_PASS_B_MIN_SECONDS` で Pass B を止めて残り時間を `Qwen3.8-27B-FP8` による Python `transform(grid)` 合成へ回した `v13-progsynth` の 4 本は、すべて Private 25.97〜30.00 にとどまりました。

終盤スコアを見る前に Slot #1 は事前登録した 6 セル評価（`keys30` 180 回）だけで決め、単発の Public 差は 2.4 pp（同一コード再実行の SD 0.90 pp, `df = 3` をもとに 2 sigma を保守設定）以内なら切り替えない方針を固定していました。前日に `v5-rs16` が 33.89（+1.67 pp）を出しても見送り、Private 27.78 への下落を避けました。

![Public vs Private LB and Noise Band](assets/public_vs_private_scatter.png)

## システム構成

Phase 1（NVARC 4B、Python 3.11 + Unsloth/Transformers）と Phase 2（`Qwen3.8-27B-FP8`、Python 3.12 + `vLLM 0.19.0`）を、オフラインの Kaggle L4 Notebook（`enable_internet: false`）内で 2 つの独立環境として分離実行しています。

![v13-progsynth Two-Phase Hybrid Runtime](assets/architecture_pipeline.png)

Phase 2 は Pass A で迷った問題から先に処理し（unsure-first、`src/v13_llm.py`）、候補コードは 1 本ずつ `python -I` サブプロセスで制限付き実行し（`src/progsynth.py`）、全訓練ペア一致のみ多数決でマージして 1 問ごとに `submission.json` をアトミック更新します（`src/v13_merge.py`、`PLACEHOLDER = [[0]]` 除外）。

## Public vs Private スコア一覧

| 提出バージョン | 構成 | Public | Private | 締切前の判断 |
| :--- | :--- | :---: | :---: | :--- |
| `v13-progsynth-v2` (`57165541`) | NVARC 4B Pass A + Qwen3.8-27B | 32.22 | **29.17** | 採用 Slot #1（152位 銀メダル） |
| `v13-progsynth-v2` r2 (`57214357`) | `v2` の決定論的再実行 | 32.22 | **30.00** | 非採用（同一コードの再実行） |
| `v13-progsynth-v5-rs16` (`57828532`) | 別シード + `conc=16` | 33.89 | 27.78 | 却下（+1.67 <= 2.4 pp 誤差帯） |
| `v13-progsynth-v4-c96` (`57301011`) | 生成上限を縮小 | 29.03 | 25.97 | 却下（E6 オフラインで横ばい） |
| `fork-boyko-v1` (`57871700`) | 公開 Boyko V22 フォーク | 30.56 | 25.42 | 却下（32.22 未満） |
| `v9-4b-v2` (`56917114`) | 4B NVARC 単体調整 | 29.72 | 24.86 | 4B 単体ベースライン |
| `v11-4b-v1` (`57001190` / `57064408`) | 4B NVARC マルチバッチ | 30.56 / 28.89 | 24.17 / 23.33 | 4B 単体ベースライン |
| `fork-perfpatch-v1` (`57122419`) | 公開 perfpatch フォーク | 30.14 | 20.83 | Private で最大幅の下落 |
| `v8-4b-v2` (`56864814`) | 4B NVARC（r2 22.08, r3 24.17） | 30.97 | 20.00 | 採用 Slot #2（多様性枠） |
| `sota-v1` (`56761143`) | 初期グリッドベースライン | 4.58 | 2.36 | 2 日目ベースライン |

## ディレクトリ構成とオフラインテスト

```text
├── README.md / README.zh-TW.md / README.zh-CN.md / README.ja.md
├── assets/               # アーキテクチャ図と Public/Private スコア比較図
├── docs/                 # KAGGLE_WRITEUP_EN.md と4言語 TECH_ARTICLE_*.md
├── src/                  # Phase 1 NVARC・Phase 2 vLLM・サンドボックス・マージ処理
├── tools/                # build.py、audit_v13.py、make_figures.py
└── tests/                # fake_vllm.py、test_v13.py、test_build_manifest.py
```

```bash
pytest tests/ -v
KAGGLE_USERNAME=your-handle python tools/build.py arc-2026-v13-progsynth-v2
```

コンペデータ・モデル重み・認証情報は一切含まれていません（`PRIVACY_AUDIT.md` 参照）。Phase 1 は公開 NVARC（`sorokin/qwen3_4b_grids15_sft139`、`sorokin/pip-install-unsloth-flash-patch`）をベースとし、Phase 2 は `Qwen3.8-27B-FP8` と `vLLM 0.19.0` を利用しています。独自コードとドキュメントは [MIT License](LICENSE) で公開します。
