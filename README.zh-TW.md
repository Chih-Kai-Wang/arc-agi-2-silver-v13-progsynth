[English](README.md) | [繁體中文](README.zh-TW.md) | [简体中文](README.zh-CN.md) | [日本語](README.ja.md)

# ARC-AGI-2 — #152 / 3,543（銀牌，`v13-progsynth`）

ARC Prize 2026（`arc-prize-2026-arc-agi-2`）乾淨公開程式碼與賽後筆記。主提交 `v13-progsynth-v2` 拿下 Private 29.17（Public 32.22；未勾選的確定性重跑 `v2 r2` 為 Private 30.00），搭配 `v8-4b-v2`（Private 20.00），結算 **第 152 名 / 3,543 隊（前 4.29%，銀牌）**。整季外部雲端實花 GCP L4 試用抵用金 $37.89 美元，另加 Kaggle 免費 20 次運行共 75.1 GPU 小時（自建訓練叢集 $0）。

- Kaggle 英文 Writeup：[`docs/KAGGLE_WRITEUP_EN.md`](docs/KAGGLE_WRITEUP_EN.md)
- 多語參賽筆記：[English](docs/TECH_ARTICLE_EN.md) | [繁體中文](docs/TECH_ARTICLE_ZH_TW.md) | [简体中文](docs/TECH_ARTICLE_ZH_CN.md) | [日本語](docs/TECH_ARTICLE_JA.md)

## 為什麼 `v13-progsynth` 在私榜更穩

七筆純 4B NVARC 變體與公開 fork 雖在 Public LB 跑到 28.89–30.97，私榜卻全部滑落到 20.00–25.42。關掉 Pass B（`ARC_V8_PASS_B_MIN_SECONDS`）把時間交給 `Qwen3.8-27B-FP8` 寫 Python `transform(grid)` 後，四筆 `v13-progsynth` 提交在 Private LB 全數守在 25.97–30.00。

看後期分數前我把第 1 名額綁死在預登記 6 格離線基準（`keys30` 180 次運行），並將 2.4 pp（同族重跑 SD 0.90 pp, `df = 3` 的保守兩倍標準差）內的單筆公榜差視為雜訊。因此最後一天 `v5-rs16` 拿到 33.89（+1.67 pp）時也沒換，開獎它掉到 27.78，等於多守住 +1.39 pp。

![Public vs Private LB and Noise Band](assets/public_vs_private_scatter.png)

## 系統架構

Phase 1（NVARC 4B，Python 3.11 + Unsloth/Transformers）與 Phase 2（`Qwen3.8-27B-FP8`，Python 3.12 + `vLLM 0.19.0`）在離線 Kaggle L4 Notebook（`enable_internet: false`）內採雙虛擬環境徹底隔離：

![v13-progsynth Two-Phase Hybrid Runtime](assets/architecture_pipeline.png)

Phase 2 依 Pass A 信心度由低到高排隊（unsure-first，`src/v13_llm.py`），每支程式跑在獨立 `python -I` 子行程（`src/progsynth.py`），通過全訓練對驗證後由 `src/v13_merge.py` 依多數決合併（過濾 `PLACEHOLDER = [[0]]`）並每題原子重寫 `submission.json`。

## 公開榜與私榜結算表

| 提交版本 | 架構說明 | Public | Private | 賽前決定 |
| :--- | :--- | :---: | :---: | :--- |
| `v13-progsynth-v2` (`57165541`) | NVARC 4B Pass A + Qwen3.8-27B | 32.22 | **29.17** | 選定第 1 名額（#152 銀牌） |
| `v13-progsynth-v2` r2 (`57214357`) | `v2` 確定性重跑 | 32.22 | **30.00** | 未勾選的同碼重跑版 |
| `v13-progsynth-v5-rs16` (`57828532`) | 同碼換種子＋`conc=16` | 33.89 | 27.78 | 拒選（+1.67 <= 2.4 pp 雜訊帶） |
| `v13-progsynth-v4-c96` (`57301011`) | 收緊推論長度上限 | 29.03 | 25.97 | 拒選（E6 離線持平） |
| `fork-boyko-v1` (`57871700`) | 公開 Boyko V22 fork | 30.56 | 25.42 | 拒選（未過 32.22 門檻） |
| `v9-4b-v2` (`56917114`) | 純 4B NVARC 調參 | 29.72 | 24.86 | 純轉導基準 |
| `v11-4b-v1` (`57001190` / `57064408`) | 純 4B NVARC 多批版 | 30.56 / 28.89 | 24.17 / 23.33 | 純轉導基準 |
| `fork-perfpatch-v1` (`57122419`) | 公開 perfpatch 原樣 fork | 30.14 | 20.83 | 私榜滑落最大的一筆 |
| `v8-4b-v2` (`56864814`) | 純 4B NVARC（r2 22.08, r3 24.17） | 30.97 | 20.00 | 選定第 2 名額避險 |
| `sota-v1` (`56761143`) | 初期網格基準 | 4.58 | 2.36 | 第 2 天基準 |

## 目錄結構與離線測試

```text
├── README.md / README.zh-TW.md / README.zh-CN.md / README.ja.md
├── assets/               # 架構流程圖與公私榜對照圖表
├── docs/                 # KAGGLE_WRITEUP_EN.md 與四語 TECH_ARTICLE_*.md
├── src/                  # Phase 1 NVARC 與 Phase 2 vLLM／沙箱／合併模組
├── tools/                # build.py、audit_v13.py、make_figures.py
└── tests/                # fake_vllm.py、test_v13.py、test_build_manifest.py
```

```bash
pytest tests/ -v
KAGGLE_USERNAME=your-handle python tools/build.py arc-2026-v13-progsynth-v2
```

本倉不含比賽資料、模型權重與憑證（詳見 `PRIVACY_AUDIT.md`）。Phase 1 衍生自開源 NVARC（`sorokin/qwen3_4b_grids15_sft139`、`sorokin/pip-install-unsloth-flash-patch`），Phase 2 使用 `Qwen3.8-27B-FP8` 與 `vLLM 0.19.0`。其餘原創程式碼與筆記依 [MIT License](LICENSE) 釋出。
