[English](README.md) | [繁體中文](README.zh-TW.md) | [简体中文](README.zh-CN.md) | [日本語](README.ja.md)

# ARC-AGI-2 — #152 / 3,543（银牌，`v13-progsynth`）

ARC Prize 2026（`arc-prize-2026-arc-agi-2`）脱敏代码与赛后笔记。主提交 `v13-progsynth-v2` 拿下 Private 29.17（Public 32.22；未勾选的确定性重跑 `v2 r2` 为 Private 30.00），配 `v8-4b-v2`（Private 20.00），最终排名 **第 152 名 / 3,543 队（前 4.29%，银牌）**。全赛季外部云端实花 GCP L4 试用抵用金 $37.89 美元，另加 Kaggle 免费 20 次运行共 75.1 GPU 小时（自建训练集群 $0）。

- Kaggle 英文 Writeup：[`docs/KAGGLE_WRITEUP_EN.md`](docs/KAGGLE_WRITEUP_EN.md)
- 多语言参赛笔记：[English](docs/TECH_ARTICLE_EN.md) | [繁體中文](docs/TECH_ARTICLE_ZH_TW.md) | [简体中文](docs/TECH_ARTICLE_ZH_CN.md) | [日本語](docs/TECH_ARTICLE_JA.md)

## 为什么 `v13-progsynth` 在私榜更稳

七笔纯 4B NVARC 变体和公开 fork 在 Public LB 虽跑到 28.89–30.97，私榜却全部跌进 20.00–25.42。关掉 Pass B（`ARC_V8_PASS_B_MIN_SECONDS`）把 L4 时间转给 `Qwen3.8-27B-FP8` 写 Python `transform(grid)` 后，四笔 `v13-progsynth` 提交在 Private LB 全部守在 25.97–30.00。

看后期分数前我把第 1 名额绑定在预登记 6 格离线评估（`keys30` 180 次运行），并将 2.4 pp（按同族重跑 SD 0.90 pp, `df = 3` 保守定两倍标准差）内的单笔公榜差异当作噪声。所以倒数第二天 `v5-rs16` 跑出 33.89（+1.67 pp）时我也没换，开奖它掉到 27.78，等于多保住 +1.39 pp。

![Public vs Private LB and Noise Band](assets/public_vs_private_scatter.png)

## 系统架构

Phase 1（NVARC 4B，Python 3.11 + Unsloth/Transformers）与 Phase 2（`Qwen3.8-27B-FP8`，Python 3.12 + `vLLM 0.19.0`）在断网 Kaggle L4 Notebook（`enable_internet: false`）内采用双虚拟环境完全隔离：

![v13-progsynth Two-Phase Hybrid Runtime](assets/architecture_pipeline.png)

Phase 2 按 Pass A 置信度由低到高排队（unsure-first，`src/v13_llm.py`），每段程序放进独立 `python -I` 子进程沙箱运行（`src/progsynth.py`），通过全训练对校验后由 `src/v13_merge.py` 按多数决合并（过滤 `PLACEHOLDER = [[0]]`）并每题原子更新 `submission.json`。

## 公开榜与私榜结算表

| 提交版本 | 方案说明 | Public | Private | 赛前决策 |
| :--- | :--- | :---: | :---: | :--- |
| `v13-progsynth-v2` (`57165541`) | NVARC 4B Pass A + Qwen3.8-27B | 32.22 | **29.17** | 选定第 1 名额（#152 银牌） |
| `v13-progsynth-v2` r2 (`57214357`) | `v2` 确定性重跑 | 32.22 | **30.00** | 未勾选的同代码重跑版 |
| `v13-progsynth-v5-rs16` (`57828532`) | 同代码换种子＋`conc=16` | 33.89 | 27.78 | 拒选（+1.67 <= 2.4 pp 噪声带） |
| `v13-progsynth-v4-c96` (`57301011`) | 收紧推理长度上限 | 29.03 | 25.97 | 拒选（E6 离线持平） |
| `fork-boyko-v1` (`57871700`) | 公开 Boyko V22 fork | 30.56 | 25.42 | 拒选（未过 32.22 门槛） |
| `v9-4b-v2` (`56917114`) | 纯 4B NVARC 调参 | 29.72 | 24.86 | 纯转导基线 |
| `v11-4b-v1` (`57001190` / `57064408`) | 纯 4B NVARC 多批版 | 30.56 / 28.89 | 24.17 / 23.33 | 纯转导基线 |
| `fork-perfpatch-v1` (`57122419`) | 公开 perfpatch 原样 fork | 30.14 | 20.83 | 私榜跌得最多的一笔 |
| `v8-4b-v2` (`56864814`) | 纯 4B NVARC（r2 22.08, r3 24.17） | 30.97 | 20.00 | 选定第 2 名额对冲 |
| `sota-v1` (`56761143`) | 初期网格基线 | 4.58 | 2.36 | 第 2 天基线 |

## 目录结构与离线测试

```text
├── README.md / README.zh-TW.md / README.zh-CN.md / README.ja.md
├── assets/               # 架构流程图与公私榜对照图表
├── docs/                 # KAGGLE_WRITEUP_EN.md 与四语 TECH_ARTICLE_*.md
├── src/                  # Phase 1 NVARC 与 Phase 2 vLLM／沙箱／合并模块
├── tools/                # build.py、audit_v13.py、make_figures.py
└── tests/                # fake_vllm.py、test_v13.py、test_build_manifest.py
```

```bash
pytest tests/ -v
KAGGLE_USERNAME=your-handle python tools/build.py arc-2026-v13-progsynth-v2
```

本仓不含任何比赛数据、权重与凭证（详见 `PRIVACY_AUDIT.md`）。Phase 1 衍生自开源 NVARC（`sorokin/qwen3_4b_grids15_sft139`、`sorokin/pip-install-unsloth-flash-patch`），Phase 2 使用 `Qwen3.8-27B-FP8` 与 `vLLM 0.19.0`。其余原创代码与笔记以 [MIT License](LICENSE) 开源。
