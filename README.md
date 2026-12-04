[English](README.md) | [繁體中文](README.zh-TW.md) | [简体中文](README.zh-CN.md) | [日本語](README.ja.md)

# ARC-AGI-2 — #152 / 3,543 (Silver Medal, `v13-progsynth`)

Code release and notes for ARC Prize 2026 (`arc-prize-2026-arc-agi-2`), finishing **#152 out of 3,543 teams (Top 4.29%, Silver Medal)** with `v13-progsynth-v2` scoring 29.17 Private (32.22 Public; unselected deterministic rerun `v2 r2` scored 30.00 Private) alongside `v8-4b-v2` (20.00 Private). Total external cloud spend was $37.89 in GCP L4 trial credits plus 75.1 built-in Kaggle GPU hours across 20 runs ($0 custom pretraining).

- Kaggle Solution Writeup (English): [`docs/KAGGLE_WRITEUP_EN.md`](docs/KAGGLE_WRITEUP_EN.md)
- Full Notes: [English](docs/TECH_ARTICLE_EN.md) | [繁體中文](docs/TECH_ARTICLE_ZH_TW.md) | [简体中文](docs/TECH_ARTICLE_ZH_CN.md) | [日本語](docs/TECH_ARTICLE_JA.md)

## Why `v13-progsynth` Helped on Private LB

All seven pure-4B NVARC variants (`sft139` runs and public forks) landed between 20.00 and 25.42 on Private LB despite scoring 28.89–30.97 on Public LB. Switching off NVARC Pass B (`ARC_V8_PASS_B_MIN_SECONDS`) and using the remaining L4 clock for `Qwen3.8-27B-FP8` Python program synthesis kept all four `v13-progsynth` variants between 25.97 and 30.00 on Private LB.

Before late scores arrived, I tied Slot #1 selection strictly to a pre-registered 6-cell offline benchmark (`keys30`, 180 runs) and treated any single Public LB difference inside a 2.4 pp band (conservative 2 sigma from empirical rerun SD 0.90 pp, `df = 3`) as noise. Leaving `v5-rs16` unchecked at 33.89 Public (+1.67 pp) avoided dropping to 27.78 Private (-1.39 pp below `v2`).

![Public vs Private LB and Noise Band](assets/public_vs_private_scatter.png)

## Architecture

Phase 1 (NVARC 4B, Python 3.11 + Unsloth/Transformers) and Phase 2 (`Qwen3.8-27B-FP8`, Python 3.12 + `vLLM 0.19.0`) run in two isolated Python virtualenvs inside one offline Kaggle notebook (`enable_internet: false`):

![v13-progsynth Two-Phase Hybrid Runtime](assets/architecture_pipeline.png)

Phase 2 prioritizes unsure tasks first (`src/v13_llm.py`), executes candidate `transform(grid)` functions in isolated `python -I` subprocesses (`src/progsynth.py`), and atomically updates `submission.json` per verified task via majority vote (`src/v13_merge.py`, skipping `PLACEHOLDER = [[0]]`).

## Final Verified Scores

| Submission | Variant | Public | Private | Pre-Close Decision |
| :--- | :--- | :---: | :---: | :--- |
| `v13-progsynth-v2` (`57165541`) | NVARC 4B Pass A + Qwen3.8-27B | 32.22 | **29.17** | Selected Slot #1 (#152 Silver) |
| `v13-progsynth-v2` r2 (`57214357`) | Deterministic rerun of `v2` | 32.22 | **30.00** | Unselected rerun of same build |
| `v13-progsynth-v5-rs16` (`57828532`) | Fresh seed + `conc=16` | 33.89 | 27.78 | Rejected (+1.67 <= 2.4 pp band) |
| `v13-progsynth-v4-c96` (`57301011`) | Tighter generation cap | 29.03 | 25.97 | Rejected via E6 offline check |
| `fork-boyko-v1` (`57871700`) | Public Boyko V22 fork | 30.56 | 25.42 | Rejected (< 32.22 bar) |
| `v9-4b-v2` (`56917114`) | Pure 4B NVARC tuning | 29.72 | 24.86 | Pure transduction baseline |
| `v11-4b-v1` (`57001190` / `57064408`) | Pure 4B NVARC multi-batch | 30.56 / 28.89 | 24.17 / 23.33 | Pure transduction baseline |
| `fork-perfpatch-v1` (`57122419`) | Public stock perfpatch fork | 30.14 | 20.83 | Worst shakeup drop |
| `v8-4b-v2` (`56864814`) | Pure 4B NVARC (r2 22.08, r3 24.17) | 30.97 | 20.00 | Selected Slot #2 hedge |
| `sota-v1` (`56761143`) | Early grid baseline | 4.58 | 2.36 | Day-2 baseline |

## Repository Layout & Running Offline Tests

```text
├── README.md / README.zh-TW.md / README.zh-CN.md / README.ja.md
├── assets/               # Architecture diagram & Public/Private charts
├── docs/                 # KAGGLE_WRITEUP_EN.md & 4-language TECH_ARTICLE_*.md
├── src/                  # Phase 1 NVARC + Phase 2 vLLM/Sandbox/Merge modules
├── tools/                # build.py, audit_v13.py, make_figures.py
└── tests/                # fake_vllm.py, test_v13.py, test_build_manifest.py
```

```bash
pytest tests/ -v
KAGGLE_USERNAME=your-handle python tools/build.py arc-2026-v13-progsynth-v2
```

No competition datasets, weights, or credentials are included (see `PRIVACY_AUDIT.md`). Phase 1 derives from open-source NVARC (`sorokin/qwen3_4b_grids15_sft139`, `sorokin/pip-install-unsloth-flash-patch`) and community vLLM wheels; Phase 2 uses `Qwen3.8-27B-FP8` with `vLLM 0.19.0`. Original code and docs are under [MIT License](LICENSE).
