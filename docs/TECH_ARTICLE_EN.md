[English](TECH_ARTICLE_EN.md) | [繁體中文](TECH_ARTICLE_ZH_TW.md) | [简体中文](TECH_ARTICLE_ZH_CN.md) | [日本語](TECH_ARTICLE_JA.md)

# ARC-AGI-2 Notes (#152 / 3,543, Silver): Two Python Runtimes, a Sandbox, and Skipping 33.89

On October 1, my first submission to ARC Prize 2026 scored 0.00. The second scored 4.58. For roughly two weeks after that, every 4B direct transduction run I tried bounced between 29.72 and 30.97 on Public LB, hovering near #280–#310 and never quite looking safe for bronze.

When private scores opened, `v13-progsynth-v2` landed at **#152 out of 3,543 teams (Top 4.29%, Silver Medal)** with 29.17 Private (32.22 Public), paired with `v8-4b-v2` at 20.00 Private. Looking over the full table, climbing 150+ places came down to keeping two incompatible inference stacks isolated and refusing to chase a noisy score on the last day.

![Private Leaderboard Retention: Program Synthesis vs Pure 4B](../assets/pub_priv_dumbbell.png)

Every number in the table below comes directly from finalized submissions on `arc-prize-2026-arc-agi-2`. Notice the clean split: all seven pure-4B runs fell into 20.00–25.42 on Private LB, while all four `v13-progsynth` variants stayed between 25.97 and 30.00.

| Submission | Variant | Public | Private | Change | Pre-Close Decision |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `v13-progsynth-v2` (`57165541`) | NVARC 4B Pass A + Qwen3.8-27B | 32.22 | **29.17** | -3.05 | Selected Slot #1 (#152 Silver) |
| `v13-progsynth-v2` r2 (`57214357`) | Deterministic rerun of `v2` | 32.22 | **30.00** | -2.22 | Unselected rerun of same build |
| `v13-progsynth-v5-rs16` (`57828532`) | Fresh seed + fixed `conc=16` | 33.89 | 27.78 | -6.11 | Rejected (+1.67 <= 2.4 pp band) |
| `v13-progsynth-v4-c96` (`57301011`) | Tighter generation cap | 29.03 | 25.97 | -3.06 | Rejected via E6 offline check |
| `fork-boyko-v1` (`57871700`) | Public Boyko V22 fork + D4 | 30.56 | 25.42 | -5.14 | Rejected (< 32.22 bronze bar) |
| `v9-4b-v2` (`56917114`) | Pure 4B NVARC tuning | 29.72 | 24.86 | -4.86 | Earlier baseline |
| `v11-4b-v1` (`57001190` / `57064408`) | Pure 4B NVARC multi-batch | 30.56 / 28.89 | 24.17 / 23.33 | -6.39 / -5.56 | Earlier baseline |
| `fork-perfpatch-v1` (`57122419`) | Public stock perfpatch fork | 30.14 | 20.83 | -9.31 | Worst private shakeup |
| `v8-4b-v2` (`56864814`) | Pure 4B NVARC (r2 22.08, r3 24.17) | 30.97 | 20.00 | -10.97 | Selected Slot #2 hedge |
| `sota-v1` (`56761143`) | Early grid baseline | 4.58 | 2.36 | -2.22 | Day-2 baseline |

## Splitting One Notebook Into Two Python Runtimes

Once NVARC (`sorokin/qwen3_4b_grids15_sft139`) flattened near 30–31 on Public LB, running Pass B stopped paying back its GPU time. I turned Pass B off with `ARC_V8_PASS_B_MIN_SECONDS` right after `assemble.py` finished Pass A and gave the rest of the L4 clock to `Qwen3.8-27B-FP8` synthesizing Python `transform(grid)` functions.

Wiring both into an offline Kaggle notebook (`enable_internet: false`) was messy because NVARC needed Python 3.11 + Unsloth/Transformers while `vLLM 0.19.0` wanted Python 3.12 and a newer wheelhouse. So `tools/build.py` and `src/v13_llm.py` never let them touch:

![v13-progsynth Two-Phase Hybrid Runtime](../assets/architecture_pipeline.png)

Phase 2 orders the queue unsure-first using Pass-A confidence so 27B tokens focus on tasks where 4B struggled. To keep an LLM from stalling or spamming disk during a 27-hour blind rerun, `src/progsynth.py` isolates each candidate function inside a fresh `python -I` subprocess:

```python
for lim, val in ((RLIMIT_AS, 2 << 30), (RLIMIT_CPU, 20), (RLIMIT_FSIZE, 10 << 20)):
    resource.setrlimit(lim, (val, val))
real = os.fdopen(os.dup(1), "w")
null = open(os.devnull, "w")
os.dup2(null.fileno(), 1)
os.dup2(null.fileno(), 2)
```

Only 100%-train-verified outputs move into `src/v13_merge.py`, which filters out `PLACEHOLDER = [[0]]`, ranks valid grids by vote count, and atomically overwrites `submission.json` (`os.replace`) before `--end-time`. Any setup issue aborts Phase 2 cleanly and leaves Pass A's submission untouched.

## Saying No to 33.89

On October 31, with roughly 24 hours left, `v13-progsynth-v5-rs16` (`57828532`) came back at 33.89 Public (+1.67 pp ahead of `v2`'s 32.22). It ran the exact same code as `v2`, only with fresh seeds and `--conc-fixed 16`. Clicking that checkbox felt almost automatic.

Earlier in October, though, I measured how much identical-code reruns bounced on Public LB (`v8` r1–r3, `v11` r1–r2) and got an empirical SD of 0.90 pp (`df = 3`). Adding 27B sampling widens spread further, so before late scores arrived I wrote down a conservative `sigma >= 1.2 pp` floor (2.4 pp for 2 sigma) and tied Slot #1 strictly to our pre-registered 6-cell offline benchmark (`keys30`: 30 tasks x 2 reps x 3 folds = 180 runs, where `v2` scored 8.278 raw / 7.753 adjusted).

![Public vs Private Score and Pre-Registered Noise Band](../assets/public_vs_private_scatter.png)

On its dev kernel, `v5-rs16`'s raw throughput ratio of 1.299 normalized down to 1.181 / 1.203 under steady-state slope (-0.028 expected delta against `v2`). With +1.67 pp inside the 2.4 pp band, I left `v2` checked. Private LB dropped `v5-rs16` -6.11 pp to 27.78 while `v2` held 29.17 (+1.39 pp saved).

## Failed Experiments and One Bad Slot-2 Call

Budget forcing (`v3` `--force-at`) cut reasoning chains early to force a final grid, which dropped matched `keys30` replay from 8.778 (`v2`) down to 7.111. Lower effort with 2-round traceback repair (`src6` C2) also scored worse offline (6.778 adjusted vs 7.753); on ARC puzzles, spending tokens upfront to find the right rule mattered much more than patching bugs later.

My clearest mistake was keeping pure-4B `v8-4b-v2` in Slot #2. On Public LB, 30.97 vs 32.22 looked close enough for an uncorrelated `E[max]` hedge. On Private LB (20.00 vs 29.17), pure 4B fell far below `v13` and offered zero protection. A second `v13-progsynth` seed belonged there instead.

## Compute Budget & Practical Notes on AI Tools

Generic 4xL4 limits and TTT loops are covered elsewhere, so here is my actual compute log across the month:

- Kaggle built-in 4xL4 quota: 75.1 GPU hours across 20 settled commit/dev runs (~13.5–13.8k GPU seconds per `v13` dev run), plus hidden evaluation reruns.
- External cloud (GCP L4 trial credits): $37.89 total for offline `keys30` validation and timing probes.
- Custom training / A100-H100 clusters: $0. All local dev ran on a laptop with no NVIDIA GPU.

Kaggle's 1-active-submission queue (~27–33 hours per rerun) dictated our pace far more than GPU hours: one wasted submit cost over a full day of waiting.

Working without a local GPU turned out to help my AI workflow. Instead of letting coding agents burn 2-hour Kaggle commits on typos, we built `tests/fake_vllm.py`, an in-process OpenAI-compatible stub server running in ~3 seconds on CPU. One real bug proved why: `v13_llm.py` did `import requests` inside `wait_ready()` caught by a broad `except`, so a missing `requests` package in one virtualenv made the stub hang silently while I spent ages blaming subprocess sockets. Once fixed, I kept stress tests in `tests/test_v13.py` (3M print flood, `os.fork()`, `open('pwned.txt', 'w')`) so overnight reruns stayed safe.

For launch code (`build.py`, `progsynth.py`, `v13_llm.py`) and selection math, I ran blind reviews through a second unrelated model family. That caught missing stdio/cwd isolation, caught a `build.py` SHA-256 manifest-bundling omission on alternate profiles, and caught that deterministic reruns (`v2 r1`/`r2`) count as `n = 1` instead of inflating df in our 0.90 pp SD estimate. Pre-registration was equally useful against LLM agreement bias: asking almost any chat model at 2 AM whether to pick a fresh 33.89 Public score gets an enthusiastic yes unless the 2.4 pp rule is already locked in.

Yes, `tests/test_v13.py` still checks `open('pwned.txt', 'w')`, and seeing unselected `v2 r2` hit 30.00 Private while `v8` got 20.00 still stings slightly. Either way, #152 silver on $37.89 of trial credits is a trade I'll take any day.
