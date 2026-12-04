# #152 Silver Medal Solution (v13-progsynth): Hybrid NVARC + Verified Program Synthesis

Thanks to the ARC Prize organizers and everyone who shared baselines and offline wheelhouses during the competition, especially the NVARC (`sft139`) contributors and the Qwen team.

Going into private leaderboard reveal, I honestly expected to land around #280–#310 and hope bronze held. My final selected score finished at **#152 / 3,543 (Top 4.29%, Silver Medal)** with 29.17 Private on `v13-progsynth-v2` (32.22 Public), paired with `v8-4b-v2` at 20.00 Private (30.97 Public). An unselected deterministic rerun of `v2` (`v2 r2`) scored 30.00 on Private.

## What Actually Helped on Private LB

Pure 4B direct transduction (`sorokin/qwen3_4b_grids15_sft139`) solved a solid baseline fast, so I spent my first two weeks tuning 4B runs and testing public forks. On Public LB they sat nicely between 28.89 and 30.97. Once Private LB opened, all seven pure-4B submissions dropped into 20.00–25.42.

To break past that ceiling inside the 12-hour L4 limit, I turned off NVARC Pass B (`ARC_V8_PASS_B_MIN_SECONDS`) right after `assemble.py` finished Pass A and gave the remaining clock to `Qwen3.8-27B-FP8` writing Python `transform(grid)` functions. All four `v13-progsynth` variants stayed between 25.97 and 30.00 on Private LB.

![Private Leaderboard Retention: Program Synthesis vs Pure 4B](../assets/pub_priv_dumbbell.png)

## Inside v13-progsynth

Packing both stacks into a single offline Kaggle notebook (`enable_internet: false`) was messy because NVARC needed Python 3.11 + Unsloth/Transformers while `vLLM 0.19.0` wanted Python 3.12 and a separate wheelhouse. Rather than breaking Phase 1 by touching its packages, `tools/build.py` and `src/v13_llm.py` run two completely isolated virtualenvs:

![v13-progsynth Two-Phase Hybrid Runtime](../assets/architecture_pipeline.png)

Phase 2 prioritizes tasks unsure-first using NVARC Pass-A confidence so 27B tokens focus on hard tasks. Because I did not want an LLM spamming disk or hanging a 27-hour blind rerun, `src/progsynth.py` isolates every candidate `transform(grid)` in a fresh `python -I` subprocess:

```python
for lim, val in ((RLIMIT_AS, 2 << 30), (RLIMIT_CPU, 20), (RLIMIT_FSIZE, 10 << 20)):
    resource.setrlimit(lim, (val, val))
real = os.fdopen(os.dup(1), "w")
null = open(os.devnull, "w")
os.dup2(null.fileno(), 1)
os.dup2(null.fileno(), 2)
```

Only programs matching 100% of training pairs enter `src/v13_merge.py` (skipping `PLACEHOLDER = [[0]]`). Verified grids (`1x1`–`30x30`, ints `0–9`) are ranked by vote count (ties by first verified) and written atomically to `submission.json` before `--end-time`. Any Phase 2 setup issue exits cleanly and leaves Pass A intact.

## Saying No to a 33.89 Score on Day 30

On October 31, one day before close, `v13-progsynth-v5-rs16` scored 33.89 Public (+1.67 pp over `v2`'s 32.22). It ran the exact same code as `v2`, only with fresh seeds and `--conc-fixed 16`. Staring at that checkbox with 24 hours left, I badly wanted to switch it into Slot #1.

Earlier in October, though, I measured within-family rerun variance across `v8` (r1–r3) and `v11` (r1–r2) and got an empirical SD of 0.90 pp (`df = 3`). Adding 27B sampling randomness widens variance further, so before late scores arrived I set a conservative `sigma >= 1.2 pp` floor (2.4 pp band for 2 sigma) and locked Slot #1 to our pre-registered 6-cell offline benchmark (`keys30`: 30 tasks x 2 reps x 3 folds = 180 runs, where `v2` scored 8.278 raw / 7.753 adjusted).

![Public vs Private Score and Pre-Registered Noise Band](../assets/public_vs_private_scatter.png)

Even on its dev run, `v5-rs16`'s raw throughput ratio (1.299) normalized down to 1.181 / 1.203 under steady-state slope (-0.028 expected delta). With +1.67 pp sitting cleanly inside the 2.4 pp band, I left `v2` selected. On Private LB, `v5-rs16` fell -6.11 pp to 27.78 while `v2` held 29.17 (+1.39 pp saved).

| Submission | Variant | Public | Private | Pre-Close Decision |
| :--- | :--- | :---: | :---: | :--- |
| `v13-progsynth-v2` (`57165541`) | NVARC Pass A + Qwen3.8-27B | 32.22 | **29.17** | Selected Slot #1 (#152 Silver) |
| `v13-progsynth-v2` r2 (`57214357`) | Deterministic rerun of `v2` | 32.22 | **30.00** | Unselected rerun of same build |
| `v13-progsynth-v5-rs16` (`57828532`) | Fresh seed + `conc=16` | 33.89 | 27.78 | Rejected (+1.67 <= 2.4 pp band) |
| `v13-progsynth-v4-c96` (`57301011`) | Tighter generation cap | 29.03 | 25.97 | Rejected (offline adj flat) |
| `fork-boyko-v1` (`57871700`) | Public Boyko V22 fork + D4 | 30.56 | 25.42 | Rejected (< 32.22 bronze bar) |
| `v9-4b-v2` (`56917114`) | Pure 4B NVARC | 29.72 | 24.86 | Pure transduction baseline |
| `v11-4b-v1` (`57001190`) | Pure 4B NVARC multi-batch | 30.56 | 24.17 | Pure transduction baseline |
| `fork-perfpatch-v1` (`57122419`) | Public stock perfpatch fork | 30.14 | 20.83 | Severe private drop |
| `v8-4b-v2` (`56864814`) | Pure 4B NVARC (r2 22.08, r3 24.17) | 30.97 | 20.00 | Selected Slot #2 hedge |
| `sota-v1` (`56761143`) | Early grid baseline | 4.58 | 2.36 | Day-2 baseline |

## What Didn't Work

Budget forcing (`v3` `--force-at`) cut reasoning chains short to emit an early answer, dropping matched `keys30` replay from 8.778 (`v2`) to 7.111. Lower effort paired with 2-round traceback repair (`src6` C2) also hurt offline (6.778 adjusted vs 7.753); getting the transformation rule right upfront mattered far more than patching runtime errors later.

My clearest mistake was keeping `v8-4b-v2` in Slot #2. On Public LB, 30.97 vs 32.22 looked close enough for an uncorrelated `E[max]` hedge. On Private LB (20.00 vs 29.17), pure 4B was in a completely lower band and offered zero insurance. Another `v13-progsynth` seed belonged there.

## Compute Used & Notes on AI Tools

Generic L4 limits and TTT loops are well covered elsewhere, so here is just my actual compute log:

- Kaggle built-in 4xL4 quota: 75.1 GPU hours across 20 settled runs (~13.5–13.8k GPU seconds per `v13` dev run), plus hidden reruns.
- External cloud (GCP L4 trial credits): $37.89 total across the month for offline `keys30` validation and latency checks.
- Custom training / A100-H100 clusters: $0. Local dev ran on a laptop with no NVIDIA GPU.

With only one active submission allowed in Kaggle's 27–33 hour scoring queue, every bad push cost over a day. Having no local GPU pushed us to build `tests/fake_vllm.py`, an in-process OpenAI-compatible stub server that runs on CPU in ~3 seconds before touching Kaggle. One bug reminded me why: `v13_llm.py` had an inline `import requests` inside `wait_ready()` caught by a broad `except`, so a missing package silently looked like a hung server until I checked the environment instead of blaming subprocesses. Afterward I kept deliberate stress tests in `tests/test_v13.py` (3M print flood, `os.fork()`, `open('pwned.txt', 'w')`).

For launch code (`build.py`, `progsynth.py`, `v13_llm.py`) and selection math, I used a second unrelated model family for blind critique. That caught missing stdio/cwd isolation early, flagged a `build.py` manifest-bundling omission on alternate profiles, and caught a statistical error before selection (`v2 r1`/`r2` are deterministic and count as `n = 1`, not independent df). Pre-registration also countered LLM agreement bias: asking almost any chat model at 2 AM whether to switch to a fresh 33.89 score usually gets an enthusiastic yes unless the 2.4 pp rule is already written down.

## Code Release

Sanitized inference code, sandbox tests (`fake_vllm.py` + `test_v13.py`), notebook builder, and gate auditor:

- GitHub: [Chih-Kai-Wang/arc-agi-2-silver-v13-progsynth](https://github.com/Chih-Kai-Wang/arc-agi-2-silver-v13-progsynth)

Still mildly salty that unselected `v2 r2` scored 30.00 Private while `v8` got 20.00, though #152 silver makes up for it.
