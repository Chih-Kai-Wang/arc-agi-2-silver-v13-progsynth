[English](TECH_ARTICLE_EN.md) | [繁體中文](TECH_ARTICLE_ZH_TW.md) | [简体中文](TECH_ARTICLE_ZH_CN.md) | [日本語](TECH_ARTICLE_JA.md)

# ARC-AGI-2 参赛笔记（#152 / 3,543，银牌）：双环境隔离、沙箱与忍住没换 33.89

10 月 1 日刚提交 ARC Prize 2026 第一版测试的时候，我的分数是 0.00，第二笔也只有 4.58。之后的两个礼拜里，我拿手头的 4B 直接转导模型来回改了十来版，Public LB 一直卡在 29.72 到 30.97 之间，排名大概晃在 #280 到 #310，每天刷新提交页都很虚。

私榜开奖那天，最后结算名次落在了 **第 152 名 / 3,543 队（前 4.29%，银牌）**，主提交 `v13-progsynth-v2` 拿到 Private 29.17（Public 32.22），配第 2 名额 `v8-4b-v2` 的 Private 20.00。把整季提交记录排开对照，能从 #300 左右跳升 150 多名，主要就是把两套打架的运行环境拆干净让程序合成跑完，加上最后一天忍住没去改勾那笔 33.89。

![Private Leaderboard Retention: Program Synthesis vs Pure 4B](../assets/pub_priv_dumbbell.png)

下面所有数字都直接来自 `arc-prize-2026-arc-agi-2` 最终结算页。趋势非常直白：七笔纯 4B 版本在 Private LB 全掉进了 20.00 到 25.42，而四笔 `v13-progsynth` 全稳在 25.97 到 30.00。

| 提交版本 | 做法 | Public | Private | 变化 | 赛前决定 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `v13-progsynth-v2` (`57165541`) | NVARC 4B Pass A + Qwen3.8-27B | 32.22 | **29.17** | -3.05 | 选定第 1 名额（#152 银牌） |
| `v13-progsynth-v2` r2 (`57214357`) | `v2` 确定性重跑 | 32.22 | **30.00** | -2.22 | 未勾选的同代码重跑版 |
| `v13-progsynth-v5-rs16` (`57828532`) | 同代码换种子＋固定 `conc=16` | 33.89 | 27.78 | -6.11 | 拒选（+1.67 <= 2.4 pp 噪声带） |
| `v13-progsynth-v4-c96` (`57301011`) | 收紧推理长度上限 | 29.03 | 25.97 | -3.06 | 拒选（E6 离线检查持平） |
| `fork-boyko-v1` (`57871700`) | 公开 Boyko V22 fork + D4 | 30.56 | 25.42 | -5.14 | 拒选（未过 32.22 铜线） |
| `v9-4b-v2` (`56917114`) | 纯 4B NVARC 调参 | 29.72 | 24.86 | -4.86 | 早期基线 |
| `v11-4b-v1` (`57001190` / `57064408`) | 纯 4B NVARC 多批 | 30.56 / 28.89 | 24.17 / 23.33 | -6.39 / -5.56 | 早期基线 |
| `fork-perfpatch-v1` (`57122419`) | 公开 perfpatch 原样 fork | 30.14 | 20.83 | -9.31 | 私榜跌得最重的一笔 |
| `v8-4b-v2` (`56864814`) | 纯 4B NVARC（r2 22.08, r3 24.17） | 30.97 | 20.00 | -10.97 | 选定第 2 名额对冲 |
| `sota-v1` (`56761143`) | 初期网格基线 | 4.58 | 2.36 | -2.22 | 第 2 天基线 |

## 在单本 Notebook 里硬拆两套 Python 环境

NVARC（`sorokin/qwen3_4b_grids15_sft139`）在公开榜停在 30–31 以后，Pass B 的性价比已经很低。我通过 `ARC_V8_PASS_B_MIN_SECONDS` 让 `assemble.py` 收完 Pass A 就关掉 Pass B，把剩下的 L4 时间留给 `Qwen3.8-27B-FP8` 直接生成 Python `transform(grid)`。

在断网 Kaggle Notebook（`enable_internet: false`）里同时塞进 Python 3.11（NVARC + Unsloth）与 Python 3.12（`vLLM 0.19.0`）只能彻底隔离。`tools/build.py` 和 `src/v13_llm.py` 让两套环境完全不见面：

![v13-progsynth Two-Phase Hybrid Runtime](../assets/architecture_pipeline.png)

Phase 2 按 Pass A 置信度由低到高排队（unsure-first），让 27B 先解决 4B 没把握的题。为防止大模型在 27 小时无人重跑里写死循环或刷爆内存，`src/progsynth.py` 把每一段候选代码都关进单独 `python -I` 子进程：

```python
for lim, val in ((RLIMIT_AS, 2 << 30), (RLIMIT_CPU, 20), (RLIMIT_FSIZE, 10 << 20)):
    resource.setrlimit(lim, (val, val))
real = os.fdopen(os.dup(1), "w")
null = open(os.devnull, "w")
os.dup2(null.fileno(), 1)
os.dup2(null.fileno(), 2)
```

只有通过 100% 训练对的程序才会进入 `src/v13_merge.py`（跳过 `PLACEHOLDER = [[0]]`），按多数决排序并于 `--end-time` 前每题原子更新 `submission.json`（`os.replace`）。前置校验若失败就安静退出，保留 Pass A 结果不动。

## 为什么最后没勾选那笔 33.89

10 月 31 日（离截止还剩一天），`v13-progsynth-v5-rs16`（`57828532`）在 Public LB 跑出了 33.89，比 `v2` 的 32.22 高出 +1.67 pp。跑的是完全一样的程序，只换了一组随机种子并固定并发 16（`--conc-fixed 16`）。看着复选框心里确实很难不动摇。

但十月中旬我统计过同代码在 Public LB 重跑的波动（`v8` r1–r3、`v11` r1–r2），样本标准差实测就有 0.90 pp（`df = 3`）。加上 27B 采样只会把方差拉大，看后期分数前我定好了保守下限 `sigma >= 1.2 pp`（2.4 pp 噪声带），第 1 名额只认预登记的 6 格离线评估（`keys30`：30 题 × 2 重复 × 3 折＝180 次运行，`v2` 原始 8.278／调整 7.753）。

![Public vs Private Score and Pre-Registered Noise Band](../assets/public_vs_private_scatter.png)

加上在 `v5-rs16` 的开发 run 里，原始吞吐比看似 1.299，换算成稳态斜率归一化后只剩 1.181 / 1.203（对 `v2` 预期差变成 -0.028）。+1.67 pp 又正好落在 2.4 pp 噪声带里，最后我关掉标签页忍住没换。开奖后 `v5-rs16` Private 掉到 27.78，`v2` 稳住 29.17（多保住 +1.39 pp）。

## 没走通的方案和一次失误

用 `--force-at`（`v3`）强行截断思考催交答案，在对齐好的 `keys30` 6 格重放里从 `v2` 的 8.778 掉到了 7.111，直接取消没交。降思考深度换两轮 traceback 修复（`src6` C2）离线实测也只拿了 6.778（`v2` 为 7.753）；碰上难点题，第一遍把规则想对远比写错再修有效。

最可惜的失误是把纯 4B 的 `v8-4b-v2` 留在第 2 名额。当时 Public LB 上 30.97 和 32.22 看起来挺近，拿它做低相关 `E[max]` 对冲还说得过去；可私榜开奖纯 4B 掉到 20.00、`v13` 全在 26–30，两边压根不在一个分段里。重选我肯定留给另一组种子的 `v13-progsynth`。

## 算力花销和 AI 工具的真实用法

L4 限时与 TTT 原理其他讨论讲得很全了，我只补自己的实账数字：

- Kaggle 免费内置 4xL4 配额：全赛季 20 次已结算运行共 75.1 GPU 小时（单次 `v13` dev run 约 13.5–13.8k GPU 秒），另加隐藏重跑。
- 外部云端（GCP L4 免费试用抵用金）：整个月累计 $37.89 美元，只用来跑 `keys30` 多格离线验证与测速。
- 自建训练／微调集群：$0；本地只有一台不带 NVIDIA GPU 的笔记本。

比 GPU 小时数更卡人的是 Kaggle 同一时间只允许一笔提交排队出分（约 27–33 小时一轮），废掉一笔就多等一天多。

手里没显卡反而让我先做出了 `tests/fake_vllm.py` 这支 3 秒跑完的纯 CPU 模拟服务器，每次改动先在本地测完断流抢救和沙箱越权，不去烧两小时 Kaggle commit。途中还踩过一个很写实的坑：`v13_llm.py` 在 `wait_ready()` 里面才写 `import requests` 且外面套了宽泛的 `except`，某个环境忘装 `requests` 时，模拟服务就这么一声不吭地卡到超时，我冤枉进程隔离半天才查出只是缺包。之后我在 `tests/test_v13.py` 塞进连打 300 万行 `print`、`os.fork()` 与 `open('pwned.txt', 'w')` 的压测，确认稳了才开过夜重跑。

修改提交链路（`build.py`、`progsynth.py`、`v13_llm.py`）和选型统计时，我都另外找不同模型家族盲审一轮，免得同家模型自己夸自己。这套做法提前抓出 `progsynth.py` 缺少 stdio 隔离、发现 `build.py` 切配置漏包 SHA-256 清单的 bug，也在定案前点出确定性重跑（`v2 r1`/`r2`）没有独立自由度、算 0.90 pp 变异性只能记作 `n = 1`。预登记同样能防住大模型迎合偏置：半夜两点把 33.89 扔给聊天模型问要不要改选，它多半会编几段理由赞成，先把 2.4 pp 门框写死才能让决定只看数字。

`tests/test_v13.py` 里还留着检查 `open('pwned.txt', 'w')` 有没有污染目录的测试。每次回头看见没勾的 `v2 r2` 在私榜拿 30.00、`v8` 只有 20.00 还是会乐一下自己，不过花 $37.89 试用金抱回 #152 银牌已经很值了。
