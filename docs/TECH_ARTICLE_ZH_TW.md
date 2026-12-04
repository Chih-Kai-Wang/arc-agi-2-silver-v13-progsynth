[English](TECH_ARTICLE_EN.md) | [繁體中文](TECH_ARTICLE_ZH_TW.md) | [简体中文](TECH_ARTICLE_ZH_CN.md) | [日本語](TECH_ARTICLE_JA.md)

# ARC-AGI-2 參賽筆記（#152 / 3,543，銀牌）：雙環境隔離、沙箱與忍住沒換 33.89

10 月 1 日剛送出 ARC Prize 2026 第一版測試的時候，我的分數是 0.00，第二筆也只有 4.58。接下來的兩週裡，我拿手上的 4B 直接轉導模型調了十幾版，Public LB 一直在 29.72 到 30.97 之間打轉，名次卡在 #280–#310 附近，每天看榜單都很難安心。

最後開獎結算停在 **第 152 名 / 3,543 隊（前 4.29%，銀牌）**，主提交 `v13-progsynth-v2` 拿下 Private 29.17（Public 32.22），配第 2 名額 `v8-4b-v2` 的 Private 20.00。回頭把整季提交表排開，能從 #300 左右跳升 150 多名，核心就是把兩套打架的運行環境拆開讓程式合成跑完，加上最後一天忍住沒去換那筆 33.89。

![Private Leaderboard Retention: Program Synthesis vs Pure 4B](../assets/pub_priv_dumbbell.png)

底下所有數字全部直接取自 `arc-prize-2026-arc-agi-2` 最終結算表。趨勢很清楚：七筆純 4B 提交在 Private LB 全掉進 20.00–25.42，而四筆 `v13-progsynth` 全數守在 25.97–30.00。

| 提交版本 | 做法 | Public | Private | 變化 | 賽前決定 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `v13-progsynth-v2` (`57165541`) | NVARC 4B Pass A + Qwen3.8-27B | 32.22 | **29.17** | -3.05 | 選定第 1 名額（#152 銀牌） |
| `v13-progsynth-v2` r2 (`57214357`) | `v2` 確定性重跑 | 32.22 | **30.00** | -2.22 | 未勾選的同碼重跑版 |
| `v13-progsynth-v5-rs16` (`57828532`) | 同碼換種子＋固定 `conc=16` | 33.89 | 27.78 | -6.11 | 拒選（+1.67 <= 2.4 pp 雜訊帶） |
| `v13-progsynth-v4-c96` (`57301011`) | 收緊推論長度上限 | 29.03 | 25.97 | -3.06 | 拒選（E6 離線檢查持平） |
| `fork-boyko-v1` (`57871700`) | 公開 Boyko V22 fork + D4 | 30.56 | 25.42 | -5.14 | 拒選（未過 32.22 銅線） |
| `v9-4b-v2` (`56917114`) | 純 4B NVARC 調參 | 29.72 | 24.86 | -4.86 | 早期基準 |
| `v11-4b-v1` (`57001190` / `57064408`) | 純 4B NVARC 多批 | 30.56 / 28.89 | 24.17 / 23.33 | -6.39 / -5.56 | 早期基準 |
| `fork-perfpatch-v1` (`57122419`) | 公開 perfpatch 原樣 fork | 30.14 | 20.83 | -9.31 | 私榜跌最多的一筆 |
| `v8-4b-v2` (`56864814`) | 純 4B NVARC（r2 22.08, r3 24.17） | 30.97 | 20.00 | -10.97 | 選定第 2 名額避險 |
| `sota-v1` (`56761143`) | 初期網格基準 | 4.58 | 2.36 | -2.22 | 第 2 天基準 |

## 在單一 Notebook 裡硬拆兩套 Python

NVARC（`sorokin/qwen3_4b_grids15_sft139`）公開分停在 30–31 之後，Pass B 的邊際效益就已經很低。我用 `ARC_V8_PASS_B_MIN_SECONDS` 在 `assemble.py` 收完 Pass A 就關掉 Pass B，把剩下的 L4 時間讓給 `Qwen3.8-27B-FP8` 去寫 Python `transform(grid)`。

要在斷網 Kaggle Notebook（`enable_internet: false`）裡同時塞進 Python 3.11（NVARC + Unsloth）與 Python 3.12（`vLLM 0.19.0`）只能徹底隔離。`tools/build.py` 與 `src/v13_llm.py` 讓兩邊完全不見面：

![v13-progsynth Two-Phase Hybrid Runtime](../assets/architecture_pipeline.png)

Phase 2 依 Pass A 信心度由低到高排隊（unsure-first），讓 27B 先解 4B 最沒把握的題。為避免 LLM 寫出來的程式在 27 小時無人重跑裡卡死或刷爆記憶體，`src/progsynth.py` 把每一段候選程式都關進獨立 `python -I` 子行程：

```python
for lim, val in ((RLIMIT_AS, 2 << 30), (RLIMIT_CPU, 20), (RLIMIT_FSIZE, 10 << 20)):
    resource.setrlimit(lim, (val, val))
real = os.fdopen(os.dup(1), "w")
null = open(os.devnull, "w")
os.dup2(null.fileno(), 1)
os.dup2(null.fileno(), 2)
```

只有 100% 通過所有訓練對（含擴增樣本）的程式才會交給 `src/v13_merge.py`，排除 `PLACEHOLDER = [[0]]` 後依多數決合併，並於 `--end-time` 前每過一題原子覆寫 `submission.json`（`os.replace`）。前置檢查沒過就安靜退出，保留 Pass A 結果不動。

## 為什麼最後沒換那筆 33.89

10 月 31 日（離截止剩一天左右），`v13-progsynth-v5-rs16`（`57828532`）在 Public LB 拿了 33.89，比 `v2` 的 32.22 高 +1.67 pp。程式碼跟 `v2` 完全一樣，只換隨機種子與固定並發（`--conc-fixed 16`）。看著提交頁面上的勾選框，手確實很癢。

但我十月中旬量過同碼重跑在 Public LB 的波動（`v8` r1–r3、`v11` r1–r2），樣本標準差實測就有 0.90 pp（`df = 3`）。加上 27B 採樣只會更晃，看後期分數前我就訂好保守下界 `sigma >= 1.2 pp`（2.4 pp 雜訊帶），第 1 名額只看預登記 6 格離線基準（`keys30`：30 題 × 2 重複 × 3 摺＝180 次運行，`v2` 原始 8.278／調整 7.753），單筆公榜沒有贏超過雜訊帶兩倍以上不准換。

![Public vs Private Score and Pre-Registered Noise Band](../assets/public_vs_private_scatter.png)

加上在 `v5-rs16` 開發 run 裡，原始吞吐比看似 1.299，換成穩態斜率正規化後卻降到 1.181 / 1.203（對 `v2` 預期差值 -0.028）。既然 +1.67 pp 落在 2.4 pp 雜訊帶內，最後我關掉分頁沒換。開獎後 `v5-rs16` Private 掉到 27.78，`v2` 停在 29.17，單靠這條規矩多守住 +1.39 pp。

## 沒做起來的實驗與一個判斷失誤

用 `--force-at`（`v3`）強制截斷推理催交答案，在對齊的 `keys30` 6 格重播裡從 8.778 掉到 7.111，直接取消。降思考深度換兩輪 traceback 修錯（`src6` C2）離線也只拿 6.778（`v2` 7.753）；在難一點的 ARC 題目上，第一次就把規則想對遠比寫錯再去修補有效。

最可惜的失誤是第 2 名額放了純 4B 的 `v8-4b-v2`。Public LB 上 30.97 跟 32.22 看起來夠近，留一筆低相關當 `E[max]` 避險似乎合理；但 Private LB 上純 4B 跌到 20.00 而 `v13` 全在 26–30，兩邊分數根本不在同一層級。重選我會把這個位置留給另一組種子的 `v13-progsynth`。

## 算力資源明細與 AI 工具實戰細節

L4 限時和 TTT 基礎其他人都寫過了，這邊只記實際花費：

- Kaggle 免費內建 4xL4 配額：整季 20 次已結算運行共 75.1 GPU 小時（每次 `v13` dev run 約 13.5–13.8k GPU 秒），另加隱藏重跑。
- 外部雲端（GCP L4 免費試用抵用金）：全月合計 $37.89 美元，只用來跑多格 `keys30` 離線評估與計時。
- 自訓模型／A100-H100 叢集：$0；本機就是一台沒有 NVIDIA GPU 的筆電。

真正卡節奏的比 GPU 小時數還致命：Kaggle 一次只能排隊一筆提交（約 27–33 小時出分），送錯一次就多等一天多。

沒顯卡反而讓我先做出 `tests/fake_vllm.py` 這支 3 秒跑完的純 CPU 模擬伺服器，每次改完先在本機測過斷流搶救與沙箱越權，不去燒兩小時 Kaggle commit。中間還踩過一個很真實的坑：`v13_llm.py` 在 `wait_ready()` 裡面才寫 `import requests` 且外層包了寬泛 `except`，某個環境缺 `requests` 時，模擬服務就無聲卡到超時，我冤枉行程隔離半天才發現只是缺套件。之後我在 `tests/test_v13.py` 塞進連打 300 萬行 `print`、`os.fork()` 與 `open('pwned.txt', 'w')` 的壓測，確定穩了才開過夜重跑。

發射路徑（`build.py`、`progsynth.py`、`v13_llm.py`）和選題統計的修改，我都另外找不同模型家族做盲審。這套做法事前抓出了 `progsynth.py` 缺少 stdio 隔離、抓到 `build.py` 切模型設定檔漏包 SHA-256 權重清單的 bug，也在定案前提醒確定性重跑（`v2 r1`/`r2`）沒有獨立自由度、算 0.90 pp 變異只能計作 `n = 1`。預登記同時防住大模型順從偏差：半夜把 33.89 丟給任何聊天模型問要不要改選，它通常很會幫你找理由贊成，先把 2.4 pp 門檻寫死才能讓決定只看數字。

`tests/test_v13.py` 裡還留著檢查 `open('pwned.txt', 'w')` 有沒有汙染目錄的測試。每次看到沒勾到的 `v2 r2` 在私榜拿 30.00、`v8` 只有 20.00 還是會自嘲笑一下，但靠 $37.89 試用金抱回 #152 銀牌已經沒什麼好挑了。
