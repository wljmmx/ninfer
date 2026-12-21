# Qwen4-35B-A3B / Qwen4Exp 六 artifact：长流程稳定性 + 性能对比矩阵（2026-12-21，final2 后修复 build）

> 实测 2026-12-22 00:37–01:20（7e03 build 五变体 + q4native/e2/Flash）+ **02:52–03:02
> ad35a24eb precision 重测**（Asia/Hong_Kong；见 §1.8 addendum）。全部测量都经 `.temp/qsa_stream/bench_mutex.py`
> 串行，GPU 为 RTX 4090 24 GB（空闲约 1.0–1.7 GiB 为 Windows 后台桌面应用占用）；host 63.7 GB。
> 本文件只记录测量，不改任何源码/默认值。

## 0. Build / provenance

- **两次 build 的 provenance（不混合）**：
  - 主表非 precision 行 = `7e03fbb1e`（docs `f94b28e2d`/`bb401e706`，hot-set state machine §250/251 +
    iq3 ensure/upload §247/249），serve exe sha256
    `C692256382CAE0E912941BEC4FC4F64F6B97D37CAE2EF020749215BB1C1B9E5B`（mtime 2026-12-22 00:20:46），
    JSON `exe_sha256 = c6922563…9e5b`。
  - **precision 3 行（4k/32k/262k）已按 final candidate `ad35a24eb` 重测**（§1.8 addendum；只改
    precision selection/startup seed，不改其它变体），serve exe sha256
    `93F6D85138A4AACFC1080E0AE97EB6EE8E97816788BB0F0A29EA50F2CB122378`（mtime 2026-12-22 02:30:51），
    对应 JSON `exe_sha256 = 93f6d851…22378`、`git_head = a75f9db5a…`。其它 5 个变体 / C8 / LMCache
    未在 ad35 上重跑（lead 证明 ad35 仅 precision selection changed）；表中已明确标注。
  **不是** frozen final2 release 的 exe（final2 8C33… 18:48 与旧 7e03 precision 数据另存
  `.temp/stability_ttft/mx/old_final2/`、`mx/old_7e03_precision/`，只作参考，不混入最终表）。
- 每个 `mx_*.json` 都记录 `exe_sha256`、`exe_mtime`、`git_head`、`cmd`、`recipe_env`、`extra_env`。
  脚本：`.temp/stability_ttft/variant_matrix.py`。
- 启动参数（六者共同）：`--host 127.0.0.1 --port 14910 --kv-dtype rk4v4 --max-pending-requests 16
  --controller-mode auto --kv-capacity auto --kv-residency-slack-mib auto --kv-evict auto
  --wddm-evictable-budget --preserve-thinking --default-max-tokens 32 --spec none --draft-tokens 0`。
  未加 `--vision`（text-only）；未开 speculative。C1 = `--max-concurrency 1`；C8 = 8。clean env 只用
  `NINFER_CONTROLLER_RECIPE=1`（Qwen4 三变体；Flash-Next 不设 recipe，因为 controller recipe 只认
  q4native/precision/e2 的 Qwen4 文件名）。所有值未改默认，env 仅 tester 显式给出。
- Qwen4-35B 三变体统一 `--max-context 262144`（才能触发 §230 的 variant-aware recipe；`recipe.applied`
  在各 JSON `state0` 中）。Flash-Next 三变体无 recipe：按 prompt 大小用 `max-context`
  8192 / 33280 / 262144（和 §207 及 flashnext 报告一致，避免 262k 配置只余 ~96 MiB free）。
- context 定义：prompt 字符数 `13500 / 104000 / 875000`（`kv_reuse_test.make_prompt(seed=1)`，与
  `run_wave.py` 同一生成器），实际 prompt tokens 记录在 JSON。4k≈4,039 tok；32k≈31,043 tok；
  262k≈261,559 tok（q4native 口径）。
- **稳定性序列（mode=c1，每个 arm 一个 fresh 进程）**，`max_tokens 32`，temperature 0，seed 123，
  `enable_thinking=false`，stream + usage；每请求间隔 1.5 s：
  1. `prime`：user `P`（冷，预期 prefill）；
  2. `same_prefix`：重复 user `P`（期望 prefix hit）；
  3. `grow_turn2`：真实多轮 `[user P, assistant reply1, user follow-up]`（期望 KV reuse / 增长）；
  4. `grow_turn3`：继续多轮（同上再加一轮）；
  5. `new_suffix`：user `P + "\n\nName one color."`（与 P 共享前缀但不是上次 checkpoint；看是否复用）；
  6. `same_prefix_again`：回到 user `P`（看旧 prefix 是否还在，或已被新 checkpoint 挤掉）。
  所有请求带 `stream_options.include_usage`，记录 HTTP/异常、TTFT（streaming 首内容 token）、wall、
  usage.prompt_tokens/completion_tokens/cached_tokens、reasoning+content sha256 前 16。
  与 `kv_reuse_test.py` 的差别只是不要求 "Reply with OK only"：让输出走满 32-token budget，server
  decode tok/s 才有意义。
- server 指标从 `req# done` 日志 parse：prefill tok/s、decode tok/s、TTFT、total（`ms`/`s` 都处理）；
  streaming TTFT 与 server TTFT 都存 JSON。`host_zero` = `host 0.0%` 慢态窗口数；`hang`=`[hang]` 次数；
  `cuda_error` = cudaError/illegal/CUDA_CHECK/out of memory 等关键字计数。`wddm_free_mib` 来自
  `/control/state.controller.wddm_governor.free_mib`（state0=ready 时，state1=序列后）。
  `free_after_mib` 是启动日志 `[qsa-stream]` 的值。

## 1. 结果总览（7e03fbb1e serve C692…9E5B 为主；**precision 行 = ad35a24eb serve 93F6…22378**）

主表非 precision 的 13 个成功 arm（4k 五个非 precision + 32k 五个非 precision + 262k q4native/q4 e2
+ C8）`exe_sha256 == C692256382CAE0E912941BEC4FC4F64F6B97D37CAE2EF020749215BB1C1B9E5B`；
**precision 4k/32k/262k 三行为 ad35a24eb 重测**（`exe_sha256 == 93F6D85138A4AACFC1080E0AE97EB6EE8E97816788BB0F0A29EA50F2CB122378`：
4k `c1`、32k `c1` 全序列、262k `single`，见 §1.8）。ad35 只改 precision selection（controller-managed
startup seed），其它行未受其影响也未在 ad35 上重跑。
4k 六变体全部 HTTP200 + 32-token 输出；32k 六变体全部完成（ad35 precision：12.65s cold）；262k q4native
全序列完成、q4 e2 与 ad35 precision 单冷完成；C1 数值如下（TTFT 为 streaming 首内容 token；prefill/decode
为 server `req# done` 的 tok/s；`a(b)` = 该请求 TTFT s 与 cached tokens；`ns` = new_suffix）。

### 1.1 4k prompt（prompt≈4,022–4,039 tok；Qwen4 `max_context 262144`+recipe，Flash-Next `8192`）

| artifact | ready s | cold TTFT s | prefill tok/s | decode tok/s | warm TTFT s (cached) | grow2 s | grow3 s | ns s (cached) | again s (cached) | host0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen4 q4native | 8.6 | 1.011 | 4140 | 52.6 | 0.109 (4027) | 0.173 | 0.157 | 0.706 (0) | 0.089 (4027) | 0 |
| Qwen4 precision (**ad35**) | 20.6 | 6.720 | 1030 | 94.6 | 0.175 (4027) | 0.171 | 0.134 | 0.786 (0) | 0.082 (4027) | 1 |
| Qwen4 e2 | 33.2 | 3.434 | 1190 | 56.5 | 0.030 (4027) | 0.398 | 0.364 | 3.210 (0) | 0.075 (4027) | 0 |
| Qwen4Exp IQ3 full | 16.6 | 2.933 | 1940 | 28.8 | 0.166 (4013) | 0.897 | 0.780 | 0.394 (4013) | 0.220 (4013) | 0 |
| Qwen4Exp e2 v5 | 87.3 | 26.360 | 154 | 9.7 | 0.407 (4013) | 1.166 | 1.196 | 0.873 (4013) | 0.458 (4013) | 4 |
| Qwen4Exp native full | 17.2 | 3.709 | 1110 | 15.6 | 0.216 (4013) | 1.237 | 1.061 | 0.601 (4013) | 0.254 (4013) | 0 |

（**ad35 precision 4k 已修**：`new_suffix` 0.786s（此前 7e03 上 218.94s/42 host0）、host0 仅 1、
无 crash；6 请求都 HTTP200/32tok。其它五行为 7e03。native 4k 的 log 还有 60 条
`[preheat] tier fill ... refused: host expert arena: every slot is in flight`，全部发生在 warmup preheat，
非 fatal，请求全 200，`cudaError` 0 条。
Flash-Next 的 `wddm_free=-1` 是 `NINFER_WDDM_GOVERNOR` 未启用（非 recipe 场景），不是负内存。）

### 1.2 32k prompt（prompt≈31,026–31,038 tok；同上配置）

| artifact | ready s | cold TTFT s | prefill tok/s | decode tok/s | warm TTFT s (cached) | grow2 s | grow3 s | ns s (cached) | again s (cached) | host0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen4 q4native | 8.1 | 4.188 | 7450 | 54.1 | 0.105 (31031) | 0.266 | 0.173 | 3.695 (0) | 0.138 (31031) | 0 |
| Qwen4 e2 | 36.2 | 17.166 | 1810 | 54.3 | 0.051 (31031) | 0.449 | 0.446 | 16.939 (0) | 0.099 (31031) | 0 |
| Qwen4Exp IQ3 full | 16.6 | 10.639 | 3190 | 23.2 | 0.195 (31017) | 0.938 | 0.914 | 0.399 (31017) | 0.248 (31017) | 0 |
| Qwen4Exp e2 v5 | 60.1 | 144.575 | 215 | 4.7 | 0.734 (31017) | 1.631 | 1.122 | 0.921 (31017) | 0.489 (31017) | 20 |
| Qwen4Exp native full | 16.6 | 14.333 | 2170 | 20.8 | 0.189 (31017) | 1.063 | 1.067 | 0.537 (31017) | 0.238 (31017) | 0 |
| Qwen4 precision (**ad35**) | 21.1 | 12.646 | 3200 | 89.6 | 0.069 (31031) | 0.217 | 0.159 | 4.968 (0) | 0.104 (31031) | 0 |

- **ad35 precision 32k 已修，完整 C1 序列都完成**：cold 12.646s（3200 tok/s）、warm 0.069s、
  grow2/3 0.217/0.159s、new_suffix 4.968s、again 0.104s、host0=0/hang0（§1.8）。7e03 上该
  32k `single` 冷请求曾 >10min 无进展（113 host0、hang3）被 kill，旧证据在
  `mx/old_7e03_precision/`；见 §1.8 addendum。
- e2 v5 32k 有 20 个 host 0.0% 窗口、3 次 `[hang]`，但最终 6 请求全 200（prime 144.6s，warm 0.7s）。
- native 32k 仍有 61 条 preheat arena refusal，非 fatal。

### 1.3 262k prompt（≈261,554 tok；Qwen4 q4native 全序列；q4 e2 单冷 + **ad35 precision 单冷**）

| artifact | ready s | cold TTFT s | prefill tok/s | decode tok/s | warm s (cached) | grow2 s | grow3 s | ns s | again s (cached) | host0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen4 q4native | 8.1 | 34.083 | 7690 | 52.1 | 0.149 (261547) | 0.328 | 0.234 | 33.592 (0) | 0.193 (261547) | 0 |
| Qwen4 e2（single） | 37.1 | 148.883 | 1760 | 53.4 | — | — | — | — | — | 0 |
| Qwen4 precision (**ad35 single**) | 19.1 | 206.880 | 1280 | 80.1 | — | — | — | — | — | 0 |

- q4native 262k 的 same_prefix 复用、grow2/3 多轮（cached 261547/261635）都命中；
  new_suffix 是真正新 cold（cached 0 / 33.59s），**之后 same_prefix_again 重新命中**（cached 261547，
  0.193s；早期 final2 build 上它曾 cached0/52.5s，本轮 final build 没有复现丢失 —— 仅记录本 build 结果）。
- e2 262k 只做了一次 `mode=single` cold（148.88s，prefill 1760 tok/s）；warm/grow 未测。
- **ad35 precision 262k single cold 完成**：206.88s（server TTFT 206.9，prefill 1280 tok/s，decode 80.1，
  host0=0；lead/c1 另记 210.52s/210.88s，同量级）。7e03 上它 >10min 未完成并终止；ad35 的
  precision startup seed prior 让这条成为可完成；warm/grow 未测。
- 三个 Flash-Next 的 262k prompt 未跑：Flash-Next 262k 需 `max_context=262144`，
  §flashnext-perf 报告已知 streamed-QSA 后 `free_after_mib≈96` 且 ≥20min prefill，不是可用配置
  （本轮未重复烧 20min；没把它算作通过或失败性能）。

### 1.4 C8（4k）与 prefix 复用要点

- **Qwen4 q4native C8 4k**：ready 11.6s；两波各 8 lane 全部 200/32tok，wave1 wall **9.57s**，
  wave2 wall **8.56s**（16/16 请求）；16 个 server 请求 prefill 3610–5550（mean 4941）tok/s，
  decode 24.8–84.9（mean 42.4）tok/s，TTFT 1.2–8.6s；prompt sum 65,388 → 3,607 tok/s
  含 wave wall。**wave2 的 8 lane cached 全为 0**（同 prompt 没命中 KV prefix）：C8 下本窗口没有
  观察到 prefix reuse；没有错误/hang。只有 q4native 做了 C8；其它变体未做 C8。
- prefix 复用（C1）很显著：q4native 4k 1.011→0.109s，32k 4.188→0.105s，262k 34.083→0.149s
  （cached 261,547/261,554=99.997%）；q4 e2 4k 3.434→0.030s，32k 17.166→0.051s；
  Flash IQ3 4k 2.933→0.166s，32k 10.639→0.195s；Flash e2 26.360→0.407s / 144.575→0.734s；
  native 3.709→0.216s / 14.333→0.189s。多轮 grow2/grow3 均复用（TTFT 0.17–1.2s 级；
  precision 的 grow2 4.7s 是被慢态拖慢）。
- `new_suffix`（P+新问句）与 `same_prefix_again`：Qwen4 三变体的 new_suffix 都 cached=0
  （Qwen4 的 tokenizer/template 下整段 P 的 checkpoint 不在这个新 prompt 的匹配 frontier；=§183 已有结论）；
  Flash-Next 的 new_suffix cached=4013/31017（它命中了 P 的前缀）。所有六个变体的
  same_prefix_again 都重新命中（Qwen4 与 Flash-Next 均如此，见上表）。

### 1.5 内存 / free（ready 时快照；单位 MiB，host free 为 GB）

| artifact / context | ready s | GPU used (nvidia-smi) | wddm_free0 | free_after log | host free (GB) | 备注 |
|---|---:|---:|---:|---:|---:|---|
| q4native 4k | 8.6 | 23,057 | 1310 | 1431 | 22.35 | governor off/inactive |
| precision 4k (**ad35**) | 20.6 | 23,283 | 234 | **0.0** | 12.63 | **wddm active, pool_shrinks=1**（seed prior；shrink floor→17807） |
| precision 32k (**ad35**) | 21.1 | 23,247 | 234 | **0.0** | 12.56 | wddm active, pool_shrinks=1 |
| precision 262k single (**ad35**) | 19.1 | 23,347 | 228 | **0.0** | 12.76 | wddm active, pool_shrinks=1 |
| q4 e2 4k | 33.2 | 22,922 | 957 | — | 38.68 | |
| q4 e2 32k | 36.2 | 22,891 | 935 | — | 45.45 | |
| q4 e2 262k single | 37.1 | 22,838 | 950 | — | 44.96 | |
| q4native 32k | 8.1 | 23,057 | 1278 | 1392 | 22.37 | |
| q4native 262k | 8.1 | 23,057 | 1312 | 1426 | 22.44 | |
| Qwen4Exp IQ3 4k / 32k | 16.6 / 16.6 | 23,223 / 23,399 | (governor n/a) | — | 17.87 / 24.59 | |
| Qwen4Exp e2 4k / 32k | 87.3 / 60.1 | 22,673 / 22,886 | — | — | **2.20 / 1.56** | 118GB artifact, host nearly full |
| Qwen4Exp native 4k / 32k | 17.2 / 16.6 | 23,354 / 23,041 | — | — | 21.61 / 20.89 | preheat arena refusals 60 / 61 |
| q4native C8 4k | 11.6 | 22,610 | 1212 | 1319 | 18.42 | |

GPU 总量 24,564 MiB；开始前空载 used 834–1,381 MiB（Windows 桌面应用）。所有测量都单次 run
（不是多次均值），窗口内 WDDM 时钟由 c1-decode 记录过 600–1500 MHz vs 2865 MHz 波动；所以表的
用途是**同窗口同 build 的相对比较 + 可行性/慢态/失败边界**，不是高置信 benchmark 均值。
Qwen4 recipe 的 WDDM governor 在 q4native/e2 是 inactive（state0）；**precision（ad35）** 因
free_after=0 启动时 enter（active=true、pool_shrinks=1，floor 17807）但 startup seed prior +
idle geometry reconcile 后不再出现长时间 slow state。Flash-Next 无 recipe→无 governor。

### 1.6 LMCache（7e03 build 主测；ad35 未重跑，q4native，T1 262k-context config，`tier_ple_test.py --lmcache`）

在 final build 上补跑：`NINFER_CONTROLLER_RECIPE=1`、`NINFER_LMCACHE_RESTORE=1`、
`NINFER_TIER_PLE=1`、endpoint `tcp://127.0.0.1:6555`、max_context 262144 / C1、20000 chars
→ prompt 6015。新进程 restore：
`[lmcache] header: state ...`；`restore req` / `req2` 都 `cached_tokens=6008`，
`completion_tokens=2`，content `OK`；TTFT 4.38s / 4.35s（其中 queue 4.1s/4.0s，engine-wall 0.29/0.37s；
= LMCache 冷读 state object 的既有代价）。store 冷 TTFT 1.47s。即 **final build 上 LMCache T1 仍通
（cached 6008 / OK）**；T2/DiskKvTier 的侧车 roundtrip 见 §207（本轮没有重复）。off 臂这次
`NINFER_TIER_PLE=0` 下 server 启动失败于 `NINFER_EXPERT_HOST_ARENA_MB names a pinned block of
19000 MiB that this snapshot cannot back (allowance 18942)` —— 属 host 内存快照/并发，不是
T2 miss 逻辑；本节不宣称 off 臂完成。

### 1.7 变体可行性/限制一览

- **Qwen4 q4native**：最健康。4k/32k/262k prompt 都过，4k ready 8.6s、262k cold 34.1s，prefix
  reuse 0.09–0.19s；C8 4k 两波 8/8（wave2 prefix hit=0）；host free ~22GB；无 host0/hang。
- **Qwen4 e2**：4k/32k 全过、262k 单冷过（148.9s，1760 tok/s）；ready 33–37s（比 q4native 慢 25s），
  warm hit 快（0.03–0.1s）；host free 39–45GB、wddm free 935–957；无 host0/hang。32k new_suffix
  16.94s（正比 cold），262k 未做 warm/grow。
- **Qwen4 precision（ad35，已修复 7e03 的慢态/hang）**：4k 全序列过（cold 6.72s、warm 0.175s、
  grow 0.171/0.134s、new_suffix **0.786s**、again 0.082s，host0=1）；32k 全序列过（12.646s / 0.069s /
  new_suffix 4.968s，host0=0）；262k single cold 206.88s（prefill 1280 tok/s，host0=0）。wddm active、
  free_after=0→shrink1（floor 17807）、host free ~12.6GB。**warm/grow 262k 未测**；旧 7e03 上
  4k new_suffix 218.9s、32k single hang 的失败仅作历史对照（`mx/old_7e03_precision/`）。
- **Qwen4Exp full IQ3**：健康；4k/32k 都过（cold 2.93/10.64s，prefix 0.17/0.20s），host free
  17.9–24.6GB，无 host0/hang；本轮未测 C8/262k。
- **Qwen4Exp e2 v5**：4k/32k 都完成（ready 87.3/60.1s，cold 26.4/144.6s，prefill 154/215 tok/s），
  warm hit 0.41/0.73s，但 4k host0=4、32k host0=20、hang=3，host free 仅 2.2/1.56GB（118GB
  artifact），是重而慢的边界配置；`wddm_free=-1`（无 governor）。
- **Qwen4Exp native full**：4k/32k 都过（cold 3.71/14.33s，prefill 1110/2170 tok/s），比 full IQ3
  慢约 25–35%；host free 21–22GB；warmup 有 60/61 次 preheat host-arena refusal（非 fatal），
  host 容量压力可见。
- 未做：precision/qwen4-e2 只有 262k single（无 warm/grow）；Flash 262k 未跑；六变体的 C8 只有
  q4native；LMCache 仅 q4native T1 262k（T2/其它变体未在本轮重测）；未测 long 262k token 的
  262k*2 多轮。ad35 上只重跑 precision 3 行，其它 5 变体/C8/LMCache 未重跑（lead 确认 ad35
  只改 precision selection）。

### 1.8 ad35 addendum — precision 修复后重测（final candidate `ad35a24eb`，serve `93F6D851…22378`）

lead 的 final candidate `ad35a24eb`（2026-12-22 02:30:51 rebuild，serve sha
`93F6D85138A4AACFC1080E0AE97EB6EE8E97816788BB0F0A29EA50F2CB122378`）只改 **precision selection**
（controller-managed startup seed prior + governor shrink floor / idle geometry reconcile），不改
q4native/e2/Flash-Next。我们用同一 `variant_matrix.py` 在 ad35 exe 上重跑了 **precision 3 行**
（全程 bench_mutex），4k/32k 为完整六请求 C1 序列，262k 为 single；其它行仍为 §1.1–1.5 的 7e03 结果，
未在 ad35 上重跑（不混合 sha；每 JSON 自带 exe_sha256）。ad35 precision JSON 位于
`.temp/stability_ttft/mx/mx_qwen4_precision_{4k_c1,32k_c1,262k_single}.json`（旧 7e03 precision 文件
在 `mx/old_7e03_precision/`，仅作历史失败记录）。

| ad35 precision | ready s | cold TTFT s | prefill tok/s | decode tok/s | warm s (cached) | grow2 s (cached) | grow3 s (cached) | ns s | again s (cached) | host0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4k C1 | 20.6 | 6.720 | 1030 | 94.6 | 0.175 (4027) | 0.171 (4065) | 0.134 (4115) | 0.786 | 0.082 (4027) | 1 |
| 32k C1 | 21.1 | 12.646 | 3200 | 89.6 | 0.069 (31031) | 0.217 (31031) | 0.159 (31119) | 4.968 | 0.104 (31031) | 0 |
| 262k single | 19.1 | 206.880 | 1280 | 80.1 | — | — | — | — | — | 0 |

- **相对 7e03 的修复**：4k new_suffix 218.94s/42 host0 → **0.786s/1 host0**；4k grow2 4.704→0.171s；
  32k single 曾 >10min hang（113 host0/hang3）→ **full C1 32k 全过**（cold 12.646s，new_suffix 4.968s，
  host0=0）；262k single 曾 >10min 未完成 → **206.88s 完成**（server 206.9；lead c1 gate 记 210.52s；
  同量级）。6 请求全 HTTP200、32 token budget；无 cudaError/hang（4k 一次 host0 窗口）。
- **ad35 precision memory/state**：四个 state0 都是 `wddm_active=true, pool_shrinks=1`、`free_after_mib=0.0`；
  wddm_free0=234.4 (4k/32k)/227.6 (262k)，state1=248.5 / 221.7 / 221.7；GPU ready used 23,283 / 23,247 /
  23,347 MiB；host free 12.63 / 12.56 / 12.76 GB。`state0.recipe` 为 applied precision recipe
  （chunk 4096）；controller-wire 记录 state0 `policy=auto-seed, phase=profiled, profile=
  …4k-rk4v4.bin`，idle geometry reconcile → `switches=1/gen=2`（docs §257/258）。
- **最终结论**：用 ad35 precision 后，**六变体 4k C1 全过；六变体 32k C1 全过**（precision 修复）；
  262k 只有 q4native 全序列 + q4 e2/precision single cold 完成（warm/grow 未测）；Flash-Next 262k
  未跑；C8 只 q4native 4k。ad35 修复前 precision 的 4k/32k/262k 失败记录已保留在旧归档，不再是
  本候选的限制。
- **仍未做/限制**：ad35 上其它变体/C8/LMCache 未重跑（依赖 lead「ad35 只改 precision selection」的
  scope 证明；要严格同-exe 全表需要再重跑 5 变体 + C8 + LMCache，约 10–15 min）。precision 262k
  只有 single cold（206.9s），warm/grow 未测；不是完整 262k 多轮稳定性门。时序均是单次 run，WDDM
  窗口波动存在，ad35 的 free 只有 ~228–248 MiB（虽然性能已正常）。golden gates 由 c1-decode §258
  PASS（24-id/PPL 三变体、clean4k、canonical 2x、C4 43/43）。

## 2. 逐项原因 / 稳定性解释

- **precision 的慢态（7e03 旧 build；ad35 已修）**：7e03 上启动 `free_after_mib=0.0`，governor 把
  expert pool 18280→16744 后 free≈1291；请求中 retained cache 增长到 free<700 再次 enter
  （`[wddm-governor] enter free=634.0MiB`），slow state 下 GPU 调用被 WDDM 拖住（`host 0.0%`、prefill
  1 长时间不结束）：4k new_suffix 219s 后恢复，32k single 未恢复被 kill。**ad35a24eb 的修复**
  = precision startup controller-managed seed prior（profiles/4k-rk4v4→ state0 `policy=auto-seed,
  phase=profiled`，idle geometry reconcile）+ governor shrink floor 17807；ad35 上 4k new_suffix 0.786s、
  32k 12.646s 完成、262k single 206.88s 完成，无 hang、host0 0–1。不是改 q4native/e2/Flash 的路径
  （lead 确认仅 precision selection changed），所以其它行仍用 7e03 结果。
- **q4native 262k 旧 build 的 same_prefix_again 丢失** 在 final build 没出现（本轮 cached261547）；
  可能是中间 controller/state machine 修复改变 retained cache/state slot 行为；只报告观测，不做归因。
- **Flash e2 host free 1.6–2.2GB** 表示 118GB artifact 把 host 内存压到极限；32k prime 有 20 个
  host0 窗口/hang3 但没有 error，仍完成。不要把它当稳定生产配置。
- 所有 arm 都没有 cudaError/illegal/out-of-memory（native 的 60/61 是 preheat arena refusal 关键字，
  已单独核对 = `every slot is in flight` 仅出现在 `[preheat] tier fill` 行）；`host_zero` 与
  host0 窗口数来自日志按 5s throughput 行计数。`hang` 是 `[hang]` 行数。

## 3. 方法与可复现

- 非 precision 的 13 个成功 arm `exe_sha256 = C692256382CAE0E912941BEC4FC4F64F6B97D37CAE2EF020749215BB1C1B9E5B`
  （serve 7e03 build mtime 2026-12-22 00:20:46；`git_head` 各 JSON = `f94b28e2d`，终态代码 7e03fbb1e）。
- **precision 3 个 arm 的 `exe_sha256 = 93F6D85138A4AACFC1080E0AE97EB6EE8E97816788BB0F0A29EA50F2CB122378`**
  （ad35a24eb final candidate serve mtime 2026-12-22 02:30:51；`git_head = a75f9db5a`）。这两个 sha 在
  各自 JSON 里都有；报告表格中标了 (ad35) 的行即后者。ad35 仅改 precision selection（lead 确认）。
- 其它 program hashes（由 lead 给出，本报告未改；7e03）：cli `93449150…337B`、ppl `A2C01F7A…C86B`、
  bench `CA06D1D2…2F56`。ad35 另见 docs §257/258。
- 每个 arm 的完整 `cmd`、`recipe_env`、`extra_env`、`exe_sha256`、`exe_mtime`、`git_head`、
  `gpu_before/ready/end`、`state0/state1`、`server_requests`、`log_stats` 都在
  `.temp/stability_ttft/mx/mx_<artifact>_<context>_<mode>.json`。state0 完整 `/control/state` 在
  `*.state0.json`。
- Qwen4-35B 变体（q4native/precision/e2）全部带 `NINFER_CONTROLLER_RECIPE=1`、`--max-context 262144`；
  Flash-Next 三变体无 recipe env、按 context 设 `--max-context 8192 / 33280 / 262144`。其余全用
  报告开头共同 flags；没有 `--vision`（text-only）、没有 speculative、没有改任何默认值。
- 测试脚本：`.temp/stability_ttft/variant_matrix.py`；汇总：`mx_summarize.py` / `mx_table.py`；
  所有命令经 `bench_mutex.py`。
- 最终构建 gates 由 lead/c1-decode 在同一 final exe 上已跑：canonical bench 184.9、recipe4k/32k、
  clean4k continuous、C4 43/43、24-id/PPL 全过（见 §246–251 及 lead 记录）。本矩阵自己不重跑
  golden gates（prompt 非 golden；只验证请求 200 / token 预算 / prefix 复用 / 无 crash）。

## 9. Repro

```powershell
cd H:/TeleAgentWorks/ninfer-4090-port/ninfer
python .temp/qsa_stream/bench_mutex.py python .temp/stability_ttft/variant_matrix.py `
  --artifact qwen4_q4native --context 4k --mode c1
# artifacts: qwen4_q4native | qwen4_precision | qwen4_e2 |
#            qwen4exp_iq3 | qwen4exp_e2 | qwen4exp_native
```

- 证据：`.temp/stability_ttft/mx/mx_<artifact>_<context>_c1.{json,err,out,state0.json}`；
  `mx_summarize.py` / `mx_table.py`；早期 final2 数据 `mx/old_final2/`，post-c1-fix（3B0D）数据
  `mx/tmp_3B0D/`（只参考，不进入最终表）。
