# 稳定性 / 间断 / TTFT：WDDM slow state 的日志证据、KV prefix reuse 实测、LMCache 可用性（2026-12-20）

> **更新：本文件是首轮测量。** 后续已在 `qwen4-qsa-sparse-gqa-occupancy-redesign.md` §183 定位
> C4/262k 同 prompt miss 的根因（prefill merge 的 near-tail fold 删掉了唯一的 InputReplay 6008
> group）、加了 env-gated 修复 `NINFER_PREFILL_KEEP_TAIL_CAPTURE=1`、console q4native 262k C4
> 调优预设、`NINFER_MIN_FREE_AFTER_MIB` guard，并更正了下文 “C1/C2 能命中” 的条件（merge 未在
> plan 时启用时）；以 §183 为准。

工作树 `H:/TeleAgentWorks/ninfer-4090-port/ninfer`，HEAD `8c585e16c`（只写报告，无源码改动）。
所有 GPU 运行都经 `.temp/qsa_stream/bench_mutex.py` 串行；原始日志在
`.temp/stability_ttft/`（本轮新建）。本轮回答用户新优先级：

1. "启动后先快一下，然后很久没有输出，过了很久又开始 prefill/decode 并输出" 是什么；
2. KV prefix reuse 现在是否真的省 TTFT，什么情况下不省；
3. LMCache 当前能否用、为什么；
4. 不破坏严格 recipe 的可行缓解。

## 0. 结论摘要

- **"快一下 → 久等 → 又跑" 的机制是 WDDM 慢状态（VRAM 超卖后 CUDA 调用被系统换页阻塞），
  不是队列、不是 admission、不是 mode switch，也不是 LMCache。** 已有日志里可以逐行看到：
  `free_after_mib=586.2` 的 8-lane 262k 跑在 `17:29:15` 还只有 `prefill 408.7 tok/s`，
  随后 **5 个 5 s 窗口 `host 0.0%`、0 token**，打印 `[hang] no scheduling pass for 20.2 s`，
  层内 `ffn 1553.7 ms/layer (route 1552.5)`、`ple_apply 1092.868 ms`，然后 **17:33:00 同一请求
  自己恢复到 `prefill 6.56k tok/s`，17:33:05 到 `7.38k tok/s`**。整轮 TTFT 10m12s / total
  10m19s，8 条全部完成（`k3_c8_262k_q1_ec15700_r2_0.err`）。恢复不是重启、不是重试，就是
  WDDM 把页面又拉回来了。
- 当前 binary 也可复现：C1 262k、`NINFER_QSA_STREAM_SLOTS=65536`（其余 §163 推荐 env）、
  **没设 `NINFER_EXPERT_CACHE_MB`（默认 ≈19000 MiB）** → `[qsa-stream] streamed_device_mib=1475.6
  free_after_mib=155.0` → `prefill 409.5 tok/s`，6015→11971 个 token 的冷 prefill **TTFT 53.7 s**
  （其中 devwait 36.2 s，submit 17.5 s）；同一 prompt 第二次 **TTFT 0.322 s / cached 11964 (99.9%)**。
  §179 的结论"free_after≥500 都未必够"在这里再次成立：**要按 ≥600–700 MiB 设计，默认 19000
  MiB expert cache 的 C1 262k 只有 155 MiB。**
- **KV prefix reuse 是有效的，TTFT 从 0.8 s 级掉到 0.1–0.4 s 级**（小上下文默认 chunk2048）：
  6015 token 冷 `0.813 s` → 同 prompt `0.093 s / cached 6008 (99.9%)` → 多轮增长
  `0.332 s / cached 6016` → `0.098 s / cached 6034`。C1 262k streamed 路径同样命中：
  冷 `53.75 s`（WDDM 慢状态）→ 同 prompt `0.324 s / cached 11964` → 增长 `0.399 s / 11972`。
  **命中时 prefill 真的跳过**（慢状态下也 0.3 s），这是当前最可靠的 TTFT 解药。
- **但不是任意前缀都能复用**：同一长 P 换一个问题（`new_suffix`）在 32768 和 262144 两种配置下
  都是 `cached 0`、cold prefill。只有 checkpoint frontier（整段上一轮 prompt / finish 时刻的
  prompt+1）能命中；没有"最长公共前缀"扫描。
- **console 的 C4/262k 默认配置下，同 prompt 重发仍然是 `cache 0`、TTFT 5.7 s**（冷 6.5 s → 重发 5.7 s，
  只省了 ~0.8 s 的 prompt-frontier capture）。不是 `--vision`（去掉 vision 仍 miss），
  也不是 device state 张数（显式 4 张仍 miss），也不是 PLE（有 PLE sidecar）。这是本轮留下的
  待查项：C4 上连 SharedPrefix 的 6008 checkpoint 都看不到 publish（见 §2.4）；C1 262k 能命中，
  C2/32768 也能命中。`--vision` 去掉后 5.52 s → 5.74 s，无变化。
- **console 的 262k C4 冷 prefill 只有 ~0.93k tok/s**（6015 token / 6.47 s），远低于调优配方
  6–7k；这本身是最大的可见 TTFT。它不是 cache 问题，是 console 的启动参数没带 learned
  expert profile（日志明说 `profile not found - dynamic placement`）和 §163/§166 的 QSA env。
- **LMCache 对当前 Qwen4/q4native 用不上**：WSL 发行版起初是 Stopped，`start_lmcache.cmd
  status` = `not running`，6555/18080 未监听（`~/lmc-venv` 存在）；没有最近 attached 的引擎日志。
  更根本的是 `ProgramImpl::tier_open()` 对 PLE 模型直接 `return std::nullopt`
  （`PLE history is not part of the third-tier payload`），而 Qwen4/Qwen4Exp 都有 PLE；
  `[prefix] PLE history sidecar enabled ... external tier restore stays off`，
  这些运行的 `checkpoint cache | off`。所以设 `NINFER_LMCACHE_RESTORE=1` 只会走冷 prefill，
  不会 restore。**把 LMCache 开关打开不能解决当前模型的 TTFT；本地 checkpoint 才是当前路径。**
- 观察（非结论）：用 2026-12-14 console.log 的完整命令（再加 `--vision --spec dflash2
  --draft-tokens 12`）在当前 binary 会在 engine ready 之后、warmup 期间
  `rc=3221225477 (0xC0000005)`；`free_after_mib=1425.6` 健康，所以不是内存。去掉 `--spec dflash2`
  后相同配置能启动并完成请求。`--vision` 本身没问题。console 若开 dflash2 需重测/定位。

## 1. 现有日志的 WDDM 慢状态证据（时间线）

`k3_c8_262k_q1_ec15700_r2_0.err`（8 lane，262k，Q=1，EC15700，state8，C8）：

| 行号 | 时间 / 内容 |
|---|---|
| 228 | `[qsa-stream] streamed_device_mib=1890.6 free_after_mib=586.2` ← 启动时看起来"有 586 MiB" |
| 1459 | `17:29:10.059 warmup complete`，`17:29:10.061 listening` |
| 1469 | `17:29:15.074 throughput | 5.0s | prefill 408.7 tok/s (2,048 tok) | running 8 | host 94.1%` |
| 1472–1473 | `[layer] 1152.17 ms/layer ... (mixer 1093.09 + ffn 59.08)`、`ple_apply=1092.868` |
| 1482–1484 | `17:29:20 / 25 / 30 / 35 ... | running 8 (prefill 8) | host 0.0% (0 us)` ← 5 个窗口 0 token |
| 1485 | `[hang] no scheduling pass for 20.2 s | phase=prefill step | waiting=0 | prefilling=8 decode_ready=0` |
| 1487 | `[ffn] 1553.7 ms/layer columns=2048 (route 1552.5 | ensure 1.0 ...)` ← host 侧计时说是 route |
| 2013 | `17:33:00.071 throughput | 5.0s | prefill 6.56k tok/s (32,768 tok) | running 8 | host 661.7% (33.1s)` |
| 2388 | `17:33:05.067 ... prefill 7.38k tok/s` |
| 结束 | `17:39:29 req#2/3/7 done ... TTFT 10m 12.5s ... cache 0 ... submit 10m 6.1s devwait 7.6s` |

- `host 0.0%` = **host 线程没有在跑**（CPU 空闲），同时 GPU 利用率 100%、功率只有 ~100 W：
  这不是 CPU 慢，是 CUDA 调用（launch/event/sync）本身被 WDDM 拖住——典型 VRAM 超卖。
  层内计时的 `route 1552.5 ms` 是 host 包住的一次 GPU 调用，不是 host 计算多。
- 慢状态**自恢复**：17:29:15→17:33:00 约 225 s 都是 ~409 tok/s，然后 6.5–7.4k 连续正常。
  用户感受就是"先快一下/开始有速度，然后很久没输出，过了很久又开始出字"。
- 其它佐证：
  - `p182_c1_ch4096.err`：`free_after_mib=0.0` → 全程 `prefill 819 tok/s`（4,096 tok/5 s），
    大量 `host 0.0%` 窗口，64 行；即 §182 的 chunk4096 不可用。
  - `k3_gate_c1_262k_old9.err`：`free=0` 时先有 1.63k 的短窗再落到 409 tok/s 并长期保持。
  - 我本轮 `kv_c1_262k_40k.err`：`free_after=155.0` → `prefill 409.5 tok/s`，`TTFT 53.7 s`,
    `phases submit 17.5s devwait 36.2s`，与上面的数值一致。
- 排除项：
  - **不是 LMCache**：这些运行日志里 `checkpoint cache | off`，没有 `[lmcache]` 行；
  - **不是队列/admission**：`req#... queue 4.6 s / 14.4 ms` 远小于 10 min TTFT，8/8 都完成；
  - **不是 mode switch**：没有 `/control/mode` 调用，controller=auto 固定；
  - **不是引擎空闲超时**。
- 阈值：启动 586 MiB 仍会慢（§179 已记）；4096 chunk 的 `free_after=0` 必慢。
  这意味着**仅看启动日志"free"不足；`free_after_mib` 应 ≥ ~700 MiB**（严格 recipe 需要在
  C8/slots49152/EC15700 的 588 或 C1/state1 的高余量基础上继续留边）。当前代码默认
  C1 262k 用 19000 MiB expert cache 时只有 155 MiB。

### 1.1 可落地的缓解（全部是已有 env，不改默认）

- 对 C8 262k：`NINFER_EXPERT_CACHE_MB=15700`、`NINFER_QSA_STREAM_SLOTS=49152`（§179）、
  `NINFER_STATE_IMAGE_DEVICE_SLOTS=1`（C1 本来 c>=4 auto 会设 state1；C8 用 state8 会 +450 MiB）。
  `free_after_mib` 目标 ≥ 600–700，低于 500 不要开跑。
- 对 C1 262k：加 `NINFER_EXPERT_CACHE_MB=15700` 或 `--kv-capacity` 相应减小，把 155 抬过 500；
  本轮没测 C1 的 EC15700 新组合（§179 只测了 C8）。**不要单独用 chunk 4096**（+~250 MiB 变成
  slow state），chunk 3072 的 A/B 见 §182。
- 不要在同一张 24 GB 卡上再跑别的 CUDA 进程（stratabench/holder 等）。
- 如果已经进入慢状态：等它恢复（本例 225 s 后自己恢复）或重启并改内存配置；
  没有改动能在运行中把 WDDM 换页的页抢回来。

## 2. KV prefix reuse 实测（本地 checkpoint；PLE sidecar 生效）

发送器是本轮新写的 `.temp/stability_ttft/kv_reuse_test.py`（streaming，量 TTFT 和
`usage.prompt_tokens_details.cached_tokens`；每次请求后停 3 s）。模型
`R:\model\qwen4_35b_a3b_q4native\qwen4_35b_a3b_q4native.ninfer`，`rk4v4`，`--controller-mode auto`，
`--kv-capacity auto --kv-eviction` 实为 `--kv-evict auto`，`--wddm-evictable-budget`，`--preserve-thinking`。
（`enable_thinking:false`；`Reply with OK only.`）

### 2.1 小上下文、默认 chunk 2048，C2 / max_context 32768（`kv_20k_ch2048_probe`）

启动 `[kv-plan] lanes=2 extra_slots=2 anchor_slots=4 state_images=257,622,016`（4 张 state image）；
`capacity | KV 74,944 tokens ... free 3.68 GiB`。提示约 20k 字符。

| 请求 | prompt | TTFT | cached | 说明 |
|---|---:|---:|---:|---|
| prime（P+问句） | 6,015 | **0.813 s** | 0 | 冷 prefill ≈7.4k tok/s |
| same_prefix 同文重发 | 6,015 | **0.093 s** | 6,008 (99.9%, checkpoint) | SharedPrefix checkpoint@6008 |
| grow_turn2（P + 上一轮 assistant + 新问题） | 6,033 | **0.332 s** | 6,016 (99.7%) | finish checkpoint@6016 |
| grow_turn3 | 6,051 | **0.098 s** | 6,034 (99.7%) | 继续命中 |
| new_suffix（同 P，最后一问不同） | 6,014 | **0.882 s** | 0 | **整段回退冷 prefill** |

`NINFER_PUBLISH_PROBE=1` 显示：prime 后先发布 `frontier=6008`（SharedPrefix，用户消息末尾，
比 prompt 少 7 个 template token），再发布 `frontier=6016`（finish continuation，prompt+1）。
下一轮同 prompt 取 6008；增长对话取上一轮 finish 的 6016。**这就是"多轮增长前缀复用"的机理。**

### 2.2 改 chunk 4096（`ALLOW_BIG_PREFILL_CHUNK=1`）会毁掉冷 prefill

`kv_20k_ch4096`：同 C2/32768，仅改 `--prefill-chunk 4096` + `NINFER_ALLOW_BIG_PREFILL_CHUNK=1`：
prime **18.03 s**（334 tok/s），同 prompt 仍 **0.229 s**、grow 0.302/0.094 s。
冷 prefill 的 18 s 是 4096 chunk 的 831 MiB workspace 让 resident 19.8 GiB 权重超卖（§182 的 4096
在 262k 上 `free_after=0` 同理）；**命中路径仍然快，因为它根本不 prefill**。默认的
"chunk 4096→2048" clamp 是有意义的，不要为了长度强行 ALLOW_BIG。

### 2.3 C1 / 262k / streamed（`kv_c1_262k_40k`）

env：`NINFER_QSA_STREAM_SLOTS=65536; NINFER_QSA_TIER_GROUP0=2048;
NINFER_QSA_RESOLVE_PARALLEL=1; NINFER_QSA_INDEX_WINDOW=256; NINFER_QSA_REFINE_FAST=1;
NINFER_STATE_IMAGE_DEVICE_SLOTS=1`；`--max-context 262144 --max-concurrency 1 --prefill-chunk 2048`。
**未设 NINFER_EXPERT_CACHE_MB** → `[qsa-stream] streamed_device_mib=1475.6 free_after_mib=155.0`
→ WDDM 慢状态。

| 请求 | prompt | TTFT | cached |
|---|---:|---:|---:|
| prime | 11,971 | **53.752 s**（慢状态，prefill 223 tok/s） | 0 |
| same_prefix | 11,971 | **0.324 s** | 11,964 (99.9%, checkpoint) |
| grow_turn2 | 11,989 | **0.399 s** | 11,972 |
| grow_turn3 | 12,007 | **0.366 s** | 11,990 |
| new_suffix | 11,970 | **52.902 s** | 0 |

含义：`qsa_streamed` 路径**可以**本地复用（SharedPrefix@11964 与 finish@11972 都有）；
TTFT 的 53.7 s 完全是 WDDM 慢状态——**同一慢状态的重发只需 0.32 s**，说明复用能绕开 prefill 的一切开销。
按 §163/§182 的 C1 配方把 EC 降到 15700 左右、free>500 后冷 prefill 才会回到 ~1.7 s 量级（本轮未重测）。

### 2.4 console 的 C4/262k 配置：同 prompt 重发不命中（开放问题）

`console_probe.py` 用 2026-12-14 console.log 的启动参数（q4native、262144、C4、chunk4096、
`--vision`、dflash2 见下；`--kv-dtype rk4v4 --kv-capacity auto --kv-residency-slack-mib auto
--kv-evict auto --wddm-evictable-budget --preserve-thinking --default-max-tokens 32768`），
**去掉 dflash2** 后能启动。`prefill_chunk 4096 → 2048` 被 resident-expert clamp。

| 运行 | free_after | state images | short 139 | long1 6015 | repeat 6015 |
|---|---:|---:|---:|---:|---:|
| `console_nospec_20k`（有 vision） | 1649.0 | 1 | 1.976 s | 6.475 s | **5.675 s, cached 0** |
| `console_nospec_20k_state4`（+`NINFER_STATE_IMAGE_DEVICE_SLOTS=4`，带 Publish probe） | 1431.4 | 4 | 1.793 s | 5.752 s | **5.699 s, cached 0** |
| `console_nospec_20k_novision`（无 vision，带 Publish probe） | — | 1 | 1.792 s | 5.525 s | **5.738 s, cached 0** |

- 带 `NINFER_PUBLISH_PROBE=1` 的两次（state4、no-vision）只看到 finish `frontier=6016`（prompt+1），
  **看不到 6008 的 SharedPrefix publish**；C2/32768 的命中运行能看到 6008。
- 所以这不是"所有 KV 复用失败"：**C1/262k、C2/32768、C2/32768 chunk4096 都能命中**；
  是 **C4/262k 的 auto 配置**让 mid-prompt SharedPrefix capture 没发生（或没发布）。
- 已排除：`--vision`（去掉仍 miss）；device state 张数（state4 仍 miss）；PLE（sidecar 开着）；
  merge 策略（C2 也显示 `engine prefill merge: on` 且能命中）。
- 未排除：4 lane 时的 checkpoint 资源预约/调度；或 `prefill_merge` 在 multi-lane 下把
  mid-capture 拒掉后丢掉了 capture 组。已另测 `console_nospec_20k_novision_qsa65536`
  （C4 no-vision + `NINFER_QSA_STREAM_SLOTS=65536` + `NINFER_QSA_INDEX_LEAF_HOST=0`，模拟 C1 的
  QSA 设置）：TTFT 5.94 s / repeat 5.86 s，仍 `cached 0`。所以 **C4 auto 的 8192 slots 与
  leaf-host 不是唯一原因；lane 数/多 lane 调度更可疑**。
  下一步应先加一个 env-gated 的 `start_capture` skip-reason 探针（`skip_capture` 目前静默），
  再判断是否需要修（详见 §6）。
- 用户若只是"多轮增长对话"（每轮 prompt = 上一轮 + assistant + 新 user），上一轮的 finish
  checkpoint（prompt+1）仍然能省掉整个上一轮 prompt 的 prefill（C2 已验证：turn2 命中 6016）；
  但"同 prompt 重发/同文档换问题"在 C4/262k 下确实还是冷 prefill。
- 另外：C4/262k console 的**冷 prefill 只有 ~0.93k tok/s**（6015/6.47 s），对比 C2/32768 的
  ~7.4k tok/s 与 §182 的 6–7k。日志 `[defaults] ... profile not found - dynamic placement`；
  console 启动没带 `NINFER_EXPERT_PROFILE`，也没带 §163 的 QSA env。**这是 console 冷 TTFT 的
  最大来源**，与 cache 无关。把 learned profile（`.temp/qsa_stream/q4_expert_profile.bin`，
  或放 `expert-profile.bin`/`<stem>.profile.bin` 到 artifact 同目录让 `discover_expert_profile`
  自动发现）与调优 env 带给 console 是首要 TTFT 改善，但需要单独 A/B 验证（本轮未做）。

### 2.5 TTFT 的其它现成开关

- `NINFER_CAPTURE_PROMPT_FRONTIER=0`：跳过首 token 前的 prompt-frontier capture（会整段导出
  Host tier，163k 实测 TTFT 1.9 s vs 0.57–0.68 s；见 `engine_core.h` 注释）。finish 时的
  publish 不受影响（跨轮复用仍有 finish checkpoint）。本轮 console 的 repeat 只比 cold 快
  ~0.8 s，就是这部分；**设 0 可把每次 cold 的这条开销去掉**，代价是暂停/重放与
  "prompt-frontier 精确恢复"少一个 checkpoint。默认保持 1；建议长上下文 console 上 A/B。
- `--device-state-slots` / `NINFER_STATE_IMAGE_DEVICE_SLOTS=1`：C1/C4 262k 省 225–450 MiB；
  本次实测 C4 state1 与 state4 都 miss，所以它与 miss 无关，但和 free 余量有关。
- `--kv-idle-reclaim-ms` 默认 60000：超过 60 s 未用会把 retained prefix 降级，下一轮命中
  可能变成 host→device 恢复；多轮聊天若间隔较长，可调大/关（0）但会占 device。

## 3. LMCache 状态与结论

- 查询时 `wsl -l -v`：`Ubuntu-26.04 Stopped`；`tools/console/start_lmcache.cmd status` → `not running`；
  `Get-NetTCPConnection -LocalPort 6555,18080` 无监听；WSL 里 `~/lmc-venv` 存在（未安装/未启动）。
  之后为查看文件启动过 WSL 发行版本身，并未启动 LMCache。
- 最近日志里没有 LMCache attached 的运行；唯一带 lmcache 的是旧 `.temp/kv-regress/...`、
  `.temp/p48/s3711_U2_short_LMC.log`、`.temp/console-engine.log`。
- **当前 Qwen4 不能用 external tier（LMCache）**：
  - `ProgramImpl::tier_open()`（`src/models/common/text_arch/program/program_impl.cpp`，约 1026 行）：
    `if (ple != nullptr && ple->present()) { *error = "PLE history is not part of the third-tier
    payload"; return std::nullopt; }`
  - 启动日志：`checkpoint cache | off`、`[prefix] PLE history sidecar enabled: local checkpoints
    carry the nine-column n-gram state and hash tail; external tier restore stays off`。
  - 第 2 层的 `NINFER_LMCACHE_ASYNC_WRITE=1` 只影响 store 的耗时（先 memcpy 后 writer 线程），
    对 restore 命中率/调度没有用；因为 tier 被拒，**打开 LMCache 后仍然每条都冷 prefill**。
  - 用 LMCache 时要确保 endpoint 用 `10.222.222.1` 或 192.168.50.54（绕 127.0.0.1 的 user-space
    relay，64→129 MB/s）以及 chunk 128；这些只对没有 PLE 的模型有意义。
- 要真正对 qwen4 启用 L3：把 `PleSlotSnapshot`（`history` 字节 + `tail[2]` + `started/valid`）
  放进 `TierCheckpointPayload`（`src/core/tier_checkpoint_payload.h` 的编解码与版本），
  `tier_adapter` 的 `to_payload/from_payload` 搬运，`tier_open`/`import_state` 回填到
  `CheckpointState::ple`，binding 的 `if (!ple_snapshot) throw` 才能满足。同时 payload 会多
  每轮 ~144 KiB 的 PLE 状态（相对 GB 级 KV 可忽略）。这是后续工作，本轮未做；不建议在
  未做该项前让 console 勾选 LMCache。

## 4. console 的 dflash2 崩溃（观察）

命令来自 `tools/console/console.log` 第一行（2026-12-14 19:59）：

```
build-win/apps/ninfer-serve.exe R:\model\qwen4_35b_a3b_q4native\qwen4_35b_a3b_q4native.ninfer
  --host 127.0.0.1 --port 11448 --max-context 262144 --max-concurrency 4 --prefill-chunk 4096
  --kv-dtype rk4v4 --vision --spec dflash2 --draft-tokens 12 --max-pending-requests 16
  --controller-mode auto --kv-capacity auto --kv-residency-slack-mib auto --kv-evict auto
  --wddm-evictable-budget --preserve-thinking --default-max-tokens 32768
```

当前 binary（17:50 build，HEAD 8c585e16c）以该命令启动：engine ready 之后、warmup 期间
`rc=3221225477`（0xC0000005），`free_after_mib=1425.6`（健康，非内存）。日志末尾是
`[dflash2] pack-native drafter: ...` 与若干 `[pf-mirror]`/`[upload-src]` 后退出。
去掉 `--spec dflash2 --draft-tokens 12` 后同一 C4/262k/vision/chunk4096 配置正常启动并完成
短/长请求（`console_nospec_20k.*`）。建议 console 使用者暂时不用 dflash2，或由 dflash2 的
owner 复核 `--vision`+`draft 12`+262k 的组合；本轮不改代码。

另外，**首个短请求固定开销 ~1.6–1.8 s**（139 token 的 short TTFT 1.79–1.98 s，而 6015 token 的
long TTFT 5.5–6.5 s）。这是首次请求的一次性开销（graph/warmup/首次状态分配），不是 WDDM：
去掉 vision 仍在。若 console 的"快一下"指首问，这个 1.8 s 可再由 graph warmup/首问预热优化，
但它不是"很久等待"的 5–10 分钟级别；后者已由 §1 解释。

## 5. 复现文件 / 命令

所有都经 `python .temp/qsa_stream/bench_mutex.py <cmd>`。

- 小上下文复用（命中）：`python .temp/stability_ttft/kv_reuse_test.py --name kv_20k_ch2048_probe
  --chars 20000 --max-context 32768 --max-concurrency 2 --prefill-chunk 2048
  --env NINFER_PUBLISH_PROBE=1` → `kv_20k_ch2048_probe.{err,json}`。
- 4096 chunk A/B：同上加 `--prefill-chunk 4096 --env NINFER_ALLOW_BIG_PREFILL_CHUNK=1` →
  `kv_20k_ch4096.*`。
- C1 262k：`--name kv_c1_262k_40k --chars 40000 --max-context 262144 --max-concurrency 1
  --prefill-chunk 2048 --env NINFER_QSA_STREAM_SLOTS=65536 --env NINFER_QSA_TIER_GROUP0=2048
  --env NINFER_QSA_RESOLVE_PARALLEL=1 --env NINFER_QSA_INDEX_WINDOW=256
  --env NINFER_QSA_REFINE_FAST=1 --env NINFER_STATE_IMAGE_DEVICE_SLOTS=1
  --env NINFER_PUBLISH_PROBE=1` → `kv_c1_262k_40k.*`（free 155 → WDDM 慢状态）。
- console 配置：`python .temp/stability_ttft/console_probe.py --name console_nospec_20k
  --chars 20000 --requests 3 --mode console_nospec [--no-vision-flag]
  --env NINFER_PUBLISH_PROBE=1` → `console_nospec_20k*`；`--mode console` 含 dflash2。
- 原始慢状态日志：`.temp/qsa_stream/k3_c8_262k_q1_ec15700_r2_0.err`（行号见 §1）、
  `p182_c1_ch4096.err`、`k3_gate_c1_262k_old9.err`。

## 6. 待办（按性价比，留给下一轮）

1. **先修 console 冷 prefill 0.93k → 6k+**：在 console 启动参数里带 learned profile
   （`NINFER_EXPERT_PROFILE=...q4_expert_profile.bin` 或放 artifact 目录自动发现）和 §163/§166
   的 QSA env；对 262k C4 用 EC 足够低以保 `free_after ≥ 600 MiB`。这是最大 TTFT 来源。
2. **查 C4/262k 的 mid-capture miss**：在 `ProgramImpl::prepare_capture_boundary` /
   `start_capture` 的 skip 分支加 `NINFER_CAPTURE_SKIP_PROBE`（env-gated）打印 frontier 与
   原因（`forkable` / `reserve_capture_destination` / `read!=write` / `reserve_checkpoint`），
   再对比 C2/32768 与 C4/262k；若确认会被 `reserve_capture_destination` 在有 4 lane 时拒绝，
   考虑在 `prepare_capture_boundary` 中不要一失败就 `skip_capture`（保留重试）或给
   SharedPrefix 预留 state。
3. **LMCache PLE sidecar** 进 tier payload（§3），之后才能讨论 LMCache 复用加载。
4. **dflash2 + C4/262k/vision 的 0xC0000005** 交给 dflash2 owner；console 暂关 dflash2。
5. **NINFER_CAPTURE_PROMPT_FRONTIER=0 的 A/B**：预计每次冷 prefill TTFT 省 0.8 s（6k）/更大
  （163k 注释称 1.9 s）；默认不变，仅作为用户可选 env 文档化。
6. 可以把 console 的 `--kv-idle-reclaim-ms` 在"多轮但停顿 >60 s"的场景加大，避免 retained prefix
   先被降级造成的下一轮慢加载（本轮未测）。

本轮 **无 source change、无 commit**；新增只有本报告与 `.temp/stability_ttft/` 的脚本/日志。
（worktree 原有文档改动属于其他 agent，未动。）
