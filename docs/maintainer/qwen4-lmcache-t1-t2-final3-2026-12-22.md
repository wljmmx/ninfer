# 六 artifact 真实 LMCache T1/T2 store→fresh-process restore（final3 / cap-build，task-13+20，2026-12-22）

> **状态：FINAL（2026-12-22 ~12:00）**。**T1：六 artifact 全部通过**；**T2：五个 artifact 通过，
> Qwen4Exp e2 v5 T2 未验证（unverified，不宣称 pass；见 §2.2）**。
> 时间：2026-12-22 08:27–11:59 + 14:0x–14:4x 的 task-34 后续（Asia/Hong_Kong；期间经历两次 host reboot，
> 所有残缺均已重测/记录）。**e2v5 T2：五次 full-prompt (3571 tok) 失败/guard-kill 见 §2.2，另一次
> lead 批准的 reduced-prompt (chars4000→**1244 tok**, supplemental、NOT equivalent to 3571-token T1/T2)
> 仍失败 → 见 §2.2a；e2v5 T2 仍 UNVERIFIED（6 次失败）。**
> GPU: RTX 4090 24 GB；host 63.7 GB；Windows + WSL LMCache 6555（chunk 128）。所有 GPU 启动/请求都经
> `.temp/qsa_stream/bench_mutex.py`；中后期加 `bench_guard.py --min-free-mb 12000 --start-min-free-mb 16000`，
> 一次一个 server。
> **User-facing final path policy：最终用户路径不能要求用户设 env 才启用 LMCache；controller 应在 LMCache
> service 可用时 auto-detect/自动决定使用，env 只作 override/debug/opt-out。本报告全部是 env-gated
> A/B 验证（`NINFER_LMCACHE_RESTORE=1`, `NINFER_TIER_PLE=1` 等），不是 auto-enable 的实现/验收；该
> controller auto wiring 交给 controller-wire（见 §5）。**

## 0. Provenance / 快照（按实际 JSON 的 exe_sha256，不混 build）

- **final3 exe `93F6D85138A4AACFC1080E0AE97EB6EE8E97816788BB0F0A29EA50F2CB122378`**（serve mtime
  03:57:31；`.temp/stability_ttft/final3_bin/ninfer-serve.exe`）：Qwen4-35B 三件 T1/T2（全部10 phase）、
  Qwen4Exp IQ3 full T1/T2（10 phase）、**Qwen4Exp e2 v5 T1（5 phase）**。这些行 exe=93F6。
- **exp_native T1/T2 的实际 exe = `63E5111AAFB10FC1178F411DAADC08080D74779A8283184E41A4422856903755`**
  （mtime 2026-12-22 11:41:24；`task18cd_bin` 快照在领到 D93D 许可后被 controller-wire 更新；JSON 记录
  `exe_sha256=63e511…`、`exe_path=.temp/controller_recipe/task18cd_bin/ninfer-serve.exe`、`extra_env=[]`）。
  这是 lead 已接受的 **新于 D93D、含 pageable cap 的 memory-safe build**；不重跑。
- **e2v5 T2 尝试的 exe**：93F6（final3）guard-kill；D93D（`d93da682…`，task18cd_bin 当时值，
  `lmc/qwen4exp_e2_cap.json` 留档 0 phase + guard log）；63E5（cap build，arena2048 slot失败 与
  arena8192 guard-kill）→ **未验证**。
- 所有 JSON 在 `.temp/stability_ttft/lmc/<artifact>[*_cap*].json`，每 phase 记 `exe_sha256` / `git_head` /
  `ready_seconds` / `prompt_tokens` / `completion_tokens` / `cached_tokens` / `ttft` / `wall` /
  `request_error` / `store_seen` / `store_wait_s` / `log_stats` / `stop`；stderr 在 `lmc/lmc13_*_*.err`。
  脚本：`.temp/stability_ttft/lmcache_task13.py`（每 artifact 一条命令；`--no-restart-lmcache` 见下）。
- 所有 GPU 运行都从 **snapshot** 启动（从不直接跑 build-win 的 exe；build-win 保持可 link）；无源码/默认值改动。
- 参数：`--max-context` 262144（Qwen4-35B 三变体，`NINFER_CONTROLLER_RECIPE=1`、recipe applied）+ `--max-concurrency 1`
  `--kv-dtype rk4v4 --max-pending-requests 8 --controller-mode auto --kv-capacity auto
  --kv-residency-slack-mib auto --kv-evict auto --wddm-evictable-budget --preserve-thinking
  --default-max-tokens 16 --spec none --draft-tokens 0`；Qwen4Exp 三变体无 recipe、`--max-context 8192`
  （LMCache T2 loop 强制 `NINFER_QSA_STREAMED=1`、`NINFER_QSA_STREAM_SLOTS=8192`）。
  prompt = `kv_reuse_test.make_prompt(1, 12000)`（Qwen4 tokenizer → **3583 tokens**；Flash-Next → **3571 tokens**）。
  请求：`max_tokens 16, temperature 0, seed 123, enable_thinking false, stream+usage`。
- **T1** = loop adapter 不加载、默认 T1 request；**T2** = `NINFER_LOOP_ADAPTER` (Qwen4: `R:\model\qwen4_35b_a3b\looped\Qwen4-35B-A3B-Loop.safetensors`;
  Qwen4Exp: `R:\model\qwen4_35b_a3b\looped\ckpt_final.safetensors`) + `NINFER_LOOP_EXPERIMENT=1,
  NINFER_LOOP_PASSES=2, NINFER_LOOP_PROBE=1`，request 带 `loop_passes: 2`。
- 每 artifact 在开始前 **stop/start LMCache** 清空状态（避免跨 artifact 污染）。Qwen4-35B 三次用默认 L1=12GB；
  Qwen4Exp IQ3 首次在 12GB L1 下启动失败（host pin allowance），改用 **L3_L1_GB=4** 后成功，后续 Qwen4Exp
  均在同一 4GB-L1 server 上连续跑（`--no-restart-lmcache`；`vmmemWSL≈5.5GB`）。
- 每 artifact 顺序（都是 fresh server 进程）：`t1_store` → `t1_restore1` → `t1_restore2` → `t1_optout` →
  `t1_off` → `t2_store` → `t2_restore1` → `t2_restore2` → `t2_optout` → `t2_off`。
  `on` = `NINFER_LMCACHE_RESTORE=1`, `NINFER_LMCACHE_ENDPOINT=tcp://127.0.0.1:6555`, `NINFER_TIER_PLE=1`；
  `optout` = LMCACHE_RESTORE=1 但 `NINFER_TIER_PLE=0`；`off` = 不设 `NINFER_LMCACHE_RESTORE`（保留 recipe/TIER_PLE）。
  store 后等 LMCache `[lmcache] store(async) ... ok=1`（`store_wait_s`）才结束该进程；restore 各为独立新进程
  （同一个 LMCache server 进程，不清空）。

## 1. 结果

（表中 `cached / TTFT / wall` 单位 token / 秒 / 秒；`optout`=`NINFER_TIER_PLE=0`，`off`=不设
`NINFER_LMCACHE_RESTORE`。`store` 列是 cold store 请求的 TTFT (wall)。每行 `result=ok` 的含义：
请求 HTTP200 + completion_tokens 16 + request_error=None；`store_seen=True` 表示日志收到
`[lmcache] store(async) ... ok=1`。两个 restore 列是**两个独立新 server 进程**，各自只发一个
请求；`optout/off` 都是 fresh 进程，cached 必须为 0。）

| artifact | kind | prompt tok | store cold TTFT (wall) | restore1 cached / TTFT / wall | restore2 cached / TTFT / wall | optout cached / TTFT | off cached / TTFT |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen4 q4native | T1 | 3583 | 1.14 (1.49) | 3576 / 4.22 / 4.45 | 3576 / 4.29 / 4.51 | 0 / 1.01 | 0 / 0.99 |
| Qwen4 q4native | T2 | 3583 | 1.83 (2.47) | 3576 / 12.43 / 12.95 | 3576 / 12.26 / 12.84 | 0 / 1.26 | 0 / 1.72 |
| Qwen4 precision | T1 | 3583 | 5.73 (5.91) | 3576 / 7.77 / 8.02 | 3576 / 7.50 / 7.74 | 0 / 9.07 | 0 / 7.72 |
| Qwen4 precision | T2 | 3583 | 33.31 (33.71) | 3576 / 16.15 / 16.56 | 3576 / 16.27 / 16.70 | 0 / 1.74 | 0 / 26.72 |
| Qwen4 e2 | T1 | 3583 | 3.15 (3.54) | 3576 / 4.33 / 4.73 | 3576 / 4.51 / 4.89 | 0 / 2.90 | 0 / 2.69 |
| Qwen4 e2 | T2 | 3583 | 12.02 (13.36) | 3576 / 12.20 / 13.26 | 3576 / 12.29 / 13.00 | 0 / 12.61 | 0 / 13.67 |
| Qwen4Exp IQ3 full | T1 | 3571 | 4.73 (5.33) | 3562 / 7.97 / 8.56 | 3562 / 8.66 / 9.26 | 0 / 3.32 | 0 / 3.44 |
| Qwen4Exp IQ3 full | T2 | 3571 | 51.30 (53.43) | 3562 / 59.77 / 60.56 | 3562 / 59.56 / 60.33 | 0 / 39.41 | 0 / 38.65 |
| Qwen4Exp e2 v5 | T1 | 3571 | 45.22 (50.35) | 3562 / 10.51 / 14.14 | 3562 / 10.73 / 13.29 | 0 / 40.12 | 0 / 48.28 |
| Qwen4Exp e2 v5 | T2 | 3571 | **未验证（§2.2：五次 guard-kill/失败；无成功 store→restore）** | — | — | — | — |
| Qwen4Exp native full | T1 | 3571 | 5.14 (6.34) | 3562 / 7.70 / 8.76 | 3562 / 7.35 / 8.36 | 0 / 3.89 | 0 / 3.85 |
| Qwen4Exp native full | T2 | 3571 | 8.65 (11.67) | 3562 / 54.17 / 56.95 | 3562 / 52.63 / 55.34 | 0 / 19.01 | 0 / 11.30 |

- **Qwen4-35B 三变体 T1/T2 十个 phase 全部 result=ok**，两个 T1/T2 fresh restore 都 cached 3576/3583
  （99.8% token）；所有 `request_error=None`、`cudaError=0`、`hang=0`、`host0=0`。
  `t1_store`/`t2_store` 均 `store_seen=True`（Q4native t2 store wait 3s；precision 3s；e2 3s；IQ3 20.6s）。
- **Qwen4Exp IQ3 full T1/T2 十个 phase 全部 result=ok**；cached 3562/3571（99.7%）。`t2_restore1/2`
  log 各有 1 个 `[hang]`（host0=0，request 仍 200/cached3562）；其它 phase hang0。T2 store TTFT 51.3s
  （loop2），T2 restore TTFT ~59.6s。
- **Qwen4Exp e2 v5 T1 五个 phase 全过**（exe=93F6；cold store TTFT 45.22s，restore cached3562
  TTFT10.51/10.73s，optout/off cached0；`result=ok` 全 5 phase）。**T2 未验证**（不是 pass）：五次
  guard-kill/失败、没有成功的 T2 store→restore；exact 数字/日志见 §2.2。10:07 早期 93F6 T2 store
  还曾 `ok=0 receive failed`（后 10:20 reboot），未被计入成功。
- **Qwen4Exp native full 十个 phase 全部 result=ok**（exe=**63E5**，mtime11:41:24；guard initial43595 /
  **min_free16060.4 MiB**, elapsed307.2s, killed=False）：T1 store cold 5.14s；restore×2 cached3562
  (TTFT7.70/7.35s)；T2 store cold 8.65s；restore×2 cached3562 (TTFT54.17/52.63s)；optout/off cached0。
  `t2_restore1/2` log 各有1个 `[hang]`（host0=0，仍200/cached3562），其它 phase hang0/cuda0。
- **最终覆盖**：**T1 六 artifact 全 pass**（6/6；e2v5 T1=93F6，其余五件为各自 exe）。**T2 五 pass
  / 一件 unverified**：q4native、precision、e2、IQ3 full、native full pass；**Qwen4Exp e2 v5 T2
  unverified**（非伪装 pass）。

### 1.1 关键观察

- T1 LMCache 恢复 hits 3576/3583 (Qwen4) 与 3562/3571 (Flash-Next)；fresh restore 两次命中一致
  （同一个 LMCache server 未重启时，两个新 server 进程都取回同一 record）。
- T2（loop pass2）五个 artifact 命中，cached 数与 T1 相同（native 也在 63E5 上 pass）；**e2 v5 T2
  unverified**（见 §2.2），所以不把它计为 T2 pass。
- 恢复到 cached 后的 TTFT 比本地 warm hit 多出 LMCache L1→GPU state/image 传输成本：q4native T1
  ~4.2s（cold store 1.14s 的本地 warm 不算）; Qwen4Exp IQ3 T2 59.6s；native T2 54.2/52.6s；e2 T2 未验证。
- 控制：所有已完成的 `optout`(TIER_PLE=0) 和 `off`(无 LMCACHE_RESTORE) 都 cached=0 / TTFT≈cold，
  说明命中确实来自 LMCache + sidecar，不是进程内缓存或 L1 误用。

## 2. 已知失败/边界（exact reason）

### 2.1 Qwen4Exp IQ3 full 在 LMCache L1=12GB 下启动失败（已用 L1=4GB 绕过）

第一次（08:58）LMCache 刚重启为默认 12GB L1 时，qwen4exp_iq3 的 `t1_store`（和随后 `t2_store`）
server 启动 3.0s/3.5s 即 exit=1，stderr 精确为：

```
the registered-mapped host tier (whole-block) cannot be pinned right now: free physical memory 35272 MiB,
commit headroom 49772 MiB, allowance 22984 MiB, ask 25776 MiB. ...
```

用 `L3_L1_GB=4` 重启 LMCache（vmmemWSL≈5.5GB）后，同一 artifact 的 T1/T2 全部通过（上表）。说明这是
host 内存/pin allowance 预算问题，不是 LMCache 路径不支持；测试时 LMCache L1 设为 4GB（操作参数，
不是源码默认）。重跑时的 host free 约 35–49GB。**建议**：LMCache 服务与 Flash-Next 同机时，L1 不宜
占满 12GB；或用 pageable cap/更严格的 guard。

### 2.2 Qwen4Exp e2 v5 T2 = **未验证**（五次 guard-kill/失败，无成功 T2 store→restore）

五次 exact attempts（都是 12000 chars→3571 tok、max_context 8192、loop T2；guard `min-free12000/start16000`；
LMCache 每次 fresh restart）：

| # | exe / L1 / 额外 knob | guard result | 失败点 / exact evidence |
|---|---|---|---|
| 1 | **93F6** (final3) / L1=4GB / 标准 | killed=True; initial_free 42593.3, **min_free 11155.8**, elapsed **11.2s**, `free 11818 < 12000` | startup preheat：`[preheat] bank 58..69/144`；server 被杀，无 store/restore。`lmcache_task13_exp_e2_t2_guard.json` |
| 2 | **D93D** (`d93da682…`) / L1=4GB / 标准 | killed=True; initial44252.0, **min10757.6**, elapsed **54.7s**, `free11424 < 12000` | pageable cap 生效：`[host] pageable dynamic window: free=39707 margin=16384 cap=23323 grant=4963 payload=58752`；`static host-leg disabled ... preheat skipped`；`listening 11:45:00.610`；req#1 11:45:01，throughput 11:45:25 `prefill 712.4 tok/s (3,562 tok)`；prefill 期间 free 掉到 <12 → kill。`_cap_guard.json` |
| 3 | **63E5** (`63e5111a…`) / L1=1GB / `NINFER_UPLOAD_TURNS=2` / **`NINFER_EXPERT_HOST_ARENA_MB=2048`** | killed=False; initial46340.2, **min34492.4**, elapsed 19.5s | memory 够但 arena 太小：server **warmup 10.0s FATAL** `text/layers/13 prefill columns=1190: host expert arena: every slot is in flight`；server_not_ready，无 store。`_cap2_guard.json` |
| 4 | **63E5** / L1=1GB / upload_turns2 / **`NINFER_EXPERT_HOST_ARENA_MB=8192`** | killed=True; initial47176.8, **min11586.4**, elapsed **66.2s**, `free11987 < 12000` | `host tier mode=pageable ... grant=8192 MiB plan=8192 [NINFER_EXPERT_HOST_ARENA_MB named]`；`listening 11:57:48.849`；`prefill 715.4 tok/s (3,571 tok) | decode 1.0 tok/s (5 tok)` 11:58:28；`[lmcache] publish covers 3562/3571 ... part0` 后被杀。`_cap3_guard.json` |
| 5 | **63E5** / L1=1GB / upload_turns2 / **`NINFER_EXPERT_HOST_ARENA_MB=6144`** | killed=True; initial45081.5, **min11133.0**, elapsed **106.3s**, `free11133 < 12000` | `host tier slots=6099`（slot 足够；warmup complete **25.0s**）；`listening 14:20:04.485`；req#1 14:20:05.189 后 **`running 0 | materializing 1 | host 0%` ~70s 无 prefill/decode 进展**；guard 杀。`_cap4_guard.json` |

- 另有 10:07（第一次 host reboot 前，93F6）e2 T2 store 的 `publish failed ... receive failed:
  Resource temporarily unavailable` / `store(async) 110.3 MiB in 38.876 s ... ok=0` 历史记录；不在上述
  五次 attempt 计数内、同样不是 pass。
- **结论：e2 v5 T2 unverified，不宣称通过**。T1 五 phase 全过（cached3562）记录有效。原因区分：
  #1/#2/#4/#5 是 host free < 12GB guard 阈值（#2 已进 pageable-cap/prefill；#4 已过 prefill 到 decode5tok；
  #5 已过 warmup/listening 但请求长期 `materializing`/host0%）；#3 是 2048MiB 专家 arena 槽不足
  （内存安全但功能失败）。没有把 e2 T2 当作已通过。
- **slot 下限与 arena 选择（CPU-only）**：arena2048→slots2033（14.1/bank）在 `columns=1190` layer13
  slot失败；已知**最小成功配置**是 task18 e2v5 4k C1 的 slots**4882**（`mx_task18_e2v5_4k_learn2.err`，
  prompt4022，走过 1190-col chunk）→ exact min ∈ (2033,4882] slots。arena≈0.9927×MiB：4096→~4066
  （<4882，不建议）；6144→6099（>4882 25%，slot 足够；#5 实测 warmup通过）但 host memory不足；
  8192→8132（prefill通过但 guard kill）。即 slot 和 memory 之间没有同时满足 guard12/16 的确认配置。
- **CPU-only knob 分析**：`--host-context-mib 4096` **无效**——22,024MiB 只是 `charged, lazily pinned
  in 64MiB extents`；到 #2 被杀时 `[host-kv] extents=1 pinned=64 MiB`，实际只占 64MiB。降低 L1
  (12→4GB 时 vmmemWSL≈12.8→8.9GB) 只能省 ~1.5–3GB；`NINFER_UPLOAD_TURNS=8→2` 省 ~0.3–0.5GB staging；
  e2 arena 2048/6144/8192 是 slot 数 vs host 内存的权衡。没有发现能在 guard12/16 + 无默认改动下安全
  通过 e2v5 T2 的确定配置；不再重试。所有这些都是 test-only env，非默认改动；**最终 no-env auto path
  仍需 controller-wire 实现/验收**（见 §5）。


### 2.2a Task-34 supplemental reduced-prompt attempt（**NOT equivalent to 3571-token T1/T2**）

Lead 批准的唯一一次“短 prompt 功能性 T2”补充尝试（不改变原 3571-token 结果，不算 T1/T2 配对）：
**63E5 snapshot / L3_L1_GB=1 / NINFER_UPLOAD_TURNS=2 / NINFER_EXPERT_HOST_ARENA_MB=6144 /
`--chars 4000` → prompt=1244 tokens**（不是 1192），guard12/16，`--phases t2`。

- `t2_store`: **ok**；prompt1244, cached0, TTFT14.31/wall17.86, `store_seen=True`
  （`[lmcache] store(async) 110.2 MiB in 18.705s ... 1244 token(s) | ok=1`；LMCache server
  `Stored 1152 tokens in 17.000s`）；`_cap5` JSON 保存了此 phase。
- `t2_restore1`（fresh server）: `fetch candidates: 1244` → **`restore miss at 1244 token(s):
  prepare_retrieve missed`** → cold prefill `prefill 248.4 tok/s (1,244 tok) | decode 1.4 tok/s (7 tok)`
  → **guard-killed**：initial46345.3 / **min_free 11664.0 MiB** / elapsed **100.7s** / `free11664<12000`。
  restore1/2 没有成功记录（guard 杀死时在该 phase；`_cap5.json` 只到 t2_store）。
- **结论：reduced-prompt 也失败，仍 UNVERIFIED**（这是第6次尝试：5 次 full-prompt + 1 次 reduced-prompt）。
  此次还观察到 L1=1 下 `store ok=1` 但 fresh restore 报 `prepare_retrieve missed`（原因未定：
  L1=1 / 短 prompt archive coverage / 其他；未重试）。按 lead 指示不再重试 e2v5 T2；也不是 3571-token
  T1/T2 的等价替代。
- 证据：`.temp/stability_ttft/lmc/qwen4exp_e2_cap5.json`（t2_store only）、
  `lmcache_task13_exp_e2_t2_cap5_guard.json`、`lmc/lmc13_qwen4exp_e2_cap5_t2_store.err` /
  `..._t2_restore1.err`。

## 3. 证据/复现

```powershell
cd H:/TeleAgentWorks/ninfer-4090-port/ninfer
python .temp/qsa_stream/bench_mutex.py python .temp/stability_ttft/lmcache_task13.py `
  --artifact qwen4_q4native
# Qwen4Exp 需保持 4GB L1 server 时加 --no-restart-lmcache
```

原始 JSON：`.temp/stability_ttft/lmc/qwen4_{q4native,precision,e2}.json`、`qwen4exp_iq3.json`、
`qwen4exp_e2.json`（93F6 T1 五 phase）、`qwen4exp_native.json`（63E5 十 phase）、以及 e2 T2 尝试
`qwen4exp_e2_cap.json`（D93D header 0 phase）、`qwen4exp_e2_cap2.json`（63E5 arena2048 失败）、
`qwen4exp_e2_cap3.json`（63E5 arena8192 guard-kill，若未写也看 stderr）。
guard 记录：`.temp/stability_ttft/lmcache_task13_{exp_native,exp_e2_t2,exp_e2_t2_cap,exp_e2_t2_cap2,exp_e2_t2_cap3}_guard.json`。
run 日志：同目录 `lmc13_<artifact>[*_cap*]_<phase>.err` 与 `.temp/stability_ttft/lmcache_task13_*.run.txt`。
e2 尝试命令（exact）：
`... bench_mutex.py python .temp/qsa_stream/bench_guard.py --min-free-mb 12000 --start-min-free-mb 16000 --poll-ms 500 --log <guard.json> -- python .temp/stability_ttft/lmcache_task13.py --artifact qwen4exp_e2 --phases t2 --no-restart-lmcache --exe ...task18cd_bin/ninfer-serve.exe --out-suffix _cap3 --extra-env NINFER_UPLOAD_TURNS=2 --extra-env NINFER_EXPERT_HOST_ARENA_MB=8192`。

## 4. 限制

- 每个 restore 是 fresh server 进程，但 LMCache server 是同一进程内存中的 L1（没有跨 server 进程重启的 L2/磁盘持久化；
  LMCache 是外部服务）；只测 T=1/T=2、C1、单 prompt。
- prompt 12000 chars（约 3.58k token），不是 262k token；无 golden 比对（LMCache 只验证 return 200 /
  cached>0 / 输出完整 16 token）。
- `optout`/`off` 只证明本机不取回（cached0）；不等于 LMCache 服务端清理。
- 未测 DFlash2/MTP speculative、vision、多并发、多轮对话增长；未测 DiskKvTier（§207）与 runtime spill。
- Qwen4Exp（IQ3 full）在默认 LMCache L1=12GB 启动会触发 host-pin allowance 拒绝（精确错误见 §2.1）；
  4GB L1 是操作参数，不是源码默认改动。**Qwen4Exp e2 v5 T2 unverified**（§2.2 五次 exact 失败）；
  e2v5 T1 通过。Qwen4Exp native 的 T1/T2 在 63E5（非93F6/D93D）上通过。
- build provenance 不统一（每 JSON 自带 exe_sha256）：93F6=Qwen4三件+IQ3+e2 T1；63E5=native 十phase
  与 e2 最后两次尝试；D93D 仅 e2 一次 kill 留档。这是 host reboot/构建迭代期间的真实运行；不假称全同 build。
- benchmark 是功能性 LMCache store→fresh restore 验证 + 单次 TTFT/wall，不是吞吐/多 rep 统计。
- **policy 未实现**：本报告用显式 env 验证，不代表最终无-env 用户路径；controller auto-enable/opt-out
  仍待 controller-wire 接线与验收（见 §5）。

## 5. 最终结论 / no-env policy note

**结论（task-13/20）**：**T1 六 artifact 全通过（6/6）**；**T2 五通过（q4native、precision、q4 e2、
Qwen4Exp IQ3 full、Qwen4Exp native full），Qwen4Exp e2 v5 T2 unverified（0/1，未伪装 pass）**。
所有通过的 T1/T2 都是“store→fresh-process restore ×2，两次 cached 一致 + optout/off controls cached0”；
fresh restore cached 数：Qwen4 3583→3576（99.8%）、Flash 3571→3562（99.7%）。LMCache L1=4GB 基线
可服务五件；Qwen4Exp e2 T2 在 guard 12GB floor 下无可复现安全配置，记录为已有 host memory 限制
（不是 LMCache 路径不支持；e2 T1 已通）。

**新用户 policy 要求**：最终 user-facing path 必须 **无需用户设 env** —— controller 在 LMCache service
可用时应 auto-detect/自动决定使用；env 仅 override/debug/opt-out。本报告全部是 env-gated A/B
验证（`NINFER_LMCACHE_RESTORE=1`, `NINFER_TIER_PLE=1`），**没有实现或宣称 auto-enable**；controller-auto
接线（含服务探测/默认开/显式 opt-out）由 controller-wire 负责，需要在其 implementation 之后再做
no-env acceptance。当前测试只验证 LMCache 路径的功能正确性与资源边界。
