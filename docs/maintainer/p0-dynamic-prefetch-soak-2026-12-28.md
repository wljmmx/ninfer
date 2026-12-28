# 第六轮：动态预取控制器 P0 长稳标定报告

日期：2026-12-28 22:16–23:06 +08:00。仓库 `H:\repo-current`（HEAD `d1c72ac53`，clean）。
构建/发布 `ninfer-serve.exe` sha256 `9e3422fd40eac33a1d64c003d4631965cda06288d091a8ea3cbf586aaf97f689`（与 release 一致）。
脚本：`.temp/policy-audit/round6_p0_soak.py`；分析：`.temp/policy-audit/round6_analyze.py`。
原始数据：`.temp/policy-audit/round6/`（`p0-off.json`、`p0-dyn.json`、`p0-trial-off.json`、`p0-trial-dyn.json`、`hysteresis.json`、`analysis.txt`、`soak_all.out`）；引擎日志在 `.temp/policy-audit/round4/p0-*.engine.log`。

## 0. 结论（先看这一段）

**真实收益为负；P0 的“无 pivot/capture”和“低命中 1 轮释放 + backoff 8”两项未通过；P2 kill 条件成立。**

- **默认 live-like 负载（q4native、C8、DFlash2 k12、混合突发 + 空闲间隙）**：2 条臂共 288 个请求全部 200、0 请求错误；18 cycles 内所有 R2 轮都是 `swap` 轮（每轮 swaps=64），coverage 从 0.676 收敛到约 0.96；动态控制器**一次也没有开启 region**（`region=0` 全程），所以两臂是同一套“region=0”执行路径，实测性能差不是预取带来的。
- **强制无 swap 试验臂（`NINFER_HEAT_SWAP_BUDGET=0` + fallback 下限 0.4，让 R2 轮进入 no-swap 分支）**：动态臂 `region 0 → 31 → 0 → 1`，真实命中了 0.70% 封顶；首开 31 槽/bank 占池 134 的 23%，coverage 从 0.7794 掉到 0.6954。随后被代价模型按命中率缩到 0（`hit_rate × cold_ema × 2·top_k·lanes < 1`），**不是**按 0.5% 低命中规则释放；释放时报告了错误原因（`dynamic cold share fell below threshold`）且未进入 backoff。之后 0→1 槽/bank 重试，命中率降到 0.21%，到进程结束（round 20）仍保持 region=1，低命中 1 轮释放/backoff 8 **未观察到**。
- **释放路径有错**：31→0 释放触发 `host.replan_static_seats_from_scores()` 的 disable→enable 静态座位重排，紧接着 `[pivot] refused: installed partition lost bank=88 expert=…` 共 **34 次**，speculative 图族未捕获、全部 batch 转 eager；从 cycle 03 到 cycle 09 的 48 个请求在 pivot 失败状态下运行，同轮配对延迟 +28.6%。之后 0→1 重排（round 16）才清掉 pivot 失败，无新增 refused。
- **对“5% 是否调低 / 换合理比例关闭”的回答**：不应调低 5%。即使冷份额 22–24% 时实际命中率只有 0.70%，说明瓶颈不是启停门槛而是预测本身与静态热座位的重叠太低；调低到 3–4% 只会让 live-like（coverage≈0.96、cold≈4%）也频繁进入试探，首开尺寸仍按未测量的 `2·top_k·lanes` 先验算（C8 时 128 槽/bank 先验），只会增加负收益暴露。要换“合理比例关闭”，应该把关闭条件统一到**实测收益/代价**：按 `decide_prefetch_slots` 的 rate-sized 结果 <1 槽即 1 轮释放并 backoff 8，同时修掉原因误报与释放重排；但在真实收益为负的前提下，更合理的动作是 P2：**默认关闭自动试探，仅保留显式 `NINFER_PREFETCH_SLOTS`**，停止继续投入。

## 1. 测试设计

- 环境：live-like q4native（`R:\model\qwen4_35b_a3b_abliterated_q4native\...ninfer`），`--max-context 262144 --max-concurrency 8 --max-pending-requests 16 --prefill-chunk 4096 --kv-dtype rk4v4 --vision --spec dflash2 --controller-mode auto --kv-capacity auto --kv-residency-slack-mib auto --kv-evict auto --preserve-thinking --default-max-tokens 32768 --draft-tokens 12`；`NINFER_EXPERT_PROFILE=R:\.temp\qsa_stream\q4_expert_profile.bin`、`NINFER_PREFILL_HOST_STAGE=1`、`NINFER_LMCACHE_RESTORE=0`。
- 负载：4 组真实多轮技术对话 fixture（short 约 309 / medium 2965 / long 9165 / xlong 25219 prompt tokens），每 cycle 8 并发、每请求唯一 nonce `[p0-cXX-tI]`，每 cycle 后空闲 10s；**全部 `cached_tokens=0`**。注意：这是固定 fixture 集而非自然流量，用户已明确“看真实收益就好”，本报告以配对实测为准。
- 五段：
  1. `p0-off`：默认 env + `NINFER_PREFETCH=0`，18 cycles（144 请求）。
  2. `p0-dyn`：默认 env（动态控制器开启），18 cycles（144 请求）。
  3. `p0-trial-off`：`NINFER_HEAT_SWAP_BUDGET=0`、`NINFER_EXPERT_PROFILE_FALLBACK_COVERAGE=0.4`、`NINFER_STATE_IMAGE_DEVICE_SLOTS=1` + `NINFER_PREFETCH=0`，14 cycles（112 请求）。
  4. `p0-trial-dyn`：同 trial env、不加 `NINFER_PREFETCH=0`，14 cycles（112 请求）。
  5. `hysteresis`：trial env，45 个顺序 medium/long 请求、每请求后空闲 5s，目标观测开启/释放/backoff。
- 近似口径：TTFT_est = `wall × 1000 − predicted_ms`（含排队，非流式）；ITL = `predicted_per_token_ms`；tok/s 取服务端 `prompt_per_second` / `predicted_per_second` 的中位数。TTFT_est、ITL 都是非流式近似，仅用于同条件相对比较。

## 2. 汇总结果

| 臂 | 请求/成功 | 耗时 | prompt / completion tokens | 中位 wall | TTFT_est | prompt tok/s | decode tok/s | ITL | 错误（日志分类） |
|---|---|---|---|---|---|---|---|---|---|
| p0-off（默认，强制 region=0） | 144/144 | 654.6s | 384,866 / 15,856 | 20.18s | 10,306ms | 284.55 | 12.18 | 82.09ms | 0 pivot；9 `decode graph recapture failed: bad allocation`；0 503/COPY/worker |
| p0-dyn（默认，动态，region 全程 0） | 144/144 | 581.0s | 384,866 / 15,856 | 17.67s | 8,459ms | 300.90 | 13.22 | 75.65ms | 0 pivot；7 同上 recapture failed |
| p0-trial-off（强制 region=0） | 112/112 | 425.2s | 310,338 / 12,304 | 14.86s | 5,824ms | 345.96 | 12.41 | 80.57ms | 0 |
| p0-trial-dyn（动态） | 112/112 | 444.0s | 310,338 / 12,304 | 16.63s | 7,006ms | 323.49 | 12.62 | 79.27ms | **34 pivot refused**；1 recapture failed；0 503/COPY/worker |
| hysteresis | 45/45 | — | — | — | — | — | — | — | 0 |

### 2.1 默认臂（live-like 生产行为）

- 两臂所有 R2 轮均为 `swap`（`[hot-set] heat policy swaps=64 …`），动态维护函数只在 no-swap/install-failed/fallback 分支调用，因此默认负载下动态控制器**不能**插手 swap 轮；18 cycles 内 coverage 从 0.6319（warmup 后）变成约 0.96（最高 0.965），`cold_now≈0.04` 已低于 5% 阈值。没有任何 `[prefetch-dyn]`/`[prefetch-region]` 行。
- 两臂其实都在 region=0：p0-off `[ctl] prefetch: region=0 … NINFER_PREFETCH=0 opt-out`；p0-dyn 启动 `profile cold share 0.001291 below auto threshold 0.050000`。因此不存在“预取开 vs 关”的性能对比；测到的差异是环境噪声/顺序漂移：
  - 整体中位：dyn wall −12.46%、TTFT_est −17.93%、prompt tok/s +5.75%、decode tok/s +8.52%；
  - 分 kind 方向不一致：short prompt tok/s −21.29%，long +8.74%，xlong −12.45%；逐 cycle 也正负交替（如 c06 dyn 快 2 倍、c14 dyn 快 2.4 倍，c04/c07/c15 dyn 更慢）。
  - 因此**“关闭期间回归 ≤2%”无法用两段顺序运行证明**：同配置重复的噪声远大于 2%。从代码路径看，region=0 时两臂热路径一致（动态控制器只在空闲边界计算），未发现机制性回归；但严格验收项按“未证实”记录。
- 默认两臂共 16 次 `[wddm-governor] decode graph recapture failed: bad allocation (eager until restart)`（off 9、dyn 7），全部发生在 swap 轮后的图重捕获（region 从未开启），之后有 deferred recapture 尝试；属于现有热集换座 + 本机 WDDM 显存压力下的既有问题（live 启动 staging 也是 `budget-denied: free VRAM 1015 MiB below arena 200 MiB + reserve 978 MiB`），不是本轮动态预取引入，但验收项“无 capture 错误”**不成立**。

### 2.2 强制无 swap 试验臂（唯一让动态控制器真正工作的场景）

trial 环境让 R2 轮进入 no-swap 分支，动态控制器开始按实测 coverage/命中率调整：

| 事件 | round | 时间（相对本臂状态采样） | coverage / cold_ema | 结果 |
|---|---|---|---|---|
| 0→31 槽/bank | round 4 | 约 82s 时（t=1798469264.5） | coverage 0.7794 / cold_ema 0.2445 / lanes=8 | `[prefetch-region] resize 0 -> 31`，`[prefetch-dyn] region 0 -> 31` |
| 首次命中读数 | round 5 | 约 90s | hit 0.0%（149,760 routes） | 计划曾短暂 `armed=True` |
| 31→0 释放 | round 7 | 约 121s（t=1798469303.1） | coverage 0.6954 / hit 0.7029%（12,864,960 routes） | `hit_rate=0.0070`，cost model 计算 rate-sized=0 槽；日志 reason 误报 `dynamic cold share fell below threshold`；`quiet=0 lowhit=0`，**未见 backoff 设置证据** |
| 0→1 重试 | round 16 | 约 333s（t=1798469514.8） | coverage 0.7623 / cold_ema 0.2261 / lanes=1 | `[prefetch-dyn] region 0 -> 1`；之后无 pivot refused |
| 结束 | round 20 | — | hit 0.4787%→0.2126%（routes 18.9M→42.4M），coverage≈0.95 | region 仍为 1，**低命中 ≤0.5% 规则未触发释放** |

- 开启门：region 开启前状态连续为未覆盖（r2 cov 0.751 → r3 cov 0.772 → r4 cov 0.779），不是首轮即开；`[prefetch-dyn]` 只在变更时打印，未暴露 cold_windows 计数，无法从日志逐轮确认“恰好第 2 个连续未覆盖轮”触发（开启前还可能有 lease-settle/重排等待导致延迟），此项只能记为**部分验证**。
- 释放门：**未通过**。按代码 `hit<0.5% && routes≥4096` 应 1 轮释放并设 backoff=8；实测第一次释放发生在 hit=0.7029%（高于 0.5%），由 `decide_prefetch_slots` 的 rate-sized 结果为 0 触发（`hit_rate × cold_ema × 2·top_k·lanes = 0.0070 × 0.2445 × 128 ≈ 0.219 → 0`），因此 `prefetch_enable_backoff_` 未赋值、reason 落到了默认的 “dynamic cold share fell below threshold”。之后 0→1 重试期间 hit 已降到 0.4787%/0.3119%/0.2135%，`routes` 18.9M–42.4M，但到 round 20 进程结束 region 仍是 1，未观察到低命中释放，更无法验证 backoff 8 轮不重开。
- `hysteresis` 段：45/45 请求 200、0 错误；state 0：round 0 cov 0 region 0；round 1 no-swap cov 0.6319；round 2 仍 0.6319 时 region 变 6（`cold 0.3681, lanes=1`），round 3 coverage 1.0、`armed=True`、hit 0.0%、3,081,920 routes；之后 round 停在 3，剩余 38 个请求没有再触发 R2 空闲轮，因此未观测到释放/backoff 转换。该段可作为“开启后命中率 0%”的补充证据，不能验证释放。

### 2.3 性能配对（真实收益）

- 只有 1 个完整突发周期（cycle 03）是在 region=31 槽/bank 下运行：配对 trial-off 同 cycle 的中位 wall 26.27s → 26.88s（**+2.3% 更慢**）、TTFT_est 10.57s → 10.04s、prompt tok/s 331→308（−7.0%）、decode tok/s 6.92→7.38（+6.6%）、ITL 145→136ms。只有 8 个请求，且是不同并发请求混合，不能称为收益。
- 整个 trial 臂：dyn 中位 wall 16.63s vs off 14.86s（**+11.9% 更慢**）、TTFT_est +20.3%、prompt tok/s −6.5%、decode tok/s +1.6%、ITL −1.6%。这不是纯预取代价，而是两个混杂因素叠加：
  1. 释放后的静态座位重排把 seats 用当前热表重算，dyn 的 coverage 从 0.6954 跳到 0.9509（off 臂整个 trial 只有 0.75–0.79，因为 budget=0 不发生 swap/重排）；所以 cycle 11–13 的 dyn 相比 off 反而更快（13.3→10.7s、18.1→16.5s、20.5→19.6s）——**这来自静态座位重排，不是预取**；
  2. cycle 04–09（region=0、但 pivot refused 尚未清除）48 个请求：dyn 中位 wall 18.67s vs off 14.52s（**+28.6% 更慢**）、TTFT_est +24.8%、prompt tok/s −20.0%、decode tok/s −15.3%，与 pivot refused→eager 降级吻合。
- 因此真实收益结论：**没有测到任何正的吞吐或延迟收益；在唯一 region 正常开启的周期里还略慢；释放路径的 pivot 失败另造成一段明确退化。**命中率 0.70% 属于“代价模型立刻判 0 槽”的量级（在 cold≈24.4%、lanes=8 时，要保住 1 槽/bank 需要 hit ≥约 1.6%；0.5% 的固定低命中线比其他价模型松得多）。
- 开启时长：region=31 观测持续约 38.6s（状态采样区间；覆盖 1 个完整周期+空闲），region=1 观测约 85s 至臂结束；合计 32/112 请求（28.6%）在 region>0 状态下发起。

## 3. 验收逐条

| 验收项 | 结果 | 证据/说明 |
|---|---|---|
| 连续 2 个空闲未覆盖轮才开 | **部分通过** | trial-dyn r2–r4 连续未覆盖后才开；hysteresis round 2 开启。`[prefetch-dyn]` 不打印 cold_windows，未逐轮证明恰好第 2 轮（lease-settle 可能延迟重排），且未验证“仅 1 个未覆盖轮不开”。 |
| hit<0.5% & routes≥4096，1 轮释放并 backoff 8 轮 | **未通过** | 首释发生在 hit=0.7029%（rate-sized=0，非 lowhit 分支），reason 误报且没有 backoff 证据；随后 region=1 在 hit=0.4787%/0.3119%/0.2135%（routes 18.9M–42.4M）下仍保持到 round 20，未触发 lowhit 释放。hysteresis 段未再出 R2 轮。 |
| 关闭期间性能回归 ≤2% | **无法证实（按未通过记录）** | 默认两臂都 region=0，顺序运行差异 −12.5%～+5.8% 且分 kind 方向相反，噪声远大于 2%；trial 臂顺序相反（+11.9% 更慢）且含 pivot 降级/座位重排混杂。没有证据表明动态控制器在 region=0 热路径引入回归，但也不能宣称 ≤2%。 |
| 无 pivot/capture/503 | **未通过** | 请求层 0 个 503/COPY FAILED/worker failed；但 trial-dyn 34 次 `[pivot] refused: installed partition lost` + 1 次 recapture failed；默认两臂 9/7 次 `decode graph recapture failed: bad allocation`。hysteresis 0 次。 |

## 4. 对“5% 是否调低 / 换合理比例关闭”的评估

- **不建议调低 5%**。5% 是开启前的冷份额条件（cold_now=1−coverage，连续 2 轮）。在强制场景 cold≈22–24% 下，真实命中率也只有 0.70%，且 coverage 在 region 开启期从 0.7794 掉到 0.6954；调低到 3–4% 只会让默认 live-like（coverage≈0.96、cold≈4%）也具备开启条件（虽然 swap 轮不维护，但一旦出现 no-swap 轮就会开），而低冷份额下唯一可预期的命中率更低。换句话说，**问题在预测本身（prev 历史预测与静态热座位重叠低）和初始试探尺寸/释放路径，不在 5%**。
- **合理的“比例关闭”应改为收益口径并统一**：
  - 当前代码里关闭有两个互相打架的口径：写死的 `hit<0.5% && routes≥4096`，以及 `decide_prefetch_slots()` 的 `want = hit_rate × cold_share × 2·top_k·lanes` 向下取整到 0。实测后者在 hit=0.70% 时就先把 region 缩到 0，导致前者永远没机会按设计触发、release reason 也错。
  - 若保留自动试探，建议统一为：**rate-sized 槽位 <1 且 routes≥4096 → 1 轮释放，写明确的 `hit_rate` 原因并设 backoff=8**；同时**首开探针要小**（当前先验 `2·top_k·lanes = 128` 槽/bank，再乘 cold_ema≈0.244 → 31 槽，占池 23% 太多；建议首开 cap 到 `2·top_k`≈16 槽/bank 或更小，并且不要按配置 lanes=8 放大首次试探，命中率证明有效后再按实测生长），释放时必须修掉 `replan_static_seats_from_scores` 后的 pivot refused（否则每次释放都触发 eager 退化和明确延迟回归）。
- **但按 P2 kill criteria，建议不修也不继续投入**：首开命中率 0.70%、复测 0.21%，吞吐/延迟无改善，且有释放后 pivot 失败。应把“自动开启”降级为仅显式 `NINFER_PREFETCH_SLOTS`（默认不自动试探），保留代码与报告供将来换模型/换预测源再评估；这与 P1 的“仅 P0 显示收益才做”一致，本轮不进入 P1。

## 5. 发布/live 恢复

- 本轮未改仓库代码、未重新发布 exe；release exes 保持 `ninfer-serve.exe` `9e3422fd…` 等 round5 哈希。
- P0 结束后已通过 release console（PID 122348）`/api/launch` 恢复 live：**引擎 PID 2708**，`/health` `{"status":"ok"}`；smoke HTTP 200（29 prompt / 14 completion / finish=stop / 0.74s）。
- 恢复后 live 状态：phase=profiled、coverage=0.6761、round=1、last_action=swap、swaps_total=64；prefetch `decision=auto-off`、`region_slots_per_bank=0`、reason `profile cold share 0.001291 below auto threshold 0.050000`；页面 `http://127.0.0.1:8099/?tab=inst` HTTP 200 且含动态原因中文化；runtime free_mib≈1221.7、wddm_active=false；staging `budget-denied`（free VRAM 1015 MiB < arena 200 + reserve 978，属环境显存不足的既有保守拒绝）。
- 更新 `.temp/heat-r2/live_launch_record.json`（enginePid=2708、restoredAt、smoke、prefetch、staging）与 release `manifest.json`（新增 `task191`，`liveLaunch` 更新）并重建 `SHA256SUMS.txt`（112 项）；`manifest.json` sha256 `c2c3457d1b44d995385e054590b1d03ec3630c6c76ac649d1276e5431c3db621`。release console.html `f1f59adc…`、serve `9e3422fd…` 未变。

## 6. 数据文件索引

- `.temp/policy-audit/round6_p0_soak.py`、`round6_analyze.py`
- `.temp/policy-audit/round6/p0-off.json`、`p0-dyn.json`、`p0-trial-off.json`、`p0-trial-dyn.json`、`hysteresis.json`、`analysis.txt`、`analysis_interim.txt`、`soak_all.out`
- engine 日志：`.temp/policy-audit/round4/p0-off.engine.log`、`p0-dyn.engine.log`、`p0-trial-off.engine.log`、`p0-trial-dyn.engine.log`、`p0-hysteresis.engine.log`
- 本次关键日志行：
  - `[prefetch-region] resize 0 -> 31 slot(s)/bank at idle boundary (pool=134 slots/bank, region=31)`
  - `[prefetch-dyn] region 0 -> 31 … coverage=0.7794 cold_ema=0.2445 lanes=8 hit_rate=-1.0000 routes=0`
  - `[pf-region] bank=102 31 slot(s)/bank | form=vram(default) staged=1 | hits=… calls=321624 (0.3%) | fill=dev(select=0 placed=0 applied=0 already=0 ring-full=0 undrained=0)`
- `[prefetch-dyn] region 31 -> 0 … coverage=0.6954 cold_ema=0.2923 lanes=8 hit_rate=0.0070 routes=12864960 quiet=0 lowhit=0`
- `[pivot] refused: installed partition lost bank=88 expert=11`（34 次，bank 均为 88）
- `[hot-set] idle state transition applied: prompt_tokens=25219 bucket=32k phase=profiled profile=R:\.temp\qsa_stream\q4_expert_profile.bin graphs=recaptured prefix_cache=released`
- `[wddm-governor] decode graph recapture failed: bad allocation (eager until restart)`（默认 off 9、dyn 7 次）

## 7. P2 收口（默认关闭自动试探）

按 P2 kill criteria 实施：

- `ModelInstance` 增加 `NINFER_PREFETCH_DYNAMIC` 显式 opt-in 门控（`1/on/true` 才开启；默认不设置即关闭）。
  构造期的 `auto_eligible` 与空闲轮次的 `maintain_dynamic_prefetch` 都要求该门控；默认
  `region=0 / decision=auto-off`，`reason` 为
  `automatic prefetch trials disabled after P0 soak (0.70% hit, negative net benefit); set NINFER_PREFETCH_SLOTS=N or NINFER_PREFETCH_DYNAMIC=1 to opt in`。
  显式 `NINFER_PREFETCH_SLOTS` / `NINFER_PREFETCH_MODE` / `NINFER_PRED_RING` /
  `NINFER_PREFETCH_SIGNAL` / `NINFER_PREFETCH_PREDICT` 覆盖保持原有优先级，不受该门控影响；
  `NINFER_PREFETCH_DYNAMIC=1` 仅用于重新打开自动 carve + 动态 enable/resize 的实验。
- 释放口径修正（仅 opt-in 路径）：rate-sized 到 0 槽时显式记录
  `rate-sized to 0 slots: measured hit rate %.4f%% below cost-model floor` 并设置 backoff=8，
  不再落回误导性的 “dynamic cold share fell below threshold”。
- 控制台 `hsReasonZh` 增加默认关闭原因与 rate-sized 释放原因的中文化，测试断言覆盖。README.md /
  README.zh-CN.md 与 tools/console/README.md 同步更新；本报告副本入库
  `docs/maintainer/p0-dynamic-prefetch-soak-2026-12-28.md`。
- 已知未修复（仅影响显式 opt-in 实验）：释放 replan 触发的 pivot refused；低命中 1 轮释放 +
  backoff 8 的完整闭环未在 P0 观测到。默认运行不会进入该路径。

## 8. P2 发布与 live 验证（2026-12-28）

- 代码/文档提交：`58ffa49283f3a9f1e341252cc0c575957cf0f9e6`（`feat(prefetch): default-off automatic
  region trials after P0 soak`）；仓库 `qsa-host-tier-batch-pager` 分支。
- 构建（`build-win/apps`，全部 rc0）：`ninfer.exe` sha256
  `48cfa0471e24e798a9c45e9e2c4fac869b40995f3d7497c930e70c79a5396925`、`ninfer-serve.exe`
  `3e5e772089b7e3017970f6b50047de99621d740230b1addaef7a7c15d768f7b1`、`ninfer-perplexity.exe`
  `958106ebf2363554a613b175039027e8a6efa0d44b56948c911093afb10dbe9d`。
- 门禁（`round7_gates.txt`）：base 7 臂 24-id/PPL 逐位同前（PPL `0.161607/1.175399`）；precision
  `0.163670/1.177825`；e2 `0.161579/1.175366`，全部 rc0。控制台三套测试通过（含新增默认关闭原因与
  rate-sized 释放原因中文化断言）。
- 启动检查（build-win，`[ctl] prefetch:` 日志）：默认环境 `region=0 … decision=auto-off
  reason="automatic prefetch trials disabled after P0 soak …"`；`NINFER_PREFETCH_SLOTS=8`
  `region=8 slot(s)/bank … decision=env-override`，显式覆盖仍生效。
- 发布（`R:\infer-a3b-release-20261224-final7`，旧文件备份 `.temp/release-backup-round7`）：三个 exe
  已替换；`console/console.html` sha256 `9af50ceddca1cf74d404e45b18fa87e84304abcfb47ba64ad660f027edbad7f4`、
  `console/README.md` `6ffa74e493d14a7e354c87fc97863806a08e61c7159f0ff8fee61f37136ffd8d`、
  测试 `e4002fef…`、`docs/p0-dynamic-prefetch-soak-2026-12-28.md` `69269e04…`；
  `manifest.json` 新增 `task192`、更新 `consoleUi` 与 `liveLaunch`，`SHA256SUMS.txt` 113 项重建。
- live 恢复：通过 release console（PID 122348）`/api/launch` 启动，引擎 **PID 130408**；`/health`
  ok；smoke HTTP 200（29 prompt / 14 completion / finish=stop / 0.72s）；页面 200 且包含新中文原因
  “自动预取试探已在 P0 标定后关闭”。live 状态：phase=profiled、coverage=0.6761、round=1 swap、
  prefetch `decision=auto-off`、`region_slots_per_bank=0`、reason 为默认关闭文本；staging
  `budget-denied`（free VRAM 892 MiB < arena 200 + reserve 978，环境既有）。
