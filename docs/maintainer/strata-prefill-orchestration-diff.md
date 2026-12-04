# Strata prefill 编排 ↔ NInfer 机制级 diff 与 4K 归因（P5，2026-12-05）

对照基准：**官方 CUDA 实现** `H:\TeleAgentWorks\.temp\strata-official\`（`engine/src/prefill/prefill.cpp` 4,900+ 行，
`engine/src/qwen35/q36_engine.cu`，`include/strata/core/expert_source.hpp`）。同机日志：
`H:\TeleAgentWorks\.temp\i125\strata125b.log:147-149`（4,063 token）。
我们侧：`H:\TeleAgentWorks\repo` HEAD `56e2bc8d5`，4K = `.temp\i139\fox4050.args` + 5 项 env（`P5base1`）。

**一句话**：Strata 的 prefill 编排里没有任何黑魔法——它也是逐 kernel eager launch、独立拷贝流、
`cudaStreamWaitEvent` 排 GEMM；真正把 host 拿掉的是**「启动时把专家补集一次性 pin 进 RAM + prefill 期间喂全补集（不看 routing）」**，
于是每层 host 只需 launch（31 ms/4K）。我们的 `wait_for_progress`/事件排序（ledger 128）**已经不是差距**：
差距是每层在关键路径上的 **host fill 腿（`front` ≈13.7 ms/层）**，而它的根因是 **host tier 的 seat window 让同一批专家反复重填**。

---

## 1. Strata prefill 端到端时序（精确到函数/行号）

### 1.1 进入：一块 prompt 一次 `prefill`
```
q36_engine.cu:3685  "a prompt in chunks (eager), one token from the decode graph"
  → prefill(...)  prefill.cpp:4600+
     ├─ :4629  const bool stream_all = m.ring > STAGE && T >= stream_all_min() && m.src != nullptr;
     │         STAGE=8 (:321)；stream_all_min() :648 默认 **1,024**（:612 文案 "chunks of %lld tokens or more
     │         stream every expert the card does not hold"）
     ├─ :4666  struct StreamEntry { int32_t l, e; const uint8_t* blob; int job; };
     ├─ :4670-4724  **一次性预发计划**：for l=LB..LE → for e=0..n_expert（expert id 升序）
     │         resident 跳过（host_res[l*NE+e]>=0）；否则
     │           m.src->transient(l,e)  → 走 Stager job（:4700）
     │           m.src->blob_stable(l,e) → 直接拿 host 指针（:4701）
     │         seq_start[l] 记录每层区间（:4689/:4721）；最后 m.stager->start(std::move(js))（:4724）
     │         **全程不读 routing**
     ├─ :4757-4760 / :4807  threaded_issue = stream_all && issuer_on（默认开）
     └─ :4831  issuer = std::thread(..., "strata-issue", core::OnDevice od(m.device))
```
⇒ 一次 chunk 的**全部**专家字节在进入层循环之前就已排好序、定好源指针，**host 不再参与每层决策**。

### 1.2 数据面：环槽 + 设备事件（`prefill.cpp`）
```
环槽：ring_slots(T) :843-879 —— T>=floor 时默认 384（或 fused 时 1024，:825-830 注释：ring 与 expert cache 抢 VRAM）
      槽地址 stage_dev[sl]，sl = idx % m.ring（:4880）
issuer 线程循环 :4873-4915
  :4874  while (idx >= a_consumed + (size_t)m.ring) std::this_thread::yield();   // 只受"已归还槽水位"限
  :4893  if (live[sl]) cudaStreamWaitEvent(m.copy, m.used[rel], 0);             // 拷贝流等设备事件（不等 host）
  :4901  cudaMemcpyAsync(m.stage_dev[sl], en.blob, bytes, cudaMemcpyHostToDevice, m.copy);
  :4904-4907  若源是 transient 文件：先 m.stager->wait(en.job)（Stager 用 16 槽 pinned 环 + 线程池做 host 拷贝，:1126-1320）
  :4909  cudaEventRecord(m.copied[sl], m.copy);
  :4914  a_issued.store(idx+1, release);
消费侧（计算流 m.cs，host 不在环）
  :4921  wait_issued(k)                    // 自旋 a_issued>k，正常情况下 issuer 早已跑在前面 → 立即返回
  :4928-4930  wait_copied(k, slot)  ==  cudaStreamWaitEvent(m.cs, m.copied[slot], 0)   // **设备事件排序**
  :4942-4944  give_back(upto) → a_consumed.store(upto)                               // 放行 issuer 复写
```

### 1.3 层内 kernel 序列与消费点
```
:4977  for (l=LB; l<LE; ++l)
  :5013/:5052 PLE（层 1 的 embedding）
  :5074  for (half = 0..1)   // attention half / ffn half
    :5085-5169 hyper-connection norm/proj
    :5194-5210 GDN / :5243-5573 QSA(注意力 + indexer)
    :5587      router: route(m.logits, m.ids, m.w, T, ...)          // ids 留在 **设备** 上
    :5760+     MoE
      :5777      fused::group(m.ids, T*K, K, n_expert, m.GU, m.slot_dev, m.src_dev, m.cs)  // 设备侧分组
      :5795-5856 batch 循环（expert id 升序，per = max(1, ring/3)）
        :5805      b.blob[e-e0] = m.stage_dev[k % m.ring]      // **批内地址 = 固定环槽**，不是按 ids 解析的池槽
        :5818-5819 wait_issued(k-1); wait_copied(k-1, (k-1)%m.ring)   // 每批只等一次（拷贝流有序 ⇒ 最后一块覆盖前面）
        发射 fused experts kernel
        :5848-5851 for(kk) cudaEventRecord(m.used[kk%m.ring], m.cs)   // 设备侧还槽信号
        :5853      give_back(consumed)
    :7623-7633 MoE combine
每层末/每层头 **无 host 同步**：:4960-4969 的 cudaStreamSynchronize 只在 STRATA_PF_STEP_SYNC=1 诊断时；
:4993/:4995 是 progress_beat() watchdog，不是同步。
host 决策点只剩：预发计划（一次）、chunk 循环边界、以及 opt-in 的 routed_stream（STRATA_PREFILL_ROUTED_STREAM=1，:4779/:6010，
默认关——即便开了，也是 router **之后**才 publish 裁剪集，属于"额外优化"而非默认编排）。
```

### 1.4 路由 ids 如何到数据面
- **默认（stream_all + fused kernel）**：ids 全程留在设备，`fused::group`（:5777）在 kernel 里选行；host **不回读**。
- host 回读只存在于非 fused 的 else 分支（:5862-5874，"group the (token,k) pairs by expert on the host"，`m.up_ring.d2h_sync`），4K 的 native/quantized 路径不走。
⇒ 我们 `expert_stream.cpp:6053` 的 `copy_bytes_status(D2H)` + `:6059 cudaStreamSynchronize` + `ffn.cpp:2080` 传 host ids，是 Strata 默认路径上**不存在**的一步。

### 1.5 图捕获的粒度（关键否证）
- prefill **没有** CUDA graph：`prefill.cpp` 全文无 `cudaGraph`/`BeginCapture`；`q36_engine.cu:1645-1648` 明说图只覆盖 "the decode step / a verify window / mtp1 draft"，:3709 decode 走 `graph_run(gs().g1, ...)`，prompt 走 eager（:3685）。
- ⇒ **"prefill 整段/整层 graph capture"不是 Strata 的机制**，不要照抄这个方向；Strata prefill 靠的是"host 无事可做"而非"host 不做"。

### 1.6 Strata 的 host 每层到底付什么
`strata125b.log:147-149`（4,063 token，同机）：
```
prefill timing: 4063 tokens, GPU timeline 1609 ms, wall 1610 ms, host staging 31 ms
  wait copy 409 (25.4%) | gemm gate/up 250 | gdn 184 | qsa attn+proj 188 | combine 109 | hc 208 | router+shared 39
  host grouping 10 (0.6%)
host: chunk setup (PLE rows, the expert stream plan) 0 ms, waiting for each chunk 6 ms, after each chunk 0 ms
```
⇒ Strata 的 host 总计 **31+6 = 37 ms**；但它自己的计算流里也有 **409 ms "wait copy"**（25.4%）——
即它的模型是「拷贝机永远有活、计算流最多等 25%」，而不是「零等待」。

---

## 2. 机制对照表（同项同口径）

| # | 机制项 | Strata（官方 CUDA） | NInfer HEAD | 判定 |
|---|---|---|---|---|
| 1 | 专家字节的 host 形态 | **启动时 pin 整个补集**：`expert_source.hpp:954-961`（`pin_cache_complement`，startup 用 unbuffered `read_direct` 直读成 pinned RAM 拷贝） | 20,092 MiB pinned arena（`[host] pinned prefix: pinned=20092 MiB / pageable=0`）+ artifact page cache；`src_ram` 仅 **11,775 MB**（含 churn） | ❌ **不同**，这是慢 2× 的主因 |
| 2 | prefill 期 DMA 源 | pinned `blob_stable()` 指针，**无 host memcpy**（`:220` "for a copy that runs asynchronously"；`:235-237` "can DMA it directly (no staging copy on the CPU)"） | 源 = artifact page cache 映射，必须 **CPU memcpy 进 pinned arena**（`host_expert_residency.h:935-956 submit_fill` / `:961-969 fill_barrier`） | ❌ **不同**：每层多一次 254 MB 主机拷贝 |
| 3 | 喂多少 | **全补集**（4K：每层所有非驻留专家，逐 expert id；约 26.9 GB/prompt） | 只喂本层 routing 所需（408 键/层，254 MB/层，10 GB/prompt） | 口径相反；Strata 字节多 2.7× 但仍在预算内 |
| 4 | 拷贝目的地 | **固定环槽** `stage_dev[k % ring]`（:5805），地址与 routing 无关 | 按 ids 解析出的 **pool 槽**，pick 时冻结、submit 时 `slot_of` 校验（`expert_cache.cpp:5852-5871`，:5860） | ❌ 不同：我们的目的地依赖 routing ⇒ 无法在 routing 前预发 |
| 5 | host 是否每层决定 | 否，一次 `std::vector<StreamEntry> seq`（:4670-4724） | 是，每层 pick/prepare/publish（`progress()` :5369-5419、`pick_upload_turn()` :5443） | ❌ 不同 |
| 6 | 预发深度 | 整个 chunk（层数 × 专家数），受 ring 槽数限 | `stage_depth` turn × `upload_batch` 键（每层窗口） | ❌ 不同（量级差 1–2 个数量级） |
| 7 | 排序方式 | **设备事件**：`cudaStreamWaitEvent(m.cs, m.copied[slot])`（:4930）+ `used[slot]` 还槽（:4893/:5848） | **已实现**：`cudaEventRecord(turn, copies)` + `cudaStreamWaitEvent(stream, turn)`（`expert_cache.cpp:5833-5846`）；`wait_for_progress` 已不阻塞（:5948-6071） | ✅ 已对齐（ledger 128）⇒ 再移植无收益 |
| 8 | routing ids 回读 | 默认不回读（`fused::group` 设备侧，:5777） | 每层 D2H + `cudaStreamSynchronize`（`expert_stream.cpp:6053/:6059`），或批量 fetch（`ffn.cpp:441-454`）后传入（:2080） | ❌ 不同；但 P3u 已量化它是 ~4 ms/层量级，非主因 |
| 9 | 图捕获 | prefill **无图**（1.5 节） | 无图（`NINFER_GRAPH` 需 all_experts_resident，`model_instance.cpp:2581-2622`） | ✅ 都不是机制 |
| 10 | 每层 host 自耗 | ~0（31 ms/4K） | **≈18 ms/层**（40 层 ≈730 ms = `[split] front 13.7 + wait 4.4` + set/fill/publish 168 ms） | ❌ 差距全部在这里 |
| 11 | 计算流空闲 | GPU timeline 连续（只有 25.4% wait-copy） | **782.7 ms / 34.9% idle**（nsys，K1 行） | ❌ 同因 |
| 12 | 内核总忙 | 1,609 ms（4,063 tok） | **886.3 ms**（4,052 tok）= 0.55× | ✅ 我们内核更快，与用户判断一致 |

---

## 3. 2.1–2.2 s 的定量归因（同口径拆段）

基线（`P5base1`，同机同 args 同 5 项 env）：`generate text prefill **2.2 s**` / `1.83k tok/s`；nsys（K1）：内核 **886.3 ms**、GPU 空闲 **782.7 ms（34.9 %）**、HtoD 1,077 次 / 670.3 ms / 14,740 MiB。

| 段 | 我们 | Strata 同口径 | 差额 |
|---|---|---|---|
| device kernel 忙 | 886 ms（6,146 launch/77 kernel） | 1,609 ms（含其 DMA 隐于其中） | **我们 −723 ms** |
| 计算流等拷贝事件 | 并入上面的空闲 | 409 ms（25.4 %，显式计入 timeline） | 我们把它变成了**空闲**而不是等待 |
| host 每层编排（fill+wait+set/publish） | **≈730 ms**（`[split] front=13.748 ×40 + wait=4.388 ×40 + prepare/set/fill/publish≈168`） | 37 ms（31 staging + 6 chunk wait） | **+693 ms** |
| 其余 host-only（tokenize/PLE/输出头/记账） | ≈2,150 − 886 − 783 ≈ **480 ms** | 0（含在 timeline 内） | ≈+480 ms |

⇒ **2.15 s ≈ 886（内核）+ 783（被 host 挡出的空闲）+ 480（host-only）**。
把 783 ms 的空闲拿掉 ⇒ **≈1.37 s**，正好落在 Strata 同机 1.0–1.6 s 区间；这就是 ≤1.5 s 目标的全部空间，**不需要改 kernel**。

空闲的生成机制（机制级，非噪声）：
1. 每层 MoE 的发射依赖 **本层 routing**（`ffn.cpp:2080` 的 `ensure(ids...)`）；
2. routing 之后要 **先把本层 254 MB 从 page cache 拷进 pinned arena**（`fill_barrier_front` 等队首，`expert_stream.cpp:5471`），再等 DMA/事件（`:5457` `wait_for_progress`）；
3. 所以 host 只能在 GPU 已经进入第 L 层的 router **之后**才开始准备第 L 层的数据 ⇒ 永远比 GPU 晚一步；
4. 我们每个 turn 只有 8 个 turn 深度（`NINFER_UPLOAD_TURNS=8`）且 `window=1` 让座位每层重排，**上一层的 fill 无法替下一层预热**。

Strata 的 26.9 GB 全补集从不进关键路径，是因为它 **① 不依赖 routing（可与 attention 并发）② 源是 pinned（无 CPU 中转）③ 深度是整个 chunk（环槽 384–1024）**。三个条件我们**只缺 ①③ 的深度**，而 ② 被我们的 arena 布局限制（见 §5）。

---

## 4. 移植尝试（P5a / P5b）——数据与结论

### P5a：照 `pin_cache_complement` 在 startup 把补集填进 host tier
实现（已回退，补丁见下）：`NINFER_HOST_PRIME=1` 时在 `model_instance.cpp` 的 `streams[i]->attach_host(residency)` 循环后，
对每个非 resident bank 造 `0..bank.count-1` 调 `residency->fill_ahead(ExpertBankId{b}, all)`（`host_expert_residency.h:911`），
再 `residency->fill_barrier()`（:961），打印 `[host] prime: …`。
| 臂 | 配置 | prime 耗时 | prefill | front 首层 | src_ram |
|---|---|---|---|---|---|
| base | grant 20,092 MiB | — | **2.2 s / 1.83k** | 13.748 ms | 11,775 MB |
| P5a-1 | + `NINFER_HOST_PRIME=1` | 6.260 s（73,728 expert / 144 bank） | **4.4 s / 922.4** | 59.874 ms | 11,775 MB（不变！） |
| P5a-2 | + prime + `NINFER_EXPERT_HOST_ARENA_MB=32018`（pin 整个补集，32 GiB 单次注册成功） | 6.825 s | **4.1 s / 996.0** | 59.874 ms | 11,775 MB（不变！） |
⇒ **否证**：prime 后 `src_ram` 逐字节不变 ⇒ 预填充的座位在层/步边界被丢弃（host tier 是**按步换窗**的缓存：
`expert_cache.cpp:1765-1777` Ledger 111 `layer_window`；`expert_cache.h:155/:413`；`host_expert_residency.h:996-1006`
"replaced wholesale on every step - that is what makes the tier follow the layer"）。6.3 s 额外读还冲刷 page cache，首层 front 反涨到 54–60 ms。
⇒ **Strata 的 startup pin 不能直接移植**：它假设"补集常驻且地址不动"，我们是"每步重排的窗口缓存"。

### P5b：seat window —— 找到真正的开关
| 臂 | `NINFER_EXPERT_LAYER_WINDOW` | prefill | `[split] … front` | 备注 |
|---|---|---|---|---|
| base | 1（文档 4K env） | 2.2 s / 1.83k | 13.748 ms | |
| P5b-1 | **不设**（默认） | **300 s 超时（挂死）** | **0.000 ms** | `uploaded=375/408`、`src_ram=9849.6` ⇒ **fill 腿消失** |
| P5b-2 | 8 | 2.4 s / 1.68k | 15.105 ms | 变差 |
| P5b-3 | 48 | 2.1 s / 1.93k | 13.435 ms | 略好，噪声内 |

⇒ **`front` 完全由 seat window 决定**：window=1 ⇒ 每层重填（13.7 ms）；撤掉 window ⇒ **0.000 ms**。
P5b-1 证明了「把 fill 腿拿掉」值 **≈550 ms**（13.7×40），与 §3 的 783 ms 空闲自洽。
但撤 window 的路径在 HEAD 上**不收敛**（>300 s 超时），原因已定位：**CPU 专家旁路被打开**——
该 run 的 stderr 出现 `[cpu-half] experts=21 tokens=4050 fill=0.006ms compute=**6919.817ms**`、
`experts=95 compute=14539.101ms`、`experts=86 compute=13635.044ms`（每 expert 153–330 ms），
即 seat window 与**放置/CPU-share 规划器**耦合：撤掉窗口后规划器把专家判给 CPU 腿，prefill 退化到 CPU 算 MoE（4050 token × 数十专家）。
⇒ P5b-1 的 `front=0.000` 虽然真实，但**不是"单独拿掉 fill 腿"的干净测量**，不能据此直接说 550 ms 可拿。
要拿到这 550 ms，必须先让"无窗口的放置规划 + 不上 CPU 腿"同时成立（下一刀入口：`[ctl] cpu leg/share` 的触发条件 + `begin_step` 的座位重排），所以本轮**不提交**。
补证（P5b-1b）：撤 window + 显式 `NINFER_CPU_PATH_POLICY=off;NINFER_CPU_LEG_ACT=off` 重跑，`[cpu-half] experts=21 tokens=4050 fill=0.006ms compute=**7064.058ms**` 仍然出现 ⇒ CPU 腿不是这两个开关拉起的，而是"无窗口 ⇒ 放置规划判给 CPU"的旁路；该旁路与 seat window 强耦合，必须一起改。

---

## 5. 哪些 Strata 机制在本架构下不可移植（源码证据 + 原因）

1. **`pin_cache_complement`（启动时 pin 整个 26.9 GB 补集）** —— 不可直接移植。
   证据：`expert_source.hpp:954-961`；`prefill.cpp:4701` 直接用 pinned 指针 DMA。
   原因：我们的 host tier 是**窗口缓存**（`expert_cache.cpp:1765-1777`，`host_expert_residency.h:996-1006`），
   座位按 step 重排，startup 预填充到第一次 `begin_step` 就被作废；且 63.7 GB 机器上 32 GiB pinned + 29.8 GiB artifact
   page cache + 24 GiB VRAM 会互相挤压（P5a-1 实测 page cache 冲刷 ⇒ 变差 2×）。
2. **固定环槽地址（拷贝目的与 routing 无关）** —— 语义上无法照搬。
   证据：Strata `prefill.cpp:5805`；我们 `expert_cache.cpp:5852-5871`（:5860 的 `slot_of[key] == publish_slots[i]` 不变量）。
   原因：我们的拷贝目的地**就是 pool 槽**（省一次 VRAM 内拷贝），而 pool 槽由 routing 的 pick 决定、层间还会 rebase；
   若改成 Strata 的固定环槽，等于在 VRAM 里再加一份 `ring_slots × blob` 的落地区，MoE kernel 还要支持"从环槽取"，
   这不是编排改动而是 kernel 接口改动（P4e 的 `NINFER_HOST_FULL_PIN` 已从侧面证明：把整条上传腿拿掉只值 39.5 ms/token decode，且算术改变）。
3. **prefill 图捕获** —— Strata 根本没有这个机制（`q36_engine.cu:3685/:3709`），不构成移植项。

## 6. 次优方案（下一刀，优先级从高到低）

1. **修 P5b-1 的挂死点，把 seat window 在 prefill 期放开**（唯一已证明有 ~550 ms 收益的杠杆）。
   入口：`expert_cache.cpp:1765-1777` 的 `layer_window` 与 `begin_step` 的座位重排；先定位超时是在
   `[ctl] cpu leg` 之后哪一步（第一块之后、第二块之前），再决定是"window=块内层数"还是"keep_seated_until_chunk_end"。
2. 若 window 放开后 RAM 不够（4K 触碰 ≈19 GB > 11.8 GB src），再评估 **按 chunk 把 `src_ram` 提到 ≥19 GB 的 pinned**，
   并用 `NINFER_HOST_PRIME` 的**正确形态**（在 chunk 开始、`begin_step` 之后 prime，而不是 startup）替代 §4 的启动期 prime。
3. **不要**再投入：设备事件排序（已对齐）、feed 深度/线程/同步类旋钮（P3t″ 已穷举）、graph capture（Strata 无此机制）。
4. **不要**再投入：分段 MoE + 逐批放行（Strata `prefill.cpp:5795-5856` 那套的移植）。P6/P7 已把 `defer_reduce` 算术修对并做到 fill 的**批级可见**（每批 `fill_barrier_front`），逐位通过；但在正确的 pinned 基线上整层一批仍慢 1.2 ms/层、批级交错慢 5.9 ms/层——fill 与 upload 共用同一条宿主带宽腿，"放行"只能重排不能并行（§6.1 末三条）。

### 6.1 P5c 实测进展（2026-12-05，HEAD `f123fa153`，探针 `NINFER_P5C_PROBE`，臂日志 `H:\dshworkfiles\p5c-*.err` / `ring1-*.err`）

- **fill 腿是首触冷数据，不是被丢掉的驻留数据**：4K（4052 token / chunk 4096 / 48 层）host tier 的 miss 每层 667–1,307、累计 **42,261** 键 ≈ 26 GB ≈ 整个补集（73,728 键）；hit 累计仅 8,949；`evict=0` 到第 19 层，occ 涨满 30,747/30,747 之后才每层 evict 647–874。一个 prefill pass 里每个专家只被路由一次 ⇒ **提容量 / 改座位窗口都消不掉这 254 MB/层**（P5c）。
- **pin 整个补集 = 更差 2.2×**：`NINFER_EXPERT_HOST_ARENA_MB=32018`（`slots=49,020`、全程 `evict=0`、hit/miss 累计与基线**逐位相同**）⇒ front 29.8–76.4 ms、prefill **975 tok/s**。32 GB pinned 挤掉 page cache，artifact→arena 的 memcpy 从 RAM 读退化成 SSD 读。P5a 的变差机制就是这个（不只是"座位在层边界被丢"）。
- **账目修正（对 §3 与 v13 §11-P3z 的口径）**：`[split] layout` **已经包含** `front`。同一 run 的探针量：`layout 18.054 = set 1.428 + fill 提交 2.554 + publish 0.264 + front 13.772`（`layout_ms` 从 `expert_stream.cpp:4229` 计到 `:5594`，`front` 从 `:5440` 计到 `:5511`；`layout_begin→layout_pub_done` 三段和 4.246 与之吻合）⇒ 每层宿主腿是 **18.05 ms（≈0.87 s/pass）**，而不是 18.3 + 16.6 两笔相加；`front` 内部 = `fill_barrier_front` 9.5–9.9 + `wait_for_progress` 4.1–4.6 + prepare 0.03（与 P3z 的 9.922/4.144/0.033 一致）。
- **逐批放行（Strata `prefill.cpp:5795-5856`）当前不可移植**：仓库里唯一已实现的逐段发射路径 `NINFER_EXPERT_RING`（`src/models/qwen3_5/execution/ffn.cpp:2002-2078`，`launch_routed_swiglu_stream` + `MaskOnes` + 逐段 issue hook，正是 §12.1 对照表那套）4K **1.85k**（基线 1.86–1.93k，不改善）、`layout=19.284`、`hotcap=10 distinct=10`（ring workspace 把池从 136 挤到 10）、`uploaded=30`；门禁 24-id **全零**、gate prefill 79.8 tok/s ⇒ 该支路是无人修的死支（Ledger 279 已记）。机制上也不赚：本项目的每层瓶颈是 **12 GB/pass 的 pinned 宿主拷贝 + 254 MB/层 DMA（同一条 16–19.5 GB/s 带宽腿，P3z）**，per-batch 放行只能重叠**等待**，重叠不了**字节**。
- **front 腿有 warm/cold 两档（同一二进制、同一 env，只差页缓存）**：一次会话的第一跑 front **13.9 ms**（冷，254 MB 的 artifact 页要真读），之后稳定 **10.7–10.8 ms**（热）。所以"fill 腿 ≈550 ms/pass"在热态是 **≈430 ms/pass**；任何 A/B 的第一跑必须丢掉。伴随量：`wait` 4.15 → 2.24–2.38、`layout` 18.15 → 17.2。
- **逐 run 放行（现有 `NINFER_HOST_FILL_FRONT=1`，把 `fill_barrier_front`/`prepare`/`wait`/`publish`/`issue` 下沉到 3 个 run 之间）5 对同机交错 A/B：中性**。base vs try 的 `front` 中位 **10.76 vs 10.77 ms**、`wait` 2.31 vs 2.24、prefill **1.65k vs 1.65–1.67k**（第 1 对 base 的 13.9 是冷态，已排除）。⇒ run 粒度太小（3 段/48 层、每段 ≈85 MB），且每段的 fill 仍是同一条宿主拷贝腿，放行只改启动顺序不改字节。
- **若继续，唯一有算术保证的入口**：先把 `launch_routed_swiglu_stream(defer_reduce=true)` + 一次 `launch_routed_swiglu_reduce` 的**算术**修对（`src/ops/moe/ggml/ggml_experts.h:81-92` 已写明 per-segment reduce 会累加尚未写入的段；该 API 当前唯一用户是上面那条坏臂），再把 `required_` 从 (bank,expert) 序改成 **expert-major**，按 32–64 专家一批 `prepare → device wait → launch` 交错。预期上界：每层宿主腿 18.05 → ≈4–5 ms（−0.65…−0.70 s/pass），但要半天量级 + 门禁逐位验证，不是旋钮级改动。
- **基线参考（供后续 A/B）**：HEAD 重建后门禁 24-id 逐位 PASS（`760 1156 369 9859 264 4145 3296 883 264 328 895 938 5968 1 318 7949 4816 310 381 264 82170 364 328 895`）；4K **gen64**（`H:\dshworkfiles\gen64.args`）ids 64 个、sha256 `6683a3b111580143ef2ae1ab0eaceb139f4c26bb6b373294cb5085b27f1c16a1`、prefill **1.88k tok/s**（日志 `H:\dshworkfiles\p5c-gate-head.err` / `p5c-gen64-head.err`）。
- **P6 真腿（给 plan）**：宿主拷贝 12 GB/pass 不可减（每专家只碰一次、页/arena 语义已 100 % direct DMA），DMA 10–12 GB/pass 也不可减；两者同一条 PCIe/RAM 带宽腿 ⇒ 不改"字节来源"（GDS/零拷贝直取，P3v(c)/P4e 已判死）就只能靠**给宿主腿找到可重叠的 GPU 工作**，而路由依赖决定了重叠只能在层内（per-expert 分段），即上面那条结构改动。
- **P6 实测（2026-12-05，HEAD `fb5d7360d` + 补丁 `p6-defer-reduce.patch`，4 文件 +229/−21）**：把 `launch_routed_swiglu_stream` 的 `defer_reduce=true` 形态算术修对（逐段只写自己的 `products[p*intermediate+j]`、down 按 `coefficients[k]·down_row(p)` 累进 `contrib[column*stride+local]`，层末一次 `launch_routed_swiglu_reduce` 用 `__fmaf_rn` 求 slot 0..top_k−1；`contrib_stride=hidden`，缓冲 4050×2560×4 B ≈41.5 MB/层）。结果**逐位正确但慢 9.2 %**（pageable 交错 A/B：base 1.61/1.55/1.61k、layout 28.38/29.36/28.32 vs ring 1.42/1.45/1.46k、layout 32.21/32.82/32.73；gen64 sha 与基线同、24-id 2/2 逐位）。慢的根因是批前 `host_->fill_barrier()`：去掉（`NINFER_P6_NO_FILL_JOIN=1`）→ **1.75k（+9 %）但 gen64 sha 变 `f429e4bb…`** ⇒ fill 未落地时 `prepare` 会静默丢 key/返旧槽字节（`expert_cache.cpp:3166-3320` `arena_image()`）。
- **P7 实测：批级可见性已实现，仍无收益（方向判否）**：把 host fill 提交改成**专家主序**（每批 = 64 专家 × 3 bank 一个 fill 作业，per-run 提交在 ring 臂关闭），每批 `fill_barrier_front()`（`host_expert_residency.h:982`，FIFO join 本批作业）→ `prepare` → `wait_for_progress` → `ring_publish` → `issue_hook`；层末 `fill_barrier()` 只兜底批外目标，跨层 ahead 移到批后。首层时序 `[p7] layer fills=245 batches=4 jobs=12`：`fill=10.74/4.49/4.63/3.85` + `wait=5.06/5.09/4.74/3.15` + `prep 0.03` + `publish 0.02` + `issue 1.17/0.06` ms，`fill_join=23.71ms、t=47.06ms`；第 2 层 `fill_join=11.25、t=38.80`。**批内 fill 等待与 upload 等待相加**，fill(k+1) 没有跑在 DMA(k) 下面（`wait_for_progress` 的 `cudaEventSynchronize` 挡住下一个 fill 作业推进）。pinned 基线上：base layout 17.59–18.00 / 1.89k vs 批级交错 23.6–24.2 / 1.69–1.74k（−7 %）；批大小 128 → 22.05、**245（整层一批）→ 18.98（front 14.93/wait 2.23，仍慢 1.2 ms/层）**；pageable 下 batch=128 → 35.97（base 29.84）。⇒ 连"不碎片化"的上限也只有 −1.2 ms/层。
- **为什么放行救不了：fill 与 upload 是同一条带宽腿**。热态 fill 3 个大作业 ≈9.4–10 ms（254 MB @ 27 GB/s）、upload wait ≈4.2–6 ms；P7 切成 12 个批作业后首层 fill 合计 **24.7 ms（≈10 GB/s，碎片化 −2.5×）**，多出的 14 ms 大于任何可重叠的 4–6 ms。消融 `NINFER_SKIP_HOST_FILL=1`：pageable layout 28.96/1.73k vs 正常 34.76/1.47k ⇒ fill 腿自身只值 ≈6 ms/层，而 ring 形态固定成本（4 次 turn 的 `cudaEventSynchronize`、`rebase_split`、批内 prepare）≈ +5.9 ms/层。
- **A/B 口径修正（唯一 ≥10 % 的收益，+23.3 %）**：4K 实验脚本 `run.ps1` 强制 `NINFER_EXPERT_HOST_MODE=pageable`，但 `src/runtime/engine/host_arena_budget.h:117` 的 `choose_host_tier_mode()` 在 auto 下选 **pinned**（:146-180 注释 "the mapped alias is worth 2x prefill (ledger 96)"）= 引擎默认。同二进制/同 args 3 对交错：pageable **1.55/1.53/1.52k**（layout 29.81/29.78/29.93、front 25.6、wait 17.8）vs pinned **1.89/1.89/1.89k**（layout 17.59/17.74/18.00、front 13.59、wait 4.23）⇒ **+23.26 %**；两档 gen64 sha 均 `6683a3b1…`、24-id 均逐位（pinned 不发布 device alias，仍走同一条 artifact→arena→stage 路径）。⇒ 任务给的 1.6–1.9k 漂移就是**两档宿主模式**，后续任何 A/B 必须显式锁 pinned 并丢弃首跑。
- **接口裁定**：不需要改 `ExpertCache`。`HostExpertResidency::fill_barrier_front()` 已给出作业级可见性，P7a 用它实现批级屏障且逐位通过；若要 per-turn 版本（草案 ≈1 天：`wait_turns_through(int)` + `pick_upload_turn`（`expert_cache.cpp:5436`）记 turn→keys + `wait_for_progress`（:5948-6067）拆 per-turn 同步），上限也只是整层一批的 18.98 ms/层，仍不如基线 ⇒ 不做。
- **宿主档位三跑交错复验（同一 args/二进制）**：pageable **1.49k/1.55k**、auto **1.88k/1.88k**、pinned **1.95k/1.94k**；`[ctl] host tier` 显示 auto 的 reason 就是 pinned（"payload fits, but the mapped alias is worth 2x prefill (ledger 96)"）⇒ **auto ≡ pinned，pinned 相对脚本强制的 pageable +25–28 %**。拆相（40 层均值）：pinned `front 8.38 + wait 3.74`、pageable `front 15.11 + wait 11.10` ms/层。两档 24-id 门禁均逐位、gen64 sha 均 `6683a3b1…` ⇒ 不改算术。工作树已回退到 HEAD `fb5d7360d`（P7 diff 存档 `p7-fill-interleave.patch`、P7 二进制存档 `infer_p7_full.exe`）。
- **P7 证据位置**：`H:\TeleAgentWorks\repo\.temp\i139\p7a_1/p7a_2/p7a_gen1.err.log`（批时序/gen64）、`p7b_off_*/p7b_on_*`、`pb128_ring/pinring128`、`pbase*/pin*/poff*/pon*/auto*`（宿主档位 A/B）、`fin_*`（最终档位复验与门禁）、`diag_nofill_*/s0_*`（消融）；工作树 diff 存档 `H:\dshworkfiles\p6-defer-reduce\p7-fill-interleave.patch`（+371/−22，未提交）。
