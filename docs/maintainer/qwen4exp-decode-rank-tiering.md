# Qwen4EXP decode：rank 分层与静态选址（P3.7 纠偏）

本文是 P3.7「纠偏」的当前权威文档。它记录三件事：本机把 Strata 的 rank 分层逐个机制落到 NInfer 需要哪些前提；
本轮实测到的路由分布与两级容量结论；以及按此结论重排后的 Slice 计划与验收口径。性能结论只认实测数字，
未测的推算一律标注“估算”。

## 0. 结论

1. **split 形态此前根本没有 hot 集学习**。只有 fused `ensure()` 在 `!fully` 分支里给 `hot_score_` 打分
   （`src/models/common/text_arch/execution/expert_stream.cpp:6151-6157`），gate/up/down 三 run 形态从未打分，
   因此 `NINFER_EXPERT_PROFILE_DUMP` 在 qwen4exp 上写出的是 **144 行全零**（profile.bin = 294,912 字节全零），
   而所有 split 排序（`freeze_split` 的冻结集、CPU half 的选择、`ensure_scored` 的填充顺序）都在全零分数上
   退化成 `cold_rank_`/插入序。rank 分层没有可用的 rank 输入，这就是“纠偏”的第一个缺口。
2. 补上打分后（`NINFER_SPLIT_HOT_SCORE=1`，默认关）测到真实 rank 分布：**设备池的 rank 前缀 171 个专家/层
   覆盖 99.44–99.80% 的路由质量**；宿主张量的 rank 前缀 340 个专家/层把余下的补到 **100%**。
   三个不同长度/题材的 profile 结论一致（见 §2）。
3. **容量不是缺口**：`[plan] ... cold_range=0 experts (73728 - 24704 - 49024)` —— 设备池 24,704 个矩阵槽 +
   pinned 宿主 arena 49,024 个槽 = 73,728 = 全量矩阵槽。每个 (bank, expert) 在本机都有固定住所，
   缺的是 **rank 分配** 和 **设备侧 slot 表**，不是空间。
4. 生产口径未变：打分默认关时 decode 32.9 tok/s、`NINFER_EXPERT_PROFILE` 播种时 33.5 tok/s，96 个 id 与改动前
   **逐位一致**；三模型门禁 GATE OK。把打分无条件打开会掉到 30.8 tok/s（冻结集随分数漂移，反复重排），
   所以它是“离线学习 rank”的开关，不是运行开关。
5. **P4.6a Slice C 根因已闭（§4.3.5）**：静态座只对「池持有 id 主场」成立，而 split 默认按热度排池集 ⇒ 前缀内
   被丢的专家「无池槽、也无座」，`missing>0` 落 CPU 半 + host-term 合并形式（舍入序列与纯设备 epilogue 不同）即数值
   分叉。修复后 seats+alias **96-id 逐位一致**，但 decode 只有 **10.8–10.9 tok/s**（id 前缀池集把约 2/3 路由送宿主
   腿）⇒ 静态帧正确但无收益，旋钮保留默认关；正确且较快仍是 Slice A。

## 1. 本轮改动（唯一一处代码）

`src/models/common/text_arch/execution/expert_stream.cpp`，`ExpertStream::ensure_split` 里在路由校验之后、
`note_routes` 之后插入了与 fused 路径**同一条规则的打分**：

```
hot_score_[route_ids[i]] += 1.0F;                       // 本层本步的每条路由
if (++since_decay_ >= hot_decay_period()) {             // 默认 256 次调用
    for (auto& score : hot_score_) { score *= 0.5F; }   // 与 fused 相同的衰减
}
```

- 只对 decode 步计分（`tokens <= kSplitSetUpdateTokens`，与 split 形态其它 decode 判定同口径），prefill 大块
  路由不参与，避免把热集冲散。
- 由 `NINFER_SPLIT_HOT_SCORE=1` 开启，**默认关**。默认关时 `hot_score_` 保持构造时来自
  `NINFER_EXPERT_PROFILE` 的种子（`expert_stream.cpp:768`），生产排序与改动前完全一致。
- 不改变任何放置、字节或发射顺序：只影响排序输入。

## 2. rank 覆盖实测（三份 profile，同机同环境）

采集方式：`NINFER_SPLIT_HOT_SCORE=1` + `NINFER_EXPERT_PROFILE_DUMP=<path>`，随机贪心 96 或 256 token。
dump 是 144 行 float32×512（每 bank 一行，bank 顺序）。**行分组实测**：同层 gate/up/down 三行的
平均相对差为 **0.0000**（block 分组：行 3i/3i+1/3i+2），而跨层分组为 0.8153，因此按“一层三行”合并。

| rank 前缀 K（专家/层） | france96 | compiler96 | france256 | top-10 每层缺失（平均） |
|---|---|---|---|---|
| 32  | 67.02% | 70.83% | 70.55% | 2.92–3.30 |
| 64  | 85.06% | 88.74% | 87.28% | 1.13–1.49 |
| 96  | 93.69% | 96.04% | 94.31% | 0.40–0.63 |
| 128 | 97.64% | 98.81% | 97.72% | 0.12–0.24 |
| 150 | 98.88% | 99.51% | 98.85% | 0.05–0.12 |
| **171** | **99.46%** | **99.80%** | **99.44%** | 0.02–0.06 |
| 192 | 99.80% | 99.91% | 99.74% | 0.01–0.03 |
| 256 | 99.99–100% | 100% | 99.99% | ~0 |
| 340 | 100% | 100% | 100% | 0 |

扫描文件：`.temp/p37/coverage3.py`；输入 `.temp/p37/profile3.bin`、`profile_compiler.bin`、`profile_long.bin`。
每层每 token 的路由量是 top_k=10（`[experts] ... top_k=10`），所以“top-10 每层缺失”= 10×(1−覆盖率)。

**口径说明**：覆盖率按 decayed hot score 的路由质量加权，是一个 96/256 token 贪心生成窗口内的分布；
换题材/长度结论稳定（三份表最大差 1.8 个百分点），但它不是全语料分布。S2 的验收要在至少两份新 prompt 上复测。

## 3. 两级容量与“为什么 100 tok/s 缺的是主机路径”

本机 decode 运行的几何（`.temp/p37/nodump1.log` 原文）：

```
[pool] SUM entry=40.0 GB slots=45.8 GB ratio=1.14
[pool] per-bank layout over 144 bank(s), widest stride 1024.0 KiB: 24704 of 73728 experts resident
[experts] host tier slots=49024 (49024 routed + 0 read-ahead) slot_bytes=1048576 banks=144 form=gate/up/down
[warm] arena block taken: kind=pinned-prefix bytes=33573830656 slots=49024 pinned=32018 MiB
[plan] ssd cap=none | cold_range=0 experts (73728 - 24704 - 49024)
```

- 全量矩阵槽 = 144 bank × 512 expert = **73,728**，载荷 40.0 GB（槽空间 45.8 GB，ratio 1.14）。
- 设备池 = **24,704** 槽 / 14,829 MiB：每层 24,704/48 ≈ **171.6 个专家**（三矩阵同层成组）。
- pinned 宿主 arena = **32,018 MiB** 实分配、**49,024** 个变长槽（0.5–1.0 MiB/槽，宽槽按 1 MiB 计价）：
  每层 ≈ **340.3 个专家**。24,704 + 49,024 = 73,728，`cold_range=0`，**全量都有固定住所**。
- 覆盖：设备前缀 171/层 ⇒ 99.4–99.8%；宿主前缀 340/层把余下补满 ⇒ 100%。

每 token 的路由权重流量（估算，按 48 层 × top_k 10 × 3 矩阵 × 平均 0.54 MB/槽）≈ **780 MB**。
今天的 32–33 tok/s 下，这部分是设备池内读 + 少量 miss 上传；主机侧每 token 的固定开销才是节拍：
`ids` 回读 11.4 ms + `ensure` 6.4 ms + `attn/lm_head` 3.7 ms ≈ 21.5 ms，与 kernels 9.87 ms 相加 ≈ 31 ms。

按 §2 的 99.5% 设备命中率，静态两级形态下：

- 设备池命中读：≈ 776 MB/token，在 HBM 上（≈800–1000 GB/s）≈ **1 ms**；
- 宿主 tier 命中读：≈ 4.2 MB/token（0.5%），按本机零拷贝读 **11.88 GB/s** ≈ **0.35 ms**；
- kernels 实测 9.87 ms/token（含当前 gather/route 语义）。

⇒ **估算 10–11 ms/token ≈ 90–100 tok/s**，前提是去掉 host 的 `ids` 回读与每层 `ensure`（主机不再需要路由）。
这个数字是待 S3 实测验证的预测，不是结果。与 P4.6a 行的“~11 ms/token ≈ 90 tok/s”同源。

## 4. Slice 计划（P3.7 纠偏 → P4.6a）

| Slice | 内容 | 验收（门禁不退位） |
|---|---|---|
| **S1（本轮，完成）** | split 形态 opt-in 打分；三份 profile；rank 覆盖实测；容量/缺口结论；生产口径 A/B | 打分默认关：96 id 逐位、decode 32.9 / 33.5（seed）、门禁 GATE OK、审计 0 违规 |
| **S2（本轮，完成；结论：已在位、非收益项）** | 启动时按 rank 一次性分配其实**早就生效**：split 形态默认 `freeze_after=4`（`freeze_after_for_form`），第 4 次 `ensure_split` 后 `freeze_split` 按 `hot_score_` 排名冻结设备池；`NINFER_HOST_STATIC_SEATS=1` 实测 `[host] static seats: 49024 experts pinned to fixed slots, 144 banks, refused=0`，即宿主补集也已固定席位。本轮只做了灰度实测与结论固化（见 §4.1），没有新增分配代码 | 96 id 逐位（打分关/播种两态）；decode 不低于基线；门禁 GATE OK |
| S3（= P4.6a） | 设备侧 `slot_of`（int32，-1 跳过）+ `body_off`（相对两级基址回绕）+ 内核按 id 查表寻址；主机不再读路由；宿主 tier 走 pinned 别名（tier-1 零拷贝）而非 CPU 半 | 24/96/4K id 逐位；门禁 GATE OK；decode 实测 ≥ 90 tok/s；未达到则记录尾因 |
| S4 | 去掉 `ids` 回读后接 P5.1 发射融合（1,115 → ≤400） | 24/96 id 逐位；decode ≥ 100 tok/s |

### 4.1 S2 灰度实测（同机同环境，96-token 贪心，profile3 播种）

| 臂 | 环境 | decode tok/s | 结论 |
|---|---|---|---|
| A 控制 | 播种 + `NINFER_ENSURE_SPLIT=1` | 32.5 | 基线 |
| B 静态宿主席位 | A + `NINFER_HOST_STATIC_SEATS=1` | 32.7 | +0.2（噪声内），`[host] static seats ... refused=0` |
| C 关席位窗口 | B + `NINFER_EXPERT_LAYER_WINDOW=0` | 29.8 | −2.7，窗口关掉反而更慢 |
| D 设备侧路由 | A + `NINFER_DEVROUTE=1` + `NINFER_EXPERT_FREEZE=1` | 31.4 | ids 回读降到 0.036 ms/层，但 miss 重取净 −1.1；印证缺的是设备侧 miss 取数（S3 的别名腿） |

结论：**两级固定席位不是收益项**，它已经是现状（`[plan] ssd ... cold_range=0` 与 `[host] static seats ... refused=0`
都在默认路径上）。`[spl]` 的 install/required 相位本身就是毫秒级小量（解码稳态 install≈0.03–0.05 ms/层、
total≈0.1–0.2 ms/层），把它们“归零”不会改变节拍——先前验收口径写错了，S3 的验收改为 **≥90 tok/s 实测**。

S2/S3 不在本轮开工：本轮先把 rank 输入与覆盖数据钉死，避免再一次“先做形态、后补依据”。

## 5. 复现

```bat
rem 构建（必须在 VS x64 环境里）
call H:\vs_ide\VC\Auxiliary\Build\vcvars64.bat
ninja -C build-win -j16 ninfer

rem 1) 生产口径（打分默认关）
.temp\p37\nodump1.cmd

rem 2) 学一份 profile（打分开 + dump）
.temp\p37\dump3.cmd

rem 3) 用 profile 播种（排序输入固定）
set NINFER_EXPERT_PROFILE=<repo>\.temp\p37\profile3.bin
build-win\apps\ninfer.exe R:\model\qwen4exp\qwen4exp-iq3_xxs-v6.ninfer --prompt "The capital of France is" --max-new 96 --greedy --kv-dtype fp8 --max-context 2048 --print-token-ids

rem 4) 覆盖表
python .temp\p37\coverage3.py
```

环境变量：`NINFER_SPLIT_HOT_SCORE=1`（打分，默认关）、`NINFER_EXPERT_PROFILE_DUMP=<path>`（dump）、
`NINFER_EXPERT_PROFILE=<path>`（播种，现已在 split 形态生效）、`NINFER_EXPERT_DECAY_STEPS`（半衰期，默认 256 次调用）。

PPL 门禁口径（58.1452）**必须带 `--token-topk 8`**：

```bat
build-win\apps\ninfer-perplexity.exe R:\model\qwen4exp\qwen4exp-iq3_xxs-v6.ninfer ^
  --text D:\ninfer-rtx4090\n4_q1.txt --context 4096 --stride 2048 --kv-dtype fp8 --token-topk 8
```

不带 `--token-topk 8` 时同一 artifact 报 **61.818799**（3,294 token，mean_nll 4.124208），
且与任何 `NINFER_*` tier 环境变量无关（alias、静态座、`MOE_ROW_BLOCK`、`BUDGET_EXPERT_MB`、
`UPLOAD_TURNS` 逐项消融均为 61.818799，见 §4.3.4）⇒ 不能拿 58.1452 与 61.8188 的差来比较不同执行路径。

## 4.2 S3 Slice A 实测（P4.6a）：宿主 tier 别名发布打通

**改动（唯一一处）**：`src/runtime/engine/model_instance.cpp::allocate_pinned_prefix_host_arena` 在整块 pin（`whole=1`）时改用 `cudaHostRegisterPortable | cudaHostRegisterMapped` 注册，并用 `cudaHostGetDevicePointer` 取 Device 基址写入 `HostArenaBlock.device`；`HostExpertResidency` 在首次 `arena()` 时按既有语义发布该别名（`arena_device_pending_`）。全过程由默认关闭的 `NINFER_TIER_ALIAS` 门控，未设时行为与已测配置逐字节相同。

**为什么这一步就够**：两级寻址的其余部分在树里已经完整——view 侧 `ExpertMatrixDeviceView.host_codes/host_high/host_scales/host_offsets/host_flags`（`src/core/weight_bank.h:143-156`）、内核侧 `IndexedExpertMatrix::resolve()`（`src/ops/moe/kernels/cuda/groupwise_int/expert.cuh:88-104`）、发布侧 `publish_split_run`（`expert_stream.cpp:3603`，`host_base = placement_mode ? host_->arena_device_base() : nullptr`，`:3635`）、放置表展开 `expand_placements_kernel`（`expert_table.cu`）。唯一缺的是 `arena_device_base()` 返回非空，即本步。

**实测（qwen4exp iq3_xxs，96-token greedy，同机交替 6 跑）**：

| 臂 | decode tok/s（3 次） | 均值 | prefill tok/s | 96 id |
|---|---|---|---|---|
| off（默认） | 32.4 / 33.1 / 33.0 | 32.83 | 32.2 / 41.6 / 41.1 | 基准 |
| on（`NINFER_TIER_ALIAS=1`） | 34.4 / 34.5 / 34.3 | **34.40** | 26.6 / 27.3 / 27.2 | **逐位一致（0/6 差异）** |

**机制证据**：on 臂出现 `[host] arena mapped bytes=33573830656 host=… dev=0000000233000000 device_accessible=1 (preallocated)`；split 准备里 25 ms/层的 `upload-turn`（= ids 回读 + 主机算路由）降到 **0.001 ms/层**，同一份时间以 `fill=25.19 ms/层` 出现在设备侧直读（宿主行按 PCIe 逐行读）。即：主机不再读路由，代价是宿主行读取从 H2D 批拷（21.9 GB/s）变成 BAR1 直读（≈11.9 GB/s）。

**代价与结论**：prefill 41.3 → 27.0 tok/s（−35%），decode +1.57 tok/s（+4.8%）。因此该旋钮**默认关**；S3 的收口方向是 Slice B——在 prefill 完成后（首个 decode token 前）再发布别名，使 prefill 走 H2D 批拷、decode 走直读。注意：本配置 off/on 两臂 id 逐位一致，说明两条腿的算术顺序不改变结果，动态发布是安全的（与 ledger 114 的 pageable 形状不同，那里别名早发会改 PPL）。

**复现**：
```powershell
# 见 .temp/p46a/pair.ps1；两臂 env 相同，on 臂仅加
$env:NINFER_TIER_ALIAS = "1"
build-win\apps\ninfer.exe R:\model\qwen4exp\qwen4exp-iq3_xxs-v6.ninfer `
  --prompt "The capital of France is" --max-new 96 --greedy --kv-dtype fp8 `
  --max-context 2048 --print-token-ids
```
环境：`NINFER_UPLOAD_TURNS=8 NINFER_UPLOAD_STAGE=1 NINFER_EXPERT_LAYER_WINDOW=1 NINFER_MOE_ROW_BLOCK=64 NINFER_BUDGET_EXPERT_MB=15000 NINFER_ENSURE_SPLIT=1 NINFER_EXPERT_PROFILE=.temp\p37\profile3.bin`。
日志：`.temp/p46a/{alias1,pair_{1..3}_{off,on}}.log`、`.temp/p46a/pair.csv`。

## 4.3 Slice C 实测（P4.6a）：全静态帧证伪——快的数字与正确性不可兼得

**设想**：当「设备池集冻结 + 宿主 tier 永久席位覆盖补集 + 三 run 的 placement 全非 absent」同时成立时，帧是常量，decode 层不再需要路由 id 与掩码，`ensure_static()` 即整层调用。实现（已回滚，仅留记录）：`expert_stream.h` 加 `static_frames_ready()/ensure_static()` 与 `frames_full_`；`publish_split_run` 掩码循环累计 absent 数写 `frames_full_`；`freeze_mode_` 在 `NINFER_HOST_STATIC_SEATS` 下隐含开启；`ffn.cpp` 在 `NINFER_STATIC_FRAMES=1 && columns==1` 时跳过读回/掩码、改调 `ensure_static()`。

**实测（96-token 贪心，v6 iq3_xxs，同机同 env，日志 `.temp/p46a/frames_*.log`）**：

| 臂 | env 增量 | decode tok/s | prefill tok/s | 96 id |
|---|---|---|---|---|
| off | — | 31.6 | — | 基准 |
| alias（= Slice A） | `NINFER_TIER_ALIAS=1` | 34.3 | 26.7 | 参考 |
| seats | alias + `NINFER_HOST_STATIC_SEATS=1` | 4.6 | 21.3 | **乱码** |
| frames | seats + `NINFER_STATIC_FRAMES=1` | 4.9 | 22.3 | **乱码** |

**两处根因，逐步排除**：
1. `freeze_split` 按 `hot_score_` 把池集换成非 id 前缀，而静态座按前缀规划（`claim()` 用 `expert - held`，`host_expert_residency.h:2761-2780`；`plan_static_seats()` 用 `banks_[b].resident` 得 held，`:2666-2725`）⇒ 映射全错。改为静态座时跳过热度排序、冻结 artifact 自身 rank 序（前缀），seats 版 4.6 → 9.8 tok/s、frames 版 4.9 → 33.0 tok/s，但 id 仍退化为 `760 1156 369 264 264 220 16 16 …`。
2. 静态座 `claim()` 只返回地址、**不物化页**；且 alias 下 `covered` 短路在 install/fill 之前返回（`[spl]` 里 `upload≈0.010 ms`、无 required 键）⇒ 宿主页从未载入，GEMM 读到空缺/旧数据。真正静态帧需在冻结时物化全部补集页 = **49,024 页**（≈32–49 GB pinned，接近/超过 pinned 预算 32,018 MiB），不可行；这些页在现架构里本就按路由惰性填充。

**结论**：Slice C「全静态帧」在本机同配置下证伪——33.0 tok/s 的数字与正确性不可兼得。要消掉 decode 每层的 ids 回读（11.4 ms/token 的同步，host 因此成为配速器），缺的不是静态地址映射而是**由预测驱动的异步页填充**：预测环（P4.8 已测为无暂存区空操作）→ pinned ids 暂存 → 在 GPU 算当前层时提前 fill 下一层所需页，属 P4.9 候选设计。Slice A 的 +9.4%（34.3 vs 31.6，§4.2 的 34.40±0.04 同向）保留，旋钮仍默认关。
（根因已于 §4.3.5 定位并修复：seats+alias 96-id 逐位一致，但 decode 仅 10.8–10.9 tok/s —— “正确但无收益”，
“快与正确不可兼得”的结论仍成立。）

**回滚**：5 个源文件 `git checkout --`；重建 EXIT=0；`tools\gate3.ps1` EXIT=0（gates 绿）。日志：`.temp/p46a/frames_{off,alias,seats,frames,seats2,frames2}.log`。
### 4.3.1 第二次尝试：物化补集页（仍证伪，剩两个可定位缺陷）

**改动**（已回滚）：`ensure_static()` 首次调用时逐 run 物化补集 —— `held = cache_->resident_capacity(bank)`，对 `[held, 512)` 调 `host_->fill_ahead(ExpertBankId{bank}, complement)`，全部 `fill_barrier()` 后逐 run `publish_split_run(..., placement_mode=true)`；`static_frames_ready()` = `host_ && arena_device_base() && frozen_ && static_seats()`；`freeze_mode_` 由 `NINFER_HOST_STATIC_SEATS` 隐含；静态座下 `freeze_split` 跳过热度排序（用 artifact 前缀序），`env` 亦作为前缀冻结判据；`ffn.cpp` 在 `NINFER_STATIC_FRAMES=1 && columns==1` 时跳过 ids 读回与掩码。

**测量**（`.temp/p46a/frames{3,4,5}.log`）：
- `alias+seats+frames`，96 tok：decode **31.9**、prefill 20.3、ids 仍退化为 `760 1156 369 264 264 220 16 16 …`（与上一轮 seats 臂同型），日志**没有** `[s3] static frame` 行。
- 插桩 24 tok：6 条调试行全是 prefill `columns=55 ready=0 arena=… seats=1 frozen=0`，即**帧从未在 decode 前装好**；上 `env` 前缀冻结后 decode 11.0、ids 仍乱码。

**结论**：物化本身没错（fill_api 与 publisher 都对），但静态座与池集在装帧时不一致，且 `frozen_` 在首次 decode 尝试时仍为 0 —— 说明 `plan_static_seats()` 晚于首个 `freeze_split`、或 `cache_->resident_capacity()` 与布局 `banks_[b].resident` 不等（日志里 down run 的冻结集只有 103 而其它 206）。这两处对齐前，Slack C 不能开；S3 暂维持「Slice A 收益已收（+4.8%），S4 记录未闭」。
**下一步（P4.6a 遗留）**：(i) `plan_static_seats()` 改到 attach/构造即执行（在任何 freeze 之前）；(ii) 断言冻结集大小 == 布局 held == 座位规划 held，不满足即拒开 static seats 并打印三者；(iii) 对齐后重测「物化 + 静态帧」。
### 4.3.2 第三轮（2026-12-07 17:0x）：静态分支的双 GEMM 与「两套分区」

**修掉的两个真缺陷**（`.temp/p46a/`）：

1. **双 GEMM**：`ffn.cpp` 的常驻分支（`missing == 0`，静态路径下 `fetch.ids` 为空必然成立）跑了一次 `routed_swiglu(AddResidual)`，随后新加的静态块又跑一次 —— 同一层残差叠两遍。改成 `if (!static_frames && missing == 0)`，静态块不再重复 `ensure_static`（此前每层建两次帧）。
2. **帧单次建立**：修后 `[s3] static frame: materialised 918–1056 complement pages in 0.063–0.100 s` 每层一次，`decode 35.6–44.4 tok/s`（此前 22.4 / 20.3），但 **ids 自首 token 起退化**（`358 0 0 …`）。

**隔离实验**（96 tok，同 env，模型 `R:\model\qwen4exp\qwen4exp-iq3_xxs-v6.ninfer`）：

| 臂 | decode | prefill | ids |
|---|---|---|---|
| `TIER_ALIAS=1`（Slice A 控制） | 33.3 | 25.7 | `760 1156 369 9859 …` 正确 |
| `+HOST_STATIC_SEATS=1`（无帧） | 4.9 | 9.6 | `10520 25536 14970 …` 退化 |
| `+STATIC_FRAMES=1` | 44.4 | 10.2 | `358 0 0 …` 退化 |
| `+SEATS` 且 `SKIP_PLACEMENT=1`（关 host 腿） | 1.8 | 3.9 | 退化 |

⇒ 错误不在帧的物化/发布，而在**静态座分区与 preheat 分区不同源**：`model_instance.cpp:1321-1377` 的 preheat 仍按布局估计 `banks_[b].resident` 填前缀补集 `[resident, 512)`，而 `plan_static_seats()`（`host_expert_residency.h:2740`）与 `freeze_split()` 按 `cache_->resident_capacity` 保留座位（三个 run 的补集实测 306/306/409，而布局估计给出 206/206/103）；两套映射下页地址与 `gate_up_offsets` 不同源，CPU 半与宿主腿都会读到别专家的字节。prefill `[spl] upload-turn=41–91 ms/层` 也是这一错位的症状。

**决策**：探针路线到此为止。WIP 以补丁形式存 `.temp/p46a/static_frame_wip.patch`（不入库），源码回滚到 HEAD `88ef6453`，门禁 GATE OK（qwen4exp 21.7 / moe35b 235.5 / dense27b 47.9）。下一步改为**启动期一次性分区**（启动序列重写，不再探针）：
1. `attach` 之后、任何 preheat 之前，按 profile 排名对每个 bank `install_static_order`（此时座位表为空，清表无代价）；
2. preheat 填「该 bank 的座位顺序表」而不是前缀补集；
3. `freeze_split` 看到座位已装且三方 held 相等时直接采用（不重排、不清表），不一致即拒开并打印三方数字；
4. 完成后 `ensure_static` 的 `fill_ahead` 应全部命中（0 页重读），首 token 物化成本≈0。

验收仍为：96 tok greedy、ids 逐位对齐 `760 1156 369 9859 …`、decode ≥90 tok/s、三模型门禁逐位通过。

## 4.3.3 第四轮（2026-12-07 17:3x–17:5x）：内核第二腿被证明正确，缺陷缩到静态座的页/表同源性

**隔离实验（关键）**：临时探针 `NINFER_HOST_LEG_DEBUG=pool` 把 `view.host_{codes,high,scales}` 指回池基址，并把 `host_offsets/host_flags` 用 D2D 直接复制池表——同一条池路由因此走核内的第二腿。96-token 贪心实测 **id 与纯池路径逐位一致（MATCH=True）**，decode 31.3 / prefill 33.0 tok/s。结论：`expert.cuh:88-104` 的 host 腿寻址（plane 基址 + 每专家偏移表 + 行内 0 偏移）在真实权重上是对的；这条腿此前从没有任何测试做过数值验证（`tests/models/qwen3_5/test_expert_stream_split_layers.cpp:916-994` 只校验 mask/offset，不校验 GEMM 结果）。

**仍未通过的是静态座臂**：`NINFER_TIER_ALIAS=1 NINFER_HOST_STATIC_SEATS=1` 自第 5 token 起退化（`760 1156 369 9859 728 310 2972 8317 …`，decode 31.6 / prefill 18.8）；`NINFER_EXPERT_FREEZE=0 NINFER_HOST_FREEZE=0` 同样第 5 token 起错（30.6 tok/s）⇒ 冻结/热排序不是触发点。

**表一致性**：`NINFER_TABLE_CHECK` 回读 `host_offsets/host_flags/placement` 并逐专家比对 `host_offsets[e] == slot_offset(seat)`，稳态 `bad=0`；首轮 `bad=186` 是 legacy `cudaMemcpy` 与 stream 的**回读竞态**（同一二进制重跑即 0），不是真错。

**本轮修掉的真实隐患**（随本提交入库）：host 与 ring 两腿此前对**未发布的 scales 平面**不判空，`nullptr + slot_offset` 会得到 1.4×10^8–3.4×10^10 这一“合法设备地址”并被当作 scale 指针——典型的静默错误、不报非法地址；split 与融合两个发布器也曾把空的 scales 平面发布成非空基址。修复后门禁 GATE OK（qwen4exp 21.9 / moe35b 222.4 / dense27b 49.4，24-id 全 exact）。

**别名映射的硬约束**：`cudaHostRegisterMapped` 对 64,507 MiB 的 pinned 前缀被驱动拒绝（`[host] tier alias: mapped register of 64507 MiB refused; falling back to the unmapped prefix`），只有 ≤ BAR1（本机约 32 GiB）的前缀才能发布别名 ⇒ 后续静态座实验必须把 pinned prefix 压回 32 GiB（`NINFER_BUDGET_EXPERT_MB=15000` 一档），否则 `NINFER_HOST_FREEZE` 直接报 “requires a device-accessible pinned arena”。

**补齐对照（17:5x 复测）**：`NINFER_TIER_ALIAS=0 NINFER_HOST_STATIC_SEATS=1`（静态座、别名关）96-token **id 与参考逐位一致**（decode 32.9 / prefill 31.7，`[host] static seats: 49024 experts pinned to fixed slots, 144 banks, refused=0`）⇒ 座位分区与 CPU 半本身没问题；错的只有「别名打开后由设备第二腿读宿主 tier 页」这一条路。结合内核腿用池数据/池表已证明正确，剩余差异只在 **tier 表的发布内容**（`host_offsets`/`host_plane` 与 fill 实际落盘位置是否同源）而不是页内容。

**下一步（最小化，不再整模型盲试）**：按 AGENTS.md 的 op 契约要求写一个单层单元测试：合成 4 个专家、1 个路由落在宿主 tier，用 FP64 oracle 直接比对 host 腿 GEMM 与池腿 GEMM 的差；再逐步换成真实布局（slot_stride/plane 顺序）。可疑点按顺序：(i) 座位规划与 preheat 填充的两套分区（`plan_static_seats` 用 `cache_->resident_capacity`，preheat 用布局 `banks_[b].resident`）；(ii) `snapshot_slots` 的 seat 与 `slot_offset(seat)` 是否同源；(iii) 静态座下 publish 的 `changed` 短路是否让页/表在某一层起不同步。

## 4.3.4 第五轮（2026-12-07 18:0x–18:2x）：表/页/座三重探针全部通过，PPL 归因更正

**探针**（临时，`NINFER_SLOT_CMP`，已随最终树回滚）：对每个 `run.host_leg` 的 split run，在 prefill 与 decode 的每一步回读三份证据——(a) 设备侧 `host_offsets[e]`（`expand_placements_kernel` 展开后的表）、(b) `slot_offset(state_.slot_of[e])`、(c) `slot_offset(run.host_slots[e])`；再把 `view.host_codes + host_offsets[e]` 处 64 B 与 `arena + (c)` 处 64 B 逐字节比对，scales 平面同样处理。

结果（8-token 运行，覆盖 run 0/1/2 与 prefill/decode 两阶段）：**7,776 行，0 MISMATCH / 0 DIFFER / 0 SEAT MOVED**。即：座位规划、`snapshot_slots`、设备表展开、别名基址与页内容在每一步都同源；`host_leg` 走的确实是「该专家那一页、那一行」的正确字节。

**由此排除**：座位规划 vs preheat 分区（§4.3.3 的疑点 i）、seat 与 offset 同源（ii）、publish `changed` 短路（iii）。结合 §4.3.3 的池数据喂入实验（内核第二腿算术正确），静态座臂的残差只剩**非寻址/非页内容**的部分：路由集合在 token 5 前后发生变化后，某些本该缺席的专家仍被判为可寻址（mask/host_flags 与真实占位不同步），或 CPU 半/合并路径在换集后未重算。

**§4.3.5 修正**：这条排除不成立。探针只证明了「同一映射下 表 = slot_offset(座) = 页内容」自洽，没有验证
「该映射是否完整覆盖池里实际持有的专家」。根因正是 **池集与座位规划的分区不同源**（池 = 热度集，座 = id 前缀补集），
已在第六轮修复。

**PPL 归因更正（重要）**：上一轮把 PPL 61.818799 归给 tier 环境是错的。逐项消融（`NINFER_MOE_ROW_BLOCK=64`、`NINFER_BUDGET_EXPERT_MB=15000`、`NINFER_UPLOAD_TURNS=8`+`UPLOAD_STAGE=1`、全部清空）**全部**得到 61.818799；alias/静态座开关也不影响。真正原因是 PPL 工具口径：冻结门禁值 58.145163 需要 `--token-topk 8`，不带该开关时同一 artifact 恒为 61.818799（3,294 token）。复现命令已补入 §5。结论：PPL 在这两个口径间不可比，静态座臂的 PPL 不可用它作判据；也解释了为什么上一轮「三臂 PPL 相同」并不代表路径无差异。

**冻结 + 别名的硬约束（复测）**：`NINFER_HOST_FREEZE=1` 会把 host tier 计划抬到整份 payload（64,507 MiB），`cudaHostRegisterMapped` 被驱动拒绝（> BAR1 ≈32 GiB）并回退 unmapped，随后 `error: NINFER_HOST_FREEZE requires a device-accessible pinned arena` 退出 ⇒ 「冻结池 + 静态座 + 别名」在本机结构上不可测；别名路径只能跑非冻结配置。

**本轮收尾**：全部临时探针回滚（`expert_stream.cpp`/`host_expert_residency.h` 恢复 HEAD），重建 EXIT=0，`tools\gate3.ps1` **GATE OK**（qwen4exp exact 22.3 / moe35b exact 227.2 / dense27b exact 50.4）。

**下一步（最小化）**：按 AGENTS.md 写单层 op 契约（4 个专家、1 条宿主 route、FP64 oracle），先证 host 腿 GEMM 数值正确；再用同样的 oracle 覆盖「换集之后」的 mask/host_flags 快照——本轮证据把缺陷指向该快照而非 GEMM 本身。

## 4.3.5 第六轮（2026-12-07 19:0x–19:3x）：根因定位——池集与座位规划必须同源；修复后 96-id 逐位一致（decode 10.8–10.9）

**根因（推翻 §4.3.4 的排除）**：`plan_static_seats()` 的不变量是「池持有 id 主场 `[0, held)`，座位按
`seat_base_ + (expert - held)` 摊排补集」，其中 `held = min(banks_[b].resident, count)` 即
`cache_->resident_capacity(bank)`。但 split 形态默认 `freeze_split` 按 `hot_score_` 排序、`ensure_split` 的 wanted
也按热度选集 ⇒ 池集不是 id 前缀。于是 id < held 但被热度排序丢掉的专家：`claim()` 的静态分支只接
`expert >= held`；动态分支在 `used_dynamic_` 已满时返回 `kNone` ⇒ 无池槽、无座 ⇒ `missing > 0`。实测
（`.temp/p85/r1_trace.log`，seats+alias 8-token 臂）：prefill 每层 `addressable=494–519/550`（`[split-form]` 汇总
541.05/550），即每层约 30–56 条路由落 CPU 半 + `moe_merge_host_term` 合并。合并路径把残余拆成
「BF16 residual → host term → device term，各一次 RNE」，与纯设备 epilogue 的舍入序列不同；单层差异极小，但
KV 逐 token 放大，故首差出现在 token 5。§4.3.4 的 7,776 行探针只验了「设备表 = slot_offset(座) = 页内容」在
同一映射下自洽，没有验「映射覆盖是否完整 vs 池实际持有谁」，因此把分区不同源误判为已排除。

**修复**（3 个源文件，默认路径逐字不变）：`ExpertStream::attach_host` 记
`static_host_seats_ = host_->static_seats()`（tier 在构造期就决定了座位计划）；`freeze_split()` 在该模式下不做
热度排序（id 序 ⇒ 前缀集）；`ensure_split()` 的 wanted 在该模式下直接取 `[0, resident_capacity(bank))`，
不额外塞路由——路由本来就有永久座，池集与座位规划/preheat 同源，宿主页不需要重物化。

**测量**（fresh env，见 §5；日志 `.temp/p85/{f1,f2}_seats_alias.log`）：

- 96-id 与冻结参考**逐位一致**（`760 1156 369 9859 264 4145 3296 883 … 321 318 258`，两次运行 `MATCH=True`）。
- run1/run2：prefill **9.5 / 9.4 tok/s**，decode **10.9 / 10.8 tok/s**（model elapsed 14.7/14.8 s，prompt 57 tok，
  生成 96）。
- `[split-form] addressable=550.00 of 550.00 routes/layer (host_routes=367)`（首个 prefill 采样；坏臂为
  541.05/550、`host_routes=0`），decode `10.00/10.00`、`host_routes` 每层 4–10 ⇒ 约 2/3 的路由由宿主页就地服务，
  host 腿成为配速项，正确静态帧的上限≈11 tok/s。前几条 prefill 层 `[spl] fill=6.8–14.3 ms/层`。
- `tools\gate3.ps1 -Model all -Ppl`：**GATE OK**（qwen4exp 22.0 exact / moe35b 221.5 exact / dense27b 49.4 exact /
  PPL 58.1452、dump `e54f9cb14ec24e33`）；`tools\audit_model_boundaries.ps1`：0 violations。

**结论修正**：Slice C 根因不是 §4.3 点 2 的「页从未载入」，也不是 §4.3.4 的「非寻址残差」，而是**池集必须与
座位规划同源**。修复后全静态座 + 别名配置**可以做到 96-id 逐位正确**，但 id 前缀池集把约 2/3 路由送到宿主腿，
decode 上限≈11 tok/s，远低于 §4.3 的 ≥90 验收 —— 因此「快与正确不可兼得」仍成立，只是从「证伪」变成
「已定位：正确配置存在，但无收益」。要拿回 §4.2 的 33–34 tok/s，池必须持有热度集；此时静态座需要按热度补集
物化全部 49,024 页（§4.3 已论证不可行）。所以 P4.6a 旋钮保留默认关，收益路径仍是 Slice A（alias + 动态填充）
加预测驱动异步页填充（P4.9）。

**复现**：基础 env 同 §4.2，另加 `NINFER_TIER_ALIAS=1 NINFER_HOST_STATIC_SEATS=1`，96-token 命令同 §5；期望启动行
`[host] static seats: 49024 experts pinned to fixed slots, 144 banks, refused=0`、`[host] tier alias: published … over
32018 MiB`，且 96-id 与参考逐位一致。
