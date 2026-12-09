# qwen4exp decode 发射融合（P5）

> 范围：计划 §P5「发射数压缩与融合」。本文件是 P5 的唯一权威记录：设计、实测、下限推导、
> 被撤回的目标与被排除的项。基线测量沿用 P0/P4 的 nsys 结果（`.temp\p1\nsys_dec40`、
> `.temp\p0\analyze_nsys.py`），本文件只写 P5 新增的合并与测量。

## 0 结论

| 项 | 结果 |
|---|---|
| P5.1 q/k/v/o（含 GDN q/k/v/z）四路输入投影合并发射 | **完成**，默认打开；`NINFER_LINEAR_GROUP=0` 回退到 4 次 `ops::linear` |
| 发射数（nsys，40 decode steps，同 env） | **1,084.0 → 940.0 次/token（−144.0，−13.3%）**；40 步总发射 45,814 → 40,198（−5,616 = 39 个 decode forward × 144） |
| 映射回基线 env（1,115 次/token；本轮 capture 多用 `NINFER_ENSURE_SPLIT=1`+profile，`expand_placements` 从 88→57 次/token，故 off 臂低 31–32） | **1,115 → 971 次/token** |
| `ggml_linear_kernel` decode 段 | 204 → 12 次/token；新增 `ggml_linear_group_kernel` 48 次/token（48 层各一次，4 矩阵 → 1 次） |
| decode A/B（96 token，n=5 对，同 binary 只差 env） | 全部为正：+3.9 / +2.0 / +0.3 / +4.4 / +2.0 tok/s；中位 32.1 → 36.0（+2.8~+3.2 tok/s，约 +9~10%） |
| `[stage]`（次级指标，含 stage 插桩的另两对） | `host_submit` 中位 28.1/26.4 → 24.6/24.7 ms；`gpu_span` 28.7/27.0 → 25.1/25.2 ms；`wait` 0.5 → 0.5–0.6 ms |
| 门禁（P5.1 提交 `fb118574b`） | **GATE OK**：qwen4exp 22.4 / moe35b 218.4 / dense27b 49.3，id 逐位，PPL 58.1452，dump `e54f9cb14ec24e33` |
| P5.2 轮：`expand_placements` 3→1/层（原登记在 P5.3 的「P5 内剩余可降项」） | **完成**，默认打开（`NINFER_EXPAND_GROUP=0` 回退）；同 binary nsys 96 步 **925 → 905 次/token（中位 −2.2%）**、`expand_placements` **38.9 → 17.6**（−21.3，其余 kernel 族逐项不变）；配对 A/B n=5 全正（中位 35.2 → 36.1）；96-id 逐位；新增 op oracle 测试；门禁 **GATE OK**（23.0 / 223.6 / 49.4，PPL 58.1452、dump 同）（见 §3.5） |
| P5.2 原名目（`swiglu_pair_tail` 并入 gate_up，47 次/token） | **未做**：需要改 `src/ops/moe/ggml/ggml_experts.cu`，不在本轮写域，已登记交接 |
| P5.3「≤200 次/token」 | **目标撤回**（改判）：依赖链下限 ≈ 720 次/token + 尾部，且发射数不是 decode 节拍项（见 §4、§5） |

## 1 基线（P0/P4 实测，非本文件重跑）

- decode 稳态：96 token ≈ 22–33 tok/s；`[stage]` `host_submit` 20–29 ms、GPU span 21–30 ms；
  kernel busy 9.87 ms/token；**1,115 次发射/token** × 4.87 µs 发射地板 ≈ 5.4 ms/token。
- 40 步 nsys（`.temp\p1\nsys_dec40`，47,061 次 launch）的 decode 段按采样器边界重算
  （`.temp\p5\per_token.py`）：**1,116.2 次/token**（中位 1,118），其中
  `ggml_linear_kernel` **204 次/token**、`hc::norm_kernel` 98、`hc::mix::up_mma_mix` 97、
  `bf16_a16_gemv` 94、`expand_placements` 88、`select_routes` 49、`routed_swiglu_gate_up` 48、
  `routed_swiglu_down` 48、`swiglu_pair_tail` 47、`router_vector` 47、`q5_rowsplit_gemm_simt` 37、
  `rmsnorm_warp_bf16x2` 36、gdn 三件套各 35。
- 204 = 48 层 × 4 路投影（46 层走 4 权重 separate 路径 + 2 层走各自形态）。单次 `ops::linear`
  在 decode 上是 `ggml_linear_kernel` 一个 warp 一行：`kWarpsPerBlock=4`、grid=`(n+3)/4`。

## 2 设计：为什么在 wrapper 层合并，而不是在 `text.cpp`

- 4 路投影的**调用点**是 `src/ops/wrapper/attn_input_proj.cpp`（`q|k|gate|v`）和
  `src/ops/wrapper/gdn_input_proj.cpp`（`q|k|v|z`）。separate 布局（qwen4exp 的 GGML 编码）
  只有这里知道：`XxxProjectionWeights` 的 `holds<SeparateProjectionWeights>` 分支返回 4 个
  `LinearParameters`，`text.cpp` 只看到包装类型。在 `text.cpp` 里改要重新判断布局，会把
  BF16/NVFP4/FP8 的 fused-parent 路径（moe35b、dense27b 走它）一起卷进来。
- 新增 API（`src/ops/linear/linear_group.h`，`src/ops/linear/linear.cpp` 实现）：

  ```cpp
  bool linear_group(const Tensor& x, const Weight* const* weights, Tensor* const* outs,
                    int count, LinearPolicy policy, cudaStream_t stream);
  ```

  一组成员共享输入行 `x[K,1]`，输出 `y_i[N_i,1] = w_i x`，`count <= 4`。
- 内核（`src/ops/linear/ggml/ggml_linear.cu`）：`ggml_linear_group_kernel(LinearGroupArgs)`。
  warp 号 = `(blockIdx.x*blockDim.x+threadIdx.x)/32`，前 `total_rows=ΣN_i` 个 warp 各领一行；
  组内按 `N_0, N_1, …` 依次相减定位矩阵，然后调用**与单矩阵完全相同的** `row_of(type, …)`
  归约、由 lane 0 执行**完全相同的** `entry.y[row] = __float2bfloat16(acc)`。
  逐行算术与 grid 形状无关，所以组输出与 4 次单发射**逐位相同**（不是新的数学，也不是近似）。
  4 组 `(weight, y, n, row_bytes, groups_per_block, type_bytes, type)` 随 launch 参数块传参，
  无额外 staging、无 H2D。
- 守卫（返回 `false` 即一个核都不发，调用方原样走 4 次发射）：`T != 1`（prefill 不变）、
  权重不是 GGML block 编码、成员 K 不一致、目标是 packed `[N,1]` bf16 之外的形态、
  `count > 4`、`NINFER_LINEAR_GROUP=0`。decode 下 `T==1` 恒成立，所以 prefill 路径
  与 P5 之前完全相同，这是三模型门禁能逐位通过的结构原因。
- 调用点各加 3–4 行：`attn_input_proj` 的 4 次 `ops::linear` 前判 `cols==1`；
  `gdn_input_proj` 把 `qkv` 父张量按 `q|k|v` 行数切成 3 个 packed 视图、`z` 单独，
  一次 group 后 `return`。

## 3 实测

### 3.1 发射计数（同 binary，只差 `NINFER_LINEAR_GROUP`）

40 步 nsys capture（`.temp\p5\capture40.ps1`，标准 env + `NINFER_STAGE_TIMING=1`，
`-t cuda --sample=none --cpuctxsw=none`，DB 为 `.temp\p5\db_dec40g_{off,on}`）：

| arm | 40 步总发射 | decode 次/token | `ggml_linear_kernel`/token | `ggml_linear_group_kernel`/token |
|---|---|---|---|---|
| off（`NINFER_LINEAR_GROUP=0`） | 45,814 | 1,084.0 | 204.0 | 0 |
| on（默认） | 40,198 | **940.0** | 12.0 | 48.0 |
| 差 | **−5,616** | **−144.0** | −192 | +48 |

`−5,616 = 39 个 decode forward × 144`，144 = 48 层 × (4−1)。与 24-token census 臂
（`NINFER_KERNEL_CENSUS=1`，off `ggml::linear` 5,388 vs on 972+1,104 = 差 3,312 = 23 forward × 144）
一致。off 臂 1,084 比基线 1,115 低 31，是因为本轮 capture env 带 `NINFER_ENSURE_SPLIT=1`，
`expand_placements` 由 3,522 降到 2,275（−31.2/token），与本合并无关；按基线 env 换算即
**1,115 → 971 次/token**。

### 3.2 decode A/B（96 token，greedy，fresh process，`NINFER_LINEAR_GROUP` 逐对交替）

`.temp\p5\abg.ps1`；日志 `.temp\p5\p51ab-{off,on}_r{1,2,3}.log`、`.temp\p5\p51st-{off,on}_r{1,2}.log`；
表由 `.temp\p5\speed.py` 提取（`summary decode speed`）。

| 对 | off tok/s | on tok/s | Δ | 96-id |
|---|---|---|---|---|
| 1 | 32.1 | 36.0 | **+3.9** | 同 |
| 2 | 34.2 | 36.2 | **+2.0** | 同 |
| 3 | 23.9 | 24.2 | **+0.3** | 同 |
| 4（带 stage） | 31.7 | 36.1 | **+4.4** | 同 |
| 5（带 stage） | 34.1 | 36.1 | **+2.0** | 同 |
| 中位 | 32.1 | 36.0 | +2.0 | — |

5 对全为正。第 3 对双臂都是慢跑（23.9/24.2，机器干扰），方向仍为正；除该对外两臂
呈 31.7–34.2 vs 36.0–36.2 的清晰分离。所有 run 的 96 token id 与基线逐位一致
（首 24：`760 1156 369 9859 264 4145 3296 883 264 328 895 938 5968 1 318 7949 4816 310 381 264 82170 364 328 895`）。

### 3.3 `[stage]`（次级指标）

| arm | `host_submit` 中位 | `gpu_span` 中位 | `wait` 中位 |
|---|---|---|---|
| off r1 / r2 | 28.1 / 26.4 ms | 28.7 / 27.0 ms | 0.5 / 0.5 ms |
| on r1 / r2 | 24.6 / 24.7 ms | 25.1 / 25.2 ms | 0.6 / 0.5 ms |

`host_submit`/`gpu_span` 各降 1.7–3.6 ms。注意：144 × 4.87 µs = 0.70 ms 只解释发射地板那一份；
多出的部分是 4 次 `ops::linear` 各自的 host 侧 dispatch/prepare 也一起省掉（每次 4 路 → 1 路），
与 A/B 的 Δ（+2.0~+4.4 tok/s ≈ −1.7~−3.6 ms/token）同一量级。

### 3.4 门禁

`pwsh -NoProfile -File tools\gate3.ps1 -Model all -Ppl`（`.temp\p5\gate_after.log`）：

```
PASS qwen4exp: ids exact, decode 22.4 tok/s
PASS moe35b:   ids exact, decode 218.4 tok/s
PASS dense27b: ids exact, decode 49.3 tok/s
PASS ppl:      58.1452 (gate 58.1452) dump e54f9cb14ec24e33
GATE OK
```

### 3.5 P5.2 轮：`expand_placements` 3→1/层

**设计**：一层 `gate/up/down` 三个 `SplitRun` 各自 publish 时，原来各发一次
`expand_placements_kernel`（每次派生一张 tier 表 + 一张 host 表）。现在单次规则抽成
`__device__ expand_placement_row`（批量与单发共用同一份逐行算术，想漂移也漂不了），
`moe_expand_expert_placements_batch` 用一次 grid（`run_count × count` 线程）写三层 tier 表 +
三层 host 表；`expert_stream.cpp` 在 `index + 1 == split_.size()`（第三次 publish 之后）flush。
安全点：每 run 的参数组在 publish 时快照（放置字/目标指针/tier stride 等），flush 取走并清空；
`tier_usable=false` 时目标为空仍然合法（kernel 不写该表）；`NINFER_EXPAND_GROUP=0` 回退逐 run 发射。
静态座位/alias、`freeze_split`、`host_expert_residency.h` 未动。

同 binary（只差 `NINFER_EXPAND_GROUP`，96 token、94 decode steps，`.temp\p52\db_baseoff` / `db_on`）：

| 指标 | off | on | Δ |
|---|---:|---:|---:|
| nsys kernel 总数（94 steps） | 91,561 | 89,393 | −2,168 |
| 发射/ kernel 次数 per token（中位/均值） | 925 / 926.4 | 905 / 905.4 | **−20 / −21.0** |
| `expand_placements_kernel` per token（均值） | 38.9 | 17.6 | **−21.3** |
| expand 连续段（<100 µs）per token | 17.73；1,667 段（size 1:469 / 2:405 / 3:793） | 17.6；1,658 段（全部 size 1） | 3→1 生效 |
| `swiglu_pair_tail` / `routed_swiglu_gate_up` / `ggml_linear_group` / `ggml_linear` / `q5_rowsplit` / `up_mma_mix` / `norm` per token | 48.5 / 48.5 / 48.5 / 12.1 / 37.4 / 98.0 / 98.0 | 逐项相同 | 0 |

配对 A/B（n=5，96 token，fresh process，两臂只差 env，`.temp\p52\p52new-*`）：

| 对 | off | on | Δ |
|---|---:|---:|---:|
| 1 | 34.0 | 36.2 | +2.2 |
| 2 | 35.5 | 36.1 | +0.6 |
| 3 | 36.0 | 36.4 | +0.4 |
| 4 | 35.2 | 36.1 | +0.9 |
| 5 | 32.9 | 35.9 | +3.0 |
| **中位** | **35.2** | **36.1** | **+2.6%**（均值 34.72 → 36.14） |

10 次 A/B + 4 次 stage 运行的 96-token id 与 `.temp\p46a\pair_1_off.log` **逐位一致**
（`py .temp\p52\compare_ids.py`）。`[stage]`（n=2 对）：`host_submit` 26.10/24.70 → 24.90/24.70 ms，
`gpu_span` 26.60/25.20 → 25.50/25.20 ms；stage 组的 decode 数字（33.8/35.8 vs 31.9/35.8）噪声大，
不作 decode 口径。

**诚实结论**：21.3 × 4.87 µs ≈ 0.10 ms 的发射地板远小于 A/B 的 +0.9 tok/s（≈0.7 ms），配对 5 对全正
但幅度小、接近噪声；on 臂中位 36.1 与 P5.1 历史中位 35.9 同量级 ⇒ 该轮只算「发射数下降、decode 不劣」，
不宣称额外提速（与 §5 对 P5.1 的告警一致）。

独立 oracle：`tests/ops/test_expert_placements.cpp` 用 host C++ 独立复述 `moe.h` 契约
（缺席/宿主/池三分支、tier 表与 `host_slot_bytes` 两种宿主腿、空目标、`runs` 上下界与钳制、
`kExperts=257` 覆盖 grid 尾块），并断言批量 = 三次单发逐位；EXIT=0。

本轮二进制的门禁（`tools\gate3.ps1 -Model all -Ppl`，`.temp\p52\gate3.log`）：

```
PASS qwen4exp: ids exact, decode 23.0 tok/s
PASS moe35b:   ids exact, decode 223.6 tok/s
PASS dense27b: ids exact, decode 49.4 tok/s
PASS ppl:      58.1452 (gate 58.1452) dump e54f9cb14ec24e33
GATE OK
```

`tools\audit_model_boundaries.ps1`：`model boundary audit: 0 violation(s)`（`.temp\p52\audit.log`）。

## 4 P5.3「≤200 次/token」：下限推导与撤回

- 现状（合并后）940 次/token = 48 层 × ≈19.6 + 每 token 尾部。
- 单层 decode 的**不可省依赖链**（合并到不能再合、且不动 CUDA graph）大致是：
  hc norm ×2、hc mix ×2、mixer 输入投影 1、归一化/conv/recurrent（GDN）或 q/k norm+rope（QSA）2–4、
  router 1、robust 占位 1、gate_up 1、down 1、共享专家尾 1、输出投影 1 ⇒ **每层 15–17 次**。
  48 层 ⇒ **720–816**；加每 token 尾部（embed/head/sampling/KV ≈ 20–40）⇒
  **结构下限 ≈ 740–860 次/token**。
- 因此「≤200 次/token」只有把整层压成 4–5 次发射才可能，而那意味着 CUDA graph（P4.2）或
  把 GDN/QSA/hc/路由/专家写成一个巨型融合核——两者都超出 P5「合并发射、不改数学」的范围。
  **结论：P5.3 的 ≤200 数值目标撤回**，改为「P5 内可再降 144 次/token（P5.2 47 + expand 88→29），
  到 ≈780」，并把「发射数」从 decode 目标的验收口径里去掉（见 §5）。本轮 P5.2 轮已完成其中
  expand 3→1（同 binary 925 → 905；基线口径按同一比例约 57 → 19），剩余为 P5.2 原名目
  47 次/token 与 1,536 桶删除。
- 顺带记录：`[lin-bytes]` 的 1536 桶实测 0 次调用，可直接删（P5.3 的「按 n 选 kernel」残留项），
  本轮未动。

## 5 为什么 −144 次发射只换来 +2~4 tok/s

- 144 × 4.87 µs = 0.70 ms/token 的纯发射地板；34.3 ms/token 的稳态分解（Lead 实测，
  重叠计数）是 12.5 kernel + 3.7 H2D + 6.7 CUDA API + 18.5 host-blocked + 9 host CPU，
  另有 **2,604 次 runtime call/token**（发射只占其中 940）。**发射数不是节拍项**：
  节拍在每层一次的路由回读同步（`ffn.cpp` 的 `fetch_ids_only` → `cudaStreamSynchronize`）
  和 **约 446 MB/token 的专家上传**（`.temp\p1\nsys_dec40`：H2D 21.92 GB / 49 token）。
- 本合并的真实收益大部分来自 host 侧：每层少 3 次 `ops::linear` 的 dispatch/prepare，
  48 层 × 3 ≈ 144 次 host 调用/token，叠加后 `host_submit` 降低 1.7–3.6 ms。
- 所以 P5.1 的验收不是「发射数线性换成 tok/s」，而是「门禁逐位 + 配对 A/B 不劣 + 发射数下降」。

## 6 复现

```powershell
# 1) 构建（build-win 是 ninja 树）
cmd /c "call H:\vs_ide\VC\Auxiliary\Build\vcvars64.bat >nul 2>&1 && ninja -C build-win ninfer > .temp\p5\build1.log 2>&1"

# 2) 门禁（拒绝并发：脚本自带 ninfer 进程检查）
pwsh -NoProfile -File tools\gate3.ps1 -Model all -Ppl

# 3) 配对 decode A/B（每 run 新进程；-Alt 逐对交替；日志 .temp\p5\p51ab-*）
pwsh -NoProfile -File .temp\p5\abg.ps1 -Tag p51ab -Runs 3 -Group both -MaxNew 96 -Alt

# 4) 40 步 nsys capture + sqlite 导出（nsys 需要 CWD=build-win，见脚本注释）
pwsh -NoProfile -File .temp\p5\capture40.ps1 -Tag dec40g_off -Group off -MaxNew 40
pwsh -NoProfile -File .temp\p5\capture40.ps1 -Tag dec40g_on  -Group on  -MaxNew 40

# 5) 计数（1,084 → 940 次/token；top kernel 表）
py .temp\p5\per_token.py .temp\p5\db_dec40g_off
py .temp\p5\per_token.py .temp\p5\db_dec40g_on
py .temp\p5\speed.py .temp\p5\p51ab-*.log .temp\p5\p51st-*.log
py .temp\p5\stage_extract.py .temp\p5\p51st-*.log
```

P5.2 轮（`expand_placements` 3→1，同 binary 只差 `NINFER_EXPAND_GROUP`，产物在 `.temp\p52\`）：

```powershell
# 6) 配对 A/B（off/on 逐对交替）、stage 对、nsys 96 步、计数与 id 对比
pwsh -NoProfile -File .temp\p52\p52ab.ps1 -Tag p52new -Runs 5 -Arm both -MaxNew 96
pwsh -NoProfile -File .temp\p52\p52ab.ps1 -Tag p52stage -Runs 2 -Arm both -MaxNew 96 -Stage
pwsh -NoProfile -File .temp\p52\p52capture.ps1 -Tag baseoff -Arm off -MaxNew 96
pwsh -NoProfile -File .temp\p52\p52capture.ps1 -Tag on      -Arm on  -MaxNew 96
py .temp\p52\per_token.py .temp\p52\db_baseoff .temp\p52\db_on
py .temp\p52\compare_ids.py .temp\p46a\pair_1_off.log .temp\p52\p52new-*.log .temp\p52\p52stage-*.log
py .temp\p5\stage_extract.py .temp\p52\p52stage-*.log
build-win\tests\ninfer_expert_placements_test.exe
```

`p52ab.ps1` 参数：`-Tag -Runs -Arm on|off|both -MaxNew -TimeoutSec -Alt -Census -Stage`；两臂基线环境
同下，另加 `NINFER_LINEAR_GROUP=1`；`on` 臂 `NINFER_EXPAND_GROUP=1`（默认），`off` 臂显式
`NINFER_EXPAND_GROUP=0`。`p52capture.ps1` 的 nsys 需要 CWD=`build-win`（同 `capture40.ps1`）。

环境（两臂相同，只有 `NINFER_LINEAR_GROUP` 不同）：

```
NINFER_UPLOAD_TURNS=8 NINFER_UPLOAD_STAGE=1 NINFER_EXPERT_LAYER_WINDOW=1
NINFER_MOE_ROW_BLOCK=64 NINFER_BUDGET_EXPERT_MB=15000 NINFER_ENSURE_SPLIT=1
NINFER_EXPERT_PROFILE=.temp\p37\profile3.bin   (+ NINFER_STAGE_TIMING=1 仅 stage 组)
模型 R:\model\qwen4exp\qwen4exp-iq3_xxs-v6.ninfer，--prompt "The capital of France is"
--max-new 96 --greedy --kv-dtype fp8 --max-context 2048 --print-token-ids
```

## 7 未做 / 交接

| 项 | 归属 | 说明 |
|---|---|---|
| P5.2 `swiglu_pair_tail` 并入 `routed_swiglu_gate_up` | **评估后不排期（2026-12-09）** | 47 次/token = 窗口图 940 个节点中的 5%；pair_tail 是**协作式**（grid barrier）内核，并入非协作的 routed gate_up 需要重写成两段 cooperative 巨型内核。收益上界按窗口图节点代价 ~1.6 µs/节点估 ≈0.08 ms/token（<1%），低于 P5 A/B 噪声且要把逐位门禁压在融合核上 ⇒ ROI 不足，不做（窗口图已经把发射数从验收口径里移除）|
| ~~`expand_placements` 3→1/层~~ | **已完成（P5.2 轮，`45356c0b9`）** | 同 binary 925 → 905 次/token（`expand_placements` 38.9 → 17.6）；基线口径按同一比例约 57 → 19；`ensure()` 的 8.57 ms/层空档仍是 P7.2 的同一对象 |
| P5.3「按 n 选 kernel」 | **完成（2026-12-09）** | 1,536 诊断桶实测 0 次调用，已从 `ggml_linear.cu` 的 `[lin-bytes]` 桶表删除（桶位后移，仅影响 `NINFER_LINEAR_BYTES` 诊断输出）；`q5_rowsplit` 的 c128 变体 37 次/token 是 head/输出投影，属 P6 的 split-K 议题 |
| 去发射数的下一步 | P4.2 CUDA graph | 整步 capture 才能把 940 次降到「一图一次」；`expert_stream.cpp` 的 `every_layer` 约束是它的前置 |

## 8 提交

- `feat(linear): …`：`src/ops/linear/linear_group.h`（新）、`src/ops/linear/linear.cpp`、
  `src/ops/linear/ggml/ggml_linear.{h,cu}`、`src/ops/wrapper/{attn_input_proj,gdn_input_proj}.cpp`
  （`fb118574b`）。
- `feat(moe): …`（`45356c0b9`）：`include/ninfer/ops/moe.h`、
  `src/ops/moe/kernels/cuda/expert_table.cu`、
  `src/models/common/text_arch/execution/expert_stream.{h,cpp}`、
  `tests/ops/test_expert_placements.cpp`（新）、`tests/ops/tests.cmake`。
- `docs(plan): …`（P5.1 轮）：本文件、`qwen4exp-decode-strata-port-plan.{md,html}` 的 P5 chip、
  `qwen4exp-decode-port-register.md` 的 P5 行。
- `docs(plan): …`（P5.2 轮）：本文件 §0/§3.5/§4/§6/§7/§8、plan md/html 的 P5.2 chip、
  register 的 P5.2/P5.3 行。

## 9 P5 收口（2026-12-09）

- **P5.1 完成**（`fb118574b`）：四路输入投影合并为一次发射，1,115 → 971 次/token（映射基线），
  `ggml_linear_kernel` 204 → 12、新增 `ggml_linear_group_kernel` 48 次/token；96-id 逐位、门禁 GATE OK。
- **P5.2 完成**（`45356c0b9`）：`expand_placements` 3→1/层（38.9 → 17.6 次/token，同 binary 925 → 905）。
  原名目 `swiglu_pair_tail` 并入 routed gate_up **评估后不排期**（协作式内核合并，收益 <1%，见 §7）。
- **P5.3 完成（目标撤回 + 残留清理）**：「≤200 次/token」不成立（结构下限 ≈740–860，且发射数不是节拍项）；
  1,536 诊断桶已删除；去发射数的正解是 CUDA graph —— **已由 P4.3''/P4.4'' 的 window graph 落地**：
  decode 现在是**每次 token 一次图发射**，940 个 kernel 全在图内 replay。
- 2026-12-09 复核：`gate3 -Model all` GATE OK（qwen4exp 23.7 / moe35b 221.4 / dense27b 48.7，ids exact）；
  canonical 512 锚点 decode 99.9 tok/s、212-id sha `4baf6cb2…` 逐位、cleanup 0 / fatal 0。
- **结论**：P5 线的目标（降低发射/主机提交开销）已被 P5.1+P5.2 与 window graph 共同覆盖并收口，
  不再有排期项。
