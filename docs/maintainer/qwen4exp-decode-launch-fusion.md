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
| 门禁 | **GATE OK**：qwen4exp / moe35b / dense27b id 逐位，PPL 58.1452，dump `e54f9cb14ec24e33` |
| P5.2（`swiglu_pair_tail` 并入 gate_up，47 次/token） | **未做**：需要改 `src/ops/moe/ggml/ggml_experts.cu`，不在本轮写域，已登记交接 |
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
  到 ≈780」，并把「发射数」从 decode 目标的验收口径里去掉（见 §5）。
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
| P5.2 `swiglu_pair_tail` 并入 `routed_swiglu_gate_up` | 需改 `src/ops/moe/ggml/ggml_experts.cu`（本轮写域外） | 47 次/token，当前 1,872 launch/40 步；共享专家的 gate/up 两投影 + SiLU 已在 `ggml_swiglu_pair_kernel` 里，差的是把 pair_tail 的写回并进 gate_up 的 epilogue |
| `expand_placements` 3→1/层 | 调用点在 `src/models/common/text_arch/execution/expert_stream.cpp`（Lead 的 host-tier 写域，未动） | 57→19 次/token；`ensure()` 的 8.57 ms/层空档是 P7.2 的同一对象 |
| P5.3「按 n 选 kernel」 | — | 1,536 桶 0 调用可删；`q5_rowsplit` 的 c128 变体 37 次/token 是 head/输出投影，属 P6 的 split-K 议题 |
| 去发射数的下一步 | P4.2 CUDA graph | 整步 capture 才能把 940 次降到「一图一次」；`expert_stream.cpp` 的 `every_layer` 约束是它的前置 |

## 8 提交

- `feat(linear): …`：`src/ops/linear/linear_group.h`（新）、`src/ops/linear/linear.cpp`、
  `src/ops/linear/ggml/ggml_linear.{h,cu}`、`src/ops/wrapper/{attn_input_proj,gdn_input_proj}.cpp`。
- `docs(plan): …`：本文件、`qwen4exp-decode-strata-port-plan.{md,html}` 的 P5 chip、
  `qwen4exp-decode-port-register.md` 的 P5 行。
