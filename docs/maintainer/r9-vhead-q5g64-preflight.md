# R9 VHEAD q5_g64 preflight (CPU-only) — 2026-12-22

Lead task-31: R9 VHEAD q5_g64 head microprofile/algorithm preflight. CPU-only; no default, no GPU run.
**结论：NO-GO（不建议做 GPU 实现/PoC）**。理由：当前 head 实测只有 0.36–0.50 ms，
hi4+lo1 最多省 19% 字节 → 上限仅约 C1 round 的 1%（~0.07–0.1 ms/token）；而且 q5_g64 的
Cauchy–Schwarz 残差上界实测**完全失效**（task-39 修正读取偏移后：随机 x 下 seed 后仍有
**~85% 行候选**）→ 预计比原路径更慢。Strata VHEAD 上游只接受 GGML Q8_0/Q6_K/Q4_K/Q5_K，
**q5_g64 不在其中**（`vhead_bitplane.cu:945-949`），无法直接复用。
**task-39 更正：§5 的“scale 异常”是我 preflight 读取偏移的 bug（漏了 payload 的 4096 对齐），
artifact 没有损坏；随之 task-31 的 bound 模拟数字也作废，§4/§5 已按正确偏移重写。**

## 1. Head shapes / formats（读 artifact header JSON，CPU-only）

| artifact | head 对象 | shape | format / layout | bytes |
|---|---|---|---|---:|
| q4native | `text.output.weight` | [248320, 2048] | q5_g64_fp16 / row_split_k128_v1 | 333,742,080 (318.3 MiB) |
| precision | `text.output.weight` | [248320, 2048] | q5_g64_fp16 / row_split_k128_v1 | 333,742,080 |
| e2 | `text.output.weight` | [248320, 2048] | q5_g64_fp16 / row_split_k128_v1 | 333,742,080 |
| Qwen4Exp v5_e2 | `weight/000212` | [248320, 2560] | q5_g64_fp16 | 417,177,600 |

- vocab_size=248320, hidden=2048（Qwen4Exp: 2560）, tie_word_embeddings=false。
- **payload 起点 = align_up(32 + jlen, 4096)**（artifact-container.md:125-131
  `entry_payload_start = align_up(metadata_end, 4096)`；也 == file_size − files[0].payload_bytes）。
  q4native: jlen=462264 → 462848（`32+jlen`=462296，差 **552**）；precision: 461543 → 462848，
  e2: 14139360 → 14139392（已对齐）。`text.output.weight` offset（相对 payload）q4native=20409423360。
  读取必须 `seek(payload_base + offset)`；**不能**用 `32 + jlen + offset`（task-31 就是错在这里）。
- q4native / precision / e2 三个 head 的字节**完全相同**：sha256
  `0e1ad35e8a27570cb9f331b828748af1d4b1da950b26643b2f19145f466b0bb6`。
- q5_g64 几何（storage-layouts.md §3 / weight_view.cpp）：G=64，K=2048 → 32 groups/row：
  codes 32 B/group，high 8 B/group，scale 2 B/group（fp16）。
  - row = 1024 (codes) + 256 (high) + 64 (scale) = **1344 B**。
  - 三个 plane：[codes 254,279,680 B][high 63,569,920 B][scale 15,892,480 B]，各自 256 对齐。
  - q = (low4 | (highbit<<4)); q = (q ^ 0x10) − 0x10 ∈ [−16,15]；w = float(q) * fp16(scale)。
  - high-bit 打包：byte j 的 bit k = value 8j+k 的 high bit（lane-major）；low nibble=偶数 lane。
  - 这 **不是** GGML Q5_K（无 super-block 256 的 6-bit 子 scale/offset）；Strata 的 Q5_K 分支
    的 d_tiled+m_tiled 公式不能套。
- 采样 token domain：public vocab 248077（argmax 注释）；padding 243 行不参与。

## 2. 已有 timing 假设核对（从本机 nsys trace 重新读，未跑 GPU）

`.temp/moekern/prof_fast8_4k.sqlite`（2026-12-20 4k C8 FAST P8，`q5_rowsplit_gemm_simt_kernel<
Q5RowSplitSimtSchedule,4,8,2,false,0>`，同一模板）：
- grid (31040,1) n=8：**mean 360.2 µs**（357.7–365.3）→ T=1 的 head（8 个单 lane 尾 round）。
- grid (31040,2) n=60：mean **763.7 µs**（714.6–980.0）→ T=8 走 C4 的旧路径（=§173 的 769 µs）。
`.temp/i139/nsdec1.sqlite`（更早 12-05 的 C1 decode trace）：grid 31040×1 n=65 mean 493.1 µs（486.4–507.9）。
§173 实测：`NINFER_Q5_C8=1`（只 vocab head）后 lm_head 0.747→**0.496 ms/round**（508 µs/call，658 GB/s）。

→ 假设“C1 decode 中 0.5–0.8 ms”**对当前 build 偏高**：当前 T=1 实测约 **0.36 ms**（927 GB/s，
已接近 DRAM 上限）；只有旧 build 是 0.49 ms。C8 T=8 一次 pass 0.50 ms/round（8 个 token 合计）。
head 占 round：C1 round ~7.4 ms（c1-decode report best 7.44）→ **0.36/7.4 ≈ 4.9%**（用 0.49 则 6.7%）；
4k C8 round ~12.4 ms → **0.50/12.4 ≈ 4.0%**。

## 3. 最大收益估算（greedy T≤16 vs non-greedy）

收益只能来自“少读字节”：hi4 平面（4 bit）+ scale（fp16/64） = 1024+64 = **1088 B/row**，对
1344 B/row 的 **80.9%**；要再存 rho（per-64-group fp16：64 B/row=15.9 MB；或 per-8-supergroup 16 B/row=4 MB）。
- 上限（stage1 同带宽 927 GB/s、stage2/其他零开销）：`0.36 ms × 19.1% ≈ 0.068 ms` → **0.9% of C1 round**。
  若用 0.5 ms（C8 round）→ 0.095 ms → 0.8% of 12.4 ms round。若按旧 0.8 ms 假设 → 1.7%。
  T=9..16 目前走 q5_mma_r64_c128（未 profile，量级相同）；至多同阶。
- non-greedy（temperature/top-k/top-p/penalty/mask）：**0**。采样需要整分布/归一化，不能剪枝；
  VHEAD 只做 exact greedy argmax。（greedy 下有 penalty/mask 时 logits 被改，也不适用 → 必须 fallback。）
- 参照：Strata 的 VHEAD 加速针对 Q8_0（8→4 bit，省一半字节）；q5_g64 是 5-bit，只省 19%。
- 还有固定代价：hi4 平面 254 MB（+rho 4-16 MB）device 内存；当前 4k C8 free_after ~600 MiB（recipe），
  再加 ~270 MB 会明显压 WDDM headroom。

## 4. q5_g64 hi4+lo1 上界算法 + CPU 数值预演（真 head 权重）

定义：q = 2h + l，h = q>>1（算术右移，∈[−8,7]），l = q&1（∈{0,1}）。
- A_r = Σ_i (2 d_g h_i) x_i（“hi4 approx”）。
- 残差 e_r = L_r − A_r = Σ_g d_g Σ_{i∈g} l_i x_i → 由 Cauchy–Schwarz：
  |e_r| ≤ Σ_g ρ_g ||x_g||₂, ρ_g = |d_g| sqrt(#l=1 in g)。
- 区间 [A−B, A+B] 覆盖精确 L：**CPU 模拟验证 True**（所有 finite 行，x~N(0,1)^2048）。
- **task-39 修正偏移后重跑**（`.temp/moekern/task39_bound_sim.py`，正确 payload base）：
  q∈[−15,15]（无 −16 极值），d∈[0.000865, 0.025528]，median |d|=0.0030937，全部 finite。
- **候选数（关键，正确数据）**：3 个 x~N(0,1)^2048：max|L|=4.001/3.766/3.941，
  median|A|=0.645/0.481/0.536，median B64=**4.489/4.546/4.587**（B 比 max|L| 还大 → 无用）；
  pre-seed g_lo = −0.50/−1.08/−0.85 → 候选 248320（全部）；seed（argmax A 行 87154/126699/164711
  的 exact 值 4.00/3.77/3.91）后候选 = **218,378 / 205,217 / 210,929（83–88% of 248320）**。
  （tok2 的 argmaxL=189581 ≠ seed 164711，seed 只是抬高 g_lo；候选集仍须含真 argmax。）
- 结论：stage1 读 0.81 份字节 + stage2 exact 读 ~85% 行（每行 1344 B → 0.85×1.23≈1.05 份）≈ **1.86×**
  → 比原路径**慢 ~86%**。即使 stage2 零开销也只有 0.81 的上限（19%），而界根本剪不掉。
- 改进也不行：per-64-group rho（已用，比 Strata 8 组更紧）已是最细；hi3+lo2 省更多字节但残差更大
  （B 更松）；C-S 对 lo1 的 ~3.5σ 松是本质。→ q5_g64 hi4+lo1 VHEAD **不可行**（NO-GO 更确定）。
- **caveat**：以上是 x~N(0,1)^2048 的随机激活模拟，不是真实 final-hidden 分布（B 与 A 都随 ||x|| 同比例
  缩放，相对松紧不变；但若真实 logits 分布更宽，候选比例会变）。结论只依赖“B 是 σ_A 的 ~3.5×”这一点。
  strata-qwen4-audit 已独立复算复核通过（数值/哈希/offset 均一致）。

## 5. task-39 复核：task-31 的“scale 异常”是读取偏移 bug（假警报，artifact 无问题）

- 根因：我读 head 时 `seek(32 + jlen + offset)`，漏了 artifact-container.md 的
  `entry_payload_start = align_up(32 + jlen, 4096)`（`[metadata_end, entry_payload_start)` 是
  4096 对齐区，writer 写零）。q4native: 462296 → 462848，早 **552 B**。
- 因此“scale 平面”实际从 scale 起点前 552 B = **276 个 fp16 = 8.625 行** 开始读：
  前 276 个“scale”其实是 high 平面尾部（随机字节 → 出现 NaN/巨大 fp16 值）→ 恰好落在
  行 0..8（最后一行只到 20/32 个 group）。原报的 8 个 NaN 下标 r*32+g = 60,78,128,146,154,217,239,269
  全部 < 276 ✓；>0.1 的 163 个值也全在行 0..8 ✓ —— 完全由这个边界解释，不是数据问题。
- **正确 base 读（`task39_recheck_scales.py`）**：
  - q4native / precision / e2：scale **NaN=0, Inf=0, 负=0**；median 0.00309372，q99 0.005329，
    q999 0.006638，**max 0.025528**；行 0..8 的 rowmax 0.00536–0.00899（与其它行一致）。
  - 三个 artifact 的 head 字节完全相同（sha256 0e1ad35e…，见 §1）。
  - model 的现有输出（24-id golden / PPL / 4k64）正常，也与“无异常行”一致。
- 语义/转换核对（排除“特殊 token 占位/转换特例”）：tokenizer.json（resource 在 part-0001 里；
  `entry_payload_bytes` 之后是续卷：`seek(4096 + (off − entry_payload_bytes))`）的 vocab 里
  **ids 0..8 = `! " # $ % & ' ( )`**（普通标点），**special/added tokens 从 248044 起**
  （`<|endoftext|>` 248044 …）—— ids 1,2,4,6,7,8 没有任何特殊性。q5_g64 编码
  `tools/qwen4exp/convert_gguf_to_ninfer.py:1664 quantize_q5_row_split`：`scale=absmax/15`
  （正 fp16，「scale>0 否则 1」）→ 本 head d∈[0.000865,0.025528] ⇔ 组内 absmax 0.013–0.383，
  与常规 q5 一致，无 special-token 分支；三个 artifact 的 head 字节相同（同一 head 复用）。
  故无异常（之前“special-token placeholder / 转换 bug / 损坏”三假设均被否定）。
- 结论：**不是 special-token placeholder、不是转换 bug、不是 artifact 损坏**。artifact 无需任何动作。
  推荐动作：(1) 已在本文件更正 §1/§4/§5 与 task-31 的 bound 数字（task-31 的 7–9 候选/37,048 等
  来自错位字节，已作废；§4 为正确重跑结果，NO-GO 结论不变且更强）；(2) 使用 `.ninfer` 的读取方
  一律用 `align_up(32+jlen,4096)`（或 file_size − files[0].payload_bytes）核 payload 起点；
  (3) 无需改 artifact/默认。

## 6. 如果要做的 PoC 设计（留作参考，不建议现在做）

- 预处理（load time，一次）：从 q5_g64 解出 h,l → 打 hi4 平面（4-bit，254.3 MB）+ rho64（fp16 round-up
  *1.005，15.9 MB）+ 复用原 scale；原权重仍需保留（stage2 exact 用），→ 峰值 +270 MB。
- Stage1 两个实现路线：
  (a) **SIMT a16 hi4 GEMV**：复用 q5 SIMT 结构，读 hi4 平面 (1024 B) + scale (64 B) = 1088 B/row，
      对同一 T 列（T≤16 自己定 tile）；x 用 bf16（无 x 量化误差 → 只需 §4 的 lo 残差界）。
  (b) Strata 式 INT8 MMA（m16n8k32）+ q8_1 量化 x：更快但需把 x 量化误差也纳入上界（多一列
      hρ_g=2|d_g| ||h_g||₂ 与 δx_g=||x−x̂||₂ 项）。PoC 建议先 (a)。
- per-token：算 N_g=||x_g||₂（32 个 float，微秒级）；B_r = Σ_g ρ_g N_g；U=A+B。
- Seed：argmax_r A 的行做 exact dot（读该行原 q5 1344 B，标量/单 warp）→ S；g_lo = max(max_r D_r, S)。
- Candidate = {r: U_r ≥ g_lo}（tie 用 ≥）；把候选行压缩成 list（或 16-row tile 版的 tile_hi）。
- Stage2：对候选行做 exact dot → **必须与现 q5 投影的 fp32 结果一致，再按参考的 bf16 舍入**
  （logits 张量是 BF16！采样器比较的是 bf16 值）；用 (value, −row) 取最大；tie → 低 id。
  → 注意候选门限要给 bf16 舍入留 margin（半 ulp ≈ 2^-9 相对）。
- 回退：x 非有限 / 出现非有限 bound（数值溢出时）/ T>16 / 非 greedy / penalty or mask / 候选数>cap
  （例如 x=0 → 全部 248,320 行候选）→ 返回 false 走原路径。

### 精确 argmax / tie / NaN gate（验收）
1. **数值**：VHEAD token id == 参考 `ops::sample`(temperature=0)/argmax 的 id，随机 + 对抗集全部相等；
   24-id / 4k64 / PPL golden 逐位不变（若仅换 greedy 选择路径）；non-greedy 完全不碰。
2. **tie**：构造重复行/全零 x：必须回最低 id（或 fallback 时同参考）；验证 bf16 舍入后的 tie 语义
   （两个 fp32 dot 只差 < 半 ulp → bf16 相等 → 低 id 胜）。
3. **NaN/Inf**：x 含 NaN/Inf；极端溢出 → 必须与参考一致
   （或 fallback 到参考后一致），不得 crash/静默错；同时记录 traps（`sampling.cuh` 在 mask 模式下
   对非有限会 trap）。
4. **性能**：C1/C8 head microprofile 实测，需显著 > 上界 19% 字节节省（否则按 R9 停规则停：head<0.5ms
   或无实质节省 → 停）。

## 7. 复现 / 文件
- `.temp/moekern/task31_artifact_head.py`、`task31_objects*.py`、`task31_allheads.py`（artifact metadata 解析）
- `.temp/moekern/task31_head_trace.py`、`task31_q5names.py`（nsys sqlite 里取 head kernel 时间/grid/模板）
- `.temp/moekern/task39_bound_sim.py`（**正确偏移**的 hi4+lo1 bound 重跑；结果见 §4）
- `.temp/moekern/task39_recheck_scales.py`（三变体 scale 复核 + 偏移断言）、`task39_hashes.py`（head sha256）
- `.temp/moekern/task31_bound_sim*.py` 是**错位读取**的旧脚本（数字作废，保留只作取证）。
- 读 head 的 payload 起点：`align_up(32 + jlen, 4096)`（= file_size − files[0].payload_bytes）——
  不是 `32 + jlen`（q4native 差 552 B）。
- 本轮无 GPU、无源码改动、无默认改动。
