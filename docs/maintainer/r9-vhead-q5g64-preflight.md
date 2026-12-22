# R9 VHEAD q5_g64 preflight (CPU-only) — 2026-12-22

Lead task-31: R9 VHEAD q5_g64 head microprofile/algorithm preflight. CPU-only; no default, no GPU run.
**结论：NO-GO（不建议做 GPU 实现/PoC）**。理由见第 6 节：当前 head 实测只有 0.36–0.50 ms，
hi4+lo1 最多省 19% 字节 → 上限仅约 C1 round 的 1%（~0.07–0.1 ms/token）；而且 q5_g64 的
Cauchy–Schwarz 残差上界实测偏松（随机 x 下 seed 后仍有 ~15% 行候选）→ 预计净收益 ~1% 的 head，
约等于 0 或被额外 kernel 开销吃掉。另发现 head scale 平面有 6 行非有限 fp16 值（需 gate/核实）。
Strata VHEAD 上游只接受 GGML Q8_0/Q6_K/Q4_K/Q5_K，**q5_g64 不在其中**（`vhead_bitplane.cu:945-949`
`if (ggml_type != Q8_0 && != Q4_K && != Q5_K && != Q6_K) return nullptr`），无法直接复用。

## 1. Head shapes / formats（读 artifact header JSON，CPU-only）

| artifact | head 对象 | shape | format / layout | bytes |
|---|---|---|---|---:|
| q4native | `text.output.weight` | [248320, 2048] | q5_g64_fp16 / row_split_k128_v1 | 333,742,080 (318.3 MiB) |
| precision | `text.output.weight` | [248320, 2048] | q5_g64_fp16 / row_split_k128_v1 | 333,742,080 |
| e2 | `text.output.weight` | [248320, 2048] | q5_g64_fp16 / row_split_k128_v1 | 333,742,080 |
| Qwen4Exp v5_e2 | `weight/000212` | [248320, 2560] | q5_g64_fp16 | 417,177,600 |

- vocab_size=248320, hidden=2048（Qwen4Exp: 2560）, tie_word_embeddings=false。
- `text.output.weight` 的 offset（q4native）= 20409423360（相对 payload 起点；文件里还要加
  32B 头 + JSON 长度 462264 → 206...）。读取时 `seek(32 + jlen + offset)`。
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
- **候选数（关键）**：先把所有行的 D=A−B 取 max 得 g_lo；seed pass（argmax A 的行算精确值
  抬高 g_lo）后，候选 = U=A+B ≥ g_lo 的行：
  - 剔除 9 个病态行（见 §5）：pre-seed 244,745 行；**seed 后 37,048 行（14.9% of 248320）**；
    median|A|=0.95，median B64=4.51 → C-S 上界约 4.7×典型 logit 幅度，偏松。
  - 含病态行时（max|L| ~ 3–6e6，被 9 行的大 scale 支配）seed 后只剩 1 行候选 —— 但不代表正常分布。
- 结论：stage1 读 0.81 份字节 + stage2 exact 读 15% 行（每行 1344 B → 0.15×1.23≈0.18 份）≈ 0.99 →
  **净省 ~1% of head（≈0.004 ms/token）**，再加 norm/seed/scan 几个小 kernel（µs 级）后可能为负。
- 可试的改进（都不改变结论量级）：per-64-group rho（已用，比 Strata 的 8 组更紧）→ 若改 8 组候选更多；
  或 hi3+lo2 省更多字节/更松；或对 top-N 近似行做二次修正——都不解决 C-S ~5× 的松。

## 5. Preflight 发现的数据异常（NaN gate 必看）

读 q4native `text.output.weight` 的 scale 平面：median |d| 0.0034，99.9% ≤0.0066；但
- **6 行有 NaN fp16 scale（共 8 个 group）**：行 1,2,4,6,7,8（组 (1,28),(2,14),(4,0),(4,18),(4,26),(6,25),(7,15),(8,13)），
- **行 0..8 有超大 scale（最多 4.2e4；>0.1 的 163 个值全在这 9 行）**。
随机 x 时这 9 行的 logits 达 1e6 量级（干净行 max|L|≈7），完全支配 argmax；NaN 行使 L=NaN。
→ 任何一个“exact argmax”替换都必须正式处理非有限与非 normal 数据（fallback 或 reproduce 采样器语义）。
也提示这 9 行可能是特殊 token 行或 artifact 数据问题，值得单独核实（不在本 preflight 范围）。
（precision artifact 同位置 scale 读出来 NaN 比例 2.7% —— 怀疑 precision 的 offset 语义不同未对齐，
未继续；shape/format 只从 metadata 核对。）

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
- 回退：x 非有限 / 出现非有限 bound（如那 6 行）/ T>16 / 非 greedy / penalty or mask / 候选数>cap
  （例如 x=0 → 全部 248,320 行候选）→ 返回 false 走原路径。

### 精确 argmax / tie / NaN gate（验收）
1. **数值**：VHEAD token id == 参考 `ops::sample`(temperature=0)/argmax 的 id，随机 + 对抗集全部相等；
   24-id / 4k64 / PPL golden 逐位不变（若仅换 greedy 选择路径）；non-greedy 完全不碰。
2. **tie**：构造重复行/全零 x：必须回最低 id（或 fallback 时同参考）；验证 bf16 舍入后的 tie 语义
   （两个 fp32 dot 只差 < 半 ulp → bf16 相等 → 低 id 胜）。
3. **NaN/Inf**：x 含 NaN/Inf；行内非有限 scale（本机 head 有 6 行）；极端溢出 → 必须与参考一致
   （或 fallback 到参考后一致），不得 crash/静默错；同时记录 traps（`sampling.cuh` 在 mask 模式下
   对非有限会 trap）。
4. **性能**：C1/C8 head microprofile 实测，需显著 > 上界 19% 字节节省（否则按 R9 停规则停：head<0.5ms
   或无实质节省 → 停）。

## 7. 复现 / 文件
- `.temp/moekern/task31_artifact_head.py`、`task31_objects*.py`、`task31_allheads.py`（artifact metadata 解析）
- `.temp/moekern/task31_head_trace.py`、`task31_q5names.py`（nsys sqlite 里取 head kernel 时间/grid/模板）
- `.temp/moekern/task31_bound_sim.py`（hi4+lo1 bound + 候选数，含病态行）、`task31_bound_sim2.py`（剔 0..8 行）
  - `task31_bound_sim.out` 输出：随机 x 3 组 + x=0；`bound-includes-exact=True`；seed 后 cand=7。
  - 说明：`task31_bound_sim2.py` 的 `excl0-8` 行是剔除病态行后的候选数 = 37,048（15%）。
- 读 head 的 payload 偏移要加 `32 + jlen`（jlen=462264 for q4native）。
- 本轮无 GPU、无源码改动、无默认改动。
