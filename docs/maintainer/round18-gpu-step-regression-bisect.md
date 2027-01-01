# Round 18 / task-103：2026-12-20→2027-01-01 decode GPU 步体 +2–3ms 回归定位（只读审计 + old/current GPU A/B）

- 日期：2027-01-01。工作树：`H:\TeleAgentWorks\perf-regress`（HEAD `c8ca1d8ea`，仅 docs 增量；源码基线 `54d85172e`）。
- **只读任务**：未改任何源码、未 commit。新增仅本文档；A/B 脚本/日志在独立目录 `H:\TeleAgentWorks\.temp\old-dec20\`
  （`ab_arm.py`、`runs\<arm>\serve.log`）。历史 k3_run 日志在 `H:\repo-current\.temp\qsa_stream\ab_*.err/.wave`。
- GPU 由 lead 协调串行（端口 11447/11448）；old/current A/B 均只跑短臂（~15–20 s/臂）。

---

## 0. 结论（先给答案）

1. **没有找到 2026-12-20→2027-01-01 的 2–3 ms GPU kernel 回归。**
   - old = `H:\repo-current\.temp\release_final\head_snapshot\infer-serve.exe`（12-20 23:21，sha256 `A05B6424…141B`，
     构建于 `b785e264c` 之后 5 个提交：docs/`09216d532` env-gated recipe wiring/`90415a8e2` tier PLE 默认 off/
     `a0a55d25d` C8 EC15300；decode T=1 路径与 §184 等价）。
   - current = `R:\infer-a3b-release-20261224-final7\infer-serve.exe`（01-01 19:41，sha256 `5DA3FA69…A2D0`，源码 `54d85172e`）。
   - **同一 §184 wave prompt**（canonical `R:\model\qwen4_35b_a3b_q4native\…`、k3_run BASE+per-C env、`--chars 3000`
     → 937 prompt tokens、`--max-new 128`、`--kv-capacity 262144` 显式、`--cuda-graph`、`--no-wddm-budget`、vision）：
     * old（`--kv-capacity auto`）：graph captured，host_submit 0.5–0.6 ms，**gpu_span 6.5/6.5/6.7/6.5/6.5/6.7/7.3 ms**，
       wall 1.41 s → decode ≈147 tok/s（§184 同类）。核过历史 `H:\repo-current\.temp\qsa_stream\c1d_incr_ch4096_0.err`：
       vision true、kv_capacity auto、`[stage] gpu_span` n=8 **mean 7.29 ms**（6.7–9.0），`[graph] capture measured -7.5 MiB`。
     * current（同样 `--kv-capacity auto`）：**`[graph] skipped: KV residency may need a Host fetch inside the step`**
       → eager、host-paced：host_submit≈gpu_span **11–12 ms**、wall 2.30 s（≈61 tok/s）。原因见 §2。
     * current（`--kv-capacity 262144` 显式，其余与 k3 short 相同）：graph captured，host_submit 1.2–1.4 ms，
       **gpu_span 7.0/7.2/7.6/7.2/7.6/…/7.0/7.2 ms**（前 2 窗 12–13 ms 为 warmup；16 窗均值≈7.5 ms），
       `[decode-gpu]` mean 收敛到 **7.17–7.41 ms**（steps 64–80）→ current 复现 §184 的 ~7.3 ms 级，**无 kernel 回归**。
2. **真实的 12/20→now 回归是配置/图捕获回归（`bccedac6a`，Dec31）：`--kv-capacity auto` + streamed QSA 时，
   `resident_cap_page_groups = capacity_curve.minimum_main_page_groups` 把 auto 容量（4682 pages）压到 4096，
   产生 586 个 host-backed dummy 页 → `kv_host_residency_active=true` → 整步图被守卫关掉。**
   - old auto：`[kv-tier] declared=4682 logical=4682 minimum=4096 resident=4682 host_payload=0` → 图捕获（`[graph] capture measured -50.1 MiB`）。
   - current auto（C1，`NINFER_LOOP_AUTOLOAD=0`）：`[kv-plan] lanes=1 … logical_slots=2 | minimum=… maximum=4682 mode=auto tiering=1`；
     `[kv-tier] declared=4682 logical=4682 minimum=4096 resident=4096 host_payload=1.5 MB`；`[kv-residency] … resident=4096/4682 (87.5%)`；
     `[kv-host] arena=21228.6 MiB payload=1.4 MiB` → `[graph] skipped: KV residency…`。dummy paged KV 的 host 载荷
     只有 **1.4–1.5 MiB**，却让 host_submit 从 1.2 ms 变 11.5 ms（token 7.2→11.8 ms）。见 §3 修复方案（源码未改）。
3. **42-token chat（代码生成）prompt 的 9.5–12 ms 是工作负载效应，old 同样存在，不是 12/20→now 回归。**
   - old_plain_novis（old exe，abiliterated，42/128 chat）：decode 95.0/105.5/82.3，gpu_span 典型 **9.5–10.3 ms**；
     current cur_plain_novis：90.9/90.8/82.8，gpu_span 典型 **9.3–12.1 ms**。
   - 跳过诊断（current，42/128 chat，同 env；`[stage] gpu_span` 33 窗均值）：
     | 臂 | decode req2/req3 | gpu_span mean (min–max) |
     |---|---|---|
     | base | 88.0 / 81.0 | **11.71 ms** (8.2–22.7) |
     | `NINFER_SKIP_FFN=1` | 198.4 / 200.0 | **5.04 ms** (4.8–7.7) |
     | `NINFER_SKIP_QSA=1` | 73.3 / 94.7 | 11.96 ms (7.2–20.1)（不变） |
     | wave prompt（937 tok）base | — | **7.0–7.6 ms**（16 窗均值≈7.5） |
     | wave prompt + `NINFER_SKIP_FFN=1` | — | **5.58 ms** (4.9–9.2)；末 3 窗 5.1–5.2 ms |
     → 非 FFN 部分两者相同（≈5.0–5.6 ms）；**chat 的 FFN≈6.67 ms，wave 的 FFN≈1.7–2.0 ms**，差 ≈4.7 ms
     全部落在 FFN（MoE routed + shared expert）。shared expert 权重/流程与内容无关，routed 权重读取中唯一随
     token 内容变化的是**该 token 的路由是否落在 79 个 host-complement 专家上（mapped host alias，PCIe 读）**：
     profile/静态 seat plan 是为长文/wave 型路由学习的热集（177 seat/bank 在 device、79/bank 在 host）；
     chat/代码 token 更常命中 host 专家 → 每层最多数个 host expert ×~0.7–0.9 MB ×40 层 ≈ 数 ms PCIe。
     与 chat 臂窗口间 8.2–22.7 ms 的大方差（路由命中比例逐 token 波动）一致；wave 臂则稳定在 7.0–7.6 ms。
     QSA 完全不是因素（SKIP_QSA 无变化；与 `[qsa-t]`≈1 ms/token 一致）。
4. **`[layer-gpu]` 逐层**：`ninfer_layer_gpu_report()`（`text.cpp:4378-4394`）只在 graph replay 第 24 步读一次
   event（**单次 replay 快照，不是平均**），wave 臂快照和 12.7 ms 明显大于其稳态 `[decode-gpu]` 7.17 ms，不能
   用来做绝对归因；chat 臂快照≈10.06 ms 接近其稳态。逐层模式一致：QSA 层恰为 3,7,11,15,19,23,27,31,35,39，
   其余 30 层 GDN。chat 快照：QSA 10 层合计 3.246 ms（层 3/35≈0.50 ms），GDN 30 层合计 6.818 ms（均值 0.227）；
   wave 快照：QSA 合计 4.576 ms（含层 19 的 0.877 异常值；去掉后 3.699），GDN 合计 8.129 ms（均值 0.271）——
   整个 wave 快照是一次偏慢的 replay。**工作负载归因以 SKIP 诊断为准（FFN）。**

---

## 1. 本轮 A/B 臂清单（全部在本机 RTX 4090、同一模型/环境、端口 11447/11448）

| 臂 | exe | 模型/提示 | 关键 env/args | decode（prompt/输出） | gpu_span / `[decode-gpu]` | host_submit |
|---|---|---|---|---|---|---|
| `old_headsnapshot_c1` | old | abliterated，42/128 chat，缺 recipe env | 未显式给 STATIC_PLACEMENT/HOST_LEG_GRAPH → 动态 split 路径 | 29.6/21.9 tok/s | host_submit≈gpu 15–55 ms（host-paced） | 15–55 |
| `old_histenv_c1` | old | abliterated，42/128 chat | 完整 HIST env（EC16000/slots65536/win524288/profile）；`LAYER_GPU=1 DECODE_GPU_GRAPH=1` | **105.3**（short_a）后第 3 请求崩于 `scalar.cu:11 cudaErrorInvalidValue` | `[decode-gpu]` mean **9.22–9.41 ms** | 0.3–0.6（含测图同步计入） |
| `old_plain_novis` | old | abliterated，42/128 chat | HIST env，no-vision，no-wddm flag，仅 STAGE_TIMING | **95.0 / 105.5 / 82.3** | **9.5–10.3 ms**（末窗 14.6） | 0.3–0.5 |
| `cur_plain_novis` | current | abliterated，42/128 chat | 同 old_plain_novis | **90.9 / 90.8 / 82.8** | **9.3–12.1 ms**（典型 10.4–10.7） | 1.0–1.2 |
| `old_k3env_canon_auto` | old | canonical，42/128 chat | K3 env + kv auto + vision + chat prompt | 85.7 / 93.6 / 81.9 | 8–18（均值 ~10–11） | 0.4–0.6 |
| `ab_old_k3short` | old | canonical，wave 937 tok/128 | k3_run BASE+extra，`--kv-capacity auto`，vision，`--no-wddm-budget`，graph | **≈147 tok/s**（wall 1.41 s） | **6.5/6.5/6.7/6.5/6.5/6.7/7.3 ms** | 0.5–0.6 |
| `ab_cur_k3short` | current | canonical，wave 937/128 | 同 ab_old_k3short + `NINFER_LOOP_AUTOLOAD=0` | ≈61 tok/s（wall 2.30 s） | **11–12 ms（host-paced）**；`[graph] skipped: KV residency…` | 11.5 |
| `ab_cur_k3short_kv262` | current | canonical，wave 937/128 | 同上 + `--kv-capacity 262144` 显式 | decode≈7.2–7.5 ms/token（wall 3.46 s 中 2.3 s 为 startup 排队） | **7.0/7.2/7.6/7.2/7.6/7.0/7.2 ms**（均≈7.5） | 1.2–1.4 |
| `ab_cur_k3wave_lg` | current | canonical，wave 937/128 | + `LAYER_GPU=1 DECODE_GPU_GRAPH=1`，kv 262144 | — | `[decode-gpu]` steps 16/32/48/64/80 = 10.84/8.75/7.87/7.41/7.17 ms | 1.0–1.3 |
| `ab_cur_wave_skipffn` | current | canonical，wave 937/128 | + `NINFER_SKIP_FFN=1`，kv 262144 | — | **mean 5.58 ms**（4.9–9.2；末窗 5.1–5.2） | 1.0–1.2 |
| `cur_chat_base` | current | abliterated，42/128 chat | HIST env（EC16000/slots65536/win524288/LOOP_AUTOLOAD=0），vision+wddm flag，kv 262144 | **88.0 / 81.0** | **mean 11.71 ms**（8.2–22.7，n=33） | 1.3 |
| `cur_chat_skipffn` | current | 同上 | + `NINFER_SKIP_FFN=1` | **198.4 / 200.0** | **mean 5.04 ms**（4.8–7.7） | 1.0 |
| `cur_chat_skipqsa` | current | 同上 | + `NINFER_SKIP_QSA=1` | 73.3 / 94.7 | mean 11.96 ms（7.2–20.1） | 1.44 |
| `cur_chat_skipmixer` / `skipgdn` | current | 同上 | `NINFER_SKIP_MIXER=1` / `NINFER_SKIP_GDN=1` | 无请求完成（图捕获/启动失败，日志无 req done） | — | — |
| `cur_chat_skiphc` | current | 同上 | `NINFER_SKIP_HC=1` | 54.5 / 55.0 | 18.21 ms（16.4–19.6） | 1.43 |

> 注：`NINFER_DECODE_GPU_GRAPH=1` 在 `DecodeGraphExecutable::launch` 里每步 `cudaEventSynchronize(tg_end)`，
> 会把同步等待计入 `[stage] host_submit`，所以带该 env 的臂 host_submit≈gpu_span、wait≈0 是仪器效应，真正
> host 提交看无该 env 的臂（0.3–1.4 ms）。`old_histenv_c1` 第 3 请求 old exe 崩在
> `src/ops/launcher/scalar.cu:11 cudaErrorInvalidValue`（带 LAYER_GPU/DECODE_GPU_GRAPH 连发请求时），
> 不再复现于 no-layer-gpu 臂；只采用其首请求数据，不影响结论。
> 输入环境小插曲：第一次 `old_k3env_canon_auto` 失败是我把 K3 profile 路径写成不存在的
> `…\infer-4090-port\infer\.temp\…`（缺 `n`），修正为 `…\infer-4090-port\ninfer\.temp\…` 后启动正常；
> 三处 `q4_expert_profile.bin` 实际 sha256 相同（122880 B，前缀 `D50B58D5E3C870CA`），不是变量。

---

## 2. `--kv-capacity auto` 被 KV residency guard 挡图：根因与数值

- 日志（`ab_cur_k3short.err`，current，C1，`NINFER_LOOP_AUTOLOAD=0`，`--kv-capacity auto`）：
  ```
  [kv-plan] automatic lane budget: NINFER_KV_AUTO_LANE_TOKENS=262144 -> 262144 tokens beyond the first lane (default 32768)
  [kv-plan] lanes=1 extra_slots=1 anchor_slots=1 state_image_bytes=64405504 state_images=64405504
            logical_slots=2 | minimum=1046159105 minimum_payload=10485760 maximum=4682 mode=auto tiering=1 host_kv_budget=21744521216
  [kv-tier] declared=4682 logical=4682 minimum=4096 resident=4096 | payload_stride=2560 ... | host_payload=1500160 ...
  [tier-plan] ... reserve=3544 kv_req=10 kv_min=0 kv_grant=10 ec_req=16000 ... free_after=3544 ...
  [graph] skipped: KV residency may need a Host fetch inside the step (the fetch's stream sync is illegal inside a capture)
  [kv-tier] graph: no capture, allowance released 12582912 B (12.0 MiB) | reserved ... | resident 4096 -> 4096 of 4682 page(s)
  [kv-residency] slack=2047 MiB usable=17471 MiB logical=4682 resident=4096 (87.5%) device_kv=10.0 MiB host_kv=1.4 MiB
  [kv-host] arena=21228.6 MiB ... payload=1.4 MiB resident=4096/4682 page(s)
  ```
- old（`ab_old_k3short.err`，同 env，`--kv-capacity auto`）：
  ```
  [kv-plan] ... lanes=1 ... | minimum=1045552897 ... maximum=4682 mode=auto tiering=1
  [kv-tier] declared=4682 logical=4682 minimum=4096 resident=4682 | ... | host_payload=0 ...
  [graph] host-leg allowance: capture resident host-leg decode, batch cap 1 ...
  [graph] capture measured -50.1 MiB (allowance 12.0 MiB)
  ```
  → old 无 streamed-QSA auto-cap，auto 的 4682 页 logical 全 resident（host_payload 0），无 KV host residency，图正常捕获。
- current 代码链（`H:\TeleAgentWorks\perf-regress`，HEAD `c8ca1d8ea`，行号）：
  * `model_instance.cpp:7951-7985`：`if (mode==Automatic && tiered_mode && qsa_streamed_enabled(...))` →
    `if (qsa_host_tier_on)` → 计算 `loop_graph_full_kv = loop_adapter().loaded() && options.use_cuda_graph &&
    (index_planes_host || dflash2_hybrid_finish_graph)`；`if (!loop_graph_full_kv) strides.resident_cap_page_groups =
    capacity_curve.minimum_main_page_groups;`（L7982-7984）。
  * `model_instance.cpp:8077-8078`：`out.kv_host_residency_active = tiered.residency_active &&
    tiered.resident_page_groups != tiered.logical_page_groups;`
  * `model_instance.cpp:9101-9110`：`if (resolution.kv_host_residency_active && options.use_cuda_graph) { … "[graph] skipped: KV
    residency may need a Host fetch inside the step …"; options.use_cuda_graph = false; planner.set_use_cuda_graph(false); }`
  * 之后 `model_instance.cpp:9111+` 释放 graph allowance、`sequence.cpp` 的 `stage_step_kv_pages`（`program/storage/sequence.cpp:1039-1053`）
    走 KV host 页扫描；`[kv-host]` arena、`NINFER_KV_EVICT_WINDOW` 等一并生效。
- 为什么 C1 也会 tiered：auto 容量按可用显存取 `maximum=4682` 页（> minimum=4096 页=1 lane×262K/64），cap 把 resident
  压回 4096 → 586 页 ×2560 B = **1,500,160 B ≈ 1.43 MiB** 的 host payload。对 35B streamed-QSA，paged KV 只是
  dummy 辅助平面（真实 KV 在 `QsaStreamRuntime` host tier），这 1.4 MiB 纯粹是"为了省 1.4 MiB VRAM 而把整步图关掉"。
  C8 起机（max_concurrency=8，state 1 运行）同理：`resident_cap=4096` 远小于 logical（8 lanes），round18 的
  `s1_nospec_short` 也是同一条 `[graph] skipped: KV residency…`（task-97 文档结论一致）。
- `bccedac6a`（Dec31 10:10，`feat(kv): 262K/C8+1M auto KV capacity and three-tier KV closure`）是引入该 cap 的提交
  （`git show --stat bccedac6a`：`model_instance.cpp` +87/-…、`kv_capacity.{h,cpp}`、`kv_stream_host_tier.{h,cpp}` 等）。
  old（Dec20）没有此逻辑；`--kv-capacity 262144` 显式时 mode=Explicit 不走该块，所以 lead 的"显式 kv 容量恢复图"成立。

---

## 3. 最小修复方案（源码未改，待 lead 确认）

目标：恢复 old 在 `--kv-capacity auto` 下的"全 resident / 图可捕获"，同时**不改变** 1M/C8 等真正多 lane auto 的显存语义
（`bccedac6a` 的 cap 本意：C8+1M 不要为了 8×1M dummy logical 页花 ~300 MiB device；见 `model_instance.cpp:7938-7950` 注释）。

**方案 A（最小、针对 C1/state=1 启动；推荐先做）**：auto cap 只在 `options.max_concurrency > 1` 时施加。
```cpp
// model_instance.cpp:7982-7984
if (!loop_graph_full_kv && options.max_concurrency > 1) {
    strides.resident_cap_page_groups = capacity_curve.minimum_main_page_groups;
}
```
- 效果（C1，`--max-concurrency 1`，`--kv-capacity auto`）：`logical=4682,resident=4682`（=old），`host_payload=0` →
  `kv_host_residency_active=false` → `[graph] host-leg allowance` + `ordinary family captured`；host_submit ~1.2 ms、
  gpu_span 7.0–7.6 ms。代价：多 586 页×2560 B = **+1.43 MiB** 设备 dummy KV（可忽略；old 就是这个行为）。
- 安全性：C1 只有一个 lane，auto 容量就是"一 lane 能放下的最大"；不存在为其它 lane 预留 host 的问题；1M/C8 不受影响。
- 注意：C8 启动后缩到 state=1 的场景 `max_concurrency` 仍=8，方案 A 不覆盖（会继续 `[graph] skipped`）。

**方案 B（通用；覆盖 C8 起机→state1 与所有 streamed-QSA；建议随后单独 task）**：
当 streamed-QSA 且**全部 attention 层都是 indexed**（对 35B：`indexed_attention_layers == full_attention_layers`；
paged KV 仅 dummy 辅助平面，forward 不读）时，不施加 `resident_cap_page_groups`（或把该 cap 仅用于真实 paged-KV 模型）。
- 即把 L7952 的条件改为 `… && qsa_streamed_enabled(...) && !streamed_qsa_paged_kv_is_dummy(parameters/text)`；或
  在 cap 前判断 `indexed_attention_layers != full_attention_layers`（有非 indexed full-attention 层才需要 paged 真实 KV）。
- 效果：C1 auto 同 A（+1.43 MiB）；C8/262K auto 时 logical dummies 全部 resident（task-97 估算 C8/262K 全 dummy KV
  ≈91 MiB、净增 ~81 MiB；C8/512K/1M 更多 ~163–300 MiB），`kv_host_residency_active=false`，整步图可捕获，
  `stage_step_kv_pages`/`[kv-host]` host 扫描消失；代价是设备多占 ~81–300 MiB（需 `[tier-plan]`/WDDM 实测；必要时
  由 `controller_recipe` 的 EC 让出/`NINFER_LOOP_GRAPH_EC_TRIM_MB` 同类 trim 机制吸收）。
- 更"外科"的变体 B'：保留 cap（device 仍 4096 页）但把 `kv_host_residency_active` 计算排除 dummy 平面，并让
  `stage_step_kv_pages` 跳读 dummy 页；**不推荐首做**——需保证 captured graph 内绝无 host fetch/sync，且要改
  `sequence.cpp` 的页扫描条件，风险大于 A/B。
- 验证门禁（任一修复）：current + `--kv-capacity auto` + C1（与 C8→state1）应打印
  `[kv-tier] … resident=${logical} host_payload=0`（或 C8 仅 dummy 的 ≤~91 MiB）与 `[graph] ordinary family captured`；
  `[stage] host_submit≈1.2 ms`、`gpu_span≈7.0–7.6 ms`（wave prompt）；`[decode-gpu]` mean 7.2–7.4 ms；24-id/hash 不变。

---

## 4. 工作负载效应（chat 9.5–12 ms vs wave 7.2 ms）：FFN / MoE host-expert 路由

- 非 FFN 部分（attention/GDN/HC/PLE/embed/head）在 chat 与 wave 上相同：`SKIP_FFN=1` 后 chat mean **5.04 ms**、
  wave mean **5.58 ms**（末窗 5.1–5.2）。FFN 本身：chat ≈ 11.71−5.04 = **6.67 ms**；wave ≈ 7.2–7.5−5.5 ≈ **1.7–2.0 ms**。
  → 2.5–4.7 ms 的差异全部来自 FFN（routed MoE + shared expert；shared 与内容无关）。
- routed MoE：每 token 8 experts ×40 层 ×~0.7–0.9 MB；device 上 177 seat/bank（EC16000, pool 21240）与 host 79/bank
  （static host-leg：`[host] static seats: 9480`）。**只有路由到 host-complement 专家的部分经 mapped host alias 走 PCIe**
  （每 host expert ≈0.7–0.9 MB；40 层每层多 1–3 个 host expert ≈ 30–100 MB/token ≈ 1.5–5 ms @~20–25 GB/s）。
  * 该 expert profile（`q4_expert_profile.bin`，sha `D50B58D5…`）是固定热集；chat/code token 更常命中 79 个 host 专家
    → FFN 变慢且逐窗抖动（8.2–22.7 ms）；wave 939-token 长文/推理型 token 路由几乎全落在 device 热集 → 稳定 7.0–7.6 ms。
  * 这也解释了 §162 ncu（C8 8-lane、静态 177/bank、wave 型流量）host alias 读只占 L2 1.3%：不是那条流量的瓶颈；
    对 42-token chat/greedy 流量则可能远高（本轮未跑 ncu；建议后续对 chat 臂取
    `lts__t_sectors_aperture_sysmem_op_read / lts__t_sectors_op_read` 佐证，注意 C8 8-lane 与 C1 不同）。
- 可落地配置 A/B（不改代码，针对"用户场景 chat prompt 的 state=1 ≥130"）：
  1. **热集重学/自适应**：`NINFER_EXPERT_PROFILE_POLICY=auto` 或 `NINFER_EXPERT_PROFILE_ADAPTIVE=1`（不传固定 profile）
     让 hot-set 按实际 chat 路由重排 seat plan（静态 seat 仍 177/bank，但把 chat-hot 的 177 个放 device）；
     或 `NINFER_EXPERT_PROFILE_BUCKET=4k`（短上下文热集）。预期把 chat 的 FFN 从 ~6.7 ms 拉回 → gpu_span 接近 wave 的 7.2–7.6 ms
     （即 ≥130）；需实测 seat 重排后的路由命中与 WDDM。
  2. **EC↑**：EC16000 已是当前 free 下上限（177/bank）；若能让出 VRAM（如 QSA index plane 按 active rows、去掉未用 dummy 页）
     继续提高 device 覆盖率 → 减少 host 路由；单独 EC12800→16000 在 round18 只 −1.4 ms（当时是 C8-state1/32768 几何）。
  3. **模型/量化**：canonical vs abliterated 在本轮 chat 臂都 ~90–94 tok/s（old canonical chat 93.6、old abliterated 105.5/82.3；
     current canonical chat 见 `c1_histcfg_short` 89.8/82.0）——差异在噪声/路由，不是主因；不改变结论。
  4. 若用户接受长文/推理型负载，wave-shaped prompt 当前已是 ~135–147 tok/s（7.0–7.6 ms）——即 §184 的"7.36 ms"类；
     用户场景若为短代码 prompt，需要按 1/2 优化路由热集，而非改 kernel。
- 其他已排除项：
  * QSA：`SKIP_QSA=1` 无变化（11.96 vs 11.71）；`[qsa-t]` 10 层 GPU ≈1 ms；QSA slots/window（历史/本轮 A/B）无影响。
  * `--vision`/`--wddm-evictable-budget`/`--kv-residency-slack-mib auto`/`--kv-evict auto`/`--controller-mode auto`：
    old/current 在有无这些 flag 时都呈同样两类（wave 7.2 / chat 9.5–12）→ 不是主因（仅 `--kv-capacity auto` 在 current
    触发图守卫，见 §2）。
  * 图体本身不慢：current graph captured 的 wave 稳态 `[decode-gpu]` 7.2–7.4 ms 与 old 6.5–7.3 同级；eager vs graph、
    QSA pin/KV dummy 扫描（host）均已在前序报告排除。
- `[layer-gpu]` 逐层数据（单次 replay @ step24；见 §0.4）仅作参考，不用于定量归因；逐层模式 QSA=3,7,…,39 已确认。
  如需按层的稳态 GPU 归因，建议 nsys `--cuda-graph-trace=node` kernel 族汇总（下一轮可选）。

---

## 5. 未决 / 后续

1. **修复 A/B**：方案 A 一行（`max_concurrency > 1` 时才 cap）恢复 C1 auto 图捕获；之后用 per-token 请求验证 24-id/hash
   与 `[kv-tier] resident=logical host_payload=0`；方案 B（dummy-only streamed QSA 不 cap）覆盖 C8-state1，需评估 ~81–300 MiB
   device dummy KV 与 EC/WDDM 平衡。源码未改，等 lead 确认后再另开 task。
2. **chat 工作负载**：用固定 profile 还是自适应热集（policy=auto/adaptive/bucket=4k）做 A/B；目标 chat 42/128 的 FFN 6.7→~2 ms、
   gpu_span 11.7→7.5 ms（≥130）。若自适应学习生效需数百 token/空闲重排；短请求冷启动可用固定 chat 热集 profile（离线学）。
3. 未跑 ncu sysmem 读数佐证 host-expert 路由比例；未跑 nsys 逐族 kernel 时间（本轮用 SKIP_FFN/QSA 差分已足够定位）。
4. old exe 的 `LAYER_GPU+DECODE_GPU_GRAPH` 连发第 3 请求崩溃（`scalar.cu:11 cudaErrorInvalidValue`）为 Dec20 旧代码问题，
   未影响 A/B（仅用其首请求）；current 无此问题。
5. 本轮未改 `perf-regress` 源码（仅新增本文档 + 独立脚本 `H:\TeleAgentWorks\.temp\old-dec20\ab_arm.py` 与日志）；
   old exe 未重建 worktree（直接复用磁盘上 Dec20 快照，省去 15–40 min 全量构建）。
