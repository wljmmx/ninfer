# Round 12 / task-85：captured Finish T=1 的 mapped host-alias wide-verify 修复尝试与门禁

- 日期：2027-01-01（round 12）。工作树 `H:\repo-current`（基于 master round 10 内容 + round 11
  诊断改动）。未 commit、未跑 GPU；GPU 由 lead 统一 A/B。
- 上一轮根因（`captured-finish-t1-rootcause-round11.md`）：captured Finish 的 target verify 在
  `ffn.cpp::split_moe_ffn` 走 `spec_verify_place`（device-only verify placement）：每层
  `moe_pool_admit → moe_pool_seat → expand_split_from_device_batch → moe_split_mask_and3 →
  masked routed_swiglu`，并 `publish_mirror` + `moe_doorbell_wait_ready` 等 host seat-upload
  服务把 host-complement 专家上传到 GPU；本机 `gpu=16080` slots / `total=30720` experts /
  `host complement=14640`，41 层 × ~0.75ms ≈ +30–40ms/轮；eager 走 host-known split +
  CPU-half/merge。7K prompt 的 accept 也从 17.9–19.9% 掉到 6.4%。

## 1. 可行方案评估

### 1.1 图内读 mapped host alias（本次实现，opt-in）

- 机器启动日志：`[host] arena allocated 19000 MiB ... device_accessible=1`、`[host] static
  seats: 14640 experts pinned to fixed slots, 120 banks`、`[host] static host-leg feasible:
  complement=14640 <= host_slots=31447 (total=30720 pool=16080)`；recipe 已设
  `NINFER_HOST_FULL_PIN=1 NINFER_PREFILL_HOST_FULL=1 NINFER_PREFILL_HOST_ALIAS=1`。mapped host
  arena 是 UVA device-accessible，kernel 可直接解引用。
- `ExpertMatrixDeviceView`（`include/ninfer/ops/moe.h:333-371`）已有 `host_codes`、
  `host_offsets`/`host_slot_bytes`、`host_flags`；`src/ops/moe/ggml/ggml_experts.cu:278` 等按
  `host_flags[expert] != 0` 选择 `host_codes + host_offsets[expert]`，这是普通 host-leg decode
  graph 已经在用的 GPU 直接读 mapped-host 路径（无 host API / 无 stream sync），**graph-safe**。
- 永久 host-leg 分区（`ExpertStream::pivot_install/pivot_publish/pivot_partition`）把每个
  bank 的 pool core 放入 VRAM、complement 专家放入 mapped host arena，并把每专家的地址
  （device 或 host alias）发布成 kernel 读的常驻表；`spec_verify_device_prepare` 每轮已在
  `ensure(nullptr, top_k, 1, stream)`/`rebase_host_leg_partition()` 里 arm/rebase 该分区，所以
  captured graph 的 host version 指针（`host_codes = host_base + host_plane[0]`）和
  `host_offsets/host_flags` 设备 buffer 在 capture 时可确定、跨 replay 稳定。
- 相比之下 `NINFER_PREFILL_HOST_ALIAS` 的 **prefill_alias** 是每次 `ensure()` 在 host 侧
  重新规划 floor/placement 再 publish 的动态形式（`expert_stream.cpp:5736`），**不能在 CUDA
  graph capture/replay 内调用**；本次复用的是同一个 mapped host alias 的**静态永久分区**形式
  （`host_leg_decode`），不是动态 `ensure` 路径。
- 改动前 `host_leg_decode(columns)` 在 `columns > 1 && verification_pass()` 时硬拒绝（task-57
  P0，因为宽 verify 走 fixed partition 的稀疏 host-alias 访存可能慢）。本次加 opt-in
  `NINFER_VERIFY_HOST_LEG`（默认 off）：truthy 时允许 wide verification 走永久 host-leg 分区，
  并在 `ffn.cpp` resident 分支里将其视为 `static_partition`（跳过 `ensure()`，避免 capture 内
  的 host readback/sync）。图内 MoE 于是变为普通 resident 形式：
  `routed_swiglu(hidden, routed, experts, routes, ExpertSubset{}, AddResidual, ...)`，每个 route
  由 kernel 按 `host_flags[expert]` 从 VRAM seat 或 mapped host alias 读权重，不再有
  admit/seat 换座、PCIe 上传和搬 mirror/doorbell 等待。
- **数值**：host-alias path 和 device path 用同一组 `routed_swiglu` kernels、同一份专家权重
  字节（分别位于 VRAM 或 mapped host arena）；预期与 eager 的 all-GPU 语义一致，但 eager
  baseline 的 generic split 可能把 host-complement route 交给 CPU-half 再 FP32 merge，若如此
  两条 GPU 路径与 eager CPU-half 会有舍入/归约顺序差异（round 11 的 7K accept 疑点）。GPU A/B
  必须同时比较 `HYBRID=0 NINFER_VERIFY_HOST_LEG=1`（eager+host-leg）与 baseline eager 的
  accept/输出 hash，以区分「host-alias 自身数值问题」与「captured vs eager 图重放问题」。
- **性能未知数**：host-complement route 的专家权重仍需 GPU 通过 PCIe 读取；若每层大量 route
  落在 host complement，读取流量可能仍大于 VRAM，且旧 task-57 注释称宽 verify host-leg 可能
  比 seat-window upload 慢。本次改动让「无换座/无 doorbell」的候选路径可被实测；如果 GPU A/B
  显示 host-leg 不优于 eager，则按 §4 门禁保持 hybrid off / 不默认开启。

### 1.2 次选（未实现，备选）

- **CPU-half / 分段图**：eager 的 generic split 已在 host 侧把 route 分区，CPU 计算
  `split_host_routed_ffn`（`MaskZeros`）再 merge；captured graph 不能含 host sync/D2H，若要图内
  保留 CPU half，需要 capture-safe 的 CPU-doorbell ring（`CpuDoorbellRuntime::begin_graph` 的
  pack→signal→wait→merge，图中已有 `graph_doorbell_on`/`o1_skip` 分支可参考），把 missing
  routes 交给 host 服务计算而不是上传到 GPU seat。该方案涉及跨层 host 服务与同步协议，风险和
  工作量高于 §1.1，本轮未实现。
- **按层分组 launch**：把 verify body 拆成「GPU 图 + host CPU-half 段」逐层/分段 launch，会让
  graph 启动次数从 1 变成多层，且每段仍需 host 同步，估计收益有限；未实现。

### 1.3 兜底门禁（本次实现）

- 在 `graphs.cpp` 的 DFlash2 Finish 捕获循环中，执行 `spec_verify_device_prepare` 之后检查
  各 routed stream 的 `host_leg_host_experts()` 总和；当
  `loop_schedule_passes <= 1`（T=1、非 T≥2 looped）、`!verify_host_leg_enabled()` 且
  host complement > 0（且未设置覆盖 env）时，**不捕获 T=1 Finish**，family 留空、该轮回 eager；
  日志：
  `[spec-finish] host-complement gate: T=1 captured Finish disabled (host complement=%llu
  experts; set NINFER_VERIFY_HOST_LEG=1 for the mapped host-alias path or
  NINFER_DFLASH2_FINISH_GRAPH_ALLOW_HOST_COMPLEMENT=1 to override)`
  以及
  `[graph] speculative family NOT captured: backend=dflash2 loop_T=... bypass=... (host-complement
  gate: set NINFER_VERIFY_HOST_LEG=1 for mapped host-alias verify or
  NINFER_DFLASH2_FINISH_GRAPH_ALLOW_HOST_COMPLEMENT=1 to override)`。
- 覆盖 env：`NINFER_DFLASH2_FINISH_GRAPH_ALLOW_HOST_COMPLEMENT=1` 仅用于复现旧 device-seat
  captured 实验臂（即 task-80 的慢路径）；默认不设门禁生效。完全驻留（complement==0）的池、
  `NINFER_VERIFY_HOST_LEG=1` 的 host-leg 路径、以及 T≥2 loop 计划不受门禁影响。
- hybrid 仍默认 off（`NINFER_DFLASH2_FINISH_GRAPH_HYBRID`、`MAX_FRONTIER=2047` 不变）；门禁只在
  operator 显式开启 hybrid 时生效，避免 opt-in hybrid 在 host-complement 场景自动落入慢的
  device-seat captured body。

## 2. 本轮代码改动

1. `src/models/common/text_arch/execution/expert_stream.h`：
   - 新增 `verify_host_leg_enabled()`（声明；`NINFER_VERIFY_HOST_LEG`：unset/空/0/false/off/no
     → off，其他 truthy；默认 off）。
   - 新增 `ExpertStream::host_leg_host_experts()` accessor（返回 `host_leg_host_`，由
     `pivot_install`/`pivot_partition` 记录 host complement 专家数，用于门禁）。
2. `src/models/common/text_arch/execution/expert_stream.cpp`：
   - 定义 `verify_host_leg_enabled()`（大小写不敏感 falsy 解析）。
   - `host_leg_decode(columns)`：verification wide（`columns>1 && verification_pass()`）在
     未开 env 时仍按 task-57 P0 返回 false；env truthy 时允许，且 `columns != 1` 的额外 gate
     增加 `verify_alias = verification_wide && verify_host_leg_enabled()`（不要求
     `NINFER_HOST_LEG_PREFILL` 或 `columns<=graph_batch_limit`）。
3. `src/models/common/text_arch/execution/ffn.cpp`：
   - resident 分支 `static_partition` 条件扩展为
     `moe.stream->host_leg_decode(columns) && (getenv("NINFER_HOST_LEG_PREFILL") != nullptr ||
     (verification_pass() && columns > 1 && verify_host_leg_enabled()))`。这样 wide verify 走
     host-leg 时跳过 `ensure()`，只读已发布的永久分区，满足 capture 内无 D2H/sync。
   - 首次进入该路径打印一次
     `[verify-host-leg] wide verify uses the permanent host-leg partition (columns=%d top_k=%d;
     mapped host alias for complement experts, no ensure/admit/seat/upload)`（诊断，证明走了新
     路径；eager 臂也会打印一次）。
4. `src/models/common/text_arch/program/graphs.cpp`：
   - 新增 `dflash_finish_host_complement_gated` 标志；DFlash2 Finish 捕获循环在
     `spec_verify_device_prepare` 成功后、`family.profiles.emplace_back()` 前执行 §1.3 门禁；
     触发时 break profile/batch 循环，family 留空；最终 NOT captured 日志增加 host-complement
     gate 分支（与 hybrid max_frontier 空 profile 分支区分）。
5. `tests/runtime/test_verify_host_leg_switch.cpp`（新）+ `tests/cmake/RuntimeTests.cmake`：
   覆盖 `NINFER_VERIFY_HOST_LEG` 默认 off、`0/false/FALSE/off/Off/no/NO` off、`1/true/on/yes/2`
   on（既有 `test_dflash2_finish_graph_hybrid.cpp` 的 FORCE_EAGER/env 断言仍保留并 PASS）。
6. **未改** `engine_core.h` / `prefill_staging_policy.h`（tier-ssd task-84 在改）、`draft.cpp`、
   `qsa_layer.cpp`、`qsa_stream_runtime.cpp`、`model_instance.cpp`（hybrid/阈值/trim/full-KV
   条件不需要改；默认行为不变）。注意：opt-in `HYBRID=1` 未设 `NINFER_VERIFY_HOST_LEG` 且门禁
   拒绝捕获时，model_instance 仍会按 hybrid 请求 full-KV+trim（EC12224）并 eager 运行；因此
   opt-in hybrid 在未启用 host-leg 时请用 `HYBRID=0` 基线，或按 §3 设置 `NINFER_VERIFY_HOST_LEG=1`。

## 3. Lead GPU 验证步骤（每臂新进程、清空无关 NINFER_*；不跑 GPU 的本轮）

统一启动参数：`--max-context 262144 --max-concurrency 8 --prefill-chunk 4096 --kv-dtype rk4v4
--controller-mode auto --kv-capacity auto --kv-residency-slack-mib auto --kv-evict auto
--wddm-evictable-budget --preserve-thinking --max-pending-requests 16 --default-max-tokens 65536
--vision --spec dflash2 --draft-tokens 12`（d7 可另测）；prompt short 42→128、7K 7129→48、
64K 64555→48（greedy，记录输出文本/hash）。统一诊断 env：
`NINFER_GRAPH_TRACE=1 NINFER_DFLASH_CAPTURE_TIMING=1 NINFER_SPEC_ROUND_TIMING=1
NINFER_POOL_UPLOAD_TIMING=1 NINFER_POOL_UPLOAD_TRACE=1 NINFER_PLE_TIMING=1`。

| 臂 | env | 目的/预期 |
|---|---|---|
| A | 无（hybrid off） | round9/10 eager baseline（auto KV cap/EC12800，device index） |
| A2 | `NINFER_VERIFY_HOST_LEG=1`（hybrid off） | eager Finish 也走 host-leg wide verify（`[verify-host-leg]` 一次）；与 A 比 host-alias 路径自身成本/数值 |
| B | `HYBRID=1 MAX_FRONTIER=2047`（不设 VERIFY_HOST_LEG） | 门禁测试：期望 `[spec-finish] host-complement gate: T=1 captured Finish disabled (host complement=14640...)`、0 profiles、`[graph] speculative family NOT captured ... host-complement gate`；eager（full-KV+trim） |
| B2 | B + `NINFER_DFLASH2_FINISH_GRAPH_ALLOW_HOST_COMPLEMENT=1` | 旧 device-seat captured 慢路径对照（应复现 +30–40ms/轮，`[spec-verify] captured verify split layer`，无 `[verify-host-leg]`） |
| C | `HYBRID=1 MAX_FRONTIER=2047 NINFER_VERIFY_HOST_LEG=1` | 短 frontier captured + host-leg verify；期望 `[spec-finish] hybrid capture ... profiles=3/6`、`[graph] speculative family captured ...`、`[verify-host-leg] ... columns=13`、无 `[spec-verify] captured verify split layer`；短 decode 应接近 eager、无 +30ms |
| C2 | C + `NINFER_DFLASH2_FINISH_GRAPH_FORCE_EAGER=1` | 同 capture/显存布局但运行期 eager body（host-leg，因为 env 仍开）；C vs C2 隔离 captured replay 开销 |
| D | `HYBRID=1 MAX_FRONTIER=8191 NINFER_VERIFY_HOST_LEG=1` | 7K captured（[2048,8191] 桶）host-leg；64K eager host-leg；与 A2/A 比 7K decode+accept |
| D2 | D + `FORCE_EAGER=1`；或 `HYBRID=0 NINFER_VERIFY_HOST_LEG=1` | 7K eager host-leg 对照（同路径、无 replay） |
| E | `HYBRID=1 MAX_FRONTIER=262143 NINFER_VERIFY_HOST_LEG=1` | 全 6 桶 captured host-leg（64K 对照；可选 `FORCE_EAGER=1` 同布局 eager） |

每臂记录：启动/捕获日志（`[verify-host-leg]`、`[spec-finish] host-complement gate`、
`[spec-finish] hybrid capture ... profiles=`、`[graph] speculative family captured/NOT captured`、
`[spec-verify] captured verify split layer` 有无、`[loop] graph`、`[tier-plan]`、`[qsa-stream]
index_planes/free_after_mib`）、每轮 `[spec-finish-t]`（prepare/prepin/ple/upload_start/launch/
wait/upload_stop）与 `[spec-round]`、`[poolupload-t]`/`[poolupload-prepare]`（host-leg 路径应
无/极少 upload 专家；B2 应多）、请求行 decode tok/s、`dflash2 accepted X/Y (%)`、prefill/TTFT/
cache、输出文本/hash。

**判定标准（硬门禁）**：
1. B 必须出现 gate 日志且 `profiles=0/6`/`NOT captured`，证明兜底门禁生效。
2. C/D 的 captured host-leg 臂短/7K decode 应 ≥ A（或至少 ≥ A2 eager host-leg，且接近/超过
   eager baseline），`[spec-finish-t] wait` 不应比 eager 多 ~30–40ms；`[poolupload-t]` 不应
   有逐层专家 upload（`[verify-host-leg]` 只打印一次）。
3. C vs A、D vs A 的 `dflash2 accepted X/Y (%)` 与输出 hash 必须不降（目标与 eager 一致；
   短链此前 tree-off accept 为 98/330=29.7%，7K 为 17.9–19.9%；若 D 的 7K accept 仍跌到
   6.4% 或 C/D decode 仍明显慢于 A2，则 host-alias 数值/性能不达标，保持 hybrid off/门禁）。
4. 若 A2（eager host-leg）本身就比 A 明显慢或 accept 变差，则 host-leg wide verify 不适合
   作为修复，结论回到「T=1 不默认捕获 + 门禁」，并交给 ffn/expert_stream owner 继续做
   CPU-half/capture-safe ring 方案。
5. 诊断尾项：B2 可用 `NINFER_POOL_ADMIT_CHECK=1` 验证旧 device path；A/A2/C/D 可用
   `NINFER_QSA_TIER_EVENTS=1` 看 QSA direct/demand；不要在同一性能臂加 POOL_ADMIT_CHECK。

## 4. 验证状态（本轮）

- `cl /Zs`（build-win 同 flags）检查修改后的 `expert_stream.cpp`、`ffn.cpp`、`graphs.cpp`、
  `test_verify_host_leg_switch.cpp` 均 exit 0（decode.cpp 既有 C4477 warning 仅出现在其重建）。
- 构建：`ninja -C build-win ninfer_verify_host_leg_switch_test` exit 0；运行时
  `verify host leg switch: ok`；`ninfer_dflash2_finish_graph_hybrid_test` 重链并运行
  `dflash2 finish graph hybrid: ok`；`ninfer_model_runtime.lib`/`ninfer_engine.lib` 已按新
  ffn/expert_stream/graphs/model_instance 源码重编。`ninfer-serve` 的 exe 链接首次因
  `build-win/apps/ninfer-serve.exe` 正被另一 GPU 进程占用（LNK1104）失败；该进程结束后
  `ninja -C build-win ninfer-serve` exit 0，`apps/ninfer-serve.exe` 已于 2027-01-01 11:23:50
  重新链接。
- 未跑 GPU、未 commit。

## 5. 风险/边界

- `NINFER_VERIFY_HOST_LEG=1` 会影响**所有** wide verification（DFlash2 Finish、MTP alignment/
  verify 等）的 MoE 路径，不仅 DFlash2；opt-in 前先按 A2 验证 eager 数值/性能。若只想评估
  DFlash2，可后续加 backend 限定的 env；当前保持全局 opt-in 以最小改动验证路径可行性。
- host-leg wide verify 的 PCIe 访存流量/延迟取决于静态分区命中率；若 host complement routes
  很多，仍可能慢于 eager；GPU A/B 是最终判据。门禁只解决「不让 opt-in hybrid 默认落入慢的
  device-seat captured」，不能替代 host-leg 性能验证。
- 门禁用 `host_leg_host_experts()>0` 判定；若 `pivot_partition` 在 prepare 中失败/拒绝
  （host-leg 不可用），`host_leg_host_experts()` 可能为 0 而门禁不触发（保留旧路径），这种
  异常配置下仍可能走 device placement；`[pivot] ... refused` 日志可识别。完全驻留池
  （complement 0）不受门禁影响，仍使用 device-placement capture。
- QSA capture-time representative frontier=0（round 11 记录的高阈值桶问题）本轮未改；默认
  2047（短）与 7K 的 direct 分支一致；`MAX_FRONTIER=262143` 的全桶臂仍可能包含该 QSA 问题，
  仅作对照，不建议恢复高阈值默认。
- 门禁拒绝捕获时 `model_instance` 仍可能按 opt-in `HYBRID=1` 请求 full-KV+trim；如需避免
  这部分短链代价，opt-in 臂应同时设 `NINFER_VERIFY_HOST_LEG=1` 或直接用 `HYBRID=0`（默认）。
