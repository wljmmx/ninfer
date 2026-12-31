# Round 9（2027-01-01）：262K/C8 q4native DFlash2 解码/prefill 性能回退定位与修复

用户基线：v1.1/v1.2 同一套 console 启动参数（`262K/C8/rk4v4/--prefill-chunk 4096/--spec dflash2
--draft-tokens 12`）下 decode ~100 tok/s、prefill 3k+ tok/s。当前 v1.4.1 live 实测长 agent 请求
prompt 49k–60k：decode 22–61 tok/s、prefill 2.05–2.28k tok/s、cache 0%、TTFT 24–27s。团队并行定位
（task-67 dflash-tree / task-68 qsa-prompt / task-69 wddm-pin / task-70 tier-ssd）后落地以下修复。

## 1. 根因与修复

1. **QSA index 回归 device（主因，task-68/69）**：v1.4.0 `cd081272f` 删除 recipe 的
   `NINFER_QSA_INDEX_LEAF_HOST=0`，并在 `discover_loop_adapter_for_artifact()` / 显式 adapter
   分支对**任意启动**（含默认 T=1 bypass）设置 `LEAF_HOST=1`+`COARSE_HOST=1`。262K/C8 的 leaf+coarse
   index（~1.65 GiB）从 VRAM 搬到 mapped pinned host，每层每步跨 PCIe 读。
   - `src/core/controller_recipe.h`：恢复 `add("NINFER_QSA_INDEX_LEAF_HOST","0")`。
   - `src/core/controller_mode.h`：新增 `loop_startup_looped_requested()`，按 loop 启动深度语义
     判断是否真正 T≥2。
   - `src/runtime/engine/model_instance.cpp`：仅真正 T≥2 启动才默认 host index；T=1 默认
     **device leaf+coarse**；`loop_graph_full_kv` 仅在 host-index 的 T≥2 图上启用（避免 VRAM 超卖；
     T1 走自动 KV cap，KV residency guard 使整步图 skip → eager）。
   - 实测 `[qsa-stream] index_planes leaf=device coarse=device`。
2. **前缀缓存 0%（task-70，TTFT 24–27s → ~0.8s）**：C8/262k recipe 默认
   `NINFER_PREFILL_KEEP_TAIL_CAPTURE=0` + prefill merge 开启；单 user 长 chat prompt 只有
   `rewrite_checkpoint.recovery_frontier` 一个近尾 InputReplay capture group，merge fold 把它删空 →
   没有任何 capture 记录发布 → 每请求只有 finish Continuation（frontier>prompt）被
   `lmcache_publishable_prefix` 拒绝 → LMCache 恒空，cache 0%。
   - `src/models/common/text_arch/program/planning/request_plan.cpp`：merge fold 仅在还存在其它
     capture（prompt-frontier 或非近尾）时执行；唯一近尾 capture 保留。实测 `[lmcache] publish
     covers 7123 of 7129 token(s)`，下一请求 `cache 64,549 (100.0%, checkpoint)`、TTFT 776ms。
   - `resource_manager.h`：publish skipped 诊断日志（进程内最多 3 次）；新增 host 测试
     `test_cache_prefix_publish.cpp`。
3. **Tree-16 默认 ON 的非 eligible 轮开销（task-67）**：DFlash2 d12 每轮每 lane 在 Forward 跑
   `select_tree16` + frame build；Finish eager 轮（C8 batch_limit=1，b=2..8 全 eager）在 greedy/
   subset 判定前对每行做 `valid_nodes` D2H + stream sync。长上下文永远用不到这些。
   - `draft.cpp` / `tree16_state.h`：新增 host 预门禁（env/headroom/greedy/grammar/full extent/
     `frontier+width<=4*S`/streamed readiness），不满足时跳过 selector/frame 与 Finish 逐行同步。
   - `pack_drafter.{h,cu}`：`invalidate_tree16_frame()`，跳过/失败后不残留上一轮 frame。
   - 新增 proposal gate host 测试。
4. **QSA direct 分支 dirty mark 去重**（qsa-prompt）：`qsa_layer.cpp` 每 4-token block 一次
   `mark_dirty_global`（原每 live token 一次）。
5. **评测结论（排除项）**：`NINFER_MTP_TIER0_VOCAB=0` 与默认完全一致（tier0 前缀头不是本负载
   接受率回退原因）；DFlash2 Finish batch_limit=1 自 v1.1 前已存在（非本轮回归）；`NINFER_DF2_TREE16_CAL=0`
   不改链提议/接受（非 eligible 轮输出应与关前逐位一致）。

## 2. Lead GPU A/B（RTX 4090，同机同 prompt，262K/C8/rk4v4/DFlash2 d12/chunk4096）

| arm | prefill 7k/64k | decode short128 / 7k48 / 64k48 | 备注 |
|---|---|---|---|
| 修复前 HEAD default | 2.46k / 2.69k | 64.0 / 24.0 / 21.5 | cache 0%，index host，图捕获（长上下文 262K 包络桶） |
| 修复前 tree off | 2.79k / 2.75k | 60.2 / 29.9 / 31.6 | cache 0% |
| 修复前 capture off（无 bypass） | 2.81k / 2.81k | 65.5 / 32.0 / 32.1 | cache 0% |
| 修复前 MTP k7 | 3.31k / 3.02k | 94.3 / 76.1 / 73.8 | prefix cache 命中（0.24–1.0s TTFT） |
| 修复后 default（tree ON，eager） | 2.81k / 3.58–3.74k | 90.6 / 70.9 / 57.8 | **cache 命中**（suffix TTFT 0.78s） |
| 修复后 tree off（eager） | — / 3.53–3.77k | 122.7 / 76.3 / 59.1 | cache 命中；短前缀最快 |
| 修复后 MTP k7 | — / 3.89k | 94.4 / 82.2 / 75.2 | cache 命中 |
| 修复后 full-KV+graph+trim（实验，已回退） | 3.41–3.72k | 77.0 / 34.1 / 25.7 | 图捕获，但长上下文反而更慢；已回退 |

说明：short/medium 请求的 decode tok/s 受生成文本与 draft 接受率影响较大（同一配置不同次运行
可能因低比特 near-tie 产生不同 greedy 文本），但 prefill 与请求阶段耗时稳定；上表为同一次
会话内 prompt 顺序一致的对照。full-KV+graph 的 262K Finish profile 包络在长上下文变慢，因此
T1 默认保持 device index + 自动 KV cap（eager）更优。

## 3. Live 复测（新的 console 进程 + 修复版 release 二进制）

- 重启 console 并重新 `/api/launch` 后 live prefill 恢复（旧 console/engine 进程期间冷长
  prompt 只有 2.25–2.60k tok/s，新 console/engine 进程 3.68k；旧 console 进程由其启动会话
  继承的 NINFER_* 操作员 env 覆盖是最大嫌疑，未完全定因；重启后 `[qsa-stream] index_planes
  leaf=device coarse=device`、`[graph] skipped` 与规范配置一致）。
- 当前 live：`--spec dflash2 --draft-tokens 12 --max-context 262144 --max-concurrency 8
  --kv-dtype rk4v4`，pid 82652（console pid 85776），`/health ok`。
- 冷长 prompt：74,752 / 72,105 tokens，**prefill 3.68k tok/s**（TTFT 20.3–21.0s），
  `[qsa-stream] index_planes leaf=device coarse=device`。
- 短 greedy 42/128：**decode 93.6 tok/s**（tree-16 默认 ON；tree off 基准 122.7）。
- 长 prompt suffix（74,765 tokens）：**cache 74,746 (100.0%, checkpoint)、TTFT 853ms、decode 75.4
  tok/s**（修复前同场景 cache 0%、TTFT ~24s、decode 22–40）。
- `[graph] skipped: KV residency may need a Host fetch inside the step`：为保留 device index，
  T1 默认走自动 KV cap → 整步图 eager（v1.2.1 同路径）；捕获图版本在当前 6 桶 Finish profile 下
  长上下文更慢，见 §2。`bat>1` 的 DFlash2 Finish 仍 eager（batch_limit=1，pre-existing）。

## 4. 仍保留边界

- 长上下文（>4*S=2048）Tree-16 不适用，仍 captured/eager chain；DFlash2 d12 在 64k 文档/agent
  prompt 上接受率 ~12–17%，是 decode 仍低于短上下文的主因（非 tree/tier0）。
- T1 默认 graph 被 KV residency guard 跳过（eager）；若要求开图，需要重新做 VRAM 预算（如
  EC trim）或 hybrid capture（短 frontier 捕获、长 frontier eager），本轮 A/B 显示直接捕获
  会让 64k 请求 decode 约减半（25.7 vs 57.8）。
- `NINFER_LOOP_GRAPH_EC_TRIM_MB` 仍保留给 T≥2/host-index 图；未新增 operator env。
- 团队文档：`dflash2-perf-regression-t67.md`、`qsa-prefill-regression-2027-01-01.md`、
  `task-69-perf-regression-262k-c8-dflash2.md`、`lmcache-prefix-cache-zero-diagnosis-2026-01-01.md`。
