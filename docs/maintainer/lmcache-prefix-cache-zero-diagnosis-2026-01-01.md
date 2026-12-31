# LMCache / checkpoint 前缀缓存 0% 诊断（task-70）

日期：2027-01-01。基线 HEAD `e13f1312c`（工作树另含其它任务改动，本轮只改
`src/runtime/engine/context_cache/resource_manager.h`、`tests/runtime/test_cache_prefix_publish.cpp`、
`tests/cmake/RuntimeTests.cmake`、`docs/maintainer/`）。未跑 GPU、未提交、未部署。
现场：v1.4.1 live，DFlash2 d12，262K/C8，streamed QSA，开 CUDA graph；长 agent 请求
prompt 49k–60k，全部 `cache 0 (0.0%)`、TTFT 24–27s。

## 1. 结论（一句话）

**LMCache 从未收到任何可发布记录，不是 lookup key/salt/长度算错。** 当前 C8 auto/performance
recipe 默认 `NINFER_PREFILL_KEEP_TAIL_CAPTURE=0`，prefill merge 又开着；对单 user 消息的长 chat
prompt，`request_plan.cpp` 的唯一 capture group（InputReplay，frontier = recovery frontier，提示
末尾前几个 token）被 merge near-tail fold 删除，`capture_groups` 为空 → 整个请求没有任何
mid-prompt capture。于是 `publish_to_cache()` 每请求只收到 finish 的 Continuation 记录
（frontier = prompt + generated > prompt），被 `lmcache_publishable_prefix()` 以
`publish skipped: record covers X of Y token(s); a byte record needs a suffix` 拒绝；缓存里永远
没有条目，每次 lookup 都对 full-prompt key 报 `header lookup missed`（v2 + v1 fallback 各一条），
整段重算 → TTFT 由 prefill 2.8–2.9k tok/s 决定（~24–27s）。

立即可用的 A/B：**启动 serve 前设置 `NINFER_PREFILL_KEEP_TAIL_CAPTURE=1`**（显式 env 覆盖 recipe
默认；`set_env_default` 只在 env 不存在时写入）。预期恢复近尾 capture → 可发布 → 下一轮 cache
命中（见 §5）。代码层推荐修复（`request_plan.cpp` 不在本任务写范围，patch 见 §4）。

## 2. 机制与源码位置

### 2.1 `lmcache_publishable_prefix` / publish skipped 语义

- `src/core/lmcache_publish_policy.h`：
  `lmcache_publishable_prefix(valid_tokens, prompt_tokens) = valid_tokens != 0 && valid_tokens < prompt_tokens`。
  字节记录携带 state image + KV tail，**没有最后的 hidden activation**，restore 必须留 suffix
  让请求自己 prefill；覆盖整个 prompt 的记录不能用于恢复（并会覆盖同 key 下更短的可复用 capture）。
- `resource_manager.h::publish_to_cache()`（约 L1012）在 export 之前用
  `effective_valid = summary.frontier` 做该判断，失败打
  `[lmcache] publish skipped: record covers %u of %zu token(s); a byte record needs a suffix`。
  因此：
  - **finish 记录（role `Continuation`，`detach_checkpoint`）**：frontier = prompt + generated
    （现场 `50669 of 48906`、`2343 of 2328`、复现 `64583 of 64568`、`64602 of 64555`、`7176 of 7129`）
    → `valid > prompt` → **必定被跳过**；
  - **prompt-frontier capture**（frontier == prompt）：`valid == prompt` → 同样被跳过；
  - **mid-prompt capture**（InputReplay recovery frontier / SharedPrefix / LongAnchor，
    frontier < prompt）：**可发布**。这就是唯一能进 LMCache 的记录类别。
- 其余早退（同一函数）：`checkpoint_cache_ == nullptr`、`!valid_checkpoint`（silent，probe
  才打印）、`frontier < kMinimumCacheableFrontier(256)`、`tokens.empty()`、`owner` 已发布过
  `>= frontier`（`published_frontiers_`，只在 publish 成功 enqueue/store 后 claim）、
  streamed-QSA `Continuation` 且该 owner 已有成功 capture（保留 capture，不覆盖）。
- streamed QSA：capture 记录带 `local_qsa_stream`（`capture.cpp::publish_capture` 调
  `capture_local_stream`，`checkpoint_export.cpp` 的 fallback 用它生成 `qsa_stream_kv/index`），
  只要存在 capture 就能通过 `program.kv_streamed_qsa() && sc.qsa_stream_blocks == 0` 的守卫并发布。
  finish 记录的 streamed-QSA 导出也有 detach sidecar fallback；但它在 publishable 判断处已被跳过，
  **不是** streamed QSA 导出失败。

### 2.2 `lookup missed` 的来源与 key/salt/length

- 打印点：`src/core/lmcache_bridge.h:544-560` `Bridge::restore_header()`：`fetch_with_retry`
  的 `has()` 返回 false（server 答复 "not cached"）时置 `error_ = "header lookup missed"` 并打印
  `[lmcache] header: lookup missed (header lookup missed)`。
- 每请求两条的原因：`generation_service.cpp::restore_prefix()` 先尝试
  `restore_header_v2_parallel`（失败不打印），再 `restore_header_v2` → 调 `restore_header`
  **第一条**；仍未命中且有 v1 fallback bridge 时再 `bridge_v1_->restore_header` → **第二条**。
  两条都是同一个“服务器没有这个 key 的条目”，不是两个不同 key 都失败。
- key 构造：`Bridge::make_key()`：`model_name`（v2 为 `<model>:lmcache-v2`；v1 为 `<model>`）+
  `cache_salt` + `token_bytes`（prompt tokens 截断到完整 chunk；现场 chunk = 2 pages × 64
  tokens = 128 tokens，即 64555 token prompt 的 lookup key 实际覆盖前 64512 tokens）。
  `cache_salt`（`LmcacheBackend::configure` + `cache_salt_for(loop_key)`）=
  `model:page_bytes:page_tokens:state_image_bytes:k<kv_dtype_tag>p<kv_planes>:l7b1`
  `[:q54s<sidecar_capacity>]`，`loop_key != 0` 再追加 `:loop%016llx`。publish 与 fetch 用同一
  `cache_salt_for(base.loop_key())`、同一 prompt tokens，所以同一进程内 key/salt 一致；
  lookup miss 是因为**从未成功 store**，而不是 key 对不上。
- fetch 候选长度：`fetch()` 先尝试完整 prompt 长度，再用进程内 `registry_.candidates(sequence, 3)`
  尝试之前成功 store/restore 过的 frontier/valid 长度（Q54，仅本进程内存）。registry 只在
  `publish_job` 成功 written 后与 restore 成功后记录；因为 publish 全被跳过，registry 恒为空，
  每请求只有 full-prompt 一次查找（v2 + v1 = 两条 miss）。v1 的 `restore()` whole-payload
  回退也不打印 header miss 行。
- 进程内增长 agent prompt 的命中方式：首请求若发布了一个近尾 capture（frontier = prompt−k），
  registry 记录 (sequence, valid/frontier)；下一轮更长 prompt 时，candidate 长度 = 旧 frontier
  （通常与旧 prompt 同处一个 chunk 桶，`floor(frontier/128) == floor(old_prompt/128)`）→ 取
  `prompt.first(frontier)` 构造 key，与存储时 full prompt 截断到相同完整 chunk 数的 key 相同 →
  命中并 restore `valid_tokens` 个 token，只 prefill 剩余 suffix。**这正是必须保留近尾 capture
  的原因**；早段 SharedPrefix 记录在增长 prompt 上因 chunk 数不同而无法命中（同长度 prompt 才可能）。

### 2.3 capture group 在哪里被删空

- `frontend/chat_template.cpp:429-441`：有 generation_begin 时设置
  `rewrite_checkpoint.recovery_offset = generation_begin`（user 消息内容末尾、assistant 模板前缀
  之前，实测约 prompt−7 tokens）。
- `request_plan.cpp:190-237`（`plan_request`）：`add(rewrite ? recovery_frontier : prompt_tokens,
  InputReplay)`；没有 rewrite 时才有 `prompt_tokens` 组，有 rewrite 时**不会**再添加
  prompt-frontier 组；再添加 context_cache opportunities（需 frontend markers/engine automatic
  shared prefixes；单 user 消息的 harness prompt 通常没有早段 marker）。
- `request_plan.cpp:270-299`：`keep_tail_capture = NINFER_PREFILL_KEEP_TAIL_CAPTURE` 显式 env，
  否则 `loop_adapter().loaded() && !bypass && active_passes >= 2`。当
  `merging && !keep_tail_capture` 时 `erase_if(group.frontier < prompt_tokens &&
  prompt_tokens - frontier < 32)` 删除所有近尾组 → 单 user 消息的 **唯一** InputReplay 组被删，
  `capture_groups` 为空。代码注释本身已记录这一后果（“the prompt is never checkpointed and an
  identical prompt re-runs the whole cold prefill (TTFT 5.9 s -> 5.7 s, 0 cached)”）。
- `merging` = `execution::policy_controller().prefill_merge.enabled`。现场日志
  `[ctl] prefill merge throughput gate: on`、`[ctl] engine prefill merge: on (controller)`。

## 3. 现场证据（当前 build 的复现日志）

复现：另一并行任务用 live argv（`R:\infer-a3b-release-20261224-final7\ninfer-serve.exe`、
abliterated q4native、262144/C8、rk4v4、dflash2 d12、auto、`--vision` 等，见
`.temp/perf/console_argv_backup.json`）跑 `.temp/perf/perf_ab.py`，输出
`.temp/perf/runs/df2_default/serve.log`、`result.json`（只读引用，本任务未改）：

- `L94 [recipe] NINFER_PREFILL_KEEP_TAIL_CAPTURE=0`（recipe 默认；`set_env_default` 可被显式 env
  覆盖）。
- `L228 [ctl] prefill merge throughput gate: on`、`L254 [ctl] engine prefill merge: on (controller)`。
- `L203 [graph] capture schedule: loop_loaded=1 bypass=1 active=0 loop_T=1 capacity_T=2`：LOOP
  adapter 已自动发现但 stock T=1 bypass；`keep_tail_capture` 的 loop 分支不成立。
- 每请求恰好 **1 次** `[lmcache] publish skipped: record covers <prompt+generated> of <prompt>`
  （L1049 `7176 of 7129`、L1091 `64602 of 64555`、L1124 `64583 of 64568`、L1186 `64602 of 64555`），
  **没有任何 capture 记录的 publish 尝试**（若有 prompt-frontier capture，应出现 `covers N of N`
  的第二次 skip；若有近尾 capture，应出现 store 日志/`publish covers`）。
- 每请求 **2 条** `[lmcache] header: lookup missed`（L255-256、L1043-1044、L1053-1054、L1095-1096
  等）= v2 single header + v1 fallback header。
- `[ckpt] program finish | req 4 | 64555 page(s) | 154 ms`（finish 产生 Continuation 记录）随后
  `publish skipped`；`[state-slot-major] active low-slot cleanup ... dropped ... 1 unreferenced
  DeviceOnly checkpoint(s)`（L1149 等）丢的就是这条 finish 记录（去引用、DeviceOnly、无复用价值）。
- `result.json`：p50k_greedy wall 26.48s、p50k_plus_greedy wall 23.9s、p50k_temp1 wall 28.34s；
  `req#5 done ... prompt 64,568 ... cache 0 (0.0%) | TTFT 23.5s ... prefill 2.81k tok/s`、req#6
  `prompt 64,555 ... cache 0 (0.0%) | TTFT 27.0s`。与用户 field 日志的
  `covers 50669 of 48906`（prompt 48906 + generated 1763）、`covers 2343 of 2328` 完全同型。

## 4. 是否 v1.2.1→HEAD 回归 / 可修复性

| 路径 | v1.2.1（2026-12-29 17dfb31fc） | HEAD e13f1312c | 结论 |
|---|---|---|---|
| merge near-tail fold / keep_tail env | `request_plan.cpp` 同逻辑；`0ae54ed96`(11-23) + `01eab1eb8`(12-20) 均已在 v1.2.1 | 仅 29b0623de 增加 `replan_request_for_loop`/request_boundary 参数，fold 未变 | 不是回归 |
| `NINFER_PREFILL_KEEP_TAIL_CAPTURE` env 读取 | 同（env 显式优先，否则 loop active T>=2） | 同 | 不是回归 |
| C8 recipe `keep_tail_capture` | v1.2.1 `controller_recipe.h:429` `concurrency <= 4`（C8 false），与 HEAD 同 | 同 | 不是回归 |
| `lmcache_publishable_prefix` / skip 语义 | `a7745da06`(12-25) 引入；v1.2.1 用 `state->valid_tokens ?: summary.frontier` 在 export 之后判断 | `53b86d8f1` 把同一判断提前到 export 前，用 `summary.frontier`；`export_state()->valid_tokens == record.frontier == summary.frontier`，语义等价 | 不是回归（提前只为省掉无谓 export；finish/capture 仍同判 skip） |
| capture/streamed QSA 导出 | capture 记录带 `local_qsa_stream`（已有） | `07b3f2df4` 等修复 QSA restore/import；streamed-QSA 守卫存在但在 capture 缺失时无关 | 不是 0% 原因 |
| `lookup missed` / key / salt | 同（v2 为 v1.2.1 已有：`584b24b70` 12-25 已在 v1.2.1） | 同 | 不是回归 |
| state-slot-major 动态 shrink / active low-slot cleanup | v1.2.1 无 `active low-slot cleanup`（`53b86d8f1` 之后新增） | 每请求丢 1 个 unreferenced DeviceOnly checkpoint；idle shrink 8→1 | **v1.2.1 后新增**，但丢的是 finish Continuation（frontier>prompt，含 generated，对增长 prompt 不可复用），不是 0% 主因；早段 capture 若存在也会被 `resources_.release_all`/shrink cleanup 释放，需保留近尾 capture 才重要 |
| loop 自动发现默认 | v1.2.1 LOOP opt-in（`NINFER_LOOP_AUTOLOAD=1` 或显式 `NINFER_LOOP_ADAPTER`）；`controller_recipe_loop_runtime_requested()` 只看 `NINFER_LOOP_ADAPTER` env | `edcf8c559`(12-31) 之后 LOOP 默认自动发现、默认 T=1 bypass；该函数仍只看 env | **最可能的回归触发点**：若 v1.2 console 启动时导出 `NINFER_LOOP_ADAPTER`（触发 `controller_recipe_with_loop_capture` → C8 KEEP_TAIL_CAPTURE=1），而新 console 依赖自动发现不再导出该 env，则 C8 keep_tail 默认从 1 变 0 → fold 删空 capture。console 不在本仓库，需核对 console 启动 env |

结论：
- **capture/publish 代码路径自 v1.2.1 以来没有行为回归**（fold、env、C8 recipe 规则、publish
  policy 均在 v1.2.1 已存在）；v1.2.1 用 C8 auto/performance 同参数时同样会把唯一近尾 capture
  折叠掉。v1.2 若同参数能命中，合理原因是当时 keep_tail_capture=1（C≤4/stable、或 console 导出
  `NINFER_LOOP_ADAPTER` 让 `controller_recipe_with_loop_capture` 设为 1），或短 prompt/多消息
  场景存在其它 capture group。
- **可修复**：只要保留近尾 capture（mid-prompt capture），`publish_to_cache` 就能发布，
  下一轮（增长或重复的）prompt 通过 Q54 registry 命中，cache 接近满 prompt、TTFT 从 ~25s 降到
  ~1–3s 级。代价是每次请求在近尾 capture frontier 处需要一个 single-lane prefill chunk
  （merge 在该 chunk 不能形成），prefill 吞吐略降；对当前 TTFT 24–27s 的痛点收益远大于代价。

### 4.1 推荐代码修复（`request_plan.cpp` 超出本任务写范围，需 lead 应用/授权）

在 `request_plan.cpp` 的 fold 处，仅当还存在非近尾 capture group 时才折叠，避免把唯一的
near-tail group 删空（保持有 prompt-frontier/早段 opportunity 时的 merge 吞吐行为）：

```cpp
if (merging && !keep_tail_capture) {
    const bool has_other_capture = std::any_of(
        base->capture_groups.begin(), base->capture_groups.end(), [&](const auto& group) {
            return group.frontier == base->summary.prompt_tokens ||
                   base->summary.prompt_tokens - group.frontier >= kMergeTailFoldTokens;
        });
    const auto before = base->capture_groups.size();
    if (has_other_capture) {
        std::erase_if(base->capture_groups, [&](const auto& group) {
            return group.frontier < base->summary.prompt_tokens &&
                   base->summary.prompt_tokens - group.frontier < kMergeTailFoldTokens;
        });
    }
    ...
}
```

替代方案（影响面更大）：在 `controller_recipe.h`/`model_instance.cpp` 中当 LMCache 启用
（`NINFER_TIER_PLE=1` 或 checkpoint cache 非空）时默认 `keep_tail_capture=true`；或让
`controller_recipe_loop_runtime_requested()` 也把“自动发现 LOAD adapter（即使 T=1 bypass）”视为
需要保留 capture（但会改变所有 C8 auto 的 merge 吞吐，不如 fold 守卫精确）。

## 5. lead 的验证 / A/B 命令（GPU）

### 5.1 主 A/B：`NINFER_PREFILL_KEEP_TAIL_CAPTURE=1`

保持 live console 的 serve 参数与 artifact 不变（`R:\infer-a3b-release-20261224-final7\ninfer-serve.exe`、
abliterated q4native、262144/C8、rk4v4、dflash2 d12、auto、`--vision`、lmcache=true、
`NINFER_TIER_PLE=1`）：

```powershell
# 实验臂：显式 env 覆盖 recipe 默认（set_env_default 不覆盖已有 env）
$env:NINFER_PREFILL_KEEP_TAIL_CAPTURE = '1'
# 可选诊断（日志更多，不改变语义）：
$env:NINFER_PUBLISH_PROBE = '1'            # [publish] timing / [lmcache] fetch candidates / [capture-groups]
$env:NINFER_CAPTURE_SKIP_PROBE = '1'
# 用相同参数重启 serve/console，然后依次发：
#   1) p50k_greedy（与 perf_ab 同一 ~64.5k token chat prompt）
#   2) p50k_plus_greedy（同前缀 + 追加一段）
#   3) p50k_temp1（同 prompt 重复）
```

预期日志/指标：
- `[recipe] NINFER_PREFILL_KEEP_TAIL_CAPTURE=1 (operator env wins)`（若 recipe 行仍打印 0 而带
  `(operator env wins)` 说明实际 env 为 1；`set_env_default` 仅在 env 缺失时写值）。
- 首请求 prefill 期间 capture 在 recovery frontier 完成：`publish_to_cache` 不再 skip 该 capture，
  出现 `[lmcache] publish covers ...`/store 成功日志（`NINFER_PUBLISH_PROBE=1` 可见
  `[publish] sink: ... page(s)`、`[lmcache] fetch candidates: ...`）；不应再出现
  `publish skipped` 对应该 capture（finish 记录仍可能被 skip，属正常）。
- 第二/第三请求：`[lmcache] header: state ... B in ... s`（命中，替代 `header lookup missed`），
  `req done ... cache <N> (<97-100>%) | TTFT ~1-3s`。
- 对照臂：不设或 `=0`（即当前 live）→ cache 0、TTFT ~24–27s、`publish skipped` 仅 finish 记录。

若 `=1` 后仍 0%：看 `NINFER_CAPTURE_SKIP_PROBE=1` 的 `[capture-groups] ... groups=` 是否仍有近尾组
（`f=<prompt-几>`）、`[capture-skip] ...` 原因、`NINFER_PUBLISH_PROBE=1` 的
`[lmcache] fetch candidates:` 与 `[publish] job refused:` 行；以及 `[lmcache] publish skipped:
streamed-QSA checkpoint frontier ... has no row-bound stream state`（若有，则 streamed sidecar
需另查）。`NINFER_LMCACHE_ENDPOINT`/`NINFER_LMCACHE_CHUNK_TOKENS`（默认 128，必须与 server
`--chunk-size 128` 一致）保持与 live 相同。

### 5.2 辅助 A/B（可选，用于确认其它因子）

- `--controller-mode stable`（C8 stable 的 report 里 `keep_tail_capture=true`，且 Stable 不做
  active shrink；但 prefill_chunk=2048、配方不同，不是等价性能臂）：若 cache 命中恢复，进一步
  印证 keep-tail 假设，但不要拿它当生产配置。
- `NINFER_PREFILL_MERGE_THROUGHPUT=0`：关闭 merge throughput 测量门（可能使 merge 不启用，
  fold 不触发；同时失去 merged prefill 吞吐）——仅诊断用，不如 `KEEP_TAIL_CAPTURE=1` 精确。
- `NINFER_STATE_*`（如 `NINFER_STATE_PROFILE_QSA=0`）只影响 QSA live resize 档案，**不能**关闭
  state-slot-major 动态 shrink；系统没有单独开关关闭 active low-slot cleanup / idle shrink
  （Stable 模式除外）。这些 cleanup 丢的是 finish DeviceOnly 记录，与 0% 主因无关。
- `NINFER_LMCACHE_STREAM=0` / `NINFER_LMCACHE_V2_HEADER_PARTS` 只影响 restore 传输；当前 miss 在
  store 从未发生，无需先动它们。

## 6. 本轮代码改动（写范围内，安全、非行为性）

1. `src/runtime/engine/context_cache/resource_manager.h`：`publish_to_cache()` 的
   `publish skipped` 分支增加一次性（进程内最多 3 次）诊断日志：指明被跳过的记录角色
   （finish/continuation 或 prompt-frontier/other）与 frontier >= prompt 的事实，并提示
   “若没有 frontier < prompt 的记录到达缓存则什么都没存；可发布的是 mid-prompt capture；
   prefill merge 下 `NINFER_PREFILL_KEEP_TAIL_CAPTURE=0`（C8 auto/performance recipe 默认）会
   折叠近尾 capture；显式 env `NINFER_PREFILL_KEEP_TAIL_CAPTURE=1` 可保留”。仅日志，不改变
   publish 行为/返回；新增 `<atomic>` include。
2. `tests/runtime/test_cache_prefix_publish.cpp`（新 host 测试，注册为
   `ninfer_cache_prefix_publish_test`）：钉住 `lmcache_publishable_prefix` 语义——near-tail
   capture(64548/64555) 可发布；prompt-frontier(64555/64555)、finish Continuation(64602/64555、
   64583/64568、7176/7129、50669/48906、2343/2328) 不可发布；0/空 prompt/valid>=prompt 边界。
3. 文档：本文件；`tests/cmake/RuntimeTests.cmake` 末尾追加注册。

验证结果（host）：
- `g++ -std=c++20 -Wall -Wextra -Wpedantic -Werror -I src -I include tests/runtime/test_cache_prefix_publish.cpp -o test_cache_prefix_publish.exe` → `cache_prefix_publish: ALL PASS`。
- `resource_manager.h` 改动经 `g++ -std=c++20 -Wall -Wextra -fsyntax-only -I src -I include -I third_party -isystem <CUDA 13.5 include> tests/runtime/test_resource_manager.cpp` 与 `src/runtime/engine/engine.cpp` exit 0；MSVC `/std:c++20 /utf-8 /W4 /EHsc /Zs` 对 `test_cache_prefix_publish.cpp`、`test_resource_manager.cpp`、`engine.cpp` 无 error。
- 未跑 GPU / serve / 完整 ninja；A/B 与 patch 由 lead 执行。

## 7. 残余风险与未做

- `request_plan.cpp` fold 守卫/recipe 默认改动不在本任务写范围，需 lead 应用 §4.1 patch 或授权；
  仅靠 env 时运维必须把 `NINFER_PREFILL_KEEP_TAIL_CAPTURE=1` 加进 console 启动环境（持久化）。
- 近尾 capture 使 capture frontier 处 chunk 走 single-lane prefill（merged prefill 在该 chunk
  不能形成），prefill 吞吐会略降；收益是 LMCache/local prefix 命中和 TTFT 大幅下降，需在 GPU A/B
  上量化权衡。
- 跨进程扩展 prompt（重启后 prompt 变长）无法通过进程内 registry 找回旧 chunk 数不同的条目；
  同进程 agent 循环命中依赖 registry（Q54）。这是现有设计，未改。
- 进程内增长时若无近尾 capture，早段 SharedPrefix capture 因 key 是 full prompt 截断 chunk 数，
  对 chunk 数变化的增长 prompt 也难命中（详见 §2.2）；本任务未改 key 方案。
- finish 记录的 DeviceOnly 清理（active low-slot cleanup/idle shrink）会持续丢 finish 记录；
  在 keep_tail 生效后，capture 记录会在 publish 后由 owner/资源管理器按既有生命周期管理，
  本任务未改清理策略（避免影响 state/EC 配额）。
