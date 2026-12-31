# task-60 — LMCache v2 restore 命中后 reclaim 报 `KV logical page is outside the address space`

来源：task-60（最终专项轮）。基线 HEAD `1630c2efb`；不跑 GPU、不提交、不改默认路径行为。
写范围：`program/storage/**`、`program/transactions/**`、`program/planning/source.cpp`、`tests/runtime/**`、`docs/maintainer/**`。

## 1. 现象（已复现的 GPU 门禁日志）

`HC wide 131072/C4`（MTP k7 + LMCache，C4，prompt 1262 tokens）wide 臂命中外部 LMCache：

```
[lmcache] fetch 0 KV byte(s) + 131519536 state byte(s) in 0.872 s (header)
[lmcache] v2 restore: 1 pass shard(s), image 64405504 B, sidecar 7506960 B, tail 5120 B
[lmcache] header: 9 chunk(s) + 5120 tail B -> 20 page(s), streamed
[ckpt] adopt: written epoch=2 read-back epoch=2
[kvt] import refs: addr_refs=1 src_pins=0 truncate=1 state_refs=0 state_pins=0 tail_page=19/20
NInfer worker failed: KV logical page is outside the address space | phase=reclaim progress_owner=0 paused=0 context=0 materializing=0
  request=3 lane=0 state=2 recovery=0
```

随后 4 个请求全部 HTTP 500。unfused 臂 lookup miss（不触发 restore）不失败；wide / wide_fuse_red 两臂因命中同一条外部记录而一致失败。
证据：`.temp/round6-gpu/hc_serve_32k_128k/serve/q4native_ctx131072_c4_wide.log:225-230` 与 `..._wide_fuse_red.log:222-227`。

## 2. 根因

不是 KV 内容错误，也不是 LMCache 协议/兼容层问题；而是 **导入记录绑定后、首个 prefill step 之前，reclaim/记账页扫描越过了 backend 地址尚未映射的页面**。

时间线（全部为 commit `1630c2efb` 既有逻辑，非 task-20/35 改动引入；task-40/44 的"imported 记录 backend 覆盖 = frontier-1"口径使该路径第一次被走到）：

1. LMCache 导入一条 **只有 main KV** 的记录：`frontier = 1256`，stored `backend_frontier = 0`，main 地址 20 页（`[kvt] import refs ... tail_page=19/20`）。`adopt_checkpoint_source()` 为它新建一个 `KVHistory`（`history->backend` 为空），checkpoint 记录进入 `ProgramImpl::checkpoints` 表。
2. 首个重用它的请求 `start_binding()` 走 `borrow_text` 路径：
   - 给该 history 新建 backend 地址并挂到共享 history 上：
     `binding.cpp` `if (tx.binding_history->backend && !...)` 等价逻辑——`tx.binding_history->backend = tx.reserved_kv->backend`（绑定开始即挂载）。
   - backend 地址在 `prepare_activation()`/`commit_activation()` 里**只是保留** `growth_pages_` 并绑定 execution row；`commit_activation()` **不增加 `address.page_count`**。页面是在首个 prefill step 调 `ensure_mapped_to_tokens()` 时才 materialize 并扩 `page_count` 的。
   - 因此在「绑定完成」到「首个 prefill step」之间：`history->backend` 有效且已挂载，但 `mapped_pages(backend) == 0`。
3. task-40/44 之后，reclaim 与 checkpoint 记账对 imported 记录使用隐含覆盖：
   `reclaim_record_backend_frontier()` / `checkpoint_backend_coverage()` = `max(stored, frontier - 1)`（MTP）= `1255` → `kv_pages_for_frontier(1255) = 20` 页。
   而 `collect_pages()`（`reclaim.cpp`）等页扫描直接用这个边界做 `logical_page(address, position)`，**没有按 `mapped_pages(address)` 截断** → 对尚未 materialize 的 backend 地址（`page_count == 0`）从 `position = 0` 就调用 `logical_page()`，抛
   `std::out_of_range("KV logical page is outside the address space")`（`kv_address_space.h:1252`）。
4. 失败发生点与日志字段完全吻合：`worker_phase_` 仍是上一轮 pass 结束时设置的 `"reclaim"`（本轮 pass 尚未走到 `"binding"`/`"prefill step"` 赋值）；`context=0`、`materializing=0`；`slots_[0]` 是已绑定完成的 request 3，`model_state = Prefill`（`complete_binding`/`progress_context_transaction` 完成后设置）。抛出路径在 `reserve_resident_units()` → `prepare_semantic_capture()` → `resources_.capture_admission()/reclaim()` → `reclaim.cpp::collect_pages()` 对全部 history（含刚挂上未映射 backend 的 imported history）建 owner 表时触发；`reclaim()` 的 `revalidate` holder 扫描（`reclaim.cpp:1130`）与 `checkpoint_footprint()/checkpoint_summary()` 的 backend 扫描有同样越界风险。

**为什么只有 LMCache 命中触发**：冷请求的 `KVHistory` 也是绑定后才创建，但它没有 checkpoint 记录，不在 `ProgramImpl::checkpoints` 表里，reclaim 的 `PhysicalFacts` 只遍历 checkpoint 表 → 不会扫描它的未映射 backend。导入记录在绑定前就已存在于 checkpoint 表，绑定给它挂上 backend 后才进入扫描范围。

**为什么 unfused 不触发**：unfused 臂 lookup miss，无导入记录，不进入该状态。

## 3. 最小修复

原则：**页扫描/记账的索引边界同时受 `mapped_pages(address)` 约束**。未映射的页没有物理副本，不能归属、计数或 revalidate；默认路径中地址的映射早已覆盖 frontier，截断为恒等操作，行为不变。

| 文件 | 位置 | 修改 |
|---|---|---|
| `src/models/common/text_arch/program/storage/checkpoint_mapping_bounds.h`（新，纯头） | `bounded_page_count()` / `bounded_page_span()` | 页数 min 与区间 [begin,end) 截断到 mapped 页的纯函数，供 reclaim/记账/inspect 复用并由 host 测试钉住。 |
| `src/models/common/text_arch/program/transactions/reclaim.cpp` | `collect_pages()`（306-325） | 先取 `mapped = pool.addresses->mapped_pages(address)`；每个 frontier 边界区间用 `bounded_page_span(begin, end, mapped)` 截断，空区间跳过（不再对未映射页调用 `logical_page`，也不会走到 `holders.back()` 空向量）。 |
| `src/models/common/text_arch/program/transactions/reclaim.cpp` | `revalidate` holders（1124-1140） | holder.pages 改为 `bounded_page_count(claimed, addresses->mapped_pages(address))`，revalidation 的 `logical_page(holder.address, page.position)` 不再越界。 |
| `src/models/common/text_arch/program/storage/checkpoints.cpp` | `checkpoint_footprint()`（593-604）、`checkpoint_summary()`（668-677） | main/backend 扫描循环上限 = `bounded_page_count(kv_pages_for_frontier(frontier), addresses.mapped_pages(address))`；未映射的 backend 页不参与 device/host/spilled 计数。 |
| `src/models/common/text_arch/program/planning/source.cpp` | `inspect_source()`（146-160，292-296） | 先检查记录声明的 text/backend 覆盖是否都已映射；未映射则把候选当作 miss 返回 `nullopt`（而不是在 `movable()`/`scan()` 抛 out_of_range）。`scan()` 的页数同样过 `bounded_page_count` 作为兜底。 |

不改动：不改变默认预算、T1/T2、binding/reclaim 策略、`complete_binding` 的延迟 materialize 设计、LMCache 协议与缓存布局、`state_store`/`state_replica_counts`/`task-35` 记账；不把 backend 地址提前 materialize（那会改变激活时延与容量峰值）。

## 4. 测试

新纯 host 测试（不依赖 Device / CUDA / 构建系统），覆盖：
- imported 场景算术：frontier 1256 → text 20 页、backend 隐含 1255 → 20 页；backend `mapped=0` → 0 页、materialize 后 `mapped=20` → 20 页、部分映射 7 → 7、映射大于声明保持声明。
- 任何 `index < bounded_page_count(claimed, mapped)` 的遍历索引都在 mapped 内；`walk(20, 0) == 0`。
- `bounded_page_span`：mapped=0 空、等长、部分、begin==mapped、begin>mapped、零长区间、相邻区间在 mapped=0/20 下分别访问 0/20 页。
- `[0,20)`/`[20,20)` 的边界组合：未映射地址任何区间都不扫描；映射后每页只扫描一次。

编译运行（已验证通过）：

```
cd H:\dshworkfiles\ninfer-repo
g++ -std=c++20 -O0 -Wall -Wextra -Werror -I src tests/runtime/test_checkpoint_mapping_bounds.cpp -o $env:TEMP\cmb.exe
& $env:TEMP\cmb.exe     # checkpoint_mapping_bounds: ALL PASS
```

测试注册片段（**未改**共享 `tests/cmake/RuntimeTests.cmake`，请 lead 注册）：

```cmake
# task-60: imported (LMCache) record binds a backend address that is only materialized at the
# first prefill step; reclaim/accounting scans must be bounded by mapped pages. Header only.
ninfer_add_test(ninfer_checkpoint_mapping_bounds_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_checkpoint_mapping_bounds.cpp")
```

## 5. lead GPU 复测命令与期望

环境：LMCache endpoint `tcp://127.0.0.1:6555`（已存储过该 prompt 前缀），HC wide 131072/C4（`MTP k7`、`--max-concurrency 4`、same prompt 1262 tokens），先跑 unfused 臂存储（`[lmcache] store(async) ... | ok=1`），再跑 `wide` 与 `wide_fuse_red` 臂各 4 个主请求。

期望：
- `[lmcache] v2 restore ...` → `[lmcache] header: 9 chunk(s) + 5120 tail B -> 20 page(s), streamed` → `[kvt] import refs: ... tail_page=19/20` 之后**不再**出现 `NInfer worker failed: KV logical page is outside the address space`。
- wide / wide_fuse_red 两臂 4/4 HTTP 200，needle 命中 4/4，输出与 unfused 臂一致；无 `[kvt] import discarded` / `[lmcache] restore failed`。
- 若启用 `documented` 诊断可另跑 `NINFER_STATE_REPLICA_PROBE=1` 观察 state 计数（与本修复无关）。

## 6. 残余风险

- 修复是"边界截断"：在 backend 地址尚未 materialize 的窗口里，reclaim 报价/记账看不到该 imported 记录的 backend 覆盖页（它们也确实还不存在，无法释放）——窗口结束后（首个 prefill step `commit_frontier`）恢复按 `frontier-1` 完整计入。若未来在绑定完成前就需要按 backend 覆盖做容量决策，需要另行把 backend 地址的 materialize 前置（会影响容量峰值，本任务按最小修复不做）。
- `inspect_source` 的未映射守卫把"记录声明了但地址未映射"当作 miss；这比抛异常安全，但若将来出现非导入路径的未映射记录会导致该候选不被复用（不会 500）。
- 本次未运行项目完整编译/GPU（按分工）；纯 host 测试已用独立 g++（`-std=c++20 -O0 -Wall -Wextra -Werror`）编译运行通过。修改与并行队友的文件不重叠（`reclaim.cpp`/`checkpoints.cpp`/`source.cpp` 仅追加本任务块；其余是新增头/测试/文档）。
- 注：本任务执行期间工作树曾迁移（`H:\TeleAgentWorks\ninfer-4090-port\infer` → `...\ninfer`），最终修改已落在迁移后的 `H:\dshworkfiles\ninfer-repo`（HEAD `1630c2efb`）工作树中。

## 7. lead 续修：LMCache 恢复记录复用时的 backend checkpoint requirement

task-60 的页边界修复上线后，HC 131072/C4 门禁复测已经不再出现
`KV logical page is outside the address space`，但 wide / wide_fuse_red 臂的 LMCache
命中请求在绑定阶段改为失败：

```
active KV prefix-view endpoints are invalid (frontier=1255 source checkpoint_frontier=0
source committed_frontier=1264 source_page_count=20 ...)
| phase=context transaction progress_owner=0 paused=0 context=1 materializing=1
```

用 `NINFER_BIND_PROBE=1` + `NINFER_KV_ACT_PROBE=1` 复现出的时序：

1. LMCache v2 restore 生成 imported 记录（main text 20 页，committed=1264；backend 尚不存在）。
2. lane 0 绑定该记录：main `prefix-fork` 到新地址，同时按 task-20 逻辑把新建的空 backend
   地址挂到共享的 KVHistory 上（`binding.cpp:618-620`）。import 时 backend_frontier=0。
3. lane 0 prefill 期间发布 frontier=1256 的前缀 checkpoint；`refresh_history_requirements`
   在该时刻计算 backend 需求时把 `frontier-1=1255` 钳制到当时已提交的 backend frontier
   （当时仍为 0），因此 active backend 地址的 `checkpoint_frontier` 停在 0；随后 backend
   地址已提交到 1264，但没有任何路径刷新它的 checkpoint requirement。
4. lane 2 绑定同一 checkpoint：MTP 规则令复用 backend 前缀为 `reuse_frontier-1=1255`
   （`source_has_backend` 为真），`prepare_active_prefix_view` 发现 active backend 源地址的
   `checkpoint_frontier=0 < 1255` 而拒绝。

修复（`src/models/common/text_arch/program/transactions/binding.cpp:945`）：
`ProgramImpl::prepare_binding` 入口在源 checkpoint 存在时调用
`refresh_history_requirements(checkpoint(*tx.source).kv)`。该函数本来就是
checkpoint 覆盖率的维护者：它把 MTP 隐含 backend 需求
`checkpoint_backend_requirement = frontier-1` 按**当前**已提交 frontier 钳制后写回
`checkpoint_frontier`，并同步 main / loop pass 的保护范围；此时 backend 已提交 1264，
因此 requirement 被设为 1255，`prepare_active_prefix_view` 通过。它只更新保护覆盖率
（`protected_columns` / `checkpoint_frontier`），不新增 page 引用或 source pin，因此
不影响同轮其他请求的 prefix-fork / active-prefix-view 语义；被消费的记录在
`complete_binding` 中仍按原逻辑 retire 并重算 requirement。

诊断改进（保留）：`kv_address_space.h` 的 `prepare_active_prefix_view` 拒绝信息现在打印
frontier、源地址 checkpoint/committed/page_count/句柄与目标地址状态字段；
`NINFER_KV_ACT_PROBE=1` 会打印 activate / prefix-fork / active-prefix-view 事件（默认关闭）。
另在 `draft.cpp` 增加 Tree-16 的 extent 门禁（`proposal_extents + 1 == width` 才走树），
避免 warmup（max_tokens=4）等小预算轮一次接受超出 `generated_tokens_remaining` 的 token。

复测：见 `docs/maintainer/three-tier-memory-design-2026-12-31.md` §15。
