# Strata 提交逐条审计 — chunk-2（seq 110–218）

- 任务：`task-12`，只读审计 Strata v0.2.40（`715c2c3b1`）→ v0.2.47（`03bfd7fa6`）区间第 2 段。
- ninfer 基线：`H:\TeleAgentWorks\ninfer-4090-port\ninfer`，HEAD `b5ff43ab7`（审计期间工作树有 task-6..10 的未提交源码改动；本任务未改/未构建/未跑 GPU/未提交）。
- 输入：`.temp/strata-audit/chunk-2.tsv`，109 个提交（seq 110–218）。已核实分段顺序等于
  `git -C H:\TeleAgentWorks\.temp\strata-official rev-list --reverse 715c2c3b1..03bfd7fa6`
  的第 110–218 项（全区间共 866 个提交）。
- 方法：对每个提交执行 `git show --stat --format=fuller <hash>`；对可能触及 Qwen4/CUDA/Windows/WDDM/MoE/GDN/
  QSA/spec/MTP/DFlash/expert/KV/quant/prefill/engine core 的提交再看定向 diff，并对照 ninfer 现有实现与
  task-6..10 范围。仅凭路径即可判定为其它引擎/平台/前端/控制层的提交，依据其实际变更路径判为 NOT APPLICABLE。
- 计数：**PORT 0；CANDIDATE 0；ALREADY COVERED 3；NOT APPLICABLE 106；合计 109 行**。

## 结论摘要

**本 chunk 没有新的高/中价值候选（无需新增 task-6..10 之外的移植任务）。**

- chunk 的主体是 glimmer / nemochonk(ncx、ncsy、Metal) / dsv41 / SYCL / HIP / Metal / vision / terminal serve /
  TUI / app / web / 控制层与打包发行提交；ninfer 是 Qwen4 文本推理引擎（CUDA，RTX 4090/sm_89，Windows/WDDM），
  这些路径在 ninfer 中不存在对应实现。
- 唯一明确“已移植”的是 `28e603d6e`（ncx Windows `wait_backoff` 去掉 10–15 ms timer sleep），ninfer 的
  `3c2fbba66` 已移植到流/图等待路径（`program/decode.cpp`、`program/graphs.cpp`）。
- `aa498cb89`（Verify 的 block-input DFlash2 tap 用 `loop_tap_pass` 门控）在 ninfer 已有等价实现：
  `execution/text.cpp:4710-4726` 的唯一 DFlash 特征采集点已按 `active_passes` 做同样的 pass 可见性门控
  （与 `ops/loop/loop_adapter.hpp:291-296` 的 `loop_tap_pass` 同规则）；ninfer 没有 Strata 的
  `tap_block_`/`tap_dev_` 独立 block-input tap 写入点。
- `e08288313`（STOP 丢弃 solo window 后回滚 QSA indexer tail/PLE history）在 ninfer 的取消语义下已等价安全：
  ninfer 在 unit 边界取消，并把 cancelled 行以 `accepted_tokens=0`/`CancelledReleased` 交给事务 commit
  （`runtime/engine/engine_core.h:1626-1645,1880-1890,1999`；`transactions/commit.cpp:430-457`），
  投机行的 GDN replay fold 使用 `committed = discarded ? 0 : accepted` 并把 `commit_columns` 设为 0
  （`program/prefill.cpp:989,1003`）后清 lane；不存在“window 已写 QSA/PLE 历史再整窗丢弃”的路径。
- 以下是容易被主题关键词误判、但经核对**不构成**新候选的项：
  - `1080bd06f`（DraftPolicy lookup retry）只作用于 lookup 窗口：`DraftPolicy::unsettled()` 明确排除
    `mtp_n_[t] > 0` 的 MTP 窗口，`reprice()` 只在 `lookup && ...` 时触发；ninfer 没有任何 n-gram/lookup
    投机路径（`lookup_max_t|lookup-max-t|lookup_draft` 在 `src/` 0 命中），`draft_window.h` /
    `mtp_cost_window.h` 也没有 lookup 字段。故与 task-8「MTP V2」无关。
  - `744d3fc07` / `6d9936db4`（`--batch-mtp` 与 `--lookup-max-t>8` 启动/窗口约束）只在 Strata 的
    lookup/piped-groups/solo-window 组合下触发；ninfer 无 `--lookup-max-t`，batch 帧按 `chosen_window` 选定，
    且同一 pending batch 禁止混合自适应窗口（`prefill.cpp:1056`），每 lane extent 已截到 `chosen_window`。
    S4.5 批处理 MTP 的适用性仍归 task-10；若未来引入“单请求窗口可宽于 batch verifier”才需重看 `6d9936db4`。
  - `26b2d9dbe` / `09208c984`（`native_expert_i8` 的 opt-in Q3_K/Q2_K prompt experts）依赖 Strata 的
    q4_lite `native_expert_i8` 与 GGML type 10/11；ninfer 的 GGML 类型表（`src/core/ggml_types.h`）
    不支持 Q2_K/Q3_K（`Q2_K|Q3_K` 在 `src/` 0 命中，只有 Q2_0/Q4_K/Q5_K/Q6_K/IQ 系列/Q8_0），
    不存在可接入的权重格式。
  - `da489eee1`（Prefill 把 `ple_raw_dev` 计入 `bytes_needed_impl`，并在 relayout/idle 同步 `ple_copy`）
    改的是 Strata `Prefill::Impl` 的 `ple_compact_on()`/`ple_copy` 流；ninfer `src/` 中
    `ple_raw_dev|ple_copy|bytes_needed_impl|ple_compact_on` 均 0 命中，其 PLE 是独立的
    `PleGpuPreparation` 固定 ticket 槽 + 流序 upload/record_consumed（`ple/gpu.h`），无对应重排/归还路径。
  - `d79700b21`（partial layout 归还所有借出的 expert 槽）依赖 Strata 的 `PpPoolTracker`/`m.borrowed`；
    ninfer `pp_tracker|mark_all_dirty|PpPoolTracker` 0 命中，其 `NINFER_EXPERT_SEAT_BORROW` 是静态 seat
    共享，不是 Strata 的 prefill 借还跟踪器。
  - `efa72cd37` / `96c093d49` / `2d573a6bd`（ConversationSpill 的看门狗心跳、等长快照保留、持久 SSD tier）
    改的是 Strata `ConversationSpill`（`ConversationSpill|conversation_spill|drop_superseded|session_file_write`
    在 ninfer `src/` 0 命中）。ninfer 的第三层是 `KVSpillFile` 惰性临时文件（`core/kv_spill_file.*`，
    进程内、退出删除），没有跨重启的持久会话 SSD tier 或 `savefile` 看门狗阶段。
  - `4b955cb4d`（DFlash2 多 GPU 层切分下跨设备 QSA selection row 暂存）只在多 GPU 层切分触发；ninfer 目标为
    单张 RTX 4090，`stage_qsa_row` 0 命中，无跨设备 selection row。
  - `b52af08e7`（glimmer Windows WDDM elastic VMM）与 `f7ab8eb4d`（Linux HIP TTM 扣 pinned host KV）虽是
    WDDM/pinned 主题，但前者只改 `engine/src/glimmer/glimmer_engine.cu`（ninfer 无 glimmer），后者只改
    Linux HIP 路径（ninfer 是 Windows CUDA）。ninfer 对应的 WDDM host pin/host KV 预算已在 task-1/task-7，
    不重复计。
- `9cdcf69f9` 是合并提交，本身不新增改动；`--stat` 相对第一父提交显示的 570 个文件是 origin/main 侧已审计的
  变更（含本 chunk 110–145 等）。相对第二父提交 `b931c3063` 的 114 个文件是 `feat/qwen4-enginebuilder-nvfp4`
  侧的 65 个提交；按 `git rev-list --reverse` 顺序它们位于 seq 17–85（chunk-1），不在本 chunk 重复审计。

## 逐提交账本（109 行）

| seq | hash | subject（短） | 关键变更路径 | 结论 | 证据 / 理由 |
|---|---|---|---|---|---|
| 0110 | 55033e3b5 | glimmer: allow seven DFlash proposals | engine/src/glimmer/glimmer_engine.cu, .hpp, glimmer_main.cpp | NOT APPLICABLE | 只改 glimmer CUDA 引擎的 `--draft-k 7` 与头文件/CLI；ninfer 是 Qwen4，无 glimmer 引擎。 |
| 0111 | 10f609dbe | dsv41: serve --parallel N | terminal/serve/server.py, dsv41_kind.py, test_dsv41_parallel.py | NOT APPLICABLE | 纯 Python 的 dsv41 serve 多流 rid/STOP 路由；ninfer 自带 C++ serve，无 dsv41 kind。 |
| 0112 | a6a17df05 | Qwen4 GGUF prompt projections on SYCL BMG | engine/sycl/**, docs/INTEL.md, settings-register.json | NOT APPLICABLE | Qwen4 但全部在 `engine/sycl` 的 BMG ESIMD/XMX/HC 面板实现；ninfer 为 CUDA sm_89，无 SYCL，diff 无 CUDA 文件。 |
| 0113 | 497e8ae9c | serve: reject ambiguous Cf tool-name collisions | terminal/serve/frontend.py, muse_dialect.py, test_frontend.py | NOT APPLICABLE | 只改 Strata Python serve 的工具名冲突与 Muse 类型归一化；非引擎。 |
| 0114 | a7e938150 | launch/serve: omit --prompt-cache-spread ... | terminal/serve/*_kind.py, server_parts/engines.py, launch/runner.py | NOT APPLICABLE | CLI/launch 对 dsv41/shape 引擎的参数裁剪与 `component:` 展开；ninfer 自有启动器。 |
| 0115 | eb93110d0 | drafting: apply user_args --spec pin | terminal/strata_control/drafting.py, test_drafting_pin.py | NOT APPLICABLE | 控制层 Python 的 draft `--spec` 用户参数固定逻辑；无引擎代码。 |
| 0116 | 110a8977b | serve: opt-in OpenCC streaming output | terminal/serve/server.py, server_parts/opencc_filter.py, frontend.py | NOT APPLICABLE | 新增 Python OpenCC 简繁过滤与工具展示过滤；非引擎。 |
| 0117 | de5e643fc | catalog: Kujirachan CHiPS-Abliterated support | app/host/**, terminal/data/*sources.json, strata_control/*_family.py | NOT APPLICABLE | 模型目录/下载/适配清单（Muse-Glimmer、NemoChonk）；不涉及推理引擎或 ninfer 模型。 |
| 0118 | 8adbe5398 | web: Strata Web UI redesign, snapshot sharing, RTL | terminal/serve/web/**（app.js/css、chatstore、monitor 等） | NOT APPLICABLE | 仅 Web 前端静态资源与对应 Python 测试；无 C++/CUDA。 |
| 0119 | 81d0a6b5b | glimmer: sm_70 include, BwSmall NVFP4, SM80+ KVQ_TC_SPLIT | engine/src/glimmer/glimmer_attn70.cuh, glimmer_prefill70.cuh, glimmer_engine.cu | NOT APPLICABLE | 仅 glimmer CUDA（Volta 头文件、sm_120a 默认、glimmer KVQ_TC_SPLIT）；ninfer 无该引擎。 |
| 0120 | a4100c80f | glimmer: aspect-preserving rectangular patch grid | engine/src/glimmer/glimmer_vision.cpp/.hpp/_cuda.cu, tests | NOT APPLICABLE | glimmer 视觉预处理与 ViT CUDA 路径；ninfer Qwen4 文本无该视觉实现。 |
| 0121 | 1f5660aa8 | packaging/glimmer: bundle Windows HIP runtime DLLs | tools/packaging/binary_deps.py, glimmer/build.py, verify_pkg.py | NOT APPLICABLE | glimmer Windows HIP 打包与 Zero-BLAS 校验；非 ninfer 引擎。 |
| 0122 | 6759a3916 | glimmer: vision paths, multi-GPU config, parser flush | terminal/serve/frontend.py, muse_kind.py, setup.py, tests | NOT APPLICABLE | Muse/Glimmer 的 serve/setup/解析器 Python 修复；非引擎。 |
| 0123 | e05ff187a | glimmer(cuda): guard cond graph loop pre-Volta | engine/src/glimmer/glimmer_cond_loop.cuh | NOT APPLICABLE | 仅 glimmer 的 SM<7.0 条件图节点保护；ninfer 目标 Ada sm_89 且无此文件。 |
| 0124 | b52af08e7 | glimmer(cuda): Windows WDDM elastic VMM chunking | engine/src/glimmer/glimmer_engine.cu | NOT APPLICABLE | 只改 glimmer 引擎的 2 MiB VMM 分块映射/同步/图失效；ninfer 无 glimmer，WDDM host pin/KV 预算另由 task-1/7 覆盖。 |
| 0125 | 73cf2df12 | metal: multi-slot logits materialization | engine/metal/src/engine/window.cpp, prompt_chain.inc, core/verify.cpp | NOT APPLICABLE | 核心 `verify.cpp` 仅把 `need_logits` 传给 `metal_engine::window_run_slots`；实际是 Metal Window/head 行物化修复，无 CUDA 路径。 |
| 0126 | efa72cd37 | core: beat serve watchdog during SSD conversation spill | engine/include/strata/core/conversation_spill.hpp, src/program/generate.cpp, test | NOT APPLICABLE | 给 Strata ConversationSpill 的写/读/fsync 接 progress/phase 回调；ninfer 无 ConversationSpill 会话 SSD 层（0 命中）。 |
| 0127 | 28e603d6e | ncx: avoid Windows timer sleep in wait_backoff | engine/src/nemochonk/ncx/ncx_cpu_expert.cpp | ALREADY COVERED | ninfer `3c2fbba66` 已移植：`program/decode.cpp`、`program/graphs.cpp` 的 Windows 流等待改为短暂 pause/yield 而非 1 ms sleep。 |
| 0128 | 6a962e303 | nemochonk: GDP halo pre-alloc and --port image routing | engine/src/nemochonk/ncx/ncx_gdp_*.cuh, nc_http_server.hpp, ncx_main.cu | NOT APPLICABLE | nemochonk 引擎的 GDP halo 与图像路由；ninfer 为 Qwen4 文本引擎。 |
| 0129 | 0e524ca76 | nemochonk: exact Section 4 expert bytes and ram-gib rounding | terminal/strata_control/nemochonk_family.py, nemochonk_fit.py, tests | NOT APPLICABLE | NemoChonk 控制层显存拟合常量；非 ninfer。 |
| 0130 | 725bdf883 | core: disable PF_GEMM_W8A8 default on sm_86 | engine/src/core/nv_defaults.cpp, adapt_fetch_default_test.cpp | NOT APPLICABLE | 只删 sm_86 默认表里的 `STRATA_PF_GEMM_W8A8`（含 2 条测试）；ninfer 目标 sm_89 且无该默认项。 |
| 0131 | 4b955cb4d | dflash2: stage cross-device QSA selection rows | engine/include/strata/core/dflash2.hpp, src/core/dflash2.cpp | NOT APPLICABLE | 仅多 GPU 层切分把 verifier 的 QSA selection row 经 cudaMemcpyAsync 拷到 draft 设备；单卡 4090 的 ninfer 无 stage_qsa_row/多设备路径。 |
| 0132 | 2495dc4fe | vision: delay-load libhipblaslt/rocblas on Windows HIP | terminal/tools/vision/CMakeLists.txt, strata_vision.cpp, test | NOT APPLICABLE | Windows HIP vision 可执行文件延迟加载；非 ninfer。 |
| 0133 | bcaf19b11 | ncx: calibrate AMD HIP CPU experts vs PCIe copy | engine/src/nemochonk/ncx/ncx_main.cu | NOT APPLICABLE | 仅 AMD HIP 链接上 CPU expert 与 PCIe 拷贝的校准；ninfer 无 ncx/AMD。 |
| 0134 | cc010fc24 | ncx: report spec_mtp classes in arch banner | engine/src/nemochonk/ncx/ncx_arch.hpp | NOT APPLICABLE | ncx 架构 banner 一行显示修正；nemochonk 专属。 |
| 0135 | fc235fbc2 | test: align nemochonk_fit with Section 4 bytes | terminal/tests/terminal/test_nemochonk_fit.py | NOT APPLICABLE | 仅 NemoChonk 控制层单测调整。 |
| 0136 | c96ba5479 | dsv41(sycl): Xe2 ESIMD XMX DPAS Q1_0 kernels | engine/src/dsv41/sycl/** | NOT APPLICABLE | 仅 dsv41 的 SYCL/B70/B580 ESIMD 内核；ninfer 无 dsv41/SYCL。 |
| 0137 | d0953e325 | glimmer(sycl): Q4_0 SOA-16 XMX and draft lm_head clone | engine/src/glimmer/sycl/*.dp.cpp | NOT APPLICABLE | glimmer SYCL 专属；非 CUDA/ninfer。 |
| 0138 | b83e0111e | docker: set $ORIGIN install RUNPATH | tools/docker/Dockerfile.src | NOT APPLICABLE | 仅 Docker 构建 RUNPATH。 |
| 0139 | 1f5c5637c | Release: bump Strata 0.2.41 / engine 0.1.93 | AGENTS.md, docs/data/release.json, engine/CMakeLists.txt, packaging 等 | NOT APPLICABLE | 版本号/发行清单更新；无运行时逻辑。 |
| 0140 | 8dc4fa600 | integration: settings os import, CHiPS bytes, web checks | terminal/strata_cli/launch/settings.py, nemochonk_family.py, tests/locales | NOT APPLICABLE | 控制层/Web 集成修复；非引擎。 |
| 0141 | 4f08e220c | metal/sycl: stage_qsa_row stub; glimmer sm_70 guards | engine/metal/src/engine/dflash2.inc, engine/src/glimmer/glimmer_model.hpp | NOT APPLICABLE | Metal/SYCL 构建桩与 glimmer Volta 头保护；ninfer 为 CUDA，无对应构建。 |
| 0142 | a8c354dad | glimmer/hip: restore vision_detail fallback stubs | engine/src/glimmer/glimmer_vision.cpp | NOT APPLICABLE | glimmer HIP/Metal/SYCL 视觉回退桩；非 ninfer。 |
| 0143 | 5fd2049fc | vision/hip: unconditional Windows /DELAYLOAD | terminal/tools/vision/CMakeLists.txt | NOT APPLICABLE | Windows HIP vision 链接选项；非 ninfer。 |
| 0144 | abc8b28ae | nemochonk: GDP halo kGdpQkvC sizing 11264→16896 | engine/src/nemochonk/ncx/ncx_gdp_halo_plan.hpp, ncx_gdp_prefill.cuh, tests | NOT APPLICABLE | nemochonk GDP halo 缓冲尺寸修正；非 Qwen4/ninfer。 |
| 0145 | b931c3063 | integration: align glimmer vision and nemochonk metal tree | engine/src/glimmer/glimmer_vision*.{hpp,cuda.cu}, engine/src/nemochonk/pack/metal/nc_engine.mm | NOT APPLICABLE | glimmer 视觉与 nemochonk Metal 集成对齐；非 ninfer。 |
| 0146 | 8f301fa62 | serve: preserve number tool args and charset=utf-8 | terminal/serve/frontend.py, muse_dialect.py, server.py, tests | NOT APPLICABLE | Python serve 工具参数/HTTP 头；非引擎。 |
| 0147 | a4d28b6c0 | control: repair AppImage /tmp/.mount_* paths | terminal/serve/server.py, strata_control/cfg_paths.py, control_paths.py | NOT APPLICABLE | Linux AppImage 控制层路径修复；非 ninfer。 |
| 0148 | e5233b6f4 | control: Intel dsv41, Qwen4 vision/v6 gate, AMD, resume, export | terminal/setup.py, launch/runner.py, dsv41_family.py, transfer.py 等 | NOT APPLICABLE | 安装/控制层的 Intel/AMD/Windows 导出与下载修复；虽提到 Qwen4 vision 但非推理引擎。 |
| 0149 | 63f6e32a7 | app: hide /compact in Chat only mode | app/host/src/lib/context-recovery.ts, screens/Chat.tsx, tests | NOT APPLICABLE | 桌面 App 前端行为。 |
| 0150 | 31614eadd | [GUI] remove Harness transcript dir on forget | app/host/server/agent/agent-bridge.mjs, tests | NOT APPLICABLE | GUI/Agent 会话管理 Node 代码。 |
| 0151 | 356c4ff1c | [GUI] honor serving.apiKey on native reload | app/host/server/index.mjs, native-control.mjs, tests | NOT APPLICABLE | GUI 控制层。 |
| 0152 | 9e7e3cc80 | [GUI] enable NODE_USE_ENV_PROXY | app/host/server/agent/harness-runtime.mjs, tests | NOT APPLICABLE | GUI Node 代理环境。 |
| 0153 | 28af4aa02 | app: /v1 answer >5min no longer 502 | app/host/server/native-gateway.mjs, tests | NOT APPLICABLE | GUI 网关 fetch→node:http；非引擎。 |
| 0154 | 0d723c0fe | app: delete any chat from All chats | app/host/src/app/Sidebar.tsx, styles, tests | NOT APPLICABLE | 桌面 App 侧栏。 |
| 0155 | 6668f2577 | tools/check: invoke vcvars64.bat on Windows | tools/check, tools/test_check_msvc_env.py | NOT APPLICABLE | Strata 仓库开发脚本的 MSVC 环境检测；ninfer 用自有 build-win/CMake，不涉及运行时移植。 |
| 0156 | 0cdac413d | Reuse HTTP connections in parallel downloader | terminal/strata_control/netpolicy.py, test_netpolicy.py | NOT APPLICABLE | 下载器 Python 连接池；非引擎。 |
| 0157 | 82fd73042 | launch: count missing Loop adapter in installed-model plan | terminal/strata_cli/launch/modelstate.py, test_qwen4_launch.py | NOT APPLICABLE | 启动计划 UI/控制层对 Qwen4 Loop adapter 的计数；非运行时。 |
| 0158 | ab3b3f91f | serve: report Glimmer DFlash-2 drafter in /metrics | terminal/strata_control/drafting.py, test_drafting.py | NOT APPLICABLE | Strata `/metrics` 的 Glimmer `--draft FILE` 识别；ninfer 自有指标。 |
| 0159 | bc54883cb | setup: run-<model>.bat non-ASCII install path | terminal/setup.py, strata_control/run_shortcuts.py, tests | NOT APPLICABLE | Windows 批处理 chcp/快捷方式修复，属 Strata 安装器。 |
| 0160 | 39d3f8df3 | update: untouched-defaults refresh stall | terminal/setup.py, strata_control/shape_engine.py, tests | NOT APPLICABLE | Strata 更新器/控制层。 |
| 0161 | 19618d05e | shape engine: keep pinned package/program across updates | terminal/strata_control/engine_component.py, shape_engine.py, tests | NOT APPLICABLE | q4_lite 引擎包管理与程序选择；非 ninfer 运行时。 |
| 0162 | 5ee12dfa0 | Scope DeepSeek DSML string overrides to one invocation | terminal/serve/dsml.py, test_dsv41_1214.py | NOT APPLICABLE | Python serve 的 DSML 解析器；ninfer 无该方言实现。 |
| 0163 | 4085328c3 | serve: NemoChonk tool calls close array, keep calls | terminal/serve/nemochonk_dialect.py, test | NOT APPLICABLE | Python serve 的 NemoChonk 工具调用方言解析。 |
| 0164 | 8d9dd2245 | Count DeepSeek image spans on /tokenize | terminal/serve/ds_pictures.py, server.py, test_server.py | NOT APPLICABLE | DeepSeek 图像 token 计数（Python serve）。 |
| 0165 | a01307683 | Keep answers in content when template closed thinking | terminal/serve/server.py, tests | NOT APPLICABLE | Python serve 的 thinking/template 处理。 |
| 0166 | 564d85431 | use HTTP/1.1 chunked framing for SSE | terminal/serve/server.py, test_chunked_body.py 等 | NOT APPLICABLE | Python serve 的 SSE 分块传输；ninfer 是 C++ HTTP 服务。 |
| 0167 | 1c1c7063a | nemochonk: reasoning_now guards and budget wrap-up | terminal/serve/server.py, test_reasoning_loop_recovery.py | NOT APPLICABLE | Python serve 的 NemoChonk 推理循环守卫。 |
| 0168 | b5bc8f570 | fix(nemochonk): encode self.think_end and hold= keys | terminal/serve/server.py, test_nemochonk_serve_hold.py | NOT APPLICABLE | Python serve 对 NemoChonk `hold=N:ID` 的编码/参数传递。 |
| 0169 | c243b0ca1 | control: read q4_lite engine_declares from pinned package | terminal/serve/qwen4_kind.py, strata_control/qwen4_family.py, tests | NOT APPLICABLE | 控制层读取 pinned q4_lite 引擎 manifest 决定 `--spec-long-ctx`；非 ninfer 引擎。 |
| 0170 | fbe70b9d2 | serve: keep plain-text XML <function> prose intact | terminal/serve/muse_dialect.py, test_muse_dialect.py | NOT APPLICABLE | Muse Glimmer 方言解析（Python）。 |
| 0171 | baa723317 | cli: recognize --vram-reserve-mib/-later-mib in launch | terminal/strata_cli/launch/params.py, test_launch.py | NOT APPLICABLE | Strata CLI Advanced 表的参数识别；非运行时预算逻辑。 |
| 0172 | 05c2e8bc4 | app: i18n keys for Chat only recovery | app/host/src/locales/fix-*.json, tests/context-ui.test.mjs | NOT APPLICABLE | 桌面 App 本地化文案。 |
| 0173 | 96d5c5ee2 | integration: pooled abort drain, chunked OSError, setup_intel 等 | terminal/serve/server.py, terminal/setup.py, strata_control/netpolicy.py 等 | NOT APPLICABLE | Python serve/下载器/安装器集成修正；非引擎。 |
| 0174 | cb703c8cc | [TUI] Deleting a Qwen4 model lists right GGUF files | terminal/strata_control/model_delete.py, test | NOT APPLICABLE | TUI 删除 Qwen4 模型文件清单；不涉及运行时。 |
| 0175 | f303e2d45 | [TUI] Delete model files: refuse while running | terminal/strata_control/model_delete.py, test | NOT APPLICABLE | TUI 模型删除保护。 |
| 0176 | 765a276b2 | Tool arguments: keep value holding XML <parameter> | terminal/serve/frontend.py, test_parser_followers.py, test_value_closer_pair.py | NOT APPLICABLE | Python serve 的工具参数 XML 解析。 |
| 0177 | f5327c956 | [TUI] strata launch Ctrl+C stops loading model | terminal/strata_cli/launch/runner.py, docs/TERMINAL_LAUNCH.md, tests | NOT APPLICABLE | TUI 启动/停止进程管理。 |
| 0178 | a266cc46b | [TUI] strata update repairs damaged engine package | terminal/strata_control/shape_engine.py, tests | NOT APPLICABLE | 更新器包校验/修复；非 ninfer 运行时。 |
| 0179 | 7f7c310e9 | Inkling: pass layer_split as layers per card | terminal/serve/inkling_kind.py, server.py, test | NOT APPLICABLE | Inkling 启动参数转换（按卡层数）；ninfer 无 Inkling。 |
| 0180 | 52690f707 | Isolate conversation cache budget test from Metal draft costs | terminal/serve/test_conversation_cache_budget.py | NOT APPLICABLE | 仅 Python 测试隔离。 |
| 0181 | 71495c7f6 | [TUI] Qwen4 --vision gpu/cpu setup switch | terminal/strata_cli/launch/runner.py, test_qwen4_launch.py | NOT APPLICABLE | 启动器视觉 reader 切换；非推理引擎。 |
| 0182 | 9cdcf69f9 | Merge origin/main into feat/qwen4-enginebuilder-nvfp4 | 合并提交（无自身代码改动；第一父 0a36b83b1，第二父 b931c3063） | NOT APPLICABLE | 纯集成合并：相对第一父的 570 文件是 main 侧已审计变更（含 110–145）；相对第二父的 114 文件来自 feature 分支 65 个提交，按 rev-list 顺序为 seq 17–85（chunk-1），不是新增代码。 |
| 0183 | 96c093d49 | conversation_spill: keep equal-length identical snapshot | engine/include/strata/core/conversation_spill.hpp, conversation_spill_test.cpp | NOT APPLICABLE | 修改 Strata ConversationSpill 的 `drop_superseded/same_live`；ninfer 无该组件（0 命中），其 KV spill 是进程内临时文件。 |
| 0184 | 2d573a6bd | conversation_spill: preserve persistent SSD tier across restarts | engine/include/strata/core/conversation_spill.hpp, src/program/generate.cpp, test | NOT APPLICABLE | 给 Strata 持久会话 SSD tier 增加 retained_bytes/spill_start 重启容量保持；ninfer 无 ConversationSpill 持久层，KVSpillFile 非跨重启、LMCache 为外部服务。 |
| 0185 | eabba3e57 | generate: don't apply NVIDIA Hopper defaults on gfx906 HIP | engine/src/program/generate.cpp | NOT APPLICABLE | 仅 gfx906 HIP 兼容构建避开 Hopper 默认；ninfer 是 CUDA/Ada。 |
| 0186 | 9102c2222 | hip_compat: native v_dot4_i32_i8 for dp4a on gfx906 | engine/include/strata/hip_compat/intrinsics.hpp | NOT APPLICABLE | gfx906 HIP 内建指令兼容；非 CUDA。 |
| 0187 | a9fad91ed | core: resolve cgroup2 mount via mountinfo | engine/include/strata/core/cgroup_mount.hpp, conversation_memory.cpp, expert_source.cpp, CMake | NOT APPLICABLE | Linux cgroup2 内存检测/挂载解析；Windows 不适用，且 ninfer 无这些文件。 |
| 0188 | 1080bd06f | spec/draft_policy: retry lookup window overpriced by cold rounds | engine/include/strata/spec/draft_policy.hpp, src/spec/draft_policy.cpp, test | NOT APPLICABLE | 仅 lookup 路径：`unsettled()` 排除 `mtp_n_[t]>0`，`reprice()` 仅 `lookup && ...` 生效；ninfer 无 lookup drafting（0 命中），不影响 task-8 MTP 成本窗口。 |
| 0189 | ca770f6dc | hip(rdna23): RX 6800 (gfx1030) on RDNA2 path | docs/AMD_HIP.md, engine/include/strata/core/rdna23_opt.hpp, test | NOT APPLICABLE | AMD RDNA2/3 架构表调整；非 NVIDIA/ninfer。 |
| 0190 | 744d3fc07 | serve: --batch-mtp with --lookup-max-t above 8 starts | engine/include/strata/program/batch_groups.hpp, generate.cpp, test | NOT APPLICABLE | 新增 `slot_drafter_rows` 解决 Strata lookup/piped-groups 下 drafter 行数超 narrow；ninfer 无 `--lookup-max-t`/piped groups，batch 内各 lane 必须同一 `mtp_window`（prefill.cpp:1056）且 extent 受 `chosen_window` 限制；S4.5 归 task-10。 |
| 0191 | 6d9936db4 | serve: batch server's own windows stay within verifier | engine/include/strata/program/batch_groups.hpp, generate.cpp, test | NOT APPLICABLE | 启动时把 `--spec/--lookup-max-t/--mtp-max-t` 截到 batch verifier `max_t()`；ninfer 无 lookup/solo 超宽窗口模式，每 lane extent 已限 `chosen_window`，问题路径不存在。 |
| 0192 | e08288313 | serve: solo window dropped after STOP leaves session intact | engine/include/strata/core/verify.hpp, src/core/verify.cpp, src/program/generate.cpp, tools/check_stopped_window.py | ALREADY COVERED | ninfer 在 unit 边界取消并以 `accepted_tokens=0`/`CancelledReleased` 提交 discarded 行（engine_core.h:1626-1645,1999；commit.cpp:430-457），GDN fold 以 `committed=discarded?0:accepted` 写 `commit_columns=0`（prefill.cpp:989,1003）再清 lane，等价于不留下 QSA/PLE 推进。 |
| 0193 | d79700b21 | prefill: restore every lent expert slot in partial layout | engine/src/prefill/prefill.cpp, pp_pool_tracker_test.cpp | NOT APPLICABLE | 修复 Strata `m.borrowed` 下 `PpPoolTracker::mark_all_dirty` 不能归还全部借出槽；ninfer 无 PpPoolTracker/partial borrow 布局（0 命中），seat borrow 为另一静态机制。 |
| 0194 | b9ed8d218 | hip(win): submit verify graph when launch helper launched it | engine/include/strata/core/host_graph_launch.hpp | NOT APPLICABLE | 仅 HIP(Windows) host graph launch 提交时机；ninfer 是 CUDA 图捕获/launch。 |
| 0195 | 26b2d9dbe | kernels: opt-in Q3_K prompt experts to native_expert_i8 | engine/include/strata/kernels/i8_q3k.hpp, i8_expert_rule.hpp, src/kernels/cuda/i8_expert.cuh, iq_kernels.cu | NOT APPLICABLE | Strata q4_lite `native_expert_i8` 的 opt-in Q3_K（GGML type 11）路径；ninfer 不支持 Q3_K（0 命中，ggml_types.h 无该 type），也没有 native_expert_i8。 |
| 0196 | 09208c984 | kernels: opt-in Q2_K prompt experts to native_expert_i8 | engine/include/strata/kernels/i8_q2k.hpp, i8_expert_rule.hpp, src/kernels/cuda/i8_expert.cuh, iq_kernels.cu | NOT APPLICABLE | 同上，Q2_K（type 10）在 ninfer 的 GGML 类型表/加载器中不存在（0 命中），不能接入。 |
| 0197 | 632fdf5e5 | prefill(hip): disable BF16 HC down WMMA under HIP_PROMPT_F16 | engine/include/strata/prefill/hc_pad_policy.hpp, src/prefill/prefill.cpp, tests | NOT APPLICABLE | 仅 HIP WMMA（act16 写 FP16 而 kernel 按 BF16 读）修复；ninfer CUDA 路径无此 WMMA 实现。 |
| 0198 | da489eee1 | prefill: account ple_raw_dev and sync ple_copy on relayout/idle | engine/src/prefill/prefill.cpp | NOT APPLICABLE | Strata `Prefill::bytes_needed_impl`/`ple_compact_on`/`ple_copy` 专属；ninfer 0 命中，PLE 由独立 `PleGpuPreparation` 固定槽与流序 upload/record_consumed 管理（ple/gpu.h），无对应漏算/未同步路径。 |
| 0199 | a498725ae | generate: document --vram-reserve-mib/-later-mib in usage() | engine/src/program/generate.cpp | NOT APPLICABLE | 只改 Strata CLI 的 `usage()` 帮助文本；无运行时逻辑，ninfer CLI 自有。 |
| 0200 | aa498cb89 | verify: gate block-input DFlash2 tap with loop_tap_pass | engine/src/core/verify.cpp, src/kernels/loop_adapter_test.cpp | ALREADY COVERED | ninfer 无独立 block-input tap；唯一 DFlash 层特征采集在 `execution/text.cpp:4710-4726` 已按 `active_passes` 做同 `loop_tap_pass` 规则的 pass 可见性门控（`loop_adapter.hpp:291-296`）。 |
| 0201 | 132a6f45e | metal: honor --vram-reserve-mib and guard IOGPU OOM | engine/metal/src/engine/arena_budget.h, stream.cpp/.h, window.cpp, generate.cpp | NOT APPLICABLE | Apple Metal/IOGPU 预算与 ExpertStream refill；ninfer 是 CUDA/WDDM，无 Metal 引擎。 |
| 0202 | f7ab8eb4d | hip(linux): deduct pinned host KV from AMDGPU TTM cap | engine/include/strata/core/hip_ttm_budget.hpp, expert_source.cpp, layer.cpp, pinned.cu | NOT APPLICABLE | 仅 Linux ROCm/HIP 的 TTM `pages_limit` 预算；Windows CUDA 不适用；WDDM 侧 host pin/KV 预算已由 task-1/7 覆盖。 |
| 0203 | c4274b669 | glimmer(hip): cap suffix rounds at 16 on non-WMMA RDNA2 | engine/src/glimmer/hip/glimmer_hip_engine.cu | NOT APPLICABLE | glimmer HIP/RDNA2 专属。 |
| 0204 | 59ed1d46e | glimmer: raise SuffixDrafter can_wide32/64 thresholds | engine/src/glimmer/glimmer_suffix.hpp | NOT APPLICABLE | glimmer 后缀 drafter 阈值；ninfer 无 glimmer/suffix drafter。 |
| 0205 | 56dade4fe | glimmer: segmented FP16 KV prefill staging beyond tile pool | engine/src/glimmer/glimmer_engine.cu, glimmer_flash_attn_tc.cuh, tests | NOT APPLICABLE | glimmer KV prefill staging；非 Qwen4/ninfer。 |
| 0206 | 137bd0849 | glimmer: zero-copy GPU embedding gather IQ3_XXS/Q2_K | engine/src/glimmer/glimmer_engine.cu, tests | NOT APPLICABLE | glimmer 嵌入 gather；ninfer 无该引擎/kernel。 |
| 0207 | eec76ea79 | glimmer(sm120a): Raw-592 cp.async.ca IQ staging | engine/src/glimmer/glimmer_tc16_wide.cuh | NOT APPLICABLE | glimmer sm_120a 专属 kernel；ninfer sm_89。 |
| 0208 | 7cec21e76 | glimmer(metal): pass -mmacosx-version-min | engine/src/glimmer/CMakeLists.txt | NOT APPLICABLE | Metal 着色器编译选项；非 ninfer。 |
| 0209 | 4b705b6b9 | glimmer: multimodal, DFlash rollback, solo prefix cache, BYIELD | engine/src/glimmer/**（CUDA/HIP/Metal/vision/CMake/tests） | NOT APPLICABLE | 全部为 glimmer 引擎的多模态/DFlash/前缀缓存修复；ninfer 无 glimmer 实现。 |
| 0210 | ac6a12846 | feat(nemochonk): GEN hold=N:ID in --serve | engine/src/nemochonk/nc_engine.cu/.hpp, nc_main.cpp, nc_unit_test.cpp | NOT APPLICABLE | nemochonk 引擎的 hold 命令与草稿界限；非 Qwen4/ninfer。 |
| 0211 | 1f1a760dd | nemochonk: wire GEN hold=N:ID across ncx and Metal serve | engine/src/nemochonk/ncx/ncx_main.cu, ncx_serve.inc, pack/metal/nc_engine.mm | NOT APPLICABLE | nemochonk ncx/Metal serve 专属。 |
| 0212 | c2d9fb78b | nemochonk: fresh random default seed per serve/port request | engine/src/nemochonk/nc_http_server.hpp, nc_main.cpp, nc_sampling.hpp, ncx, metal | NOT APPLICABLE | nemochonk 采样默认种子；ninfer 采样/HTTP 自有。 |
| 0213 | ec49ec206 | ncsy: fresh random default seed per --serve request | engine/src/nemochonk/sycl/ncsy/ncsy_serve.cpp | NOT APPLICABLE | nemochonk SYCL serve 专属。 |
| 0214 | c7d194d2f | ncx: honor clamped Tmax on cold prefill/serve | engine/src/nemochonk/ncx/ncx_main.cu, ncx_prefill_clamp.hpp, ncx_serve.inc, tests | NOT APPLICABLE | ncx 引擎的 Tmax clamp 传播；非 ninfer。 |
| 0215 | ee9359ae8 | nemochonk metal: prefix checkpoints and conversation cache | engine/src/nemochonk/pack/metal/nc_engine.mm | NOT APPLICABLE | nemochonk Metal serve 的检查点/会话缓存；非 ninfer。 |
| 0216 | c9a9ee565 | ncx: faster GDP prefill scan on RDNA2, same output | engine/src/nemochonk/nc_kernels.cu, ncx/ncx_gdp_prefill.cuh, ncx_hip_dpp.cuh, ncx_hip_gdp_scan.cuh | NOT APPLICABLE | 仅 RDNA2 ncx HIP GDP 扫描内核。 |
| 0217 | 9b11e4ba0 | fix(ncx): wait on ev_promo before non-decode pool steps | engine/src/nemochonk/ncx/ncx_main.cu | NOT APPLICABLE | ncx 引擎 MoE pool 流等待；非 Qwen4/ninfer。 |
| 0218 | 38aac33fa | Default Pascal DP4A trunk prefill to X8 in ncx | engine/src/nemochonk/ncx/ncx_main.cu | NOT APPLICABLE | ncx Pascal sm_61/62 的 DP4A 预填 X8/X16 选择；ninfer 无 ncx 引擎。 |

## 给 lead 的去重/后续提示

1. **无需新增默认项或 task**：本 chunk 无 PORT/CANDIDATE；task-6..10 的范围（Tree16 T16-B、WDDM follow-up、
   MTP V2、QSA prompt、S4.5 batch-MTP）不被这些提交扩大。
2. **task-8（MTP V2）**：`1080bd06f` 的 lookup retry 明确不碰 MTP 窗口（`mtp_n_[t] > 0` 被排除），无需并入。
3. **task-10（S4.5 batch-MTP）**：`744d3fc07`/`6d9936db4` 属于 Strata lookup/piped-groups 与“solo 窗口可宽于
   batch verifier”的启动约束；ninfer 当前批内固定窗口且禁止混合 `mtp_window`，暂不需要。若 task-10 后续决定
   引入每 lane 自适应宽度或超宽 solo 窗口，再回看这两条；`e08288313` 的窗口丢弃回滚语义 ninfer 事务已具备。
4. **quant/expert**：`26b2d9dbe`/`09208c984` 只有在 ninfer 新增 Q2_K/Q3_K GGUF 权重类型且实现 q4_lite 式
   int8 prompt experts 时才有意义；当前 0 命中，不建议排期。
5. **WDDM/HIP 主题**：`b52af08e7`、`f7ab8eb4d` 分别属于 glimmer 与 Linux HIP，不应从主题词误报为 ninfer WDDM
   候选；对应 ninfer 侧工作仍以 task-1/task-7 为准。

## 限制

- 未运行构建、单测、GPU 或任何运行时命令；未修改 `src/`、`build-win/`、`release/`、live 或其它文档；未提交 commit。
- 对路径直接属于 glimmer/nemochonk/dsv41/SYCL/Metal/HIP/vision/terminal serve/TUI/app/web/控制层的提交，按实际
  变更路径判定，未逐行审阅其 Python/前端实现细节；这不影响“与 ninfer Qwen4 CUDA 引擎无关”的结论。
- 对与本 chunk 相关但缺 Strata 前置数据面的条目（lookup drafting、Q2_K/Q3_K、ConversationSpill 持久层、
  `Prefill` 的 `ple_copy`/`PpPoolTracker`、多 GPU DFlash2 QSA 暂存），结论基于 ninfer 源码符号 0 命中与架构核对；
  若未来 ninfer 新增这些子系统，需重新评估相应提交。
