# Strata 提交逐条审计 — chunk-8（seq 764–866）

- 任务：`task-18`，只读审计 Strata v0.2.40（`715c2c3b1`）→ v0.2.47（`03bfd7fa6`）区间第 8 段。
- ninfer 基线：`H:\TeleAgentWorks\ninfer-4090-port\ninfer`，HEAD `b5ff43ab7`（审计期间工作树有 task-9/10 等未提交源码改动；本任务未改 `src/`、`build-win/`、`release/`、live，未构建、未跑 GPU、未提交）。
- 输入：`.temp/strata-audit/chunk-8.tsv`，103 个提交（seq 764–866）。已核实与 `git -C H:\TeleAgentWorks\.temp\strata-official rev-list --reverse 715c2c3b1..03bfd7fa6` 的尾部一致（全区间共 866 个提交）。
- 方法：对每个提交执行 `git show --stat --format=fuller <hash>`；对涉及 Qwen4/CUDA/Windows/WDDM/GDN/QSA/MTP/DFlash/MoE/KV/quant/prefill/engine core 的提交再看定向 diff，并对照 ninfer 现有实现、task-1..10 范围及 `docs/maintainer/strata-0-2-47-conditional-port-review.md` / `dflash2-tree16-v0247-port.md` / `qsa-rk4v4-int8-prompt-attention-plan-2026-12-31.md`。仅凭路径即可判定为 ncx/hy4flash/glimmer/dsv41/SYCL/HIP/Metal/vision/app/Python serve/launch/打包/测试的提交，依据实际变更路径判为 NOT APPLICABLE；8 个 `Merge v0247/l*` 为集成分支合并，内容提交均在本段或前面 chunk 各自审计，合并本身不引入新改动。
- 计数：**PORT 0；CANDIDATE 7；ALREADY COVERED 1；NOT APPLICABLE 95；合计 103 个提交行**。

## 结论摘要

**本 chunk 没有可直接照搬的新高性能移植项；最高价值的是 `d539b6847` + `04a7b45f8` 的 Tree-16 默认与自动门控（必须在 Tree-16 verify/tree 模式接线之后才可启用），以及 `b2f155e9c` 尚未落地的 tree verification 部分。**

- **DFlash2 Tree-16（`b2f155e9c` / `d539b6847` / `04a7b45f8`）**：task-4 已移植 calibrated selector、GPU lattice/select 内核、host 参考与单测，但 tree verify（按节点 KV/GDN 状态寻址、祖先可见 mask、按深度 RNG/采样、tree accept）尚未接线（`docs/maintainer/dflash2-tree16-v0247-port.md`）；task-6 正在接 draft tree mode（工作树 `src/ops/dflash2/pack_drafter.cu`、`src/models/common/text_arch/execution/draft.cpp` 的 `pack_drafter.cu:1243-1255` 等未提交改动）。`d539b6847` 给出默认策略：`STRATA_Q4_LITE` 下 Ampere/Ada ≥20 GiB（sm_86/sm_89，不含 sm_120）默认 `STRATA_DF2_TREE16_CAL=1`；`04a7b45f8` 追加自动门控：`--draft-conf > 0` 或 `req_spec < 8` 时关自动默认（显式 env 仍可开）。ninfer 当前 `NINFER_DF2_TREE16_CAL` 默认关（`src/ops/dflash2/dflash2_tree16.h:40-55`），无 nv_defaults 默认项；**这是本 chunk 唯一的高价值后续默认项，但被 tree verify 接线阻塞，本段不应直接改默认**。
- **QSA INT8 prompt attention（`43a8c2095`）/ FP16-H16 indexer（`3a0641e4f`）**：前者已由 task-9 承接（q4_0 数据面不能照搬；本轮只落地 rk4v4 INT8 算术核心与只读 profile 开关，kernel 未实现）；后者在 task-5 与 task-9 已评「不适用」（ninfer indexer 是 FP32 全序精确 top-k、窗口最多 256 行，达不到 `active>=1024`）。**均非新候选**。
- **GDN / 既有候选去重**：`fec7f23e7` 的 GDN batch commit 在 ninfer 已由 `GdnReplayFoldPlan` 单 launch 覆盖（ALREADY COVERED）；`238ad2d52`（ampere_i8 + cublasLt）、`4eb9306ab`（BankedSlabs 诊断开关）按 task-5 结论不适用（ninfer 无 cublasLt/ampere_i8，VmmPool 已覆盖弹性需求）。
- **WDDM/Windows 低优先安全项（新，非高价值）**：`177e1136f` F21（Windows >100K 上下文自动 prefill chunk 压到 2048）、`965ae966b` #8817（WDDM 低显存时激活 graph 前主动驱逐 + 会话恢复前 <256 MiB 跳过）、`3c6f02830` F19/F14（瞬时低显存读数退避重试 + 专家缓存缩容后回升）。ninfer 已有启动 headroom 定价、并发 >2048 夹到 2048（`src/runtime/engine/model_instance.cpp:6648-6658`）、graph 捕获失败回退 eager（`program/graphs.cpp:128-144,195-207`、`program/program.cpp:810`、`program/decode.cpp:158-163`），因此这三条只在 lead/wddm 观察到 WDDM Event 153 或启动期瞬时 0 MiB 时再考虑。

## 逐条审计表

| seq | hash | subject（短） | 关键变更路径 | 结论 | 证据 / 理由 |
|---|---|---|---|---|---|
| 0764 | dd0f3afd2 | ncx: read draft layer and vision projector from GGUF | engine/src/nemochonk/ncx/** | NOT APPLICABLE | 只改 nemochonk ncx 打包/主程序；ninfer 无 ncx 引擎。 |
| 0765 | 94cdf8a72 | serve(q4_lite): keep system prompt checkpoint after template header and gate split on repeat | engine/include/strata/program/root_boundary.hpp, engine/src/program/generate.cpp, conv_cache_test.cpp | NOT APPLICABLE | 仅 `#ifdef STRATA_Q4_LITE` 的 Strata ConvCheckpoint 链（root_boundary/SeenPrefixes）；ninfer 前缀缓存是 frontend 显式 `PromptCacheMarker`（`chat_template.cpp:482-525`、`frontend.cpp:442-525`，含 LeadingInstructionBoundary/ToolBoundary），无此 turn-token checkpoint 架构，不能直接移植。 |
| 0766 | 084dba1a5 | engine(glimmer): slot-cache restore/Tier-2 SSD/Wide-24/32/E7 | engine/src/glimmer/** | NOT APPLICABLE | glimmer 专属引擎（CUDA/HIP/Metal/SYCL 副本）。 |
| 0767 | e0eaeeae0 | fix(downloads): hf-mirror / ModelScope mirrors | terminal/setup.py, terminal/tools/download_source.py | NOT APPLICABLE | 纯 Python 下载源选择。 |
| 0768 | 8251b4bfa | ci(backends): pass Q4S tier to Q4-Lite checks | .github/workflows/backends.yml | NOT APPLICABLE | CI 配置。 |
| 0769 | 2ebf612d3 | fix(launch): preserve think_eos_ban across restarts | terminal/strata_cli/launch/runner.py, tests | NOT APPLICABLE | Strata CLI 启动器 Python。 |
| 0770 | bbb7eddf7 | fix(serve): give the turn to the request that waited longest | terminal/serve/fifo_lock.py, server.py, tests | NOT APPLICABLE | Strata Python serve 的 FIFO 锁/调度；ninfer 是 C++ serve，架构不同。 |
| 0771 | e46a04a06 | engine(inkling2/hip): elastic VRAM cache + DMA sync | engine/src/inkling2/hip/** | NOT APPLICABLE | 仅 inkling2 HIP 后端。 |
| 0772 | b2f155e9c | dflash2(q4_lite): calibrated Tree-16 selector and GPU exp-race tree verification | include/strata/spec/ubtree.hpp, core/dflash2.cpp, cuda/dflash2.cu, core/verify.cpp, program/generate.cpp | CANDIDATE | 已由 task-4/task-6 部分落地：selector/GPU kernels 在 `src/ops/dflash2/dflash2_tree16.{h,cu}`、host 测试与 pack_drafter tree mode（未提交）；**tree verify/accept/sampler/graph 尚未接线**，见 `docs/maintainer/dflash2-tree16-v0247-port.md` 摘要与 §3。属已认领的高价值剩余项，不是新任务。 |
| 0773 | ca275ce62 | cmake: define STRATA_Q4_LITE=1 for geometry fence | engine/cmake/strata_geometry.cmake | NOT APPLICABLE | Strata 构建几何宏。 |
| 0774 | 5793f1d16 | ncx: load split GGUF with MXFP4 experts | engine/src/nemochonk/ncx/** | NOT APPLICABLE | ncx 专属加载器。 |
| 0775 | 97637889d | hip: separate residency-table stream only for layer splits | engine/src/program/generate.cpp | NOT APPLICABLE | 仅 `#if defined(STRATA_USE_HIP)` 的 HIP 多卡路径；ninfer 单卡 CUDA。 |
| 0776 | 43a8c2095 | cuda/qsa(q4_lite): INT8 m16n8k32 prompt attention for --kv q4_0 | engine/src/kernels/cuda/qsa_prompt_attn.cu | CANDIDATE | 已由 task-9 承接：q4_0 数据面与 ninfer 的 rk4v4 不兼容，不能照抄；本轮已落地 rk4v4 INT8 算术核心与只读 profile/预留开关，kernel 未实现未接线（`docs/maintainer/qsa-rk4v4-int8-prompt-attention-plan-2026-12-31.md`）。非新候选。 |
| 0777 | 2e54a782d | fix(nemochonk): Intel Arc Alchemist XMX/ESIMD DPAS | engine/src/nemochonk/sycl/** | NOT APPLICABLE | SYCL/XMX 专属。 |
| 0778 | 3383e56bf | hy4_flash: dual-GPU peer bugs + VRAM vendor check | engine/src/hy4flash_gguf/dfly.cu, peer_tier.cu, terminal/** | NOT APPLICABLE | hy4_flash 双卡引擎与安装脚本。 |
| 0779 | fec7f23e7 | decode: batch window GDN state commit under STRATA_GDN_SPLIT=1 | engine/src/kernels/cuda/verify_kernels.cu, kernels/gdn_parity.cpp | ALREADY COVERED | ninfer 的窗口 GDN state commit 已是单 launch：`GdnReplayFoldPlan::execute` → `launch_replay_fold` → 一个 `recurrent_fold_kernel`，覆盖所有行/层/loop pass（`replay.cpp:420-438`、`recurrent.cu:129-168,236-273`；task-5 §2.6）。 |
| 0780 | 238ad2d52 | prefill/ampere_i8(q4_lite): persistent W_i8 cache + cached cublasLt layouts | engine/src/prefill/gemm.cu, gemm_ampere_i8.cuh | NOT APPLICABLE | ninfer 无 cublasLt、无 ampere_i8 int8 dense GEMM；W4A8 工作区是每次瞬态且 W_i8 常驻约 2× 权重 VRAM（task-5 §2.3）。 |
| 0781 | 3a0641e4f | cuda/qsa(q4_lite): FP16-H16 QSA block selection for sm_80+ | engine/src/kernels/cuda/qsa_select.cu, prefill.cpp | NOT APPLICABLE | ninfer indexer 为 BF16 MMA + FP32 全序精确 top-k，窗口 ≤256 行，Strata 的 pooled/steps/R/old_sel 数据面与 `active>=1024` 触发条件均不存在；FP16 分数会改选块质量门禁（task-5 §2.1、task-9 §5）。 |
| 0782 | b54356c76 | gfx11: keep HC_Q8 off by default on Windows gfx1101 | engine/src/core/native_dense.cpp | NOT APPLICABLE | 仅 `STRATA_Q4_LITE && _WIN32` 下 Windows HIP gfx1101；ninfer 无 HIP/Q8 HC 读路径。 |
| 0783 | 3b438cee5 | hip(q4_lite): F6/F25/F29, ByNeed coalescing, 16GB w16 reserve, rocBLAS, p1a/pp890 | pin_by_need_cap.hpp, hip_compat, gemm.cu, moe_fused_iq.cu, prefill.cpp, generate.cpp | NOT APPLICABLE | 内容为 HIP/ROCm/RDNA23/rocBLAS（`#if STRATA_Q4_LITE`）。ByNeed 范围合并只服务 Strata 的按需 host-pin 范围表；ninfer 主机 pin 是整层前缀/切片单次注册（`expert_cache.cpp:5411-5461`），无 `coalesce_by_need_ranges` 对应物。 |
| 0784 | 97666d912 | hy4_flash: dual SQ .strata + GGUF CUDA packaging | hy4flash_gguf/engine.cpp, terminal/**, tools/packaging/hy4/** | NOT APPLICABLE | hy4_flash 打包/选引擎。 |
| 0785 | edb51738c | fix(launch): warn and drop unknown --set names | terminal/strata_cli/launch/** | NOT APPLICABLE | Strata CLI Python。 |
| 0786 | 48445937c | vision: universal all-GPU dynamic elastic vision | dsv41/hy4flash/inkling2/ling32/nemochonk vision files | NOT APPLICABLE | 多引擎 vision。 |
| 0787 | db02747cb | fix(serve): keep unread queue waiters behind active conversations | terminal/serve/server.py, tests | NOT APPLICABLE | Strata Python serve 排队策略。 |
| 0788 | 5bc97dec8 | desktop/host: native Win32 bridge replaces PowerShell | app/desktop/**, app/host/** | NOT APPLICABLE | 桌面 app/host JS/Rust。 |
| 0789 | 1273b0a93 | fix(setup): preserve multi-GPU card dicts for Qwen4 GGUF installs | terminal/setup.py, terminal/tools/test_setup_qwen4.py | NOT APPLICABLE | 安装脚本 Python。 |
| 0790 | 0cce33d54 | fix(glimmer): use host_ram.total_physical_bytes for E12 SSD spill | engine/src/glimmer/glimmer_engine.cu, hip copy | NOT APPLICABLE | glimmer 专属。 |
| 0791 | a94d6c894 | nemochonk: HIP peer-pool for two-card starts | engine/src/nemochonk/** , terminal/** | NOT APPLICABLE | nemochonk HIP 双卡。 |
| 0792 | 4f139a8e2 | metal(q4_lite): propagate STRATA_Q4_LITE into Metal prelude | engine/metal/src/engine/geo.h | NOT APPLICABLE | Metal 专属。 |
| 0793 | 812713839 | metal: fix divergent barrier in gemv_fq8/mma | engine/metal/kernels/gemv.metal, tests | NOT APPLICABLE | Metal kernel。 |
| 0794 | 53f7726ff | metal: sort NaN below -Inf in qsa okey | engine/metal/kernels/qsa.metal, tests | NOT APPLICABLE | Metal kernel。 |
| 0795 | 90ff70db5 | fix(dsv41): guard CUDA-only set_tc_kernel helpers for Metal | engine/src/dsv41/ds4_iq.cu | NOT APPLICABLE | dsv41 Metal 编译适配。 |
| 0796 | 307f1399f | hy4_flash: fix SWA ring rewind and prefill borrow/chunk OOM | hy4flash_gguf/**, hy4_convcache.h, terminal/** | NOT APPLICABLE | hy4_flash 引擎 KV/借用/pool 逻辑。 |
| 0797 | 3c6f02830 | core(q4_lite): F3/F5/F10/F14/F19 null-expert, KV spill, SidePreserve, OOM backoff, 0-MiB guard | verify.cpp, iq_kernels.cu, kv_auto_spill.hpp, generate.cpp | CANDIDATE | 低优先，仅 WDDM 启动健壮性 F14/F19 可能相关：ninfer 启动 `cudaMemGetInfo` 得 0/失败直接抛（`model_instance.cpp:430-432`），无 50/100/200 ms 退避重试、无缩容后回升；F3 空专家守卫 ninfer 无对应失效模式（task-5 A24.1），F5/F10 为 Strata kv_auto_spill 与 side-request in-place 专用，不适用。建议归 wddm-pin/lead 评估，不急着排期。 |
| 0798 | 969406293 | metal: opt-in FP16 streaming MoE for GSQ-RCO | engine/metal/kernels/**, window.cpp | NOT APPLICABLE | Metal 专属。 |
| 0799 | 59142cc9f | nemochonk(sycl): 2-GPU layer split + --parallel + NCSY_PIPE_PP | engine/src/nemochonk/sycl/**, terminal/** | NOT APPLICABLE | SYCL/nemochonk。 |
| 0800 | 8e8464693 | metal: fix split MoE overlap with KQP + ROUTE_TAIL_SKIP | engine/metal/src/engine/stream.*, window.cpp | NOT APPLICABLE | Metal 专属。 |
| 0801 | b09785546 | test(qwen4-control): wire Qwen4 into release grid, L3 tests | terminal/tests/**, tools/release_grid/** | NOT APPLICABLE | Strata release grid 与 Python L3 测试，无引擎代码。 |
| 0802 | d7adb7c92 | metal(q4_lite): stream Qwen4 .strata experts in bounded arena | engine/metal/src/engine/prompt_chain.inc, sx_stream.h, window.cpp | NOT APPLICABLE | Metal 专属（ninfer 无 Metal 后端）。 |
| 0803 | 177e1136f | core(q4_lite): dead nv_defaults gate, --spec-min-p vs SPEC_COST, MTP OOM fallback, prefill-head-alias, direct-native, Win >100K chunk guard | nv_defaults.cpp, mtp.cpp, native_dense.cpp, prefill.cpp, generate.cpp | CANDIDATE | 低优先：仅 F21 长上下文 WDDM 防护可作 lead 参考——Windows WDDM CUDA >100K 上下文把自动 chunk 压到 2048。ninfer 并发已夹到 2048（`model_instance.cpp:6648-6658`），单请求仍用 4096（`:6620`）且 262K 实测可用，故仅建议观察 WDDM stall 后再加 env 门控；F20 MTP graph OOM 回退 ninfer 已有 try/catch→eager（`graphs.cpp:128-144,195-207`、`program.cpp:810`、`decode.cpp:158-163`）；F17 需 `--spec-min-p` 旋钮（ninfer 无）；F15/direct-native/prefill-head-alias 为 q4_lite native_dense/Strata 借用专用。 |
| 0804 | ee6c62248 | nemochonk(ncx): guard POSIX_FADV_DONTNEED for macOS Metal | engine/src/nemochonk/ncx/ncx_dmtp.inc, ncx_pack.cpp | NOT APPLICABLE | ncx/macOS。 |
| 0805 | d5cdd6355 | vision: universal all-GPU elastic policy in control and serve | terminal/serve/**, terminal/setup.py, terminal/strata_control/** | NOT APPLICABLE | Python 控制/服务层（flash_next untouched）。 |
| 0806 | 11203f8ae | serve(nemochonk): omit prompt tools on tool_choice='none' | terminal/serve/server.py, tests | NOT APPLICABLE | Strata Python serve。 |
| 0807 | 32177240b | metal(q4_lite): side-request prefix zero, F16 reserve, L14 experts | engine/metal/**, core/conversation_snapshot.cpp | NOT APPLICABLE | conversation_snapshot 改动仅在 `STRATA_GPU_METAL && STRATA_Q4_LITE` 分支；其余 Metal。 |
| 0808 | 6aaf841d8 | Eliminate Harness AMSI triggers, CLI fast-path, shell selector | app/desktop/**, app/host/** | NOT APPLICABLE | 桌面 app/host。 |
| 0809 | 215219d28 | launch(nemochonk): placeholder drafting='off' drops DMTP-5 | terminal/setup.py, launch/runner.py, tests | NOT APPLICABLE | Strata 启动器 Python。 |
| 0810 | 965ae966b | core/program(q4_lite): E9 wide suffix verify, E7 prefill yield, E12 cold-KV SSD spill, #8817 tight-VRAM restore guard | kv_lazy.hpp, lookup_default.hpp, batch_window_planner.hpp, kv_auto_spill.hpp, layer.cpp, verify.cpp, generate.cpp, prefill_yield.hpp | CANDIDATE | 低优先：#8817 为 Windows WDDM 防护——Verifier 实例化新 graph 前若 free <192 MiB 主动驱逐旧图，会话恢复前若任一卡 free <256 MiB 跳过（Strata verify.cpp/generate.cpp）；ninfer 无 `cudaMemGetInfo` 图前驱逐（`program/*.cpp` 0 命中），只有启动 headroom 定价与捕获失败回退 eager，疑似 WDDM Event 153/TDR 时可借鉴。E9 lookup 宽窗口（ninfer 无 lookup 草稿）、E7 prefill_yield 默认（Strata 混排专用）、E12 SSD spill（`#if Q4_LITE && __linux__`，Windows 编掉）均不适用。 |
| 0811 | b25b8b5c5 | fix(glimmer): raise E9 can_wide32 threshold to 18/20 | engine/src/glimmer/glimmer_suffix.hpp | NOT APPLICABLE | glimmer 专属。 |
| 0812 | 2b1c5a5f2 | Migrate Terminal Python PowerShell queries to native Win32 ctypes | terminal/**, app/host/tests/** | NOT APPLICABLE | 终端 Python/遥测。 |
| 0813 | 1df93868b | nemochonk: unify auto --kv-resident to 18% rule | ncx_main.cu, terminal/** | NOT APPLICABLE | nemochonk 专属。 |
| 0814 | 8a84bdd66 | hy4-flash: optional 33.2 GiB IQ4_NL Engram | terminal/setup.py, launch/**, hy4_gguf.py | NOT APPLICABLE | hy4_flash 启动/安装 Python。 |
| 0815 | 564d47050 | cuda/sm120_v3(q4_lite): mount Wave-3 Qwen4 headers + 30b settings + default-ON qwen4_sm120_ops | engine/include/strata/cuda/sm120_v3/**（38 files, +26071） | NOT APPLICABLE | 全部为 sm_120 Blackwell 隔离头文件与 `qwen4_sm120_ops`（`#if STRATA_Q4_LITE` + sm120 编译）；ninfer 构建 `NINFER_ARCH_SM89=1`，无此架构。 |
| 0816 | 0ac0f3436 | Fix Engines Refresh, Docker GPU_ROLES, install subtitle | app/host/**, terminal/**, tools/docker/** | NOT APPLICABLE | app/控制/打包。 |
| 0817 | 8bf4f2ffb | hy4-flash: Certified 132 B INT8 Indexer Pool | engine/src/hy4flash_gguf/indexer.cu, forward.cu | NOT APPLICABLE | hy4_flash 模型专属。 |
| 0818 | eb2dec219 | nemochonk(hip): guard CUDA-only k_topk_det_fast_nt | engine/src/nemochonk/ncx/ncx_dsa_prefill.cuh | NOT APPLICABLE | nemochonk HIP 编译。 |
| 0819 | 07bd4239d | Enable Mac NemoChonk Vision UI + local /api escape hatch | app/host/**, terminal/serve/nemochonk_*, terminal/strata_control/** | NOT APPLICABLE | Mac NemoChonk/桌面。 |
| 0820 | 3519b66e2 | nemochonk(metal): lower METAL_MIN_MACOS, Metal Vision, dead PSOs | engine/src/nemochonk/pack/metal/**, terminal/** | NOT APPLICABLE | Metal/nemochonk。 |
| 0821 | 4da5146d7 | perf(glimmer/hip): promote RDNA2 prefill/DP4A/taps | engine/src/glimmer/hip/** | NOT APPLICABLE | glimmer HIP gfx103x。 |
| 0822 | b1ce48275 | core(q4_lite): use WeightKind enum in native_dense split-tensor synthesis | engine/src/core/native_dense.cpp | NOT APPLICABLE | ninfer 无 `native_dense`（grep 0 命中）；仅 q4_lite direct-native 合成清理。 |
| 0823 | 2fd3943ee | hy4-flash: 3-zone tiered --kv-resident DSA gather + DFly slab + E12 DSA spill | engine/src/hy4flash_gguf/** | NOT APPLICABLE | hy4_flash 模型专属。 |
| 0824 | 4555830c1 | Fix wide chat column, Monitor layout, minimize-to-tray | app/desktop/**, app/host/** | NOT APPLICABLE | 桌面 UI。 |
| 0825 | f19fd5d8f | hip(q4_lite): guard R9700 WMMA dense/shared-expert against Q8_0 in-place | engine/src/kernels/cuda/dense_i8_tc.cu, shared_expert.cu | NOT APPLICABLE | 补丁在 `__HIPCC__`/`r9700_q4_*` 路径；ninfer 无 R9700/AIMD WMMA。 |
| 0826 | c31b266d8 | hy4flash: Wave-2 lossless speedups | engine/src/hy4flash_gguf/**（own/dfly_head_v3, mla_indexer_v2, dense_packed_hc_v2 等） | NOT APPLICABLE | hy4_flash 模型专属（含其自有 HC/DFly）；非 Qwen4 GDN/HC。 |
| 0827 | bd892c956 | fix(core,nemochonk): expose Verifier::refresh_slot_offsets, iterate NcxPack::tensors | engine/include/strata/core/verify.hpp, ncx_vision.cu | NOT APPLICABLE | 仅 `STRATA_Q4_LITE` BankedSlabs 刷新槽偏移（ninfer 无 BankedSlabs，task-5 §2.4）与 ncx vision。 |
| 0828 | d86dcd807 | Fix Win32 hardware timeout retry, registry guard, French NBSP, Monitor UI | app/host/**, terminal/serve/web/locales/fr.json | NOT APPLICABLE | 桌面/控制台 UI 与 host 硬件探测。 |
| 0829 | e860533fd | sycl(q4_lite): per-context pinned handoff staging | engine/sycl/src/core/verify.cpp, sycl/include | NOT APPLICABLE | SYCL 专属。 |
| 0830 | 6118c9c89 | hy4flash: isolated Blackwell Wave-3 sm120_v3 xl_sm120 IQ2/IQ3/IQ4_XS MoE | engine/include/strata/cuda/sm120_v3/**, hy4flash_gguf/own/** | NOT APPLICABLE | Blackwell sm_120 + hy4flash。 |
| 0831 | db595ca05 | sycl(q4_lite): keep GDN Wave-2 and Qwen4 Q8_1 quantizer consistent across verify widths | engine/sycl/** | NOT APPLICABLE | 仅 SYCL backend 的 GDN/Q8_1 一致性；无 CUDA 文件。 |
| 0832 | e3600a201 | sycl(q4_lite): F13 RoPE cache, F22 BF16 head, F24 Xe CAT/CCS timeout | engine/sycl/** | NOT APPLICABLE | SYCL 专属。 |
| 0833 | af58b0ee2 | hip(q4_lite): wire L7 calibrated STRP + refresh hip_spill_baseline | engine/src/program/generate.cpp, tools/hip_spill_baseline.json, packaging | NOT APPLICABLE | HIP 专用 STRP/spill 基线。 |
| 0834 | b7e22e6d2 | hy4flash: fix CUDA 12.8 build details | engine/src/hy4flash_gguf/**, tests | NOT APPLICABLE | hy4_flash 模型源码编译适配。 |
| 0835 | 18871951d | vision(nemochonk): expert-pool tail borrow + Host-RAM re-seed | engine/src/nemochonk/ncx/ncx_*.cu | NOT APPLICABLE | ncx vision。 |
| 0836 | 4eb9306ab | core(q4_lite): allow STRATA_EXPERT_CACHE_BANKED=1 diagnostic | engine/src/core/expert_cache.cpp | NOT APPLICABLE | 只对 BankedSlabs 生效；ninfer 无 BankedSlabs，VmmPool 已覆盖弹性语义（task-5 §2.4/§2.5）。 |
| 0837 | 7c41a6578 | hip(q4_lite): fabsf on signed Q4_0 V scales in Strix Halo WMMA prompt attention | engine/src/kernels/cuda/qsa_prompt_attn.cu | NOT APPLICABLE | 仅 `STRATA_Q4_LITE` 下 Strix Halo/HIP WMMA prompt attention 路径；ninfer 无 q4_0 WMMA prompt kernel。 |
| 0838 | e74dd5bce | nemochonk(ncx): ALL-GPU elastic vision, WDDM TDR & AMD reserve, PCI/UUID logs, host pin cleanup | engine/src/nemochonk/ncx/**, terminal/strata_control/nemochonk_family.py | NOT APPLICABLE | 全部在 ncx 引擎与 nemochonk 控制层；ninfer 无 ncx，WDDM 相关是 ncx vision 专用。 |
| 0839 | 71b5c0a56 | nemochonk(sycl): fix Arc Pro B70 DEVICE_LOST | engine/src/nemochonk/sycl/** | NOT APPLICABLE | SYCL/Arc 专属。 |
| 0840 | 6c8bef56e | nemochonk(sycl): adaptive decaying-heat VRAM expert cache | engine/src/nemochonk/sycl/** | NOT APPLICABLE | SYCL 专属。 |
| 0841 | 64c798ff2 | hy4_flash: Wave-2/3 silicon optimizations | engine/src/hy4flash_gguf/** | NOT APPLICABLE | hy4_flash 模型专属。 |
| 0842 | d539b6847 | cuda/defaults(q4_lite): sm120_v3 scratch pool + 0-env default-ON Tree-16 on >=20GB sm_86/sm_89 | nv_defaults.cpp, nv_defaults_test.cpp, qwen4_sm120_ops.cu, qwen4_sm120_bench.cpp | CANDIDATE | 高价值但被阻塞：`#ifdef STRATA_Q4_LITE` 下 sm_86/sm_89 显存 ≥20 GiB 默认 `STRATA_DF2_TREE16_CAL=1`（sm_120 不设）；ninfer 目前 `NINFER_DF2_TREE16_CAL` 默认关（`dflash2_tree16.h:40-55`），无默认项。待 Tree-16 verify/tree 模式接线（task-4/task-6）后由 lead 在 recipe 给 Windows Ada ≥20 GiB 加默认，并叠加 `04a7b45f8` 的自动门控。qwen4_sm120_ops 静态 scratch 池为 sm_120 Blackwell 专属，不适用。 |
| 0843 | 4c2cbea4d | hy4_flash: reject hc_transition_v2, E9 kv-resident gate, ActQ16, ConvCache3Tier | engine/src/hy4flash*/** | NOT APPLICABLE | hy4_flash 模型专属。 |
| 0844 | 77e512d65 | hy4flash: default args to k_router_topk_w32 for CUDA SQ build | engine/src/hy4flash/run/hy4_mtp.hip.h | NOT APPLICABLE | hy4flash 编译。 |
| 0845 | 1a012a361 | hy4_flash: DFly verify_exact uniform Q8_1 + E12 SSD prefill gather | engine/src/hy4flash_gguf/attention.cu, forward.cu | NOT APPLICABLE | hy4_flash 模型专属。 |
| 0846 | 720bfec88 | hy4_flash: disable graph capture on E12 SSD spill; uniform Q8_1 | engine/src/hy4flash_gguf/forward.cu | NOT APPLICABLE | hy4_flash 模型专属。 |
| 0847 | 98199f731 | nemochonk(cuda): Wave-3 sm120_v3 xl routed decode | engine/include/strata/cuda/sm120_v3/ncx/**, ncx_sm120_v3.cu | NOT APPLICABLE | Blackwell sm_120 + ncx。 |
| 0848 | 11bc60135 | nemochonk(ncx): E9 wide lossless suffix-copy verify up to T=32 | engine/src/nemochonk/ncx/** | NOT APPLICABLE | ncx 专属。 |
| 0849 | e8c6d7dcd | nemochonk(ncx): E12 DSA-indexed cold-KV SSD spill tier | engine/src/nemochonk/ncx/**, nc_unit_test.cpp | NOT APPLICABLE | ncx 专属。 |
| 0850 | dd4291f21 | Merge v0247/l3-qwen4-control into v0247/rc-integration | 集成分支合并（qwen4 control/serve/launch/tests） | NOT APPLICABLE | 合并提交；内容由 `b09785546` 及前面 chunk 的 qwen4-control 提交组成，均按各自提交判定。 |
| 0851 | 3296ea60d | Merge v0247/l1-av-app into v0247/rc-integration | 集成分支合并（app/host/terminal） | NOT APPLICABLE | 合并提交；内容为桌面/host/终端提交，已单独审计。 |
| 0852 | b4e71a8b3 | Merge v0247/l2-elastic-vision into v0247/rc-integration | 集成分支合并（vision + elastic expert cache） | NOT APPLICABLE | 合并提交；内容为 vision/verify/BankedSlabs（含 `4eb9306ab`）等，已单独审计。 |
| 0853 | 258814649 | Merge v0247/l4-qwen4-cuda into v0247/rc-integration | 集成分支合并（Qwen4 CUDA lane） | NOT APPLICABLE | 合并提交；内容为 `b2f155e9c`、`43a8c2095`、`3a0641e4f`、`238ad2d52`、`177e1136f`、`965ae966b`、`d539b6847` 等，均已在本表或前面 chunk 逐条审计，合并无新增改动。 |
| 0854 | b96c0a434 | Merge v0247/l5-qwen4-hip-metal-sycl into v0247/rc-integration | 集成分支合并（HIP/Metal/SYCL lane） | NOT APPLICABLE | 合并提交；内容为 `3b438cee5`、`4f139a8e2`、`812713839`、`53f7726ff`、`7c41a6578`、`d7adb7c92`、`32177240b` 等，均已审计。 |
| 0855 | f42d5ac2b | Merge v0247/l6-nemochonk into v0247/rc-integration | 集成分支合并（nemochonk） | NOT APPLICABLE | 合并提交；nemochonk 分支内容。 |
| 0856 | cf50907a2 | Merge v0247/l7-hy4-flash into v0247/rc-integration | 集成分支合并（hy4-flash） | NOT APPLICABLE | 合并提交；hy4_flash 分支内容。 |
| 0857 | 0bf90563e | Merge v0247/l8-ds4-glimmer-inkling into v0247/rc-integration | 集成分支合并（dsv41/glimmer/inkling） | NOT APPLICABLE | 合并提交；dsv41/glimmer/inkling 分支内容。 |
| 0858 | b1ec1900f | chore(rc-integration): dedup STRATA_Q4_LITE fence, AV guard | strata_geometry.cmake, kv_auto_spill.hpp, engine_component.py, host test | NOT APPLICABLE | 构建宏去重（`STRATA_Q4_LITE` 改由其它位置定义）、kv_auto_spill 宏清理、AV 测试/Windows 适配器脚本；无 ninfer 可移植逻辑。 |
| 0859 | 441332ec2 | fix(serve): pass intel=True to card_free_mib only for Intel | terminal/serve/server.py | NOT APPLICABLE | Strata Python serve 的 Intel 参数兼容。 |
| 0860 | b0b453b27 | fix(launch): preserve caller_detail in WEB_SETTINGS_KEYS, vision fence, tests | terminal/strata_cli/launch/catalog.py, runner.py, tests | NOT APPLICABLE | Strata CLI Python。 |
| 0861 | a07435d17 | sycl: fence Wave-3/Wave-4 Xe2 kernels strictly to q4_lite geometry | engine/sycl/CMakeLists.txt, qwen4_xe2_w3.hpp | NOT APPLICABLE | SYCL/Xe2 专属。 |
| 0862 | 1299b48b6 | dsv41(sycl): promote Xe2 Wave-4 prompt MoE, Q5_K verify GEMM, fused LM head | engine/src/dsv41/** , sycl/** | NOT APPLICABLE | dsv41 SYCL/Xe2 专属。 |
| 0863 | 561c4db04 | sycl(q4_lite): promote Xe2 Wave-4 fused LM head and fix F13 QsaState null | engine/sycl/** | NOT APPLICABLE | SYCL/Xe2 专属。 |
| 0864 | 30cc510d8 | sycl(q4_lite): declare Verifier::refresh_slot_offsets, BankedSlabs regrow | engine/sycl/** | NOT APPLICABLE | SYCL/BankedSlabs 专属。 |
| 0865 | 04a7b45f8 | v0.2.47 RC polish: P0 parity/stability, ALL-GPU elastic vision, launch plan speedup | generate.cpp, expert_cache.cpp, ncx/**, hy4flash/**, terminal/** 等 38 files | CANDIDATE | 与 `d539b6847` 配套的低优先门控：Qwen4（`STRATA_Q4_LITE && STRATA_RTX30_CUDA`）新增 `df2_tree16_cal_allowed()`——自动 `STRATA_DF2_TREE16_CAL` 在 `--draft-conf > 0` 或 `req_spec < 8` 时关闭，显式 env 仍生效（Strata generate.cpp:5531-5540, 19927 等）；ninfer 当前无 tree16 自动默认，落地 Tree-16 默认时必须一并实现此门控。其余 Qwen4 部分：Metal verify 窗口夹到 kWindowMaxT（Metal 专属）；≤12 GiB BankedSlabs 256 MiB 上限（ninfer 无 BankedSlabs）；ncx/hy4flash/vision/launch 均不适用。 |
| 0866 | 03bfd7fa6 | release: bump versions and manifest to v0.2.47 | 版本/文档/打包清单 31 files | NOT APPLICABLE | 纯发行版本号与文档。 |

## 给 lead 的去重与后续提示

1. **最高价值后续（已阻塞）**：`b2f155e9c` 的 Tree-16 剩余部分（tree verify/accept/sampler/graph，见 `dflash2-tree16-v0247-port.md` §3）→ 完成后按 `d539b6847` 给 Windows Ada sm_89 ≥20 GiB（RTX 4090）默认开 `NINFER_DF2_TREE16_CAL=1`，并加 `04a7b45f8` 的门控（`--draft-conf > 0` 或 `--spec < 8` 时关自动默认，显式 env 优先）。这三条不是新任务：`b2f155e9c` 归 task-4/task-6，默认+门控是它们的收尾项；在 tree mode 未接线前保持默认关，不要提前进 controller_recipe。
2. **低优先 WDDM 观察项（本段新增，非高价值）**：
   - `177e1136f` F21：Windows WDDM CUDA >100K 上下文自动 chunk 2048（Strata 称 >=4096 间歇 stall/fault）。ninfer 并发已夹 2048（`model_instance.cpp:6648-6658`，`NINFER_ALLOW_BIG_PREFILL_CHUNK=1` 可越过），单请求在 262K 实测用 4096；如 live 出现 WDDM stall 再考虑在 `model_instance.cpp` 增加 env 可覆盖的 >100K 限幅（需 lead/wddm-pin 改，非本任务写权限）。
   - `965ae966b` #8817：WDDM 低显存时 graph 实例化前主动驱逐（<192 MiB）与会话恢复前 <256 MiB 跳过；ninfer 捕获失败已能回退 eager（`graphs.cpp:128-144,195-207`、`program.cpp:810`、`decode.cpp:158-163`），但无主动驱逐/恢复门槛。仅当 Event 153/TDR 或恢复后 graph capture OOM 复现时排期。
   - `3c6f02830` F19/F14：启动 `cudaMemGetInfo` 瞬时 0/极低的退避重试（50/100/200 ms）与专家缓存缩容后回升；ninfer 当前 free==0 直接抛（`model_instance.cpp:430-432`）且只定价一次。低概率启动健壮性项。
3. **已有任务去重**：`43a8c2095` → task-9（仅算术核心/profile，kernel 未实现）；`fec7f23e7` → ALREADY COVERED；`238ad2d52`、`3a0641e4f`、`4eb9306ab` → task-5 已判不适用；`0765` 的 system-prompt checkpoint 概念在 ninfer 以显式 frontend `PromptCacheMarker`（LeadingInstructionBoundary/ToolBoundary）实现，非同一架构，不建议照搬。
4. **sm_120/Blackwell 专属**：`564d47050`、`98199f731`、`6118c9c89`、`d539b6847` 中 qwen4_sm120_ops 部分均为 sm_120 Wave-3；ninfer 当前只编 sm_89，不适用。

## 限制

- 未运行构建、单测、GPU 或任何运行时命令；未改 `src/`、`build-win/`、`release/`、live；未提交 commit。仅新增本文件。
- 对 hy4flash/glimmer/nemochonk(ncx/ncsy)/dsv41/SYCL/HIP/Metal/vision/app/Python serve/launch/打包/测试的提交，按 `git show --stat` 的实际变更路径判定为 NOT APPLICABLE，未逐行审阅其实现；这不影响与 ninfer（Qwen4 CUDA sm_89 Windows 引擎）无关的结论。
- 本段 3 个 WDDM 候选为代码阅读推断（对照 ninfer 现有启动 headroom、并发 chunk 夹取与 graph 回退），无新测量；若 lead 需要，可先让 wddm 相关任务在 4090/WDDM 下加只读计数（graph 实例化前 free 分布、启动 `cudaMemGetInfo` 0 值次数）再决定是否移植。
- 工作树有 task-9/10 等未提交改动（`qsa/**`、`draft.cpp`、`decode.cpp`、`startup.cpp`、`host_arena_budget.h` 等），引用的 ninfer 行号以 b5ff43ab7 加当前未提交内容为准，可能随后续提交漂移。
