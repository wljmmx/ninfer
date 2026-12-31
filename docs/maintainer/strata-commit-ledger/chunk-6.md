# Strata 提交逐条审计 — chunk-6（seq 546–654）

- 任务：`task-16`，只读审计 Strata v0.2.40（`715c2c3b1`）→ v0.2.47（`03bfd7fa6`）区间第 6 段。
- ninfer 基线：`H:\TeleAgentWorks\ninfer-4090-port\ninfer`，HEAD `b5ff43ab7`（审计期间工作树有 task-6..10 等的未提交改动；本任务未改/未构建/未跑 GPU/未提交）。
- 输入：`.temp/strata-audit/chunk-6.tsv`，109 个提交（seq 546–654，2026-12-27 04:07 → 2026-12-28 18:44）。
- 方法：对全部 109 个提交逐个执行 `git show --stat --format=fuller <hash>` 并读取完整 message + changed files；对 59 个触及 `engine/{src,include,cmake,tests}` 的提交逐个核对路径，再对其中可能跨引擎/通用的 0565、0559、0560、0573、0576、0584、0587、0588、0593、0594、0600、0630、0631、0635、0636、0641、0647、0648、0649、0650、0654 看定向 diff 或文件头，并对照 ninfer 现有实现（含 task-1..16 已做/在做的项）。
- 计数：**PORT 0；CANDIDATE 2；ALREADY COVERED 2；NOT APPLICABLE 105；合计 109 行**。

## 结论摘要

**本 chunk 没有可直接 PORT 的 Qwen4 CUDA 提交；有两个 sm_89 相关的候选（同源），以及两项已由 ninfer
等价覆盖。**

- chunk 的主体是 **Hy4.1-Flash（hy4flash_gguf / hy4flash）** 的独立内核与运行时提交（Hy4.1 专属 MLA/MoE/DFly2.1/
  Engram/Suffix-SAM/3-tier session/SSD store，覆盖 Apollo/Turing/Volta/Pascal/Ampere/Ada/Blackwell 与 HIP/SYCL/Metal），
  以及 **gui-reconcile / harness-b / goals-040** 应用层重构（0602–0629、0633–0634、0639、0644、0651、0653），
  再加 0546/0547 两个合并提交。ninfer 是 Qwen4-35B-A3B（CUDA sm_89，Windows/WDDM，QSA/GDN/DFlash2），
  这些路径没有对应实现——即便 0593 的 Ada sm_89 内核，也绑定 Hy4.1 的量化面与投影布局。
- **候选（CANDIDATE）**
  - `0593 de8e8dd1a`：`ada_fp8_prefill`（+ `ampere_sm86_moe_v2`、`slab_tierpool_v2`、`vhead_bitplane`）——
    Ada sm_89 的原生 **FP8 E4M3 prefill GEMM + 融合 MoE + 48 MiB L2 persistence + block-32 打包权重缓存**。
    是 chunk-6 唯一真正针对 RTX 4090/sm_89 的新内核模块；但它是 `strata::hy4_flash::ada_fp8`，只覆盖
    Hy4.1 GGUF 的 BF16/Q8_0 dense 与 IQ2_XXS/IQ2_S/Q2_K/Q3_K MoE（`ada_fp8_prefill.hpp:20-32`），ninfer 的
    Qwen4 UD-Q4_K_XL/Q4native 量化面（Q4_K/Q5_K/Q6_K）不直接覆盖；v0.2.47 中仅 opt-in
    （`STRATA_HY4_FLASH_ADA_FP8_DENSE` 默认 false，`engine.cpp:2921`、`mat.cu:217-223`）。
  - `0631 6fb77d43b`：`selective_dense_pp`（ARCH-19b）——sm_89 选择性 block-32 FP8 E4M3 128x128x64
    cp.async TC（≤96 MiB 复用 scratch、同层 sibling 共享一次 A 量化、48 MiB L2 persist）+ 敏感投影 allowlist；
    同样只覆盖 Hy4.1 dense（F32/F16/Q8_0/BF16/Q8_0_Packed，`selective_dense_pp.hpp:16-30`），opt-in
    （`STRATA_HY4_FLASH_SELECTIVE_DENSE_PP=1` 默认 OFF，`mat.cu:225-231`）。与 0593 是同一方向的
    「sm_89 FP8 预填」研究参考，**不是可直接搬的 Qwen4 kernel**。
- **已覆盖（ALREADY COVERED）**
  - `0588 6aa0bf15c`：Hy4.1 的 ARCH-15 三级会话卸载（VRAM↔Host RAM↔NVMe SSD、STHY4PK2 v2、会话 LRU）——
    ninfer 已有等价能力：QSA 真 KV 的 host tier + SSD backing（`src/ops/softmax_attention/qsa/kv_stream_host_tier.cpp`、
    `docs/maintainer/qsa-1m-host-tier-architecture.md`）、legacy KV 三级溢写
    （`docs/maintainer/kv-spill-legacy-three-tier-2026-12-31.md`）、state image + LMCache v2 会话保存
    （`docs/maintainer/task138-state-image-elasticity-and-lmcache-v2.md`、`task139-default-state-image-and-lmcache-v2.md`）。
    Hy4.1 的 STHY4PK2/会话格式不可移植。
  - `0650 e1c047ce7`：唯一与 ninfer 相关的是 hy4flash `forward.cu` 的 **D2 Windows stepped page-locking**
    （`VirtualAlloc + cudaHostRegister` 分步/整张量打包、层间交错最热优先、受 `~min(avail-12GiB, 29GiB)` 的
    Windows pin 上限与超时约束，`STRATA_HY4_FLASH_WIN_PIN_MAX_GIB/PIN_TIMEOUT_MS`）。ninfer task-1/7 已落地
    同源 Strata WDDM pin 语义：`src/runtime/engine/host_arena_budget.h:251-307`
    （`wddm_auto_pin_cap`/`host_pin_prefix_target`/`pin_slices_to_release_on_refusal`/`host_kv_budget_ceiling`）
    与 `src/models/common/text_arch/execution/host_expert_residency.h:115-140,1137-1151`（pinned 前缀、
    VirtualLock 工作集锁），无需再搬。其余为 Hy4.1 Engram/DFly/decode 调优，N/A。
- **易被主题关键词误判、实为不适用或已有等价的项**
  - `0576 2b4120a6f` 的通用头 `engine/include/strata/io/direct_io_queue.hpp`（IOCP/io_uring、双优先级
    demand>prefetch、`PrefetchVirtualMemory`/`MADV_WILLNEED`、`available_ram_bytes`、`SsdPrefillReadAhead`）：v0.2.47 中
    仅被 hy4flash HIP/SYCL 使用（`hy4_cpu_experts.cpp`、`sy_dfly_v3_turbo.hpp`）；ninfer 自己的
    `src/artifact/file_io.h` 已有 Windows `OVERLAPPED` + `FILE_FLAG_NO_BUFFERING` 直读、io_depth/lane 队列与超时
    （V13-AU，`:47-64,92-131`），PLE 另有 `ple/read_queue.h`，无需引入。
  - `0565 bf9489ff3` 的 Qwen4 部分是把 `STRATA_NATIVE_DENSE_ARENA` 默认 ON（`native_dense.cpp`、`dense_arena.hpp`，
    Strata 的 NativeDense `.strata` 读取器把矩阵打进一个 256B 对齐 arena，省约 200–300 MiB VRAM）：ninfer 的
    `.ninfer` q4native 走自有 artifact/binder，没有 Strata NativeDense 路径 → N/A；其余为 sm_120 `HC_BF16TC_SM120`
    默认（`fused_gr.cu` telemetry）、glimmer 与 nemochonk ncx 修复，N/A。
  - `0584 754765f8f` 的 `ElasticVmmKvArena`（Hy4.1 MLA KV 的 16K→131K 弹性 VMM、物理 chunk 借给 TierPool、
    VMM 不可用时 cudaMalloc 回退）：ninfer `VmmPool` 已提供稳定 VA + 段级 release/acquire（`src/core/vmm_pool.h:10-20,43-58`），
    且 KV 是 QSA rk4v4/streamed host tier，不是 Hy4.1 MLA KV 布局 → N/A（回退思路仅在未来非 VMM WDDM 目标时有参考价值）。
  - `0594 129b79b47`：Strata terminal 安装器的 Q4 C4 `--direct-native` 分片后缀与独立 PLE GGUF 回退
    （`terminal/setup.py`、`strata_control/qwen4_family.py`、`iq_pack.py`）。ninfer 不用该安装器；其转换器
    `tools/convert/gguf_qwen4exp.py` 已有自己的 GGUFSource split-set 打开（`:84-94`）与 PLE 表 attach（`:537-...`）。
    仅 `split_shards_complete` 的兄弟分片校验思路可作为工具健壮性参考，非引擎项。
  - `0570 7258ffc87` / `0581 21b94eb07` / `0587 a2814ef3f` 的 DFly2.1 tree、CostLearner、2-tier head、
    Suffix-SAM：全是 Hy4.1 草稿/词表机制，不是 Qwen4 DFlash2/MTP；Qwen4 的 Tree-16 与 MTP 2-tier 已分别由
    task-4（`b2f155e9c`/`d539b6847`）、task-3（`009bb3212` 的 MTP_2TIER_VOCAB）覆盖。
- 给 lead：本 chunk 无需新增 Qwen4 移植任务；若对 0593/0631 的 sm_89 FP8 预填感兴趣，建议单列一个
  「仅评估」小项（先确认 ninfer Q4_K/Q5_K/Q6_K 量化面扩展到 FP8 的成本与 Golden-36 类质量门禁），不要直接搬
  Hy4.1 模块。0548/0549/0551/0552/0558/0602–0629/0633–0634/0639/0644/0651/0653 等 app/control/UI/测试提交
  与 0546/0547 合并提交同属明确不适用。

## 逐提交账本（109 行）

| seq | hash | subject（短） | 关键变更路径 | 结论 | 证据 / 理由 |
|---|---|---|---|---|---|
| 0546 | 1ba85d436 | merge: ecfd90fba → v0245/rc-integration | engine/src/nemochonk/ncx/{ncx_kv_stream.hpp,ncx_kvarena.hpp,ncx_main.cu,ncx_serve.inc}, nemochonk/sycl/ncsy/* | NOT APPLICABLE | 合并提交，仅 NemoChonk NCX/NCSY KV stream/kvarena；ninfer 无 nemochonk 引擎。 |
| 0547 | 73410943f | merge: d3d8fa847 → v0245/rc-integration | engine/src/hy4flash/run/{hy4_gguf_quant.hip.h,skmoe.hip.h,test_hy41_gsq_rco.hip.cpp} | NOT APPLICABLE | 合并提交，仅 Hy4.1-Flash HIP GGUF quant/Super-MoE；ninfer 为 Qwen4 CUDA。 |
| 0548 | db76a8131 | control: ModelScope mirrors/HF_ENDPOINT/source order | terminal/setup.py, terminal/strata_control/pictures.py, terminal/tools/download_source.py, terminal/tests/* | NOT APPLICABLE | 安装/下载源与镜像；非推理引擎。 |
| 0549 | 3c4a326dd | downloads: mirrors/drafters/vision/Windows proxy | app/desktop/src-tauri/{main.rs,updater.rs}, app/host/server/{image-models.mjs,native-control.mjs}, terminal/strata_control/download_files.py, terminal/setup.py | NOT APPLICABLE | 桌面端更新/代理与下载硬化。 |
| 0550 | 22312a6a8 | hy4 catalog + 4-backend Q8 Vision | app/host/server/hy4.mjs, app/host/src/lib/native*.ts, engine/src/hy4flash/run/{hy4_vision.h,hy4_vision.hip.h}, hy4flash/sycl/sy_vision*.h, hy4flash_gguf/vision_cpu.cpp, terminal/data/hy4-sources.json | NOT APPLICABLE | Hy4.1-Flash 目录/启动 + Hy4.1 Q8 视觉；引擎改动全为 hy4flash 视觉。 |
| 0551 | 0d9268d04 | setup: tail read1 256KiB / drafting_fetch hosts | terminal/setup.py, terminal/strata_control/drafting_fetch.py | NOT APPLICABLE | 安装器写合并与模型主机过滤。 |
| 0552 | 89e17564d | Hy4 version notes + Qwen4/MCP fixtures | app/host/src/{components/VersionPicker.tsx,lib/native-catalog.ts}, app/host/tests/hy4-gguf.test.mjs, terminal/tools/test_qwen4_gsq_rco.py, test_strata_mcp.py | NOT APPLICABLE | 仅版本说明与测试夹具（含 Qwen4 夹具文案），非引擎。 |
| 0553 | a21f7c2ef | hy4-cuda layer-major staging guard | engine/src/hy4flash_gguf/forward.cu | NOT APPLICABLE | Hy4.1 layer-major staging 的未加载 dense/draft VRAM 守卫（11–16 GB）。 |
| 0554 | c4d690f1b | hy4-cuda cold dense/indexer accounting, auto Q8_0 KV | engine/src/hy4flash_gguf/{engine.cpp,forward.cu} | NOT APPLICABLE | Hy4.1 层主/ring 显存账目与 Q8_0 KV 自动策略（≤18 GB）。 |
| 0555 | a41fffffb | hy4-hip Linux hipHostRegister cap | engine/src/hy4flash/run/hy4_graph.hip.h | NOT APPLICABLE | AMDGPU TTM pages_limit/cgroup 上限，HIP/Linux；ninfer 为 CUDA/WDDM。 |
| 0556 | f3c61c458 | hy4-cuda dfly scratch + 11–16GB tier headroom | engine/src/hy4flash_gguf/{engine.cpp,forward.cu} | NOT APPLICABLE | Hy4.1 serve DFly bind scratch 与 tier 预留。 |
| 0557 | 86585d339 | hy4-cuda Linux MemAvailable/cgroup UMA | engine/src/hy4flash_gguf/{engine.cpp,forward.cu,own/device.hpp} | NOT APPLICABLE | Linux 内存查询（DGX Spark GB10 UMA）。 |
| 0558 | 485274bb2 | hy4 template/thinking levels + rename pin | app/host/server/agent/*, app/host/server/hy4.mjs, app/host/src/components/ComposerControls.tsx, terminal/serve/*, terminal/strata_cli/* | NOT APPLICABLE | Hy4.1 聊天模板/思考档位与 UI/CLI。 |
| 0559 | 9792a8f23 | SsdExpertStore kMaxClasses 8→32 | engine/include/strata/hy4flash_gguf/ssd_store.hpp, engine/src/hy4flash_gguf/forward.cu | NOT APPLICABLE | Hy4.1 GSQ-RCO mixed-quant SSD 专家类别表上限；ninfer 无 SsdExpertStore/该类别表（artifact + expert_cache 体系）。 |
| 0560 | 23a8efa33 | hy4flash_gguf defaults/CPU_WORKERS/telemetry | engine/include/strata/hy4flash_gguf/forward.hpp, engine/src/hy4flash_gguf/{attention.cu,engine.cpp,forward.cu,mtp.cu,prefill_moe.cu,serve.cpp} | NOT APPLICABLE | Hy4.1 运行时默认、CPU_WORKERS=0 与 Hy4.1 MTP/prefill。 |
| 0561 | e05eec5fb | hy4 prefill chunk 4096 on 80–96GB | engine/src/hy4flash_gguf/forward.cu | NOT APPLICABLE | 仅 Hy4.1 大显存默认 chunk；ninfer chunk 由自有 recipe 管理（4096）。 |
| 0562 | 1bc5e4271 | hy4 auto_pring alloc/free thrash | engine/src/hy4flash_gguf/forward.cu | NOT APPLICABLE | Hy4.1 prefill ring 生命周期。 |
| 0563 | bcdd2371e | hy4 HIP auto Q8_0 VRAM KV ≥64K | engine/src/hy4flash/run/{hy4_gpu_model.hip.h,hy4_kv_resident.h} | NOT APPLICABLE | Hy4.1 HIP KV 默认选择。 |
| 0564 | 2d4c9b181 | sycl(b70) Wave-3 defaults/telemetry | engine/src/nemochonk/sycl/ncsy/*, engine/sycl/src/{core/*,kernels/xe2/*,prefill/prefill.cpp,program/generate.cpp}, include/strata/kernels/qwen4_xe2_w3.hpp | NOT APPLICABLE | 全部 SYCL/Xe2（Qwen4 SYCL + NCSY），无 CUDA 文件；ninfer 为 sm_89 CUDA。 |
| 0565 | bf9489ff3 | v0.2.45 defaults: Qwen4 NATIVE_DENSE_ARENA, sm120 HC_BF16TC, ncx/glimmer | engine/include/strata/core/dense_arena.hpp, engine/src/core/{native_dense.cpp,nv_defaults.cpp,dense_arena_test.cpp}, engine/src/kernels/cuda/fused_gr.cu, glimmer/*, nemochonk/ncx/ncx_main.cu | NOT APPLICABLE | Qwen4 部分是 Strata NativeDense（`.strata` native dense 读取器）把矩阵打进单 arena 的默认 ON（`native_dense.cpp:336,487-...` 省 ~200–300 MiB）；ninfer 的 `.ninfer` q4native 权重走自有 artifact/binder，无 NativeDense 路径。其余：sm_120 `HC_BF16TC_SM120` 默认（仅 sm_120）+ telemetry、glimmer P0-3、ncx P0-2，均不适用。 |
| 0566 | 920e6f142 | hy4 Turing ASYNC_SHARED_STREAM guard | engine/src/hy4flash_gguf/{engine.cpp,forward.cu} | NOT APPLICABLE | sm_75 Hy4.1 图 mailbox 死锁守卫。 |
| 0567 | 5325e4975 | metal(hy4flash) v2 UMA/MPP/GPU-route/indexer | engine/metal/src/hy4flash_gguf/{msl/*,resident_uma_v2.*}, engine/metal/tests/hy4_metal_v2_test.cpp | NOT APPLICABLE | Metal 专属 Hy4.1。 |
| 0568 | fd0333a28 | hy4 Turing sm_75 INT8 TC + Volta sm_70 HMMA | engine/src/hy4flash_gguf/{own/mla_hmma_legacy.*,pgemm/pgemm_tc_legacy.*}, engine/tests/hy4flash_gguf/tc_legacy_test.cu | NOT APPLICABLE | sm_70/75 Hy4.1 MLA/MoE prefill kernel；与 sm_89 ninfer 无关。 |
| 0569 | fef18930a | hy4 fused MoE v2 INT8 TC + sm_120a MXFP8 | engine/src/hy4flash_gguf/pgemm/{fused_moe_v2.cu,fused_moe_v2.cuh,moe_mxfp8_sm120.cu}, engine/tests/hy4flash_gguf/fused_moe_v2_test.cu | NOT APPLICABLE | Hy4.1 GGUF MoE v2；MXFP8 仅 sm_120a。 |
| 0570 | 7258ffc87 | hy4 CPU GU/NEON/DFly2.1 tree/Suffix-SAM/CostLearner/cache_complement | engine/include/strata/hy4flash_gguf/{cache_complement.hpp,cost_learner.hpp,dfly_tree.hpp,suffix_sam.hpp}, engine/src/hy4flash_gguf/cpu/*, tests/hy4flash_gguf/cpu_dfly_v2_test.cpp | NOT APPLICABLE | 全部 `hy4flash_gguf` 命名空间、Hy4.1 专属（DFly2.1 非 Qwen4 DFlash2；CostLearner 是 Hy4.1 草稿策略，与 task-3/8 的 Qwen4 MTP 无关）。 |
| 0571 | 7e1b799c4 | hy4 CUDA verify_dedup_v2/smem_iq/2-tier head/W8A8 dense | engine/src/hy4flash_gguf/{own/verify_dedup_v2.*,own/bf16_gemv_r4.*,own/iq_smem_codebooks.cuh,pgemm/dense_bf16_w8a8.*}, tests | NOT APPLICABLE | Hy4.1 专属 verify/head/dense；其「2-tier head」≠ MTP_2TIER_VOCAB（后者 Qwen4 已由 task-3 处理）。 |
| 0572 | 3cce6b084 | hy4 HIP BM=128 WMMA/sdot4 verify/Q8_0 MLA | engine/src/hy4flash/run/{hy4_sdot4_verify.hip.h,hy4_suffix_sam.hip.h,hy4_wmma128_gguf.hip.h,hy4_wmma_indexer.hip.h,test_hy4_hip_v2.hip.cpp} | NOT APPLICABLE | HIP 专属 Hy4.1。 |
| 0573 | d427d5b30 | hy4 CUDA turbo prefill/decode/Super-MoE/indexer/dfly + hy4_flash.py | engine/src/hy4flash_gguf/{forward.cu,indexer.cu,prefill_moe.cu,dfly_policy.cpp,dfly_loop.cpp,pgemm/prompt_gemm.cu,engine.cpp,device_loop.inc,window_supply.inc,serve.cpp}, engine/include/strata/hy4flash_gguf/*, terminal/strata_control/hy4_flash.py | NOT APPLICABLE | Hy4.1 专属 prefill/indexer/DFly 与 Hy4 控制脚本。 |
| 0574 | 51fb118c2 | hy4 SYCL Xe2 ESIMD MoE v2/L0 copy engine | engine/src/hy4flash/sycl/{sy_esimd_mla_q8.dp.*,sy_esimd_moe_v2.dp.*,sy_l0_copy_engine.*,test_hy4_sycl_v2.dp.cpp} | NOT APPLICABLE | SYCL/Xe2 专属。 |
| 0575 | 4a8447110 | hy4 MoE expert mask/router profiler/SCORE | engine/include/strata/hy4flash_gguf/{expert_mask.hpp,expert_stats.hpp}, engine/src/hy4flash_gguf/own/expert_mask_ops.*, tests | NOT APPLICABLE | Hy4.1 可选专家掩码/路由统计（--expert-mask/--expert-stats-out）。 |
| 0576 | 2b4120a6f | hy4 ARCH-2/3/5/8/9 + strata::io::DirectIoQueue | engine/include/strata/io/direct_io_queue.hpp, engine/include/strata/hy4flash_gguf/{engram_prefetch_v2.hpp,ep2_latent_split.hpp,zipf_profile.hpp}, hy4flash_gguf/own/{dense_packed_hc_v2.*,mla_indexer_v2.*} | NOT APPLICABLE | 其余模块为 hy4flash 专属；唯一通用头 DirectIoQueue 在 v0.2.47 仅被 hy4flash HIP/SYCL 使用（`hy4_cpu_experts.cpp`、`sy_dfly_v3_turbo.hpp`）。ninfer `src/artifact/file_io.h` 已有 Windows OVERLAPPED + NO_BUFFERING 直读、io_depth/lane 队列与超时（`:47-64,92-131`），PLE 另有 `ple/read_queue.h`，无需 IOCP/io_uring 重写。 |
| 0577 | c059f7070 | hy4 HIP compact worklists/BM=64 WMMA/split-occ verify | engine/src/hy4flash/run/{hy4_gguf_quant.hip.h,hy4_gpu_model.hip.h,hy4_graph.hip.h,hy4_main.hip.cpp,hy4_serve.hip.h,hy4_spec.hip.h,mla_attn.hip.cpp} | NOT APPLICABLE | HIP 专属 Hy4.1。 |
| 0578 | 902e1234c | hy4 vision prefill cap + borrow_failed | engine/src/hy4flash_gguf/{forward.cu,serve.cpp} | NOT APPLICABLE | Hy4.1 serve 视觉 chunk/会话借出失败修复。 |
| 0579 | e8205fbfa | metal hy4 M1–M4 MPP fallback/TK64/UMA | engine/metal/src/hy4flash_gguf/* (19) | NOT APPLICABLE | Metal 专属。 |
| 0580 | 98928754c | hy4 CUDA W1 prefill turbo | engine/include/strata/hy4flash_gguf/{mat.hpp,prefill_moe.hpp,arch_tuning.hpp}, engine/src/hy4flash_gguf/{attention.cu,engine.cpp,forward.cu,mat.cu,pgemm/fused_moe_v2.*,pgemm/moe_mxfp8_sm120.cu,prefill_moe.cu}, cmake | NOT APPLICABLE | Hy4.1 GGUF prefill（fused_moe_v2 100% quant/dense BF16/legacy TC）。 |
| 0581 | 21b94eb07 | hy4 CUDA W2 decode/verify/CPU/DFly | engine/src/hy4flash_gguf/{attention.cu,cpu/*,cpu_experts.cpp,dfly.cu,dfly_loop.cpp,engine.cpp,forward.cu,own/decode_*.cu,own/verify_dedup_v2.cu,window_kernels.inc}, engine/include/strata/hy4flash_gguf/{forward.hpp,dfly_loop.hpp,cpu/native_expert.hpp} | NOT APPLICABLE | Hy4.1 专属解码/验证/CPU GU/DFly。 |
| 0582 | f48639ff1 | hy4 CUDA W3 partial-offload/Engram/route-prior/vision | engine/include/strata/hy4flash_gguf/{attention.hpp,engram.hpp,forward.hpp,own.hpp,window.hpp,expert_heat.hpp}, engine/src/hy4flash_gguf/{attention.cu,engine.cpp,engram_layer.cu,forward.cu,own/router.cu,serve.cpp,window_*.inc} | NOT APPLICABLE | Hy4.1 专属部分卸载/Engram/视觉。 |
| 0583 | 7a259ebb1 | hy4 SYCL A1/A5/A7 | engine/src/hy4flash/sycl/{sy_common.h,sy_gguf_experts.*,sy_graph.h,sy_main.cpp,sy_model.h,test_hy4_sycl_v2.dp.cpp} | NOT APPLICABLE | SYCL 专属。 |
| 0584 | 754765f8f | hy4 CUDA C7–C11 (Elastic VMM KV, CondGraph, sm120a, OverlappedMoe, WideVerify) | engine/include/strata/hy4flash_gguf/{kv_vmm_elastic.hpp,dfly_cond_graph.hpp,moe_tma_fp4_sm120.hpp,overlapped_moe_v2.hpp,wide_verify_w32.hpp}, engine/src/hy4flash_gguf/{kv_vmm_elastic.cu,dfly_cond_graph.cu,own/*,pgemm/moe_tma_fp4_sm120.cu} | NOT APPLICABLE | 绑定 Hy4.1 MLA KV/DFly/sm_120a；稳定 VA 的弹性 VMM 性质 ninfer `VmmPool` 已有（`vmm_pool.h:10-20,43-58`），FP8 MLA KV 与 QSA rk4v4 不同，WideVerify W=32 为 Hy4.1 验证。 |
| 0585 | 9c1296264 | hy4 HIP H1 WMMA128 prefill/128K indexer/Q8 MLA | engine/src/hy4flash/run/{hy4_dfly2.hip.h,hy4_graph.hip.h,hy4_kernels.hip.h,hy4_main.hip.cpp,hy4_serve.hip.h,hy4_wmma128_gguf.hip.h,hy4_wmma_indexer.hip.h,...} | NOT APPLICABLE | HIP 专属 Hy4.1。 |
| 0586 | f01cc2d9f | hy4 HIP H2 decode/verify/Suffix-SAM/DirectIoQueue | engine/src/hy4flash/run/{hy4_cpu_experts.cpp,hy4_dfly2.hip.h,hy4_engram.cpp,hy4_gguf_quant.hip.h,hy4_gpu_model.hip.h,hy4_graph.hip.h,hy4_kernels.hip.h,...} | NOT APPLICABLE | HIP 专属（DirectIoQueue 仅在此被 HIP CPU experts 使用）。 |
| 0587 | a2814ef3f | hy4 DFly2.1 Hybrid IQ4_NL + Head Turbo v3 | engine/include/strata/hy4flash_gguf/{dfly.hpp,dfly_loop.hpp,dfly_policy.hpp,dfly_slim.hpp}, engine/src/hy4flash_gguf/{dfly.cu,dfly_loop.cpp,dfly_policy.cpp,own/dfly_head_v3.*}, cmake, tests | NOT APPLICABLE | Hy4.1 DFly2.1（非 Qwen4 DFlash2；task-4 已覆盖 DFlash2 Tree-16）；head 为 Hy4.1 词表，sm_89 0-spill 也仅该模型。 |
| 0588 | 6aa0bf15c | hy4 ARCH-15 3-tier session offloading default-ON | engine/include/strata/hy4flash_gguf/{session_3tier.hpp,session_disk.hpp,conversation_cache.hpp,serve.hpp}, engine/src/hy4flash_gguf/{conversation_cache.cpp,engine.cpp,serve.cpp}, terminal/serve/hy4_kind.py, terminal/strata_control/hy4_flash.py | ALREADY COVERED | 能力等价：ninfer 已有 QSA 真 KV host tier + SSD backing（`kv_stream_host_tier.cpp`、`docs/maintainer/qsa-1m-host-tier-architecture.md`）、legacy KV 三级溢写（`docs/maintainer/kv-spill-legacy-three-tier-2026-12-31.md`）、LMCache v2/state image 会话保存（task138/139 文档）。STHY4PK2/会话格式与 Hy4.1 耦合，不移植。 |
| 0589 | 66a008c1e | hy4 HIP ARCH-15 stage 2 | engine/src/hy4flash/run/{hy4_convcache_3tier.h,hy4_main.hip.cpp,hy4_serve.hip.h} | NOT APPLICABLE | HIP 接入三级会话（同为 Hy4.1）。 |
| 0590 | 43d50bf66 | hy4 Volta/Turing MoE v2 + HMMA indexer | engine/include/strata/hy4flash_gguf/{fused_moe_legacy_v2.hpp,indexer_hmma_legacy.hpp}, engine/src/hy4flash_gguf/{own/indexer_hmma_legacy.cu,pgemm/fused_moe_legacy_v2.cu}, tests | NOT APPLICABLE | sm_70/75 Hy4.1。 |
| 0591 | 29505004a | hy4 Pascal sm_61 dp4a / sm_60 FP16x2 | engine/include/strata/hy4flash_gguf/{pascal_dp4a_moe.hpp,pascal_sm60_hfma2.hpp,pascal_sm61_decode_mla.hpp}, engine/src/hy4flash_gguf/{own/pascal_sm61_decode_mla.cu,pgemm/pascal_dp4a_moe.cu,pgemm/pascal_sm60_hfma2.cu} | NOT APPLICABLE | sm_60/61 Hy4.1。 |
| 0592 | 6fc0a6d00 | metal hy4 v2 wire | engine/metal/src/hy4flash_gguf/* (17) | NOT APPLICABLE | Metal 专属。 |
| 0593 | de8e8dd1a | hy4 Ampere sm_86 + Ada sm_89 Phase B modules | engine/include/strata/hy4flash_gguf/{ada_fp8_prefill.hpp,ampere_sm86_moe_v2.hpp,slab_tierpool_v2.hpp,vhead_bitplane.hpp}, engine/src/hy4flash_gguf/{pgemm/ada_fp8_prefill.cu,pgemm/ampere_sm86_moe_v2.cu,own/slab_tierpool_v2.cu,own/vhead_bitplane.cu}, tests | CANDIDATE | Ada sm_89 原生 FP8 E4M3 prefill GEMM + 融合 MoE（`mma.sync.m16n8k32` f32/块-32 f16 累加）+ 48 MiB L2 persistence（`cudaAccessPolicyWindow`）+ block-32 打包 FP8 权重缓存（`kTypeFP8_B32=108`）：`ada_fp8_prefill.hpp:1-45`、1772 行 kernel。是 chunk-6 唯一针对 RTX 4090/sm_89 的新预填内核，可作 ninfer sm_89 预填研究方向；但只覆盖 Hy4.1 量化面（BF16/Q8_0 dense、IQ2_XXS/IQ2_S/Q2_K/Q3_K MoE），不含 Q4_K/Q5_K/Q6_K，且 v0.2.47 仅 opt-in（`STRATA_HY4_FLASH_ADA_FP8_DENSE` 默认 false，`engine.cpp:2921`、`mat.cu:217-223`；Golden-36 KLD 门禁在头文件定义）→ 不直接移植。 |
| 0594 | 129b79b47 | qwen4 install: C4 --direct-native suffixes + standalone PLE fallback | terminal/setup.py, terminal/strata_control/qwen4_family.py, terminal/tools/iq_pack.py, terminal/tests/terminal/test_v0245_q4_ctrl_serve_round2.py | NOT APPLICABLE | Strata terminal 安装器修复（`split_shards_complete` 兄弟分片校验、独立 PLE GGUF 如 ngram-BF16 回退 trunk40、`iq_pack._skip_direct_native` 合并张量后缀）。ninfer 不用 C4 安装器；其转换器 `tools/convert/gguf_qwen4exp.py` 已有自己的 GGUFSource split-set 与 PLE attach（`:84-94,537-...`）。分片校验思路可作 ninfer 工具健壮性参考，非引擎项。 |
| 0595 | 3cbe813ad | hy4 SYCL ARCH-18 stage1 | engine/src/hy4flash/sycl/{sy_dfly_v3_turbo.hpp,sy_esimd_moe_decode_v3.dp.*,sy_vasync_tierpool_v3.hpp,sy_xe2_mla_xmx_v3.dp.*,test_hy4_sycl_v3_opt2.dp.cpp} | NOT APPLICABLE | SYCL 专属。 |
| 0596 | 857a13d79 | hy4 SYCL Xe2 raw-GGUF wire | engine/src/hy4flash/sycl/* (16), CMakeLists.txt | NOT APPLICABLE | SYCL 专属。 |
| 0597 | 3ed6e8c6f | hy4 Bucket B/Blackwell C1–C6/14 arch tuning/Phase A | engine/cmake/hy4_flash_gguf.cmake, engine/include/strata/hy4flash_gguf/* (10+), engine/src/hy4flash_gguf/{attention.cu,dfly_loop.cpp,engine.cpp,engram_io.cpp,forward.cu,ihc.cu,indexer.cu,kv_cache.cu,mat.cu,own/*,pgemm/*,prefill_moe.cu,serve.cpp}, tests | NOT APPLICABLE | Hy4.1 架构调优（AdaHigh/Mid/Tight 等 14 档是 Hy4.1 ArchTuning）+ Hy4.1 模块接线；sm_86 W8A8=OFF 等是其模型约束。 |
| 0598 | 01a132922 | metal hy4 v3 modules | engine/metal/src/hy4flash_gguf/{hy4_dfly_v3_metal.hpp,msl/*}, engine/metal/tests/hy4_metal_v3_opt2_test.cpp | NOT APPLICABLE | Metal 专属。 |
| 0599 | 625f94bd9 | metal hy4 v3 wire | engine/metal/{CMakeLists.txt,src/hy4flash_gguf/*}, engine/metal/tests/* | NOT APPLICABLE | Metal 专属。 |
| 0600 | d3c1f17cb | hy4 Blackwell C7–C11 wiring | engine/include/strata/hy4flash_gguf/{dfly_cond_graph.hpp,dfly_loop.hpp,forward.hpp,kv_cache.hpp,kv_vmm_elastic.hpp,overlapped_moe_v2.hpp,wide_verify_w32.hpp,window.hpp}, engine/src/hy4flash_gguf/{attention.cu,dfly_cond_graph.cu,dfly_loop.cpp,engine.cpp,forward.cu,head.cu,kv_cache.cu,kv_vmm_elastic.cu,mat.cu,own/*,pgemm/moe_tma_fp4_sm120.cu,prefill_moe.cu,window_*.inc}, cmake | NOT APPLICABLE | ElasticVmmKvArena/DFly CondGraph/WideVerify/零门铃 Tier-0 均 Hy4.1 专属 + sm_120；ninfer 稳定 VA 弹性由 VmmPool 提供，Qwen4 无此 MLA KV/验证结构。 |
| 0601 | 098a00945 | hy4 SYCL ARCH-18 wire | engine/src/hy4flash/sycl/* (19), cmake | NOT APPLICABLE | SYCL 专属。 |
| 0602 | 1939b9ff2 | harness-a pin/prune Harness 0.4.0 | app/desktop/harness-pin.json, app/desktop/scripts/harness-*.mjs, tools/packaging/*, tools/test_check_harness_bundle.py | NOT APPLICABLE | 桌面应用 Harness 打包/补丁。 |
| 0603 | 760613368 | harness-a unused rows/rmSync | app/host/server/agent/*, app/host/server/safe-rm.mjs, app/host/server/index.mjs | NOT APPLICABLE | 应用 host/agent（Harness 运行时）。 |
| 0604 | fbbb645fd | tests Harness 0.4.0 pin/patches/packaging | app/host/tests/*, fixtures (33) | NOT APPLICABLE | 应用测试/夹具。 |
| 0605 | feeeab540 | gui SQLite chat library | app/host/scripts/chat-storage.mjs, app/host/server/{chat-library*.mjs,chat-migration.mjs,chat-search.mjs,chat-sql.mjs,chat-store.mjs} | NOT APPLICABLE | 应用 host 聊天存储。 |
| 0606 | ccb8b66d1 | gui tool calls/memory/session ownership | app/host/server/agent/* (32) | NOT APPLICABLE | 应用 host/agent 协议。 |
| 0607 | 6775d7332 | gui model lifecycle/engine library/downloads | app/host/** (93) | NOT APPLICABLE | 应用 host UI/库。 |
| 0608 | 7d4bcef99 | gui catalogs/Hy4.1 hints | app/host/src/locales/*, app/host/** (130) | NOT APPLICABLE | 应用目录/本地化。 |
| 0609 | 5543a38cb | gui redesigned interface on 0.2.45 store | app/host/** (334: index.html, public/*, src/*) | NOT APPLICABLE | 前端资源/界面。 |
| 0610 | f50c66c40 | gui tray/update recovery | app/desktop/** (14) | NOT APPLICABLE | 桌面壳。 |
| 0611 | a5179db71 | tests redesigned host/interface | app/host/tests/* (282) | NOT APPLICABLE | 应用测试。 |
| 0612 | cb3e8186c | gui interface notes | app/host/docs/* (3) | NOT APPLICABLE | 应用文档。 |
| 0613 | 348e88160 | gui engine page w/o version policy | app/host/server/engine-library.mjs, app/host/src/components/SettingsEngine.tsx, app/host/tests/{engine-policy,engine-tab}.test.mjs | NOT APPLICABLE | 应用 host UI。 |
| 0614 | 3630d421c | gui Control readiness/download source | terminal/strata_control/{local_readiness.py,download_files.py,download_service.py,models.py}, terminal/serve/{glimmer_kind.py,server.py}, terminal/strata_cli/downloads_cmd.py | NOT APPLICABLE | 控制层下载/就绪界面。 |
| 0615 | f281d0246 | harness-b window secret/backtick folders | app/desktop/harness-pin.json, app/desktop/scripts/harness-shell-command.mjs, app/desktop/src-tauri/src/{main.rs,supervisor.rs} | NOT APPLICABLE | 桌面壳/应用安全。 |
| 0616 | 077d25e48 | goals-040 goal engine | app/host/server/agent/goal-*.mjs (22) | NOT APPLICABLE | 应用 agent goals。 |
| 0617 | e030223f1 | harness-b Harness 0.4.0 in host | app/host/server/agent/*, app/host/server/* (129) | NOT APPLICABLE | 应用 host/agent。 |
| 0618 | 896dd4649 | harness-b texts → words-*.json | app/host/scripts/*, app/host/src/locales/words-*.json (42) | NOT APPLICABLE | 应用本地化脚本。 |
| 0619 | fa87d7a66 | harness-b interface 10 languages | app/host/src/** (222) | NOT APPLICABLE | 应用前端。 |
| 0620 | b95573cd8 | harness-b inventory/benchmark scripts | app/host/scripts/*, app/host/README.md, app/host/docs/* | NOT APPLICABLE | 应用脚本/文档。 |
| 0621 | b1bca790a | gui Control staged update/drafters | terminal/strata_cli/{drafting_cmd.py,update_cmd.py}, terminal/strata_control/updater.py | NOT APPLICABLE | 控制层 CLI/更新。 |
| 0622 | d611e4e3a | tests Harness/goals/Control update | app/host/tests/* (400), terminal/tests/*, app/host/server/* (1), terminal/serve/* (1) | NOT APPLICABLE | 测试为主。 |
| 0623 | 0f2d43abd | gui settings register | terminal/data/settings-register.json | NOT APPLICABLE | 配置登记表。 |
| 0624 | afcb77d34 | tests Windows line ends | app/host/tests/*.test.mjs (6) | NOT APPLICABLE | 应用测试。 |
| 0625 | a2682de5e | test drafting word Auto | terminal/tests/snapshot/test_drafting_word_restart.py | NOT APPLICABLE | 测试。 |
| 0626 | 121b42d60 | tests host concurrency 12 | app/host/scripts/test.mjs | NOT APPLICABLE | 测试脚本。 |
| 0627 | 7136998df | gui chat search/trash/Retry | app/host/src/app/Sidebar.tsx, app/host/src/screens/Chat.tsx | NOT APPLICABLE | 应用 UI。 |
| 0628 | 979ab0270 | tests browser partial saves/trash | app/host/tests/*.test.mjs (3) | NOT APPLICABLE | 应用测试。 |
| 0629 | 7bd2719af | tests temp folder for closed box | app/host/scripts/test.mjs, app/host/tests/{agent-host,goal-checks}.test.mjs | NOT APPLICABLE | 应用测试。 |
| 0630 | a9f2bac71 | hy4 ARCH-19a 8K layer-major pipe | engine/include/strata/hy4flash_gguf/layer_major_8k_pipe.hpp, engine/src/hy4flash_gguf/layer_major_8k_pipe.cu, engine/tests/hy4flash_gguf/pp_cuda_1pass_test.cu | NOT APPLICABLE | Hy4.1 专属 layer-major attention-overlapped prefill 管道。 |
| 0631 | 6fb77d43b | hy4 ARCH-19b selective dense prefill (sm_120a MXFP8, sm_89 FP8, sm_86 INT8) | engine/include/strata/hy4flash_gguf/selective_dense_pp.hpp, engine/src/hy4flash_gguf/pgemm/selective_dense_pp.cu, engine/tests/hy4flash_gguf/pp_cuda_dense_test.cu | CANDIDATE | sm_89 列：block-32 FP8 E4M3 128x128x64 cp.async TC 选择性 dense prefill（≤96 MiB 复用 scratch、同层 sibling 投影共享一次 A 量化、48 MiB L2 persist、敏感投影 allowlist）：`selective_dense_pp.hpp:1-30`、2799 行 kernel。但只覆盖 Hy4.1 dense（F32/F16/Q8_0/BF16/Q8_0_Packed，无 Q4_K/Q5_K/Q6_K），v0.2.47 默认 opt-in（`STRATA_HY4_FLASH_SELECTIVE_DENSE_PP=1`，`mat.cu:225-231`）→ 与 0593 同列为 sm_89 FP8 预填研究候选，不直接移植。 |
| 0632 | f302399e3 | security blocked-folders/B70 GDN note/Windows tests | app/host/server/agent/blocked-folders.mjs, app/host/tests/* (3), terminal/data/settings-register.json | NOT APPLICABLE | 应用安全/测试/寄存器注释。 |
| 0633 | 98e6e2d54 | i18n Hy4.1 notes/9 locales | app/host/src/locales/* (13) | NOT APPLICABLE | 本地化。 |
| 0634 | e58717e10 | app Hy4 drafter loading/CLI/MTP gating | app/host/server/{drafter-options.mjs,hy4.mjs,native-control.mjs}, app/host/tests/* | NOT APPLICABLE | 应用 host（Hy4.1 drafter/CLI 选择与 MTP 显示门控）。 |
| 0635 | c650b019b | hy4 Pre-Blackwell Phase B wiring | engine/cmake/hy4_flash_gguf.cmake, engine/include/strata/hy4flash_gguf/{attention.hpp,forward.hpp,indexer.hpp,slab_tierpool_v2.hpp}, engine/src/hy4flash_gguf/{attention.cu,dfly_loop.cpp,engine.cpp,forward.cu,head.cu,indexer.cu,mat.cu,own/*,pgemm/*,prefill_moe.cu} | NOT APPLICABLE | Hy4.1 的 Phase B 调度/接线（ada_fp8、sm_86 MoE、sm_70/75 legacy 等在 `engine.cpp` 的 opt-in gate 与 `mat.cu` 选择）；不是 ninfer 可复用代码，FP8 模块本体见 0593/0631 候选。 |
| 0636 | 44a43aba7 | hy4 Phase B gates/vhead prewarm/8-arch zero-spill | engine/src/hy4flash_gguf/{engine.cpp,forward.cu,mat.cu,pgemm/ampere_sm86_moe_v2.cu,prefill_moe.cu} | NOT APPLICABLE | Hy4.1 调优/预热的收尾。 |
| 0637 | 79b162be7 | hy4 legacy MoE determinism/ring sync/sm_61 guards | engine/src/hy4flash_gguf/{own/pascal_sm61_decode_mla.cu,pgemm/fused_moe_legacy_v2.cu,pgemm/pascal_dp4a_moe.cu,prefill_moe.cu} | NOT APPLICABLE | Hy4.1 legacy MoE（sm_61/60/70/75）确定性与守卫。 |
| 0638 | e4604ed5e | hy4 Pascal prefill MLA split-K OOM | engine/src/hy4flash_gguf/{own/pascal_sm61_decode_mla.cu,pgemm/pascal_sm60_hfma2.cu} | NOT APPLICABLE | sm_61/60 Hy4.1 MLA 预填 OOM。 |
| 0639 | b878ee1c8 | app Chrome OOPIF focus/goal worker | app/host/server/agent/{agent-bridge.mjs,goal-points.mjs}, app/host/server/visual-browser.mjs, app/host/tests/helpers/* | NOT APPLICABLE | 应用/浏览器。 |
| 0640 | 64592c9af | hy4 SYCL ARCH-21 B70 prefill turbo | engine/src/hy4flash/sycl/* (21), cmake | NOT APPLICABLE | SYCL 专属。 |
| 0641 | c5368fd9d | hy4 CUDA ARCH-19a wire/eager init/2D DMA/5-GPU | engine/cmake/hy4_flash_gguf.cmake, engine/include/strata/hy4flash_gguf/{mat.hpp,ssd_store.hpp}, engine/src/hy4flash_gguf/{dfly.cu,engine.cpp,forward.cu,layer_major_8k_pipe.cu,mat.cu} | NOT APPLICABLE | Hy4.1 专属。 |
| 0642 | 80c516612 | metal hy4 v4 prefill turbo | engine/metal/src/hy4flash_gguf/* (7) | NOT APPLICABLE | Metal 专属。 |
| 0643 | c2319b67d | hy4.1 control unified plan F4/F8/F11/F13 + Wave1.1 VRAM | terminal/serve/{hy4_kind.py,test_hy4_kind_unified_plan.py}, terminal/strata_control/{hy4_flash.py,hy4_gguf.py}, terminal/tests/* | NOT APPLICABLE | Hy4.1 控制/启动参数与 VRAM 估算（AMD/UMA 等）。 |
| 0644 | 88c1f8890 | app 12 UI/UX items + window chrome | app/host/** (53), app/desktop/** (2) | NOT APPLICABLE | 应用界面。 |
| 0645 | 435aa60fa | hy4 HIP full-family prefill turbo | engine/src/hy4flash/run/{hy4_cpu_experts.cpp,hy4_flash_mla_unabs.hip.h,hy4_gguf_quant.hip.h,hy4_gpu_model.hip.h,hy4_graph.hip.h,hy4_io.h,hy4_kernels.hip.h,...} | NOT APPLICABLE | HIP/RDNA 专属。 |
| 0646 | 917958d15 | metal hy4 F9/F13/packaging/X1–X12 | engine/metal/src/hy4flash_gguf/* (17), tools/packaging/* | NOT APPLICABLE | Metal/打包。 |
| 0647 | d4666680a | hy4 SYCL review findings | engine/src/hy4flash/sycl/* (12) | NOT APPLICABLE | SYCL 专属（含其 top-64 采样放开等，均 Hy4.1 SYCL 路径）。 |
| 0648 | 311b3a7fc | hy4 CUDA Wave 0 release blockers | engine/include/strata/hy4flash_gguf/{conversation_cache.hpp,forward.hpp,session_3tier.hpp,session_disk.hpp,ssd_store.hpp}, engine/src/hy4flash_gguf/{conversation_cache.cpp,cpu/pool.cpp,engine.cpp,forward.cu,serve.cpp,window_supply.inc}, tests | NOT APPLICABLE | Hy4.1 CUDA 会话/SSD/前向 release blocker 修复。 |
| 0649 | ca7270a21 | hy4 CUDA Wave 1 memory plan/SWA ring/session save/OOM | engine/include/strata/hy4flash_gguf/{arch_tuning.hpp,conversation_cache.hpp,dfly_loop.hpp,forward.hpp,reply_ledger.hpp,session_3tier.hpp,ssd_store.hpp}, engine/src/hy4flash_gguf/{conversation_cache.cpp,dfly_loop.cpp,engine.cpp,forward.cu,kv_cache.cu,serve.cpp,vision_cpu.cpp,window_supply.inc}, tests | NOT APPLICABLE | Hy4.1 内存计划、SWA ring 检查点、异步会话保存与 reply_ledger；ninfer 的会话/状态持久化由自有 LMCache v2/state image 承载（见 0588 行）。 |
| 0650 | e1c047ce7 | hy4 Wave 2+3 Engram/Windows stepped pin/decode & drafting | engine/cmake/hy4_flash_gguf.cmake, engine/include/strata/hy4flash_gguf/{arch_tuning.hpp,dfly_loop.hpp,forward.hpp,reply_ledger.hpp}, engine/src/hy4flash_gguf/{attention.cu,cpu/fused_gu_cpu.cpp,cpu/own_rows_neon.cpp,dfly.cu,dfly_loop.cpp,engine.cpp,engram_io.cpp,forward.cu,mat.cu,serve.cpp,vision_cpu.cpp,window_supply.inc}, tests | ALREADY COVERED | 与 ninfer 相关的只有 `forward.cu` 的 D2 Windows stepped page-locking（`VirtualAlloc + cudaHostRegister` 分步/整张量打包、层间交错最热优先、`~min(avail-12GiB,29GiB)` Windows pin 上限与超时，`STRATA_HY4_FLASH_WIN_PIN_MAX_GIB/PIN_TIMEOUT_MS`）：ninfer task-1/7 已落地同源 WDDM pin 上限/前缀/拒绝回退（`host_arena_budget.h:251-307`、`host_expert_residency.h:115-140,1137-1151`）。其余 Engram 预取/DFly/decode/serve 为 Hy4.1 专属。 |
| 0651 | a7a8b45ea | app/host macOS crash-recovery/runner/Darwin tests | app/host/server/agent/{check-runner.mjs,project-saves.mjs}, app/host/tests/* (6) | NOT APPLICABLE | 应用 host（macOS/Darwin）。 |
| 0652 | 695e0f05d | hy4 mac/serve P0 + child_env pool-workers | engine/metal/src/hy4flash_gguf/{dfly.cpp,serve.cpp}, terminal/serve/server.py, terminal/setup.py, terminal/tests/terminal/test_hy4_mac_p0_fixes.py | NOT APPLICABLE | macOS Metal/serve 协议修复。 |
| 0653 | e1fb1bb6a | app 18 appreview2 items | app/host/** (59) | NOT APPLICABLE | 应用界面/目录/API 设置。 |
| 0654 | f3e4f21b3 | hy4 HIP AMD review findings/decode audit | engine/src/hy4flash/run/{hy4_cpu_experts.cpp,hy4_dfly2.hip.h,hy4_gpu_model.hip.h,hy4_graph.hip.h,hy4_kernels.hip.h,hy4_main.hip.cpp,hy4_mtp.hip.h,hy4_serve.hip.h,hy4_spec.hip.h,hy4_suffix_sam.hip.h,hy4_vision*.h,hy4_wmma128_gguf.hip.h,mla_attn.hip.cpp,skhy4.hip.h} | NOT APPLICABLE | HIP/RDNA（AMD）专属修复。 |

## 限制

- 未修改任何源码/构建产物，未运行构建/GPU，未提交；只新增本账本文件。
- 对 105 个 NOT APPLICABLE 条目，依据是逐个读取的 commit message 与完整 changed-file 列表（路径全部落在
  hy4flash/hy4flash_gguf/NemoChonk/SYCL/HIP/Metal/app/terminal/测试/夹具等 ninfer 不存在的组件）；对其中
  可能跨引擎或通用的 21 个条目额外查看了 diff 或文件头（见开头方法）。Hy4.1（`hy4flash_gguf`）与 ninfer 的
  Qwen4-35B-A3B（QSA + GDN + DFlash2，CUDA sm_89）在模型结构、量化面与运行时上均不同，故未逐文件细读全部
  Hy4.1 kernel 实现。
- `0593`/`0631` 的 sm_89 FP8 模块仅作为**研究方向候选**记录；是否值得移植取决于 ninfer 是否愿意把
  Q4_K/Q5_K/Q6_K 量化面扩展到 FP8 预填、引入 Golden-36 级质量门禁并接受 FP8 数值口径，本 chunk 不作实现承诺。
- 行号均以审计时工作树（ninfer HEAD `b5ff43ab7` + 未提交改动）与 Strata v0.2.47（`03bfd7fa6`）为准；并发
  task 的改动可能使个别行号漂移。
