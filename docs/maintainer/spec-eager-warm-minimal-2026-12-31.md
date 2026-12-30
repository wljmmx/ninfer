# MTP speculative eager warm 最小化与图更新回退（2026-12-31）

## 结论

- MTP 启动不再以完整 48 层 verify+draft Round 作为 eager 预热。该 dry-run 的输出被丢弃，其 host-fed seat doorbell 在 WDDM 上可让预热停住数分钟；它仅用于触发惰性分配，因此改为在 capture 外直接完成必要分配。
- 保留的最小预热分配：
  - PLE `PleLayerRuntime::StepScratch`：按每个被覆盖的 verify 矩形 `(tokens=draft_window+1, batch)` 调 `ple::prepare_step`；新增 `src/models/common/ple_scratch.h`、`ple_stage.cpp` 以及 `ple_layer.h/.cpp` 的 `prepare_step`。
  - Loop adapter LoRA `Bf16Scratch` x/dy：新增 `loop::prepare_lora_scratch(n_tok)`，按最宽 `(draft_window+1)*max_concurrency` 与所有 active core/coda LoRA pair 的最大 in/out 维预分配；失败抛错，而不是留到 capture 内做 `cudaMalloc`。
  - tier-0 proposal head：在 capture 外调用 `tier0_vocab_prefix_head` 构建（65536 rows 约 105 MiB，131072 rows 约 210 MiB），以 full head 的 `weight.qdata` 调 `note_mtp_tier0_head_ready`；`Program::refresh_tier0_decode_graphs_idle` 同步改为登记 full head 指针。
- 已安装图的 `warm_family` 热回放删除（ordinary 与 spec）。保留 MTP draft-block seat restore（`reset_split_planned_set` + `ensure` + sync）、spec PLE reset 与 ordinary PLE reset。
- 每个 batch capture 前调用 `prepare_representative(code_warm.min, batch)` 并同步；capture 内不再有 PLE/LoRA/tier0 head 的惰性分配。
- Upload server 覆盖：MTP `VerifyAccept` split 与 DFlash2 Finish 图在 `ninfer_upload_server_begin/end` 内 launch 并等待完成，eager Draft/Forward 在 stop 之后执行；MTP merged Round 使用同一 RAII `UploadServerRound`。`ExpertCache::wait_for_progress` 在 server active 时不做任何 CUDA query/wait，直接结清已确认的 turn 事件与 slab lease。
- `cudaGraphExecUpdate` 间歇返回 result 5（`node_type=memcpy`）时，在 `instantiate_graph_family` 与 `DecodeGraphFamily::install` 中先 `cudaGetLastError()` 清除锁存错误，再 `reset()` + `instantiate()`；仍保证每个 topology 只保留一个 executable。`NINFER_GRAPH_TRACE` 下打印 error/result/node_type/func。
- DFlash2 仍保留 Forward+Finish eager warm，但通过 `warm_dry_run` 标志跳过 dry-run 的 seat 上传拷贝与 stream 同步（`expert_stream.cpp`），避免 WDDM 上传线程与 parked doorbell 互锁。
- 清理临时诊断开关（`NINFER_SPEC_WARM_REPLAY`、`NINFER_GRAPH_MEMCPY_TRACE`）；新增 `[graph-update]`、`[spec-body]`、`[warm-ts]` 等日志仅在 `NINFER_GRAPH_TRACE`/`NINFER_SPEC_TRACE`/`NINFER_SPEC_CAPTURE_TRACE` 下输出。

## 验证

最终二进制 `ninfer-serve.exe` SHA256 `55D0B6940FDE5B085ADC125F39FCE7E47BA3F73A80292368ED52115B62601B14`（2026-12-31 00:30:54，472,811,008 B）。

- 9 项宿主 ctest 全部通过：controller_recipe、layer_capture_defaults、mtp_resident_policy、wddm_recovery、state_ec_dynamic、state_image_slot_layout、controller_headroom、controller_split_pool、kv_seam（`.temp/flashnext-fix/ctest_final_01.log`）。
- 32300 MiB 生产 host arena，T=2 MTP loop auto：startup 18.6 s，CUDA graphs ready 696 ms，HTTP 200/12.36 s，64 tokens，reasoning 132 chars，SHA16 `8e67cb11c0c15ce6`（m14036）；`static host-leg feasible: complement=51586 <= host_slots=53714`，两族各 5 profiles 捕获。
- 31018 MiB，T=2 MTP loop auto 复测：startup 18.5 s，HTTP 200/13.73 s，132 chars/hash 一致（m14034）。
- stable→auto 运行时重捕：31018（m14032）与 32300（m14037）均成功；rows=65536 重捕完成后 tuner 提升 65536→131072 并第二次重捕完成（两次 `tier0 decode-graph refresh complete`），切换后请求 HTTP 200（32300: 12.79 s, 297 chars），无 hang。
- stable→performance 运行时重捕：31018（m14033）与 32300（m14038）均成功；内联重捕 `loop_T=8`、`speculative tier0 family captured rows=131072`，`decode graphs recaptured ... tier0 rows=131072`；请求 HTTP 200（32300: 17.26 s, 273 chars）。
- DFlash2 T=2 draft 8 auto（31018）：startup 17.96 s，Finish 图 4 profiles 捕获，HTTP 200/8.61 s，115 chars，SHA16 `f49b9dd5adbb4c05`（m14035）。
- `regress.py --tier fast`（重建后的 ninfer/ninfer-perplexity）：PPL `7.405974` PASS，selector-off dump `86c4842591aa9cd3` PASS，11 个 accuracy 点全部 PASS，`regressions: 0`（`.temp/flashnext-fix/regress_fast_final_01.log`）。
- 图更新 result 5 的回退在 m14030/m14032/m14037 启动中实际触发（speculative round profile 0/1）并成功恢复，无启动失败或图回放 hang。

## 限制

- DFlash2 只在 31018 MiB 验证，未在 32300 MiB 单独复测。
- `regress.py` 仅跑 `--tier fast`；`--tier moe/full` 与 Qwen4-35B 全量 gates 未在本次重跑。
