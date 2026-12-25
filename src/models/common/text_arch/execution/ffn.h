#pragma once

#include "core/device.h"
#include "models/common/text_arch/execution/parameters.h"

namespace ninfer::models::text_arch::execution {

[[nodiscard]] std::size_t ffn_workspace_bytes(const FfnParameters& parameters, std::int32_t first,
                                              std::int32_t last, bool mtp = false);
void ffn(const Tensor& hidden, const FfnParameters& parameters, Tensor& residual,
         const ops::SparseMoeHints& hints, WorkspaceArena& workspace, DeviceExecutionView execution,
         bool mtp = false,
         // port (sm_89): Q68b probe. The residual stream as it stood at the end of the previous
         // layer, or null. This layer's router applied to it is a *prediction* of this layer's
         // routes: z_(L-1) is what x_L would be if this block's attention added nothing. Diagnostic
         // only - the routes actually used are still computed from `hidden`.
         const Tensor* predictor_input = nullptr,
         // port (sm_89): Q68b, the form the plan describes. The NEXT layer's routed block: at the end
         // of this layer its router is scored against the residual just produced, and the answer is
         // handed to that layer's stream. Null on the last layer, and a no-op unless
         // NINFER_PREFETCH_PREDICT is set.
         const RoutedMoeParameters* predict_next = nullptr,
         // gated_workspace loop adapter hooks (v3): the step run_layers is executing, or -1 when
         // no loop hook applies to this FFN call.
         int loop_pass = -1, int loop_layer = -1);

// Probe-only plumbing (NINFER_LAYER_PROBE=2, decode only): the layer loop records the residual
// stream after each layer and hands it back as the next layer's predictor input. Both are no-ops
// unless the switch is on, so a normal run allocates and copies nothing.
[[nodiscard]] bool router_probe_enabled();
void router_probe_save(const Tensor& residual);
[[nodiscard]] const Tensor* router_probe_input(Device device);

// port (sm_89), resize safety: destroys every captured per-bank layer graph. A captured exec
// bakes the offset-table addresses its kernels read; ExpertCache::resize moves the pool layout
// and hands freed segments back to the driver, so a replay against a pre-resize capture would
// read a table the pool no longer serves (expert_cache.cpp's own note calls the stale-table
// read an illegal address the first grouped kernel trips over). The engine's resize path calls
// this after a successful ExpertCache::resize; the next layer captures fresh, as it did the
// first time. Safe when no graph was captured at all (it is then a no-op).
void discard_layer_graph_captures() noexcept;

// Graph-native pool-admission prototype check (NINFER_POOL_ADMIT_CHECK): replay the host admission
// rule over the shadow set from the device state + saved ids and report disagreements.
void graph_pool_admit_check(cudaStream_t stream);

// task-57 P2 - device-only verify placement.
//
// A captured speculative verify rectangle (DFlash2 Finish / MTP Round, draft_window+1 columns per
// row) must not call ensure(): that reads the route ids back and synchronises the stream. These two
// helpers are the host half of the replacement:
//   * spec_verify_device_columns_covered: pure host capacity check for a rectangle of `columns`
//     flattened columns. Every routed stream (text layers and the fused MTP draft block) must have
//     a per-bank seat capacity that can hold the distinct routes of `top_k * columns` values. An
//     uncovered width is a round-boundary decision: capture is skipped for that batch and the round
//     runs eagerly (never fall back inside a capture).
//   * spec_verify_device_prepare: (host, outside any capture) installs the permanent pool partition
//     (a one-column ensure per routed text stream), arms the MTP draft block's planned static set,
//     rebuilds each static set from the seats the pool actually holds and seeds the device
//     admission/seat mirror (CpuDoorbellRuntime::admit_seed) for every routed stream. Returns false
//     when the pool cannot present the planned partition; the caller must then run the round eagerly.
[[nodiscard]] bool spec_verify_device_columns_covered(const Parameters& parameters,
                                                       std::int32_t columns);
[[nodiscard]] bool spec_verify_device_prepare(const Parameters& parameters, cudaStream_t stream);

// Stop and join the process-wide graph CPU-doorbell workers. The workers hold raw pointers into
// ExpertStream/cache objects, so model teardown must call this before those members are destroyed.
// Safe to call when the workers were never started; a later graph use restarts them.
void shutdown_cpu_doorbell_graph_workers() noexcept;

} // namespace ninfer::models::text_arch::execution
