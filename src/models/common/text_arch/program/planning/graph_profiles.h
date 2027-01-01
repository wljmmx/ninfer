#pragma once
#include "models/common/text_arch/program/program.h"

namespace ninfer::models::text_arch::execution {
struct MtpCausalAttentionEnvelopes;
struct DFlashEnvelopes;
} // namespace ninfer::models::text_arch::execution

namespace ninfer::models::text_arch::detail {

[[nodiscard]] std::vector<GraphExecutionProfile> ordinary_graph_profiles(std::uint32_t capacity);
[[nodiscard]] std::vector<GraphExecutionProfile> mtp_graph_profiles(std::uint32_t capacity,
                                                                    std::uint32_t draft_window);
[[nodiscard]] std::vector<GraphExecutionProfile> dflash_graph_profiles(SpeculativeBackend backend,
                                                                       std::uint32_t capacity,
                                                                       std::uint32_t draft_window);
// DFlash2 Finish captures only batches 1..limit. NINFER_DFLASH2_FINISH_BATCH_MAX overrides the
// limit: unset/empty -> 1, 0 -> all (max_concurrency), positive N -> min(N, max_concurrency).
// Invalid values log once and fall back to 1. The cap affects capture/allocation and warm replay
// only; decode still decides per round via DecodeGraphFamily::covers(), so uncovered batches stay
// on the ordinary eager Finish path without installing/reloading an executable.
[[nodiscard]] std::uint32_t dflash2_finish_batch_limit(std::uint32_t max_concurrency);

// task-74 hybrid Finish capture (DFlash2). A captured Finish graph bakes its profile envelope, so
// the capacity-wide [32768, capacity-1] bucket made a 49k-64k frontier round pay a 262K attention
// envelope (measured decode 57.8 -> 25.7 tok/s). Hybrid capture keeps the short-frontier profiles
// captured/replayed and leaves wider frontiers on the exact eager path.
//   NINFER_DFLASH2_FINISH_GRAPH_HYBRID: unset/empty -> off (round 10 default: T=1 stays eager, as
//       round 9); 0/false/off/no -> off (legacy: T>=2/host-index paths may still capture/replay every
//       profile, e.g. the round-9 all-bucket experiment); truthy -> on (T=1 device-index full-KV
//       graph requested, short buckets captured and replayed, wider frontiers eager).
//   NINFER_DFLASH2_FINISH_GRAPH_MAX_FRONTIER: when hybrid is on, the largest profile envelope
//       (and frontier) that is captured and replayed. unset/empty -> 2047; 0 -> no Finish profile
//       is captured or replayed (all rounds eager); positive N -> N (values >= capacity-1 capture
//       every profile). Invalid/negative values log once and fall back to the default.
// The T=1 device-index full-KV graph request is made only while hybrid is on and the threshold is
// positive. An explicit operator threshold between profile boundaries keeps only buckets whose
// max envelope is <= the threshold (8192..32767 share the [8192,32767] bucket).
// Round 10 A/B: the 7K prompt falls in the [2048,8191] bucket; capturing it measured 29.2 tok/s /
// 6.4% accept (8191) and 27.6 tok/s / 6.4% (32767) vs eager 74.9 tok/s / 17.9%, so the opt-in
// default stops at 2047. Wider opt-in thresholds remain available for experiments.
inline constexpr std::uint32_t kDflash2FinishGraphDefaultMaxFrontier = 2047;
[[nodiscard]] bool dflash2_finish_graph_hybrid_enabled();
[[nodiscard]] std::uint32_t dflash2_finish_graph_max_frontier();
[[nodiscard]] bool dflash2_finish_graph_frontier_allowed(std::uint32_t frontier);
[[nodiscard]] bool dflash2_finish_graph_capture_requested();
// task-80 diagnostic/A-B control: keep the captured Finish family (and the T=1 full-KV+trim
// graph plan) alive, but force the runtime Finish selection to finish == nullptr. This compares
// the captured replay against the exact eager body under the same capture/memory layout for
// short frontiers where no MAX_FRONTIER threshold can separate capture from replay.
//   NINFER_DFLASH2_FINISH_GRAPH_FORCE_EAGER: unset/empty/0/false/off/no -> off; truthy -> on.
[[nodiscard]] bool dflash2_finish_graph_replay_forced_eager();

[[nodiscard]] execution::MtpCausalAttentionEnvelopes
mtp_causal_attention_envelopes(std::uint32_t max_frontier, std::uint32_t k, std::uint32_t capacity);
[[nodiscard]] execution::DFlashEnvelopes dflash_envelopes(std::uint32_t max_frontier,
                                                          std::uint32_t k);

} // namespace ninfer::models::text_arch::detail
