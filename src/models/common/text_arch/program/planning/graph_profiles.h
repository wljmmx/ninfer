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

[[nodiscard]] execution::MtpCausalAttentionEnvelopes
mtp_causal_attention_envelopes(std::uint32_t max_frontier, std::uint32_t k, std::uint32_t capacity);
[[nodiscard]] execution::DFlashEnvelopes dflash_envelopes(std::uint32_t max_frontier,
                                                          std::uint32_t k);

} // namespace ninfer::models::text_arch::detail
