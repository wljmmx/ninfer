#pragma once

// task-41: host-only window arithmetic for the QSA host-tier demand resolver.
//
// `kv_stream_resolve_qsa_serial` only mutates a layer's residency map when the number of distinct
// 4-token blocks named by the call fits the layer's slot pool (`n_slots`); an overflowing call
// leaves the map untouched (kv_stream.cu, `kv_stream_claim_misses`), which is what lets
// qsa_layer.cpp shrink the query window and retry. The host tier then uploads the missed blocks
// once per accepted window (`kv_stream_upload_missed_batch`).
//
// A layer owns ONE slot pool shared by every table row, i.e. by every lane of a merged prefill.
// A lane's read set already fills that pool on its own, and two lanes name disjoint block ids
// (different table rows), so merging lanes into one resolve cannot widen the window: the distinct
// union is the sum of the lanes'. What IS shared across lanes is the window geometry - every lane
// resolves the same number of queries per demand call - and that geometry is what this header
// keeps across layers and passes. Before it, every indexed layer re-ran the whole halving search
// from the operator ceiling (NINFER_QSA_TIER_GROUP0), so a C4/C8 merged pass paid a run of
// overflowing resolves per layer whose only effect was ctl[3]=1.
//
// Worst-case contract of a window of `len` queries: each query names at most `selected_blocks`
// selected ids plus one partial tail block, so `len * (selected_blocks + 1) <= n_slots` is
// guaranteed overflow-free whatever the selection is. A wider window may still fit through
// selection overlap; the caller still probes those and halves on an actual overflow, exactly as
// before. This header changes nothing about the resolver, the slot count, the pinned window or
// the host-side upload: it only chooses where the search for the window starts.

#include <cstdint>

namespace ninfer::ops::detail::qsa {

struct KvStreamDemandGroupConfig {
    std::int32_t n_slots         = 0; // per-layer device slot pool (shared by every table row)
    std::int32_t selected_blocks = 0; // indexer's per-query selection cap
    std::int32_t max_group       = 0; // operator/controller ceiling (NINFER_QSA_TIER_GROUP0)
};

// A query names at most `selected_blocks` selected ids plus one partial tail block.
[[nodiscard]] constexpr std::int32_t
kv_stream_demand_per_query_cap(std::int32_t selected_blocks) noexcept {
    return selected_blocks > 0 ? selected_blocks + 1 : 1;
}

// Largest query window guaranteed to fit the slot pool without relying on selection overlap.
// Zero means even one query may exceed the pool; the caller then keeps its halving probe.
[[nodiscard]] constexpr std::int32_t
kv_stream_demand_safe_group(const KvStreamDemandGroupConfig& config) noexcept {
    if (config.n_slots <= 0) return 0;
    return config.n_slots / kv_stream_demand_per_query_cap(config.selected_blocks);
}

// Remembers the last accepted window for one (n_slots, selected_blocks) geometry and resets
// whenever that geometry changes, so a runtime slot resize or a different model cannot inherit a
// window the current pool cannot hold. It never decides correctness: begin() only chooses where
// the search starts, the caller still halves on a real overflow down to a single query.
//
// The object is lane-count agnostic on purpose: the window is the per-lane query extent, because
// the slot pool is per layer (shared), not per lane. Applying one sizer to a merged C2..C8 pass
// therefore yields the same window per lane the single-lane pass would use for that geometry,
// without re-probing it for every layer or lane in the pass.
class KvStreamDemandGroupSizer {
public:
    // Start one demand pass whose per-lane query extent is `width`. Returns the first window to
    // try: the last accepted window for this geometry (clamped by the operator ceiling and the
    // pass), otherwise the operator ceiling clamped by the pass - the previous start, so the
    // first pass of a geometry behaves exactly as it did before.
    [[nodiscard]] std::int32_t begin(KvStreamDemandGroupConfig config, std::int32_t width) noexcept {
        if (config.n_slots != config_.n_slots ||
            config.selected_blocks != config_.selected_blocks) {
            hint_ = 0;
        }
        config_ = config;
        if (config_.selected_blocks < 0) config_.selected_blocks = 0;
        if (config_.max_group < 1) config_.max_group = 1;
        const std::int32_t seed  = hint_ > 0 ? hint_ : config_.max_group;
        std::int32_t group       = seed < config_.max_group ? seed : config_.max_group;
        if (width < group) group = width;
        return group < 1 ? 1 : group;
    }

    // The `group`-query resolve did not overflow: remember it for the next layer/pass. Call this
    // only when the window actually tried was the full `group` (a shorter tail proves nothing).
    // It never lowers the remembered window: a pass narrower than the current hint must not make
    // the next wide pass start smaller. Only a real `overflow` (or a geometry change) shrinks it.
    void accepted(std::int32_t group) noexcept {
        if (group < 1) return;
        const std::int32_t capped = group < config_.max_group ? group : config_.max_group;
        if (capped > hint_) hint_ = capped;
    }

    // The `len`-query resolve overflowed. Returns the smaller window to retry (>= 1); when the
    // overflowing window was the full remembered size (`full_window`), it also caps the next pass
    // at the smaller window. A short tail that overflows does neither prove the remembered size
    // wrong nor may it shrink it for later layers.
    [[nodiscard]] std::int32_t overflow(std::int32_t len, bool full_window = true) noexcept {
        const std::int32_t next = len > 1 ? len / 2 : 1;
        if (full_window && (hint_ == 0 || next < hint_)) hint_ = next;
        return next;
    }

    [[nodiscard]] std::int32_t hint() const noexcept { return hint_; }

private:
    KvStreamDemandGroupConfig config_{};
    std::int32_t hint_ = 0;
};

} // namespace ninfer::ops::detail::qsa
