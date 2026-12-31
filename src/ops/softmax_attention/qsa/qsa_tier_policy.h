#pragma once

// task-28: QSA streamed-KV three-tier policy (VRAM slots / pinned RAM window / host backing).
// Pure host arithmetic shared by QsaStreamRuntime (slot/window selection at construction),
// qsa_layer.cpp (direct-branch eligibility and demand routing) and the host tests.
// Design: docs/maintainer/three-tier-memory-design-2026-12-31.md §3.1 (QSA 关键策略) and §4.
//
// Rules implemented here:
//  1. Direct eligibility: a pass may use the tiered direct branch only when the pinned window
//     covers the visible prefix AND the pass's worst-case selected-block union fits `n_slots`
//     (so the resolver cannot overflow). Otherwise the pass must go through the demand group
//     path (which splits overflowing groups and uploads every needed block), and a `slot<0`
//     host fallback is then a correctness net only (`NINFER_QSA_SAFE_HOST_FALLBACK=1`, counted).
//  2. `NINFER_QSA_OVERFLOW_CHUNK=1` keeps the A3 slot-budget chunking as an opt-in diagnostic /
//     safety net: it re-admits direct when a chunk of rows fits the pool and lets the chunk loop
//     resolve/upload/attend each chunk (measured 878 tok/s vs the 1613 tok/s pre-existing UVA
//     path on the 262K bench, so it is not the default).
//  3. Residency selection: `n_slots` = explicit env, else raised from the historical default
//     toward the visible demand (`min(n_blocks, blocks_per_row)`) only as far as the VRAM slot
//     budget allows; `window_blocks` = explicit env, else the controller-mode policy cap for
//     auto/stable, and for performance possibly raised within an explicit pinned-RAM budget.
//     Explicit operator envs always win.
//  4. A7 device-resident fallback: only when the device can hold every block resident after the
//     VRAM reserve (C1 262K ≈ 2.72 GiB may fit after freeing EC; C8 262K ≈ 21.8 GiB does not).

#include "ops/softmax_attention/qsa/kv_stream_chunk_plan.h"

#include <algorithm>
#include <cstdint>
#include <limits>

namespace ninfer::ops::detail::qsa {

enum class QsaTierMode { Auto, Stable, Performance };

// Smallest pinned window the A7 shrink ladder tries before giving up on the pinned host tier
// (4096 blocks × 2176 B × 10 layers ≈ 85 MiB pinned).
inline constexpr std::uint64_t kQsaTierWindowFloorBlocks = 4096;

// Proven maximum distinct 4-token-block read set of one query: `selected_blocks` selected ids
// plus its partial tail block (kv_stream.cu:101-133; kv_stream_demand_plan.h).
[[nodiscard]] constexpr std::int32_t qsa_stream_read_cap(std::int32_t selected_blocks) noexcept {
    return selected_blocks > 0 ? selected_blocks + 1 : 1;
}

// Worst-case distinct blocks named by one resolve + attention pass. Each of the width*batch
// queries names at most `qsa_stream_read_cap` blocks; all selected ids lie inside the visible
// prefix of their table row and batch rows are disjoint table rows, so the union is also bounded
// by batch * visible_blocks.
[[nodiscard]] inline std::uint64_t qsa_stream_union_bound(std::int32_t batch, std::int32_t width,
                                                          std::uint64_t visible_blocks,
                                                          std::int32_t selected_blocks) noexcept {
    if (batch <= 0 || width <= 0 || visible_blocks == 0) return 0;
    const std::uint64_t cap = static_cast<std::uint64_t>(qsa_stream_read_cap(selected_blocks));
    const std::uint64_t by_ids = static_cast<std::uint64_t>(batch) *
                                 static_cast<std::uint64_t>(width) * cap;
    const std::uint64_t by_visible = static_cast<std::uint64_t>(batch) * visible_blocks;
    return std::min(by_ids, by_visible);
}

struct QsaDirectInputs {
    bool window_covers_prefix = false;  // tiered conservative: window >= rows * visible_blocks
    bool direct_disabled = false;       // NINFER_QSA_NO_TIER_WINDOW_DIRECT
    bool overflow_chunk = false;        // NINFER_QSA_OVERFLOW_CHUNK=1 (A3 opt-in)
    bool capture_decode = false;        // window_capture() && width == 1: demand cannot capture
    std::int32_t batch = 0;
    std::int32_t width = 0;
    std::uint64_t visible_blocks = 0;
    std::int32_t n_slots = 0;
    std::int32_t selected_blocks = 0;
};

struct QsaDirectDecision {
    bool direct = false;
    bool chunked = false;   // direct pass runs through the A3 slot-budget chunk loop
    std::int32_t kv_chunk = 0;
    std::uint64_t union_bound = 0;
    const char* reason = "denied";  // ok | overflow_chunk | window_not_covered | direct_disabled |
                                    // union_over_slots | no_safe_chunk
};

[[nodiscard]] inline QsaDirectDecision qsa_decide_direct(const QsaDirectInputs& in) noexcept {
    QsaDirectDecision out;
    out.union_bound =
        qsa_stream_union_bound(in.batch, in.width, in.visible_blocks, in.selected_blocks);
    if (in.direct_disabled) {
        out.reason = "direct_disabled";
        return out;
    }
    if (!in.window_covers_prefix) {
        out.reason = "window_not_covered";
        return out;
    }
    const std::uint64_t slots = in.n_slots > 0 ? static_cast<std::uint64_t>(in.n_slots) : 0;
    if (out.union_bound <= slots) {
        out.direct = true;
        out.reason = "ok";
        return out;
    }
    // A captured width-1 decode pass cannot take the demand path (the pager host-synchronises
    // inside the capture). It keeps the pre-existing direct branch as the documented capture
    // exception; any unresolved block still goes through the counted SAFE_HOST_FALLBACK net.
    if (in.capture_decode) {
        out.direct = true;
        out.reason = "capture_decode";
        return out;
    }
    // The pass's selected union can exceed the slot pool. Default: deny direct and let the
    // demand group path split/upload (never rely on the slot<0 host UVA fallback).
    if (!in.overflow_chunk) {
        out.reason = "union_over_slots";
        return out;
    }
    // A3 opt-in diagnostic/safety net: chunk the rows when every chunk's worst-case union fits.
    const std::int64_t rows = static_cast<std::int64_t>(in.width) * in.batch;
    const std::int32_t chunk = kv_stream_max_rows_per_chunk(in.n_slots, in.selected_blocks);
    const std::uint64_t chunk_bound =
        static_cast<std::uint64_t>(chunk) *
        static_cast<std::uint64_t>(qsa_stream_read_cap(in.selected_blocks));
    if (chunk >= 1 && rows > chunk && chunk_bound <= slots) {
        out.direct = true;
        out.chunked = true;
        out.kv_chunk = chunk;
        out.reason = "overflow_chunk";
        return out;
    }
    out.reason = "no_safe_chunk";
    return out;
}

// ---------------------------------------------------------------------------------------------
// Residency selection (n_slots / window_blocks) within the VRAM / pinned-RAM budgets.
// ---------------------------------------------------------------------------------------------
struct QsaResidencyPlanInputs {
    std::int64_t n_blocks = 0;          // table_rows * blocks_per_row
    std::int64_t blocks_per_row = 0;    // one full max_context row, in 4-token blocks
    std::uint64_t block_bytes = 0;      // 2176 for rk4v4/2kv heads
    std::uint32_t layers = 0;           // indexed QSA layers sharing identical pools
    QsaTierMode mode = QsaTierMode::Auto;
    std::int64_t explicit_slots = 0;        // NINFER_QSA_STREAM_SLOTS (0 = unset)
    std::uint64_t explicit_window = 0;      // NINFER_QSA_HOST_TIER_WINDOW (0 = unset)
    std::uint64_t mode_window_cap = 0;      // qsa_host_tier_window_cap(mode, n_blocks)
    std::uint64_t vram_budget_bytes = 0;    // bytes available for all layers' device slots
    std::uint64_t pinned_budget_bytes = 0;  // bytes available for all layers' pinned windows
    std::uint64_t historical_default_slots = 32768;
};

struct QsaResidencyPlan {
    std::int64_t slots = 0;
    std::uint64_t window_blocks = 0;
    std::int64_t visible_need = 0;   // min(n_blocks, blocks_per_row)
    std::uint64_t slots_bytes = 0;
    std::uint64_t window_bytes = 0;
    bool slots_cover_visible = false;
    const char* slots_source = "default";    // explicit | vram_budget | default
    const char* window_source = "mode_cap";  // explicit | mode_cap | pinned_budget
};

[[nodiscard]] inline std::uint64_t qsa_tier_bytes_for_blocks(std::uint64_t blocks,
                                                             std::uint64_t block_bytes,
                                                             std::uint64_t layers) noexcept {
    constexpr std::uint64_t kMax = std::numeric_limits<std::uint64_t>::max();
    if (blocks == 0 || block_bytes == 0 || layers == 0) return 0;
    if (blocks > kMax / block_bytes) return 0;
    const std::uint64_t per_layer = blocks * block_bytes;
    if (layers > kMax / per_layer) return 0;
    return per_layer * layers;
}

[[nodiscard]] inline QsaResidencyPlan
qsa_plan_stream_residency(const QsaResidencyPlanInputs& in) noexcept {
    QsaResidencyPlan out;
    if (in.n_blocks <= 0 || in.block_bytes == 0 || in.layers == 0) return out;
    const std::uint64_t n_blocks = static_cast<std::uint64_t>(in.n_blocks);
    const std::int64_t positive_per_row =
        in.blocks_per_row > 0 ? in.blocks_per_row : in.n_blocks;
    out.visible_need = std::min<std::int64_t>(in.n_blocks, positive_per_row);

    // ---- n_slots ----
    if (in.explicit_slots > 0) {
        out.slots = std::min<std::int64_t>(in.explicit_slots, in.n_blocks);
        out.slots_source = "explicit";
    } else {
        const std::int64_t historical = std::min<std::int64_t>(
            in.n_blocks,
            std::max<std::int64_t>(1, static_cast<std::int64_t>(in.historical_default_slots)));
        std::int64_t chosen = historical;
        out.slots_source = "default";
        const std::uint64_t per_slot_all_layers =
            in.block_bytes > std::numeric_limits<std::uint64_t>::max() / in.layers
                ? 0
                : in.block_bytes * in.layers;
        if (in.vram_budget_bytes > 0 && per_slot_all_layers > 0) {
            const std::uint64_t budget_slots_u =
                in.vram_budget_bytes / per_slot_all_layers;
            const std::int64_t budget_slots = static_cast<std::int64_t>(
                std::min<std::uint64_t>(budget_slots_u, n_blocks));
            // The budget may raise the pool toward the visible demand; it never lowers the
            // historical default (a below-default budget keeps today's behaviour).
            if (budget_slots > chosen) {
                chosen = std::min<std::int64_t>(budget_slots, out.visible_need);
                if (chosen > historical) out.slots_source = "vram_budget";
            }
        }
        out.slots = std::max<std::int64_t>(1, std::min<std::int64_t>(chosen, in.n_blocks));
    }

    // ---- window_blocks ----
    const std::uint64_t mode_cap =
        in.mode_window_cap > 0 ? std::min<std::uint64_t>(in.mode_window_cap, n_blocks) : n_blocks;
    if (in.explicit_window > 0) {
        out.window_blocks = std::min<std::uint64_t>(in.explicit_window, n_blocks);
        out.window_source = "explicit";
    } else {
        std::uint64_t window = mode_cap;
        out.window_source = "mode_cap";
        const std::uint64_t bytes_per_block_all_layers =
            in.block_bytes > std::numeric_limits<std::uint64_t>::max() / in.layers
                ? 0
                : in.block_bytes * in.layers;
        if (in.mode == QsaTierMode::Performance && in.pinned_budget_bytes > 0 &&
            bytes_per_block_all_layers > 0) {
            const std::uint64_t budget_blocks =
                in.pinned_budget_bytes / bytes_per_block_all_layers;
            if (budget_blocks > window) {
                window = std::min<std::uint64_t>(budget_blocks, n_blocks);
                out.window_source = "pinned_budget";
            }
        }
        out.window_blocks = window;
    }

    out.slots_bytes = qsa_tier_bytes_for_blocks(
        static_cast<std::uint64_t>(std::max<std::int64_t>(out.slots, 0)), in.block_bytes,
        in.layers);
    out.window_bytes = qsa_tier_bytes_for_blocks(out.window_blocks, in.block_bytes, in.layers);
    out.slots_cover_visible = out.slots >= out.visible_need;
    return out;
}

// A7: device-resident KV fallback is allowed only when the whole KV fits free VRAM while keeping
// `reserve_bytes` (the 1200–1300 MiB steady band) untouched.
[[nodiscard]] inline bool qsa_device_resident_fits(std::uint64_t needed_bytes,
                                                   std::uint64_t free_bytes,
                                                   std::uint64_t reserve_bytes) noexcept {
    if (needed_bytes == 0) return false;
    constexpr std::uint64_t kMax = std::numeric_limits<std::uint64_t>::max();
    if (reserve_bytes > kMax - needed_bytes) return false;
    return free_bytes >= needed_bytes + reserve_bytes;
}

} // namespace ninfer::ops::detail::qsa
