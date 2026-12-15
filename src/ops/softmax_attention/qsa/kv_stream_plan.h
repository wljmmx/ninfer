#pragma once

// CPU reference for QSA 4-token-block KV streaming (round 3, 2026-12-15).
//
// QSA selects 512 four-token blocks per query. A per-layer device slot pool caches the selected
// blocks; `page_table[block]` is the slot or -1, and `slot_ref` implements the CLOCK second-chance
// bit. The step planner is the reference the CUDA `kv_stream_resolve` kernel must match: it marks
// every resident block named by the queries, claims one miss per distinct absent block, picks a
// CLOCK victim that is not named by the SAME call (also never steals an already claimed slot), and
// returns the upload list (block -> slot). It mutates the residency map only when the number of
// distinct blocks fits in n_slots.
#include <cstdint>
#include <stdexcept>
#include <unordered_set>
#include <vector>

namespace ninfer::ops::detail::qsa {

struct KvStreamPlanConfig {
    std::int32_t n_blocks = 0;
    std::int32_t n_slots  = 0;
};

struct KvStreamStepPlan {
    std::vector<std::int32_t> miss_blocks; // distinct absent blocks, first-seen order
    std::vector<std::int32_t> miss_slots;  // device slot each miss uploads into
    bool overflow = false;                 // distinct blocks of the call exceed n_slots
    std::int32_t hits = 0;
    std::int32_t misses() const noexcept { return static_cast<std::int32_t>(miss_blocks.size()); }
};

class KvStreamPlanner {
public:
    explicit KvStreamPlanner(KvStreamPlanConfig config) : config_(config) {
        if (config.n_blocks <= 0 || config.n_slots <= 0 || config.n_slots > config.n_blocks) {
            throw std::invalid_argument("kv stream planner: invalid geometry");
        }
        reset();
    }

    void reset() {
        page_table_.assign(static_cast<std::size_t>(config_.n_blocks), -1);
        slot_block_.assign(static_cast<std::size_t>(config_.n_slots), -1);
        slot_ref_.assign(static_cast<std::size_t>(config_.n_slots), 0);
        slot_stamp_.assign(static_cast<std::size_t>(config_.n_slots), 0);
        epoch_ = 0;
        hand_  = 0;
    }

    // One step's queries: each inner vector is one query's selected 4-token block ids (QSA
    // `block_counts[q]` entries). Duplicate ids within a row or across the step's queries are one
    // block. `stamp` is the caller's epoch and is only advanced when the call fits.
    KvStreamStepPlan plan(const std::vector<std::vector<std::int32_t>>& queries) {
        const std::int32_t stamp = ++epoch_;
        KvStreamStepPlan out;
        std::unordered_set<std::int32_t> seen;
        std::vector<std::int32_t> absent;
        for (const auto& q : queries) {
            for (const auto id : q) {
                if (id < 0 || id >= config_.n_blocks) {
                    throw std::out_of_range("kv stream planner: selected block outside the pool");
                }
                if (!seen.insert(id).second) { continue; }
                if (page_table_[static_cast<std::size_t>(id)] >= 0) {
                    const auto slot = page_table_[static_cast<std::size_t>(id)];
                    slot_stamp_[static_cast<std::size_t>(slot)] = stamp;
                    slot_ref_[static_cast<std::size_t>(slot)]   = 1;
                    ++out.hits;
                } else {
                    absent.push_back(id);
                }
            }
        }
        if (static_cast<std::int32_t>(seen.size()) > config_.n_slots) {
            out.overflow = true;
            return out;
        }
        // Build the unprotected CLOCK victim order once: free/ref-0 slots in circular order from the
        // hand, then the former ref-1 slots (second chance cleared in pass 0), all O(n_slots).
        std::vector<std::int32_t> evict;
        evict.reserve(static_cast<std::size_t>(config_.n_slots));
        for (int pass = 0; pass < 2; ++pass) {
            for (int scanned = 0; scanned < config_.n_slots; ++scanned) {
                const int s = (hand_ + scanned) % config_.n_slots;
                const auto us = static_cast<std::size_t>(s);
                if (slot_stamp_[us] == stamp) { continue; }
                if (pass == 0) {
                    if (slot_ref_[us] == 0) { evict.push_back(s); slot_ref_[us] = 2; }
                    else { slot_ref_[us] = 0; }
                } else if (slot_ref_[us] != 2) {
                    evict.push_back(s);
                }
            }
        }
        for (int s = 0; s < config_.n_slots; ++s) {
            if (slot_ref_[static_cast<std::size_t>(s)] == 2) {
                slot_ref_[static_cast<std::size_t>(s)] = 0;
            }
        }
        if (evict.size() < absent.size()) { out.overflow = true; return out; }
        for (std::size_t k = 0; k < absent.size(); ++k) {
            const auto victim = evict[k];
            const auto old = slot_block_[static_cast<std::size_t>(victim)];
            if (old >= 0) { page_table_[static_cast<std::size_t>(old)] = -1; }
            slot_block_[static_cast<std::size_t>(victim)] = absent[k];
            page_table_[static_cast<std::size_t>(absent[k])] = victim;
            slot_ref_[static_cast<std::size_t>(victim)]   = 1;
            slot_stamp_[static_cast<std::size_t>(victim)] = stamp;
            hand_ = (victim + 1) % config_.n_slots;
            out.miss_blocks.push_back(absent[k]);
            out.miss_slots.push_back(victim);
        }
        return out;
    }

    [[nodiscard]] std::int32_t slot_of(std::int32_t block) const noexcept {
        if (block < 0 || block >= config_.n_blocks) { return -1; }
        return page_table_[static_cast<std::size_t>(block)];
    }
    [[nodiscard]] std::int32_t block_at(std::int32_t slot) const noexcept {
        if (slot < 0 || slot >= config_.n_slots) { return -1; }
        return slot_block_[static_cast<std::size_t>(slot)];
    }
    [[nodiscard]] std::int32_t n_slots() const noexcept { return config_.n_slots; }
    [[nodiscard]] std::int32_t n_blocks() const noexcept { return config_.n_blocks; }

private:
    KvStreamPlanConfig config_;
    std::vector<std::int32_t> page_table_;
    std::vector<std::int32_t> slot_block_;
    std::vector<std::int32_t> slot_ref_;
    std::vector<std::int32_t> slot_stamp_;
    std::int32_t epoch_ = 0;
    int hand_ = 0;
};

} // namespace ninfer::ops::detail::qsa
