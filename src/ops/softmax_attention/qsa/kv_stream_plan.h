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
        std::vector<int> protected_slot(static_cast<std::size_t>(config_.n_slots), 0);
        for (std::int32_t s = 0; s < config_.n_slots; ++s) {
            if (slot_stamp_[static_cast<std::size_t>(s)] == stamp) {
                protected_slot[static_cast<std::size_t>(s)] = 1;
            }
        }
        for (const auto block : absent) {
            int victim = -1;
            // A free slot is always preferred; a freshly claimed slot is protected by stamp too.
            // Start at the rotating hand and advance it on selection: scanning from slot 0 for
            // every miss was O(misses * n_slots) on the one-thread GPU oracle (80 ms at 2048).
            for (int scanned = 0; scanned < config_.n_slots; ++scanned) {
                const int s = hand_;
                hand_ = (hand_ + 1) % config_.n_slots;
                if (slot_block_[static_cast<std::size_t>(s)] < 0 &&
                    !protected_slot[static_cast<std::size_t>(s)]) { victim = s; break; }
            }
            if (victim < 0) {
                // CLOCK: every unprotected slot gets one second chance (ref 1 -> 0), and the next
                // pass evicts the first zero. Protected slots are skipped outright.
                for (int scanned = 0; scanned < 2 * config_.n_slots; ) {
                    const int s = hand_;
                    hand_ = (hand_ + 1) % config_.n_slots;
                    if (protected_slot[static_cast<std::size_t>(s)]) { ++scanned; continue; }
                    ++scanned;
                    if (slot_ref_[static_cast<std::size_t>(s)] != 0) {
                        slot_ref_[static_cast<std::size_t>(s)] = 0;
                        continue;
                    }
                    victim = s;
                    break;
                }
            }
            if (victim < 0) { out.overflow = true; return out; }
            const int old = slot_block_[static_cast<std::size_t>(victim)];
            if (old >= 0) { page_table_[static_cast<std::size_t>(old)] = -1; }
            slot_block_[static_cast<std::size_t>(victim)] = block;
            page_table_[static_cast<std::size_t>(block)]  = victim;
            slot_ref_[static_cast<std::size_t>(victim)]   = 1;
            slot_stamp_[static_cast<std::size_t>(victim)] = stamp;
            protected_slot[static_cast<std::size_t>(victim)] = 1;
            out.miss_blocks.push_back(block);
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
