#pragma once

#include <cstdint>
#include <limits>
#include <stdexcept>

namespace ninfer::models::text_arch {

// Per-lane bookkeeping for the optional MTP own-QSA state. The device index/tail bytes are held
// by the separate MTP PagedKVCache created from DecoderStateSpec::mtp_qsa; this cursor captures
// the visibility rules that must accompany a device snapshot (raw tail keys/first-RoPE copied
// with copy_qsa_tail_slot_to/from).
//
// Invariant: only the first visible_tokens tokens of the lane are admissible. A speculative
// window is published by append_rows(), then either accepted in full (accepted == window_rows)
// or rolled back to a snapshot taken before append_rows() and re-prepared for accepted prefix
// rows. The epoch changes on every visibility mutation; a snapshot is only valid for the single
// append_rows() immediately following it, so an old snapshot cannot silently accept a newer
// window.
//
// Blocks written beyond the accepted prefix are not made visible by commit_window(): selection
// uses the accepted length only, and the next prepare pass at those positions overwrites the
// stale group before it can be selected again. This is the device equivalent of the CPU
// reference's "rollback snapshot, then re-append accepted prefix" rule.
struct QsaOwnKvLaneSnapshot {
    std::uint32_t visible_tokens = 0;
    std::uint64_t epoch          = 0;
};

class QsaOwnKvLaneState {
public:
    explicit QsaOwnKvLaneState(std::uint32_t group_size = 4) : group_size_(group_size) {
        if (group_size_ == 0) { throw std::invalid_argument("QSA lane group size must be positive"); }
    }

    [[nodiscard]] std::uint32_t group_size() const noexcept { return group_size_; }
    [[nodiscard]] std::uint32_t visible_tokens() const noexcept { return visible_tokens_; }
    [[nodiscard]] std::uint32_t complete_groups() const noexcept {
        return visible_tokens_ / group_size_;
    }
    [[nodiscard]] std::uint32_t tail_tokens() const noexcept { return visible_tokens_ % group_size_; }
    [[nodiscard]] std::uint64_t epoch() const noexcept { return epoch_; }

    [[nodiscard]] QsaOwnKvLaneSnapshot snapshot() const noexcept {
        return {.visible_tokens = visible_tokens_, .epoch = epoch_};
    }

    // Publish rows that were written into the lane's MTP KV/index state (prefix prefill or the
    // whole speculative window before verification). The caller must have taken a snapshot.
    void append_rows(std::uint32_t rows) {
        const std::uint64_t next = std::uint64_t(visible_tokens_) + rows;
        if (next > std::numeric_limits<std::uint32_t>::max()) {
            throw std::invalid_argument("QSA own-KV lane visibility overflow");
        }
        visible_tokens_ = static_cast<std::uint32_t>(next);
        ++epoch_;
    }

    // Commit an accepted prefix of a previously appended speculative window. accepted == 0 is a
    // valid full rollback; accepted == window_rows keeps the whole window. The device side must
    // restore its raw tail snapshot before re-preparing the accepted prefix, then call this to
    // publish the final visibility.
    void commit_window(const QsaOwnKvLaneSnapshot& before, std::uint32_t window_rows,
                       std::uint32_t accepted) {
        if (accepted > window_rows) { throw std::invalid_argument("accepted exceeds MTP window"); }
        if (epoch_ != before.epoch + 1 || before.visible_tokens > visible_tokens_ ||
            std::uint64_t(before.visible_tokens) + window_rows != visible_tokens_) {
            throw std::invalid_argument("stale QSA own-KV lane snapshot or window mismatch");
        }
        visible_tokens_ = before.visible_tokens + accepted;
        ++epoch_;
    }

    // Drop all visible state and invalidate every outstanding snapshot. Used when a lane is
    // released/reused and no device tail restore is desired (a fresh prefill must rebuild state).
    void invalidate() noexcept {
        visible_tokens_ = 0;
        // Skip an epoch value: otherwise a zero-visible snapshot from just before invalidate
        // could look like "snapshot + one append" and be accepted as a no-op window.
        epoch_ += 2;
    }

    // Hydrate visibility after a checkpoint/state-image import or prefix prefill. The caller must
    // also restore the device raw tail/first-RoPE for this lane (copy_qsa_tail_slot_from) or
    // rebuild it from the prefix; this call only replaces the Host cursor and invalidates pending
    // snapshots. It is the only supported way to move the visible length without appending rows.
    void reset_to(std::uint32_t visible_tokens) noexcept {
        visible_tokens_ = visible_tokens;
        epoch_ += 2;
    }

private:
    std::uint32_t visible_tokens_ = 0;
    std::uint32_t group_size_     = 4;
    std::uint64_t epoch_          = 0;
};

} // namespace ninfer::models::text_arch
