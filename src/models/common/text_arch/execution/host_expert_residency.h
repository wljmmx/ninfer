#pragma once

#include "artifact/expert_reader.h"
#include "core/expert_cache.h"
#include "core/expert_file.h"
#include "core/expert_stage_stats.h"
#include "core/weight_bank.h"
#include "ninfer/ops/moe.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace ninfer::models::text_arch::execution {

// The 12-09 static-seat recipe (Qwen4Exp/Flash-Next) keeps the seat partition armed through
// prefill and had no hard failure for a fill whose expert was still served by the Device pool.
// The family defaults set this marker ONLY for Qwen4Exp; Qwen4-35B/q4native never see it, so
// their host-leg/freeze recipes keep the strict no-seat failure below and their defaults are
// unchanged.
inline bool host_legacy_static_seats_mode() noexcept {
    const char* value = std::getenv("NINFER_QWEN4EXP_LEGACY_STATIC_SEATS");
    return value != nullptr && value[0] != '\0' && value[0] != '0' &&
           std::getenv("NINFER_HOST_FREEZE") == nullptr &&
           std::getenv("NINFER_HOST_LEG_PREFILL") == nullptr;
}

// Everything the host tier needs to describe one expert bank: the slot image the loader fills, the
// plane layout the CPU kernels address through, and the geometry those views belong to.
struct HostExpertBankDesc {
    ExpertBankLayout entry;
    WeightBankLayout gate_up_layout;
    WeightBankLayout down_layout;
    WeightGeometry gate_up_geometry;
    WeightGeometry down_geometry;
    // port (sm_89): true when the artifact gives every expert its own object. It has to be carried
    // here: a per-expert artifact may still pack all those objects into one container file, so the
    // chunk's file index cannot tell the two layouts apart. Keying on it made an e2 bank report
    // `one=1` and would have addressed expert e as `base + e * stride` - the wrong image entirely.
    bool per_expert = false;
    // V13-AM: how many seats the Device pool keeps of THIS bank. The host tier's job is the
    // complement (count - resident), and both the count and the seats vary per bank - measured
    // 341/375/409 rows on one artifact - so a class-wide average cannot size it.
    std::uint32_t resident = 0;
};

// The warm tier's three budgets, in bytes and kept apart. They used to be one arena with the
// auxiliary ranges carved out of the routed range, so enabling prefetch or the second-chance band
// silently took routed slots away - the pool got smaller exactly when a cache was added. Each range
// now has its own grant: the caller reserves these separately (and routed first), and this class
// only gives each its own slots. A range that is not granted is zero; it never borrows from routed.
struct HostWarmBudget {
    std::uint64_t routed_bytes        = 0;
    std::uint64_t prefetch_bytes      = 0;
    std::uint64_t second_chance_bytes = 0;
};

// The block the tier is built on. It is allocated by the caller BEFORE the tier exists, because the
// allocator is the only thing that knows how much of this box can be mapped at this instant: asking
// for a number and hoping it holds was the failure this replaces (a 21 GiB ceiling, then 20941 MiB
// refused underneath it). `bytes` is the authority on how many slots exist - the tier derives its
// capacity from it instead of the other way round.
//
// The caller allocates it; the tier it is handed to OWNS it from then on (see HostArenaOwner) and
// gives it back when it goes away.
struct HostArenaBlock {
    void*         host   = nullptr;
    void*         device = nullptr; // Device-visible alias of `host`, null when the alias was refused
    std::uint64_t bytes  = 0;
    // port (sm_89): which half of the arena architecture this block is. Both are legitimate, and
    // which one is right is a machine question, not a preference:
    //
    //   pinned    a cudaHostAlloc(Mapped) block. The whole complement it holds is locked, so the
    //             Device can DMA straight out of it and (freeze mode) address it directly. Its size
    //             is capped by PHYSICAL RAM: a mapped request above what is free is refused, and a
    //             refusal costs the process its commit (allocate_host_arena's note). This is the tier
    //             a box whose expert payload does NOT fit in RAM has to use - it is a warm cache.
    //   pageable  a VirtualAlloc(MEM_RESERVE) range committed one slot at a time on first fill. It
    //             is ordinary system RAM, so the tier can hold the WHOLE complement when RAM can;
    //             nothing is locked, and the Device reaches it only through the upload path's pinned
    //             staging ring (ExpertCache's copy pool), never by DMA. This is the tier a box whose
    //             payload DOES fit uses - it is residency, not a cache.
    //
    // `pageable` is the only thing that distinguishes them downstream: a pageable block publishes no
    // Device alias (block.device stays null), which is exactly what the split path already keys on to
    // send every host route through an upload.
    //
    // V13-AB: `pinned_bytes` is the PREFIX of a reserved block that was committed and registered
    // (cudaHostRegister) at construction - the Strata three-state source. The prefix is locked, so a
    // Device copy leaves from it directly; everything past it stays ordinary RAM and is staged
    // through the uploader's pinned slab. A block with 0 < pinned_bytes < bytes is deliberately NOT
    // mapped: `device` stays null, so no host_direct placement can be built over a range half of
    // which the Device cannot address. Measured on this box: the mapped whole-block variant made
    // every host route a per-line PCIe read (397.6 tok/s prefill), while the staged upload from the
    // same bytes ran 968.6 - the alias is the trap, not the lock.
    std::uint64_t pinned_bytes = 0;
    // V13-AB: the ladder's piece size when the whole-prefix registration was refused. Zero means
    // `pinned_bytes` was registered as one range; otherwise it is a run of equal pieces that has to
    // be released piece by piece (cudaHostUnregister names one registered range, not a span).
    std::uint64_t pinned_slice_bytes = 0;
    // Strata 67c2a95ce: the caller may cap this prefix at the WDDM shared-segment / RAM-commit
    // allowance when the whole arena would not fit. `bytes` stays the whole arena and the bytes
    // past the prefix stay ordinary host RAM, committed per slot by HostExpertResidency::commit()
    // and staged through the uploader's pinned slab; nothing here changes.
    bool pageable = false;
};

// Ownership of that block. A block is a pinned (and mapped) cudaHostAlloc, so its bytes stay
// charged to the process as commit for as long as the pointer lives - releasing it is not
// bookkeeping, it is what makes a second Engine in the same process price its own tiers against the
// machine instead of against the first one. Measured before this existed (V10-73, 35B-e2, 4090):
// every engine left its arena behind (14550 MiB in the first round, 3684 in the second, 8846 in the
// third), the commit headroom each construction read fell 21.4 GiB -> 3.4 GiB -> 0, the host tier
// was clamped to a third of its ask, the 2 GiB pinned context arena was then refused, and the
// fourth construction could not allocate its tier at all.
//
// Freeing here rather than in the caller is the ordering that works: the block backs this tier, so
// it must outlive every slot table and every view of it, and the tier is the last owner.
struct HostArenaOwner {
    HostArenaBlock block{};

    HostArenaOwner() noexcept = default;
    explicit HostArenaOwner(HostArenaBlock value) noexcept : block(value) {}
    HostArenaOwner(const HostArenaOwner&)            = delete;
    HostArenaOwner& operator=(const HostArenaOwner&) = delete;

    ~HostArenaOwner() {
        if (block.host == nullptr) { return; }
        if (block.pageable) {
            // V13-AB: a registered prefix is ours to release before the reservation goes away. The
            // registration is a driver resource, not a page attribute: releasing the reservation
            // without it leaves the pages charged to the process.
            if (block.pinned_bytes != 0) {
                const std::uint64_t slice = block.pinned_slice_bytes != 0
                                                ? block.pinned_slice_bytes
                                                : block.pinned_bytes;
                for (std::uint64_t offset = 0; offset < block.pinned_bytes; offset += slice) {
                    const std::uint64_t piece =
                        std::min<std::uint64_t>(slice, block.pinned_bytes - offset);
                    const cudaError_t unregistered = cudaHostUnregister(
                        static_cast<std::byte*>(block.host) + offset);
                    if (unregistered != cudaSuccess) {
                        std::fprintf(stderr, "[warm] pinned prefix unregister failed for %p (%s)\n",
                                     static_cast<std::byte*>(block.host) + offset,
                                     cudaGetErrorString(unregistered));
                        std::fflush(stderr);
                        (void)cudaGetLastError();
                    }
                    if (piece == 0) { break; }
                }
            }
            // A pageable block was reserved, not locked, so there is nothing to unpin: releasing the
            // reservation is the whole release. Done with the same discipline as the pinned branch -
            // report the failure rather than swallow it, because a leaked reservation here is what
            // makes a second Engine price its tiers against a machine that is not there.
#if defined(_WIN32)
            if (VirtualFree(block.host, 0, MEM_RELEASE) == 0) {
                std::fprintf(stderr, "[warm] pageable arena release failed for %p\n", block.host);
                std::fflush(stderr);
            }
#else
            std::free(block.host);
#endif
            block = {};
            return;
        }
        // The return value of this call, not cudaGetLastError(): a stale error left by an earlier
        // allocation must not be reported as this release failing.
        const cudaError_t status = cudaFreeHost(block.host);
        if (status != cudaSuccess) {
            std::fprintf(stderr, "[warm] arena block release failed for %p (%s)\n", block.host,
                         cudaGetErrorString(status));
            std::fflush(stderr);
        }
        block = {};
    }
};

// The host half of a split expert tier. It holds one uniform slot per expert using the same entry
// image the Device pool stores. A slot is evicted coldest-first when the arena fills, so RAM holds
// what fits and everything else keeps streaming in from the artifact.
//
// The CPU op validates a host-packed bank: planes start at 0, at codes_bytes and at
// codes_bytes + high_bytes, and expert_offsets name each expert's segment. Gate/up and down begin
// at different byte origins inside that segment, so each plane view carries its own table.
class HostExpertResidency final : public HostResidency, public ExpertArenaSource {
public:
    // Reserved for the compatibility raw-pointer API below; ring tokens stay small and pool
    // tokens use the top bit, so the three namespaces cannot collide.
    static constexpr std::uint64_t kLegacyLeaseToken = std::uint64_t{1} << 62;
    HostExpertResidency(std::span<const HostExpertBankDesc> banks,
                        std::span<const ExpertFileBank> files, const ExpertBlobReader* reader,
                        HostWarmBudget budget, HostArenaBlock block = {})
        : arena_owner_(block), banks_(banks.begin(), banks.end()),
          files_(files.begin(), files.end()), reader_(reader) {
        // Ledger 112: how many threads read one fill's experts. The fill is the SSD -> RAM leg and
        // it runs at ~1 GB/s one expert after another (the reads fault mapped artifact pages), while
        // three threads faulting three of the same run's slots measured 2.5x that on this box. The
        // phase split below (claim -> read -> bind) is what makes the reads independent: after the
        // claims are placed, nothing about them can move, and the bytes are pure copies into slots.
        //
        // Ledger 113: four lanes, and each lane now drives its own overlapped queue of `fill_depth_`
        // reads on its own handles (see InputFile::begin_lane_read). The store is NVMe with a deep
        // queue; one read waited on before the next is what capped this leg, not the device.
        // Ledger 163 (P3v): eight lanes, not four. With the whole tier pinned the fill is a
        // page-cache -> pinned copy and the leg is CPU copy throughput: four lanes left the routed
        // fill of a layer at ~14 GB/s, eight at ~20 GB/s, which is 3-4 ms off `[split] upload front`
        // every layer (18.1 -> 14.7 ms measured on the 4K prefill, interleaved A/B). The clamp is 16
        // because this box has 32 logical cores and a wider queue can still help a bigger tier.
        fill_threads_ = 8;
        if (const char* value = std::getenv("NINFER_HOST_FILL_THREADS");
            value != nullptr && *value != '\0') {
            fill_threads_ = static_cast<std::uint32_t>(std::strtoul(value, nullptr, 10));
            // The warm tier's fill scales with this queue: measured on the freeze prefill, 8 -> 16
    // threads took ensure 22.3 -> 14.5 ms/layer (447.6 -> 527.0 tok/s). The cap keeps the
    // A/B honest for larger boxes without changing the default.
    fill_threads_ = std::min<std::uint32_t>(std::max<std::uint32_t>(fill_threads_, 1U), 64U);
        }
        if (std::getenv("NINFER_HOST_FILL_DEBUG") != nullptr) {
            std::fprintf(stderr, "[fill-dbg] threads=%u depth=%u freeze=%d warm=%d\n",
                         fill_threads_, fill_depth_,
                         std::getenv("NINFER_HOST_FREEZE") != nullptr ? 1 : 0,
                         std::getenv("NINFER_HOST_WARM") != nullptr ? 1 : 0);
            std::fflush(stderr);
        }
        if (const char* value = std::getenv("NINFER_HOST_FILL_DEPTH");
            value != nullptr && *value != '\0') {
            fill_depth_ = static_cast<std::uint32_t>(std::strtoul(value, nullptr, 10));
            fill_depth_ = std::min<std::uint32_t>(std::max<std::uint32_t>(fill_depth_, 1U), 64U);
        }
        // port (sm_89), ledger 98: the tier prices and lays out each bank at its OWN stride.
        // `slot_bytes_` stays the MAX stride and is only an upper bound now (warm scratch, the
        // "one slot must fit" checks); every address and every per-slot length comes from the two
        // tables `rebuild_layout()` builds (slot_offset_/slot_stride_).
        build_classes();
        const auto bank_count =
            std::max<std::uint32_t>(1U, static_cast<std::uint32_t>(banks_.size()));
        // port (sm_89), ledger 96/97: what a per-bank stride would cost, beside what one uniform
        // slot actually costs. The tier has always charged every bank the WIDEST bank's slot, which
        // is what inflates the complement (47.9 GiB asked for a ~26 GiB payload). Printed once, under
        // the same switch the rest of the tier's layout diagnostics use, because the numbers are what
        // decides whether per-bank pricing is worth its complexity on a given artifact.
        if (std::getenv("NINFER_HOST_DEBUG") != nullptr) {
            std::uint64_t payload = 0, uniform = 0, per_bank = 0, experts = 0;
            std::array<std::uint64_t, 8> strides{};
            for (const auto& bank : banks_) {
                const auto stride = slot_bytes_for(bank.entry.entry_bytes);
                payload += bank.entry.entry_bytes * bank.entry.count;
                uniform += slot_bytes_ * bank.entry.count;
                per_bank += stride * bank.entry.count;
                experts += bank.entry.count;
                strides[5] = std::min<std::uint64_t>(strides[5], stride);
                if (stride > 512 * 1024) { ++strides[0]; }
                else if (stride > 256 * 1024) { ++strides[1]; }
                else if (stride > 128 * 1024) { ++strides[2]; }
                else if (stride > 64 * 1024) { ++strides[3]; }
                else { ++strides[4]; }
                if (strides[6] == 0 || stride < strides[6]) { strides[6] = stride; }
                strides[7] = std::max<std::uint64_t>(strides[7], stride);
            }
            std::fprintf(stderr,
                         "[stride] banks=%zu experts=%llu payload=%llu MiB | one-uniform-slot=%llu MiB "
                         "(x%.2f) | per-bank=%llu MiB (x%.2f) | stride min=%llu KiB max=%llu KiB | "
                         "classes >512K:%llu >256K:%llu >128K:%llu >64K:%llu rest:%llu | "
                         "one-slot-per-bank=%llu KiB (the divisor every per-bank byte budget uses)\n",
                         banks_.size(), static_cast<unsigned long long>(experts),
                         static_cast<unsigned long long>(payload >> 20),
                         static_cast<unsigned long long>(uniform >> 20),
                         payload != 0 ? double(uniform) / double(payload) : 0.0,
                         static_cast<unsigned long long>(per_bank >> 20),
                         payload != 0 ? double(per_bank) / double(payload) : 0.0,
                         static_cast<unsigned long long>((strides[6] ? strides[6] : slot_bytes_) >> 10),
                         static_cast<unsigned long long>((strides[7] ? strides[7] : slot_bytes_) >> 10),
                         static_cast<unsigned long long>(strides[0]),
                         static_cast<unsigned long long>(strides[1]),
                         static_cast<unsigned long long>(strides[2]),
                         static_cast<unsigned long long>(strides[3]),
                         static_cast<unsigned long long>(strides[4]),
                         static_cast<unsigned long long>(stride_sum_ >> 10));
            std::fflush(stderr);
        }
        // ---- capacity, in bytes and each bank's own stride -------------------------------
        //
        // The tier used to divide every byte budget by ONE slot width - the widest bank's - which
        // is what charged a 49024 MiB complement for a 40979 MiB payload. Every byte figure below
        // is now divided by the stride the bytes will actually be laid out at: `stride_sum_` is
        // what one slot per bank costs the whole tier, so a uniform-per-bank region (the
        // second-chance band, the read-ahead) gets bytes/stride_sum_ slots a bank instead of
        // bytes/(banks * max_stride).
        //
        // Routed is the primary range and is granted first by the caller. Prefetch and the
        // second-chance band get their own bytes; they are not subtracted from routed here.
        //
        // Ranges: S [0, banks*s) per bank (the frozen set), D per class (the layer's working set),
        // C and P per bank above that. S is what "冻结一层" names, so it is the one range that must
        // never be borrowed; D is demand, and a layer's demand is not the grant divided by forty -
        // the shared range is what keeps a tier able to hold a 41-route prefill layer.
        const auto per_bank_from_bytes = [this](std::uint64_t bytes) {
            if (stride_sum_ == 0) { return std::uint32_t{0}; }
            return static_cast<std::uint32_t>(std::min<std::uint64_t>(
                bytes / stride_sum_, std::numeric_limits<std::uint32_t>::max()));
        };
        // A tier that can hold no slot at all cannot answer one fill: the floor is one widest slot.
        routed_bytes_           = std::max<std::uint64_t>(budget.routed_bytes, slot_bytes_);
        prefetch_per_bank_      = per_bank_from_bytes(budget.prefetch_bytes);
        second_chance_per_bank_ = per_bank_from_bytes(budget.second_chance_bytes);
        // The static stripe is configured later (it is a policy decision, not a budget); until
        // then every routed slot is dynamic and the tier behaves as a single-segment arena.
        static_per_bank_ = 0;
        rebuild_layout();
        // The bytes this tier may address. When the caller hands a block, its byte count is the
        // authority: the grants are trimmed to it (auxiliaries first - routed is the working set) so
        // no slot table can ever name a byte outside the block. Without a block the grants are the
        // whole answer, which is the pre-P0.1 path and only reachable when the allocator was never
        // asked.
        if (block.bytes != 0) {
            if (block.bytes < slot_bytes_) {
                throw std::runtime_error(
                    "host expert arena: the allocated block is smaller than one slot (" +
                    std::to_string(block.bytes) + " < " + std::to_string(slot_bytes_) + " bytes)");
            }
            if (arena_bytes_ > block.bytes) {
                const auto asked = arena_bytes_;
                if (second_chance_per_bank_ != 0) {
                    second_chance_per_bank_ = 0;
                    rebuild_layout();
                }
                if (arena_bytes_ > block.bytes && prefetch_per_bank_ != 0) {
                    prefetch_per_bank_ = 0;
                    rebuild_layout();
                }
                // Routed is the last thing to give: scale it to the block and rebuild. The division
                // is monotone, so this converges; a block too small for one slot per class throws.
                for (int guard = 0; guard < 8 && arena_bytes_ > block.bytes; ++guard) {
                    const auto scaled = static_cast<std::uint64_t>(
                        static_cast<double>(routed_bytes_) * static_cast<double>(block.bytes) /
                        static_cast<double>(arena_bytes_));
                    routed_bytes_ = std::max<std::uint64_t>(scaled, slot_bytes_);
                    rebuild_layout();
                }
                if (arena_bytes_ > block.bytes) {
                    throw std::runtime_error(
                        "host expert arena: the allocated block cannot hold one slot per bank (" +
                        std::to_string(block.bytes) + " < " + std::to_string(arena_bytes_) + ")");
                }
                std::fprintf(stderr,
                             "[warm] arena block trims the tier: block=%llu MiB, the grants asked "
                             "%llu MiB (routed now %llu MiB, second-chance %u/bank, read-ahead "
                             "%u/bank)\n",
                             static_cast<unsigned long long>(block.bytes >> 20),
                             static_cast<unsigned long long>(asked >> 20),
                             static_cast<unsigned long long>(routed_bytes_ >> 20),
                             second_chance_per_bank_, prefetch_per_bank_);
                std::fflush(stderr);
            }
        }
        // The block already exists, so the tier starts from it: every byte it addresses is inside
        // what the allocator granted, and `arena()` has nothing left to allocate. The DEVICE ALIAS is
        // published on the first `arena()` call, not here - the split path asks
        // `arena_device_base()` before the layer's first fill, and an alias that appears one layer
        // early turns that layer's routes into Device-direct placements instead of CPU-leg ones.
        // That is a real change of arithmetic order (measured: ppl114 6.017490 with the alias early
        // vs 6.024313 with it published at first use, same 17203 slots), so the timing is kept.
        if (block.bytes != 0) {
            arena_                = static_cast<std::byte*>(block.host);
            arena_device_pending_ = static_cast<std::byte*>(block.device);
            // A pageable block is not locked, so it is not "pinned": commit() has to VirtualAlloc
            // each slot on first fill, and no Device alias is ever published (block.device is null by
            // construction, and the pending pointer therefore stays null too).
            pinned_               = !block.pageable;
            // V13-AB: the prefix a reserved block registered at construction. It is the only part of
            // a pageable block a Device copy may leave from directly; every slot past it is staged.
            pinned_bytes_ = pinned_ ? arena_bytes_
                                    : std::min<std::uint64_t>(block.pinned_bytes, arena_bytes_);
            if (pinned_bytes_ != 0 && pinned_bytes_ < arena_bytes_) {
                std::uint32_t pinned_slots = 0;
                for (std::uint32_t slot = 0; slot < slot_capacity_; ++slot) {
                    if (slot_offset_[slot] + slot_stride_[slot] <= pinned_bytes_) { ++pinned_slots; }
                }
                std::fprintf(stderr,
                             "[warm] pinned prefix covers %u of %u slots (%.2f of %.2f GiB); the rest "
                             "is pageable and staged\n",
                             pinned_slots, slot_capacity_,
                             static_cast<double>(pinned_bytes_) / 1073741824.0,
                             static_cast<double>(arena_bytes_) / 1073741824.0);
                std::fflush(stderr);
            }
            // Ledger 130: pin the tier, but do NOT publish the Device alias. With the alias up the
            // kernels read host rows over PCIe one line at a time - measured 200.2 tok/s against
            // 634.2 on the pageable arm with only a third of the host time and a 13.4% residual,
            // i.e. the cost sat inside "GPU busy". Keeping the block pinned but unmapped makes the
            // split path upload instead, and a pinned source batches at 21.88 GB/s (ledger 129 probe)
            // with no CPU memcpy at all.
            if (std::getenv("NINFER_HOST_NO_ALIAS") != nullptr) { arena_device_pending_ = nullptr; }
            std::fprintf(stderr,
                         "[warm] arena block taken: kind=%s bytes=%llu slots=%u routed=%u "
                         "pinned=%llu MiB device_alias=%s (published on first use)\n",
                         pinned_ ? "pinned"
                                 : (pinned_bytes_ != 0 ? "pinned-prefix"
                                                       : "pageable"),
                         static_cast<unsigned long long>(arena_bytes_), slot_capacity_,
                         routed_capacity_, static_cast<unsigned long long>(pinned_bytes_ >> 20),
                         pinned_ ? (block.device != nullptr ? "pending" : "absent")
                                 : "none-by-design");
            std::fflush(stderr);
        }
        std::fill(used_dynamic_.begin(), used_dynamic_.end(), std::uint32_t{0});
        static_used_.assign(bank_count, 0);
        used_prefetch_.assign(bank_count, 0);
        second_chance_used_.assign(bank_count, 0);
        second_chance_free_.resize(bank_count);
        static_frozen_bank_.assign(bank_count, 0);
        if (second_chance_slots_ != 0 || prefetch_slots_ != 0) {
            std::fprintf(stderr,
                         "[warm] striped arena: banks=%u routed=%u static/bank=%u "
                         "dynamic=%u second-chance/bank=%u read-ahead/bank=%u (slots %u)\n",
                         bank_count, routed_capacity_, static_per_bank_,
                         dynamic_capacity_, second_chance_per_bank_, prefetch_per_bank_,
                         slot_capacity_);
            std::fflush(stderr);
        }
        if (std::getenv("NINFER_HOST_WARM") != nullptr || std::getenv("NINFER_HOST_FREEZE") != nullptr) {
            std::fprintf(stderr,
                         "[warm] arena path enabled: CPU half reads the pinned tier, in-place "
                         "artifact addressing disabled\n");
            std::fflush(stderr);
        }
        slot_bank_.assign(slot_capacity_, kNone);
        slot_expert_.assign(slot_capacity_, kNone);
        slot_last_use_.assign(slot_capacity_, 0);
        // port (sm_89): slots whose bytes a Device copy is reading right now. Handing out the pointer in
        // arena_image() is the only moment that becomes true, and uploads_settled() is the only moment
        // it stops - see the note on ExpertArenaSource.
        in_flight_.assign(slot_capacity_, 0);
        // port (sm_89): slots the read-ahead filled and no routed layer has used yet. Per slot, not
        // per expert, because that is the lifetime that matters: whichever expert the slot holds
        // next loses the mark, and only a hit on the same slot can count as usefulness.
        prefetched_.assign(slot_capacity_, 0);
        // Q20 second leg: slots a queued GEMM is addressing. Two generations, see begin_layer().
        device_held_.assign(slot_capacity_, 0);
        device_held_prev_.assign(slot_capacity_, 0);
        // P4.1: opt-in static host seats. Runs after the final layout is known, because a seat is a
        // fixed page inside D: each bank's per-class complement is reserved for it here, once, and
        // claim() hands that page back for the rest of the process.
        {
            const char* preserve = std::getenv("NINFER_SEAT_PRESERVE");
            seat_preserve_ = preserve != nullptr && *preserve != '\0' && preserve[0] != '0';
        }
        plan_static_seats();

        state_.resize(banks_.size());
        direct_.assign(banks_.size(), false);
        // Q69: one bit per expert per bank, so a warming pass can tell "already in the page cache"
        // from "must be read". Sized here rather than lazily because load() asks the question on
        // every fill and a size check per fill is not worth the branch.
        warmed_.resize(files_.size());
        // V13-BF: one saturating read counter per expert, so the backfill can wait for a re-read
        // instead of keeping a one-off miss. Flat because the gate runs before either lock and a
        // per-bank vector would make that read a double indirection on every artifact read.
        {
            std::uint32_t expert_total = 0;
            expert_base_.assign(banks_.size(), 0);
            for (std::size_t i = 0; i < banks_.size(); ++i) {
                expert_base_[i] = expert_total;
                expert_total += static_cast<std::uint32_t>(banks_[i].entry.count);
            }
            if (expert_reads_ == nullptr || expert_reads_count_ != expert_total) {
                expert_reads_      = std::make_unique<std::atomic<std::uint8_t>[]>(expert_total);
                expert_reads_count_ = expert_total;
                for (std::uint32_t i = 0; i < expert_total; ++i) {
                    expert_reads_[i].store(0, std::memory_order_relaxed);
                }
            }
        }
        for (std::size_t i = 0; i < banks_.size(); ++i) {
            auto& s = state_[i];
            s.slot_of.assign(banks_[i].entry.count, kNone);
            s.gate_up_offsets.assign(banks_[i].entry.count, 0);
            s.down_offsets.assign(banks_[i].entry.count, 0);
            s.gu_codes.assign(banks_[i].entry.count, 0);
            s.gu_high.assign(banks_[i].entry.count, 0);
            s.gu_scales.assign(banks_[i].entry.count, 0);
            s.dn_codes.assign(banks_[i].entry.count, 0);
            s.dn_high.assign(banks_[i].entry.count, 0);
            s.dn_scales.assign(banks_[i].entry.count, 0);

            // port (sm_89): a bank that lives in one object can be addressed where it already is.
            // The artifact parent then holds every expert's rows, so the CPU op addresses expert e
            // by row range and nothing has to be copied. Only the fused layout qualifies: the
            // per-expert layout spreads the bank over one object per expert, which a single parent
            // cannot describe, so it keeps the arena path.
            const auto& bank_files = i < files_.size() ? files_[i] : ExpertFileBank{};
            // A per-expert bank never qualifies, whatever its container looks like: its experts are
            // separate objects, and one parent can only describe one of them.
            const bool one_object =
                !banks_[i].per_expert && !bank_files.experts.empty() &&
                !bank_files.experts.front().chunks.empty() &&
                std::all_of(bank_files.experts.begin(), bank_files.experts.end(),
                            [&](const ExpertFileEntry& entry) {
                                return !entry.chunks.empty() &&
                                       entry.chunks.front().file_index ==
                                           bank_files.experts.front().chunks.front().file_index;
                            });
            const auto gate_up_base =
                one_object && reader_ != nullptr
                    ? reader_->object_base(bank_files.experts.front().chunks.front().file_index)
                    : nullptr;
            const auto down_base =
                one_object && reader_ != nullptr
                    ? reader_->object_base(bank_files.experts.front().chunks.back().file_index)
                    : nullptr;
            if (std::getenv("NINFER_HOST_DEBUG") != nullptr && i < 2) {
                std::fprintf(stderr,
                             "[direct] bank=%zu one=%d per_expert=%d count=%u base=%p/%p\n", i,
                             int(one_object), int(banks_[i].per_expert),
                             banks_[i].entry.count, static_cast<const void*>(gate_up_base),
                             static_cast<const void*>(down_base));
            }
            // A bank that fits in one object can be addressed in place. The gate is the pair of
            // bases: a non-null base means the object was mapped, and the bank's experts sit at
            // expert * expert_stride inside it. Off by default: the addressing is only correct if
            // the bank is plane-major with a stride matching its own plane, so it stays behind a
            // switch until that has been verified against the PPL gate.
            // port (sm_89): in-place addressing is the default now that both layouts resolve. The
            // branch picks itself per bank - a fused bank has one object for the whole bank, a
            // per-expert bank has one object per expert - and each one verifies its own layout
            // before it is used, falling back to the copying path when the check fails.
            // NINFER_HOST_COPY=1 forces the copying path, which is what the split gate compares
            // against. The freeze mode is an arena mode by definition: its whole placement is a
            // slot table in this tier, so a run that sets only NINFER_HOST_FREEZE must not fall
            // back to in-place artifact addressing (which never fills a slot at all).
            static const bool warm_arena = std::getenv("NINFER_HOST_WARM") != nullptr ||
                                           std::getenv("NINFER_HOST_FREEZE") != nullptr;
            // NINFER_WARM_DIRECT=1: the Q20 prototype - let a warm-arena run take the in-place
            // artifact addressing as well, so the GPU host leg names the artifact mapping instead
            // of a filled slot. Off by default: the warm placement is a slot table, and a run that
            // mixes the two addressing forms must opt in explicitly.
            static const bool warm_direct =
                warm_arena && std::getenv("NINFER_WARM_DIRECT") != nullptr;
            static const bool allow_direct =
                std::getenv("NINFER_HOST_COPY") == nullptr && !managed_even_in_place() &&
                (!warm_arena || warm_direct);
            // port (sm_89): a fused bank keeps codes, high and scales in three runs per matrix, far
            // apart inside one object, so one per-expert offset cannot name all three. Each plane
            // gets its own table (WeightBankView::codes_offsets and friends), filled from the chunk
            // table - which is the authority on where a run starts, and is object relative, the same
            // convention the per-expert plan below uses.
            if (allow_direct && !banks_[i].per_expert && reader_ != nullptr &&
                !bank_files.experts.empty() && banks_[i].entry.count > 0) {
                const auto& entry     = banks_[i].entry;
                const auto& gu_layout = banks_[i].gate_up_layout;
                const auto& dn_layout = banks_[i].down_layout;
                const auto count      = static_cast<std::uint32_t>(entry.count);
                // The two matrices may live in different objects (the 35B artifact keeps gate_up and
                // down apart), so each is resolved from its own object and addressed from that
                // object's base: a chunk's offset is object relative, never file relative.
                bool usable = !bank_files.experts.front().chunks.empty();
                const std::uint32_t gate_up_object =
                    usable ? bank_files.experts.front().chunks.front().file_index : 0;
                std::uint32_t down_object = gate_up_object;
                for (const auto& chunk : bank_files.experts.front().chunks) {
                    if (chunk.image_offset >= entry.down_codes.offset) {
                        down_object = chunk.file_index;
                        break;
                    }
                }
                // widest chunk seen per plane: the layout and the artifact do not agree on it.
                std::uint64_t plane_bytes[6] = {};
                for (std::uint32_t e = 0; e < count && usable; ++e) {
                    const auto& ex = bank_files.experts[e];
                    if (ex.chunks.empty()) {
                        usable = false;
                        break;
                    }
                    for (const auto& chunk : ex.chunks) {
                        // Sort by the plane's image range, not by "before the next plane": a q4
                        // gate_up has no high plane, so its high offset equals its scales offset.
                        const struct {
                            std::uint64_t begin, bytes;
                            std::vector<std::uint64_t>* target;
                        } planes[] = {
                            {entry.codes.offset, entry.codes.bytes, &s.gu_codes},
                            {entry.high.offset, entry.high.bytes, &s.gu_high},
                            {entry.scales.offset, entry.scales.bytes, &s.gu_scales},
                            {entry.down_codes.offset, entry.down_codes.bytes, &s.dn_codes},
                            {entry.down_high.offset, entry.down_high.bytes, &s.dn_high},
                            {entry.down_scales.offset, entry.down_scales.bytes, &s.dn_scales},
                        };
                        int index = -1;
                        for (int pi = 0; pi < 6; ++pi) {
                            const auto& plane = planes[pi];
                            if (!plane.bytes) { continue; }
                            if (chunk.image_offset >= plane.begin &&
                                chunk.image_offset < plane.begin + plane.bytes) {
                                index = pi;
                                break;
                            }
                        }
                        if (index < 0) {
                            usable = false;
                            break;
                        }
                        // A matrix is addressed from the base of the object that carries it, so a
                        // chunk of one matrix never borrows the other's object.
                        if (chunk.file_index != (index < 3 ? gate_up_object : down_object)) {
                            usable = false;
                            break;
                        }
                        plane_bytes[index] = std::max(plane_bytes[index], chunk.bytes);
                        // Only a plane's first segment names its origin; the rest continue it.
                        if (chunk.image_offset == planes[index].begin) {
                            (*planes[index].target)[e] = chunk.file_offset;
                        }
                    }
                }
                // The backing has to cover what plane() checks: every origin plus that plane's size.
                std::uint64_t extent = 0;
                const auto reach     = [&](const std::vector<std::uint64_t>& table,
                                       std::uint64_t bytes) {
                    if (!bytes) { return; }
                    for (const auto origin : table) { extent = std::max(extent, origin + bytes); }
                };
                reach(s.gu_codes, std::max<std::uint64_t>(gu_layout.codes.expert_bytes, plane_bytes[0]));
                reach(s.gu_high, std::max<std::uint64_t>(gu_layout.high.expert_bytes, plane_bytes[1]));
                reach(s.gu_scales,
                      std::max<std::uint64_t>(gu_layout.scales.expert_bytes, plane_bytes[2]));
                const auto gate_up_extent = extent;
                extent                    = 0;
                reach(s.dn_codes, std::max<std::uint64_t>(dn_layout.codes.expert_bytes, plane_bytes[3]));
                reach(s.dn_high, std::max<std::uint64_t>(dn_layout.high.expert_bytes, plane_bytes[4]));
                reach(s.dn_scales,
                      std::max<std::uint64_t>(dn_layout.scales.expert_bytes, plane_bytes[5]));
                const auto down_extent = extent;
                const auto* gate_up_base = usable ? reader_->object_base(gate_up_object) : nullptr;
                const auto* down_base    = usable ? reader_->object_base(down_object) : nullptr;
                if (gate_up_base != nullptr && down_base != nullptr) {
                    s.gate_up_parent.geometry       = banks_[i].gate_up_geometry;
                    s.gate_up_parent.geometry.bytes = gate_up_extent;
                    s.gate_up_parent.device         = Device::cpu();
                    s.gate_up_parent.data           = gate_up_base;
                    s.down_parent.geometry          = banks_[i].down_geometry;
                    s.down_parent.geometry.bytes    = down_extent;
                    s.down_parent.device            = Device::cpu();
                    s.down_parent.data              = down_base;
                    s.gate_up.parent         = &s.gate_up_parent;
                    s.gate_up.layout         = with_zero_planes(gu_layout);
                    s.gate_up.codes_offsets  = s.gu_codes.data();
                    s.gate_up.high_offsets   = s.gu_high.data();
                    s.gate_up.scales_offsets = s.gu_scales.data();
                    s.gate_up.expert_offsets = nullptr;
                    s.down.parent         = &s.down_parent;
                    s.down.layout         = with_zero_planes(dn_layout);
                    s.down.codes_offsets  = s.dn_codes.data();
                    s.down.high_offsets   = s.dn_high.data();
                    s.down.scales_offsets = s.dn_scales.data();
                    s.down.expert_offsets = nullptr;
                    s.view.gate_up        = s.gate_up;
                    s.view.down           = s.down;
                    direct_[i]            = true;
                    if (std::getenv("NINFER_HOST_DEBUG") != nullptr && i < 2) {
                        std::fprintf(stderr,
                                     "[fused-in-place] bank=%zu experts=%u gu_codes=%llu "
                                     "gu_scales=%llu dn_codes=%llu dn_scales=%llu gu_extent=%llu "
                                     "dn_extent=%llu\n",
                                     i, count, (unsigned long long)s.gu_codes.front(),
                                     (unsigned long long)s.gu_scales.front(),
                                     (unsigned long long)s.dn_codes.front(),
                                     (unsigned long long)s.dn_scales.front(),
                                     (unsigned long long)gate_up_extent,
                                     (unsigned long long)down_extent);
                    }
                    continue;
                }
            }

            // port (sm_89): a per-expert bank is addressable in place. Its experts are one object
            // each, so the bank needs one mapping per matrix plus each expert's object offset inside
            // that mapping: the chunk table names objects and offsets inside them (object relative,
            // the convention every reader now shares), and object_mapping_of() answers where an
            // object sits in its file. No ensure, no arena bytes, no second pass over 2.8 MB per
            // layer.
            //
            // The image is contiguous per matrix, not as a whole: on the 35B artifact an expert's
            // gate_up run sits at 3,383,009,792 and its down run 284 MB later (measured). Each
            // matrix has its own parent and its own offset table, so the two runs are resolved
            // independently - which is exactly why the single-parent form failed before. The offset
            // stored is `object_offset_in_file + run_in_object + plane_offset_in_image`, the same
            // shape the arena branch stores as `slot * slot_bytes + plane_offset`, so the op cannot
            // tell the two apart. An object that crosses a part boundary has no single mapping, so
            // such a bank keeps the arena path.
            if (allow_direct && banks_[i].per_expert && reader_ != nullptr &&
                !bank_files.experts.empty() && !bank_files.experts.front().chunks.empty()) {
                const auto& entry       = banks_[i].entry;
                const auto down_origin  = entry.down_codes.offset;
                const auto experts      = bank_files.experts.size();
                bool usable             = true;
                std::uint64_t widest_end = 0;
                std::vector<std::uint64_t> gate_up_run(experts, 0);
                std::vector<std::uint64_t> down_run(experts, 0);
                std::vector<std::uint32_t> gate_up_object(experts, 0);
                std::vector<std::uint32_t> down_object(experts, 0);
                const std::byte* gate_up_base = nullptr;
                const std::byte* down_base    = nullptr;
                // Each expert's matrix is its own object, so each has its own offset inside the
                // solved mapping. One offset for the whole bank addresses every expert inside the
                // first expert's object - the run below is object relative, so it cannot carry the
                // per-expert part.
                std::vector<std::uint64_t> gate_up_place(experts, 0);
                std::vector<std::uint64_t> down_place(experts, 0);
                // The planes are stored plane-major across the bank, so each expert's run base
                // differs (run_base + expert * stride). What has to hold is that, inside one expert
                // and one matrix, every chunk names the same object and the same run: that is what
                // makes the pair of pointers the op derives from `base + offset[e]` land on the
                // right bytes.
                for (std::size_t e = 0; e < experts && usable; ++e) {
                    const auto& expert_entry = bank_files.experts[e];
                    if (expert_entry.chunks.empty()) { usable = false; break; }
                    bool have_gate_up = false, have_down = false;
                    for (const auto& chunk : expert_entry.chunks) {
                        const auto run      = chunk.file_offset - chunk.image_offset;
                        const bool is_down  = chunk.image_offset >= down_origin;
                        auto& base          = is_down ? down_run[e] : gate_up_run[e];
                        auto& object        = is_down ? down_object[e] : gate_up_object[e];
                        auto& seen          = is_down ? have_down : have_gate_up;
                        if (!seen) {
                            base   = run;
                            object = chunk.file_index;
                            seen   = true;
                        } else if (base != run || object != chunk.file_index) {
                            usable = false;
                            break;
                        }
                    }
                    if (!usable) { break; }
                    const auto gate_up_mapping = artifact::object_mapping_of(*reader_, gate_up_object[e]);
                    const auto down_mapping    = artifact::object_mapping_of(*reader_, down_object[e]);
                    if (!gate_up_mapping || !down_mapping) {
                        usable = false;
                        break;
                    }
                    // One base per matrix: the first expert names it, and every later expert has to
                    // sit in the same mapping - a second file is a second address space, and offsets
                    // from one do not address the other.
                    if (e == 0) {
                        gate_up_base = gate_up_mapping->base;
                        down_base    = down_mapping->base;
                    } else if (gate_up_mapping->base != gate_up_base ||
                               down_mapping->base != down_base) {
                        usable = false;
                        break;
                    }
                    gate_up_place[e] = gate_up_mapping->offset;
                    down_place[e]    = down_mapping->offset;
                    // Every chunk already lies inside the object it named (the loader built it from
                    // the object's own payload range), so the run base is inside that object by
                    // construction; what the mapping has to guarantee is only that the base pointer
                    // comes from the file the object was solved in.
                    widest_end = std::max<std::uint64_t>(
                        widest_end, gate_up_place[e] + gate_up_run[e] + entry.entry_bytes);
                    widest_end = std::max<std::uint64_t>(
                        widest_end, down_place[e] + down_run[e] + entry.entry_bytes);
                }
                if (usable) {
                    for (std::size_t e = 0; e < experts; ++e) {
                        s.gate_up_offsets[e] = gate_up_place[e] + gate_up_run[e] + entry.codes.offset;
                        s.down_offsets[e]    = down_place[e] + down_run[e] + entry.down_codes.offset;
                    }
                    s.gate_up_parent.geometry       = banks_[i].gate_up_geometry;
                    s.gate_up_parent.geometry.bytes = widest_end;
                    s.gate_up_parent.device         = Device::cpu();
                    s.gate_up_parent.data           = gate_up_base;
                    s.down_parent.geometry          = banks_[i].down_geometry;
                    s.down_parent.geometry.bytes    = widest_end;
                    s.down_parent.device            = Device::cpu();
                    s.down_parent.data              = down_base;
                    s.gate_up.parent         = &s.gate_up_parent;
                    s.gate_up.layout         = with_packed_planes(banks_[i].gate_up_layout);
                    s.gate_up.expert_offsets = s.gate_up_offsets.data();
                    s.down.parent         = &s.down_parent;
                    s.down.layout         = with_packed_planes(banks_[i].down_layout);
                    s.down.expert_offsets = s.down_offsets.data();
                    s.view.gate_up        = s.gate_up;
                    s.view.down           = s.down;
                    direct_[i]            = true;
                    if (std::getenv("NINFER_HOST_DEBUG") != nullptr && i < 2) {
                        std::fprintf(stderr,
                                     "[in-place] bank=%zu object=%u experts=%zu gu_run=%llu "
                                     "dn_run=%llu end=%llu mapped=%p/%p\n",
                                     i, gate_up_object.front(), experts,
                                     (unsigned long long)gate_up_run.front(),
                                     (unsigned long long)down_run.front(),
                                     (unsigned long long)widest_end,
                                     static_cast<const void*>(gate_up_base),
                                     static_cast<const void*>(down_base));
                    }
                    continue;
                }
                if (std::getenv("NINFER_HOST_DEBUG") != nullptr && i < 2) {
                    std::fprintf(stderr, "[in-place] bank=%zu usable=%d mapped=null\n", i,
                                 int(usable));
                }
            }

            // The arena, not the artifact parent, is the backing these views address: the offset
            // table runs over the whole slot range, so the span check has to see the arena size.
            s.gate_up_parent.geometry       = banks_[i].gate_up_geometry;
            s.gate_up_parent.geometry.bytes = arena_bytes_;
            s.gate_up_parent.device         = Device::cpu();
            s.down_parent.geometry          = banks_[i].down_geometry;
            s.down_parent.geometry.bytes    = arena_bytes_;
            s.down_parent.device            = Device::cpu();

            s.gate_up.parent         = &s.gate_up_parent;
            s.gate_up.layout         = with_packed_planes(banks_[i].gate_up_layout);
            s.gate_up.expert_offsets = s.gate_up_offsets.data();

            s.down.parent         = &s.down_parent;
            s.down.layout         = with_packed_planes(banks_[i].down_layout);
            s.down.expert_offsets = s.down_offsets.data();

            s.view.gate_up = s.gate_up;
            s.view.down    = s.down;
        }
    }

    // port (sm_89): R3's shape, in one place so the budget that reserves the bytes and the class
    // that uses them cannot disagree.
    //
    // P4.2c: the rounding block is the tier's wasted bytes per seat. At 128 KiB a 49,024-seat
    // static plan cost 32,018 MiB of slots for 28,034 MiB of expert bytes - 3,984 MiB of padding
    // that a box which must keep the pin under Strata's `STRATA_ARENA_PIN_GIB=29` cannot spare.
    // The static-seat mode therefore rounds at 32 KiB (measured: the plan fits 29,696 MiB with
    // every seat pinned); `NINFER_HOST_SLOT_ALIGN_KB` names another block for A/B. The slices
    // pack per class, so the stride only has to hold the expert image contiguously - no copy
    // engine alignment is involved on the mapped-read path.
    static std::uint64_t slot_bytes_for(std::uint64_t entry_bytes) {
        static const std::uint64_t kBlock = [] {
            const bool static_geometry = std::getenv("NINFER_HOST_STATIC_SEATS") != nullptr ||
                                         std::getenv("NINFER_HOST_STATIC_GEOMETRY") != nullptr;
            std::uint64_t kb = static_geometry ? 32u : 128u;
            if (const char* value = std::getenv("NINFER_HOST_SLOT_ALIGN_KB");
                value != nullptr && *value != '\0') {
                kb = std::strtoull(value, nullptr, 10);
            }
            if (kb < 4) { kb = 4; }
            if (kb > 128) { kb = 128; }
            return kb * 1024;
        }();
        return (entry_bytes + kBlock - 1) / kBlock * kBlock;
    }
    // port (sm_89), ledger 99: what one slot per bank costs the whole tier - the sum of every bank's
    // OWN stride, which is the number the layout charges (`stride_sum_`, built by build_classes()).
    // A byte budget that has to buy one slot per bank must divide by this, not by banks x widest
    // stride: the latter priced 32 read-ahead slots at 32 MiB when one slot per bank costs 91.5 MiB,
    // so the tier divided that grant by its own sum and laid out ZERO slots a bank - the region was
    // switched on and empty (measured, ledger 99). `entry_bytes` projects a bank to its entry image,
    // so the tier's own HostExpertBankDesc and the cache's ExpertBankLayout both come through this
    // one formula - `slot_bytes_for`.
    template <typename Banks, typename EntryBytes>
    static std::uint64_t stride_sum_for(const Banks& banks, EntryBytes entry_bytes) {
        std::uint64_t sum = 0;
        for (const auto& bank : banks) { sum += slot_bytes_for(entry_bytes(bank)); }
        return sum;
    }
    // Slots the read-ahead owns. Zero unless the read-ahead is on: an off switch must not move the
    // arena size, or "prefetch off" would stop being the baseline it is compared against.
    //
    // ledger 100: NINFER_PREFETCH_SLOTS is the DEVICE prediction region's name - the region carved
    // out of each bank's routed seats (core/expert_cache.cpp). It used to size this band too, so
    // every host read-ahead experiment was also a Device experiment: 32 slots there cut pool
    // residency 24704 -> 20096 and the run collapsed to 2.4/4.1 tok/s while a 4608-slot
    // second-chance band alone cost nothing (12.5/17.9). The band has its own name now.
    // NINFER_PREFETCH stays the gate for BOTH regions. The old name is still read here as a
    // FALLBACK so an arm recorded before this change runs unchanged - prefetch_slots_source()
    // says which of the two was in force, because a band of N slots without its source cannot be
    // told from a default that grew.
    static std::uint32_t prefetch_slots_from_env() {
        if (std::getenv("NINFER_PREFETCH") == nullptr) { return 0; }
        if (const char* value = std::getenv("NINFER_HOST_PREFETCH_SLOTS");
            value != nullptr && *value != '\0') {
            return static_cast<std::uint32_t>(std::strtoul(value, nullptr, 10));
        }
        if (const char* value = std::getenv("NINFER_PREFETCH_SLOTS");
            value != nullptr && *value != '\0') {
            return static_cast<std::uint32_t>(std::strtoul(value, nullptr, 10));
        }
        return 128;
    }
    // Which knob the read-ahead's count came from. Printed once, beside the Device region's own
    // source, in model_instance's `[ctl] prefetch knobs:` line.
    static const char* prefetch_slots_source() {
        if (std::getenv("NINFER_PREFETCH") == nullptr) { return "off"; }
        if (const char* value = std::getenv("NINFER_HOST_PREFETCH_SLOTS");
            value != nullptr && *value != '\0') {
            return "NINFER_HOST_PREFETCH_SLOTS";
        }
        if (const char* value = std::getenv("NINFER_PREFETCH_SLOTS");
            value != nullptr && *value != '\0') {
            return "NINFER_PREFETCH_SLOTS(fallback)";
        }
        return "default";
    }
    // port (sm_89): Q53's second-chance band. Off in the streaming path, where a region that changes
    // where an evicted expert goes changes the read behaviour and has to be measurable against a run
    // without it. The freeze mode turns it on by default: its D is deliberately smaller than the
    // complement, so a second chance is the difference between an eviction and a re-read. 160 slots
    // is 4 a bank on this model; NINFER_WARM_SECOND_CHANCE_SLOTS overrides.
    static std::uint32_t second_chance_slots_from_env() {
        const char* value = std::getenv("NINFER_WARM_SECOND_CHANCE_SLOTS");
        // v8 renamed the band; keep the old spelling as an input alias so recorded experiments are
        // still runnable, but never print the old name as if it were the current one.
        if (value == nullptr || *value == '\0') { value = std::getenv("NINFER_WARM_COLD_SLOTS"); }
        if (value != nullptr && *value != '\0') {
            return static_cast<std::uint32_t>(std::strtoul(value, nullptr, 10));
        }
        return std::getenv("NINFER_HOST_FREEZE") != nullptr ? 160U : 0U;
    }
    // Bytes those slots add to the arena, so the ledger can be told before the arena exists. The
    // argument is `stride_sum_for(banks, ...)` - one slot per bank at each bank's own stride - which
    // is exactly the divisor the tier applies to this number below (bytes/stride_sum_ gives that
    // many slots a bank). Pricing it at the widest bank's slot asked 32% too much here.
    static std::uint64_t prefetch_bytes_for(std::uint64_t stride_sum) {
        return std::uint64_t{prefetch_slots_from_env()} * stride_sum;
    }
    // Q53: the second-chance band asks for its own bytes now. Zero unless NINFER_WARM_SECOND_CHANCE_SLOTS
    // says otherwise; the caller reserves it separately and never subtracts it from routed.
    static std::uint64_t second_chance_bytes_for(std::uint64_t stride_sum) {
        return std::uint64_t{second_chance_slots_from_env()} * stride_sum;
    }

    ~HostExpertResidency() override {
        {
            std::lock_guard<std::mutex> guard(fill_mutex_);
            fill_stop_ = true;
        }
        fill_cv_.notify_all();
        if (fill_worker_.joinable()) { fill_worker_.join(); }
        // V13-BF: the run's total. Printed whenever the arm could have backfilled (on, or auto -
        // where a single stream sums to seats=0 and says so), so the baseline 0/off arm's log is
        // exactly what it was.
        if (backfill_mode() != BackfillMode::kOff) {
            std::fprintf(stderr,
                         "[tier-backfill] done seats=%llu drops=%llu bytes=%.1fMB "
                         "evictions=%llu first=%llu min_reads=%u\n",
                         static_cast<unsigned long long>(stats_.backfills),
                         static_cast<unsigned long long>(stats_.backfill_drops),
                         static_cast<double>(stats_.backfill_bytes) / (1024.0 * 1024.0),
                         static_cast<unsigned long long>(stats_.evictions),
                         static_cast<unsigned long long>(stats_.backfill_first_reads),
                         backfill_min_reads());
            std::fflush(stderr);
        }
    }

    void ensure(ExpertBankId bank, std::span<const std::int32_t> experts,
                const std::int32_t* resident_mask) override {
        // port (sm_89): the slot tables and the arena are mutated here and read by the uploader in
        // arena_image(), and D1 wants the fill on its own thread. One lock covers all three entry
        // points so that is a safe call to make; without it the two threads would race on slot_of.
        //
        // V10-85: this is the streaming leg's artifact read, and it blocks the layer's own thread, so
        // it is the one number a per-layer fill price can be measured from. Timed from BEFORE the
        // lock, because waiting for it is part of the layer's wall too; two clocks per layer, no
        // other cost (core/expert_stage_stats.h says where the counter goes and who reads it).
        // V13-BF: one fill in flight at a time, and none while the read side is backfilling. The
        // parallel fill's middle phase writes slot bytes with NO lock held (see fill_parallel), so
        // its window has to be exclusive against the only other writer of slot bytes.
        std::lock_guard<std::mutex> window(backfill_window_mutex_);
        const auto stage_begin = std::chrono::steady_clock::now();
        if (fill_threads_ > 1 && experts.size() >= kParallelFillFloor) {
            fill_parallel(bank, experts, resident_mask);
        } else {
            std::lock_guard<std::mutex> guard(mutex_);
            fill_locked(bank, experts, resident_mask, /*prefetch=*/false, nullptr);
        }
        auto& stage = ninfer::core::expert_stage_stats();
        stage.read_seconds +=
            std::chrono::duration<double>(std::chrono::steady_clock::now() - stage_begin).count();
        ++stage.read_calls;
    }

    // Ledger 117: the head start of the read leg. Same fill as ensure(), but a seat it cannot take is
    // dropped instead of raised: this list is the NEXT layer's set (chosen before that layer's routing
    // exists), so it is a guess by construction and a guess may lose. The producer runs it in queue
    // order - behind the current step's own jobs - so a step's bytes are never queued behind it.
    void fill_ahead(ExpertBankId bank, std::span<const std::int32_t> experts) {
        std::lock_guard<std::mutex> window(backfill_window_mutex_); // V13-BF: see ensure()
        const auto stage_begin = std::chrono::steady_clock::now();
        if (fill_threads_ > 1 && experts.size() >= kParallelFillFloor) {
            fill_parallel(bank, experts, nullptr, /*speculative=*/true);
        } else {
            std::lock_guard<std::mutex> guard(mutex_);
            fill_locked(bank, experts, nullptr, /*prefetch=*/false, nullptr);
        }
        auto& stage = ninfer::core::expert_stage_stats();
        stage.read_seconds +=
            std::chrono::duration<double>(std::chrono::steady_clock::now() - stage_begin).count();
        ++stage.read_calls;
    }

    // Ledger 112: the same routed fill, but handed to the producer thread so the layer thread can
    // finish everything that does not need the bytes (the Device pool's install, its publish and the
    // upload list) before it waits. `fill_barrier()` is the single hand-off point. The leg stays
    // dormant when nothing is queued - a resident layer submits an empty list or none at all - and it
    // is a plain queue of (bank, experts) jobs, so a later model that has to stream SSD -> RAM while
    // RAM -> VRAM is in flight needs no new machinery here.
    // Ledger 117: `ahead` marks a job that belongs to a LATER step - the reads a step issues for the
    // next layer's banks so the read leg never empties at a step boundary. Such a job is queued behind
    // this step's jobs (the producer is FIFO), and this step never waits for it: only the step that
    // owns it (as its own fill, or by finding its experts already seated) reads it.
    void submit_fill(ExpertBankId bank, std::span<const std::int32_t> experts,
                     bool ahead = false) {
        std::vector<std::int32_t> copy(experts.begin(), experts.end());
        std::promise<void> done;
        std::shared_future<void> ordered = done.get_future().share();
        {
            std::lock_guard<std::mutex> guard(fill_mutex_);
            fill_queue_.emplace_back(bank.index, std::move(copy), std::move(done), ahead);
            if (ahead) {
                fill_ahead_order_.push_back(std::move(ordered));
                ++fill_ahead_outstanding_;
            } else {
                fill_order_.push_back(std::move(ordered));
                ++fill_step_outstanding_;
            }
            ++fill_outstanding_;
            if (!fill_worker_.joinable()) {
                fill_worker_ = std::thread([this] { fill_worker_loop(); });
            }
        }
        fill_cv_.notify_one();
    }

    // Waits for every submitted fill of THIS step to be done. Called once a step, immediately before
    // the uploader may read a slot: that is the only point at which the RAM leg is on the critical
    // path. A job submitted with `ahead` is not this step's and is never waited for here.
    void fill_barrier() {
        std::unique_lock<std::mutex> guard(fill_mutex_);
        fill_done_cv_.wait(guard, [this] { return fill_step_outstanding_ == 0; });
        // Ledger 116: whatever the per-run gate did not consume is dropped here, so a later step can
        // never wait on a job this one already joined.
        fill_order_.clear();
        prune_ahead_locked();
        if (fill_failure_ != nullptr) { std::rethrow_exception(fill_failure_); }
    }

    // task-70 candidate A (env NINFER_AHEAD_BARRIER): wait for every queued fill including the
    // next-step `ahead` jobs that fill_barrier() deliberately ignores. A big prefill chunk's last
    // layer submits fire-and-forget ahead fills for the next bank group (banks 120-122 = the MTP
    // draft block in the MTP recipe); the following small chunk / decode steps do no async fill, so
    // nothing would wait them. Called before a small (<= 8 column) ensure so no background fill can
    // still be claiming host slots while that step publishes/reads its host tables.
    void fill_barrier_all() {
        std::unique_lock<std::mutex> guard(fill_mutex_);
        fill_done_cv_.wait(guard, [this] { return fill_outstanding_ == 0; });
        fill_order_.clear();
        fill_ahead_order_.clear();
        if (fill_failure_ != nullptr) { std::rethrow_exception(fill_failure_); }
    }

    // Ledger 117: how many jobs of the next step are still being read (observation, and what the
    // step's own log line reports so "the leg never empties" is visible rather than assumed).
    [[nodiscard]] std::uint64_t fill_ahead_outstanding() const noexcept {
        return fill_ahead_outstanding_.load();
    }

    // Ledger 116: the FRONT of the producer's queue, not its tail. The three runs of a step are
    // submitted in the order the uploader pumps them, and each run's RAM -> VRAM turn only needs its
    // own bytes - so waiting for the oldest job is what lets run 0's upload run while run 1 and run 2
    // are still being read. Without it the two legs are one serial block (measured 83 + 78 ms a layer),
    // and with it they are a pipeline whose wall is the slower of the two.
    void fill_barrier_front() {
        std::shared_future<void> front;
        {
            std::lock_guard<std::mutex> guard(fill_mutex_);
            if (fill_order_.empty()) { return; }
            front = fill_order_.front();
            fill_order_.pop_front();
        }
        front.wait();
        front.get(); // rethrows the producer's failure, if it recorded one
    }
    [[nodiscard]] bool fill_pending() const noexcept { return fill_outstanding_.load() != 0; }

    // The runs of one step: a stride class's run is shared, so the second run of a step (up against
    // gate, which share a class) must not evict the seats the first one just took. Mirrors
    // ExpertCache::begin_step(); replaced wholesale on every step, so a past layer's banks become
    // evictable again - that is what makes the tier follow the layer instead of holding forty of them.
    void begin_step(std::span<const std::uint32_t> runs) {
        std::lock_guard<std::mutex> guard(mutex_);
        if (step_protect_.size() != state_.size()) { step_protect_.assign(state_.size(), 0); }
        std::fill(step_protect_.begin(), step_protect_.end(), std::uint8_t{0});
        for (const auto bank : runs) {
            if (bank < step_protect_.size()) { step_protect_[bank] = 1; }
        }
    }

    // Q53: the ranked fill. `scores` is this bank's decayed route score (one float per expert), the
    // same number the Device-side placement ranks by. The second-chance band's admission uses it to answer
    // "is the expert being evicted hotter than the one that would lose its second-chance slot"; without it
    // the region is the old "eviction is admission" rule, which measured +33% ens / -29% tps.
    //
    // The pointer is borrowed for the duration of the call and is stable for the bank's life (the
    // stream allocates the score vector once). A torn read would at worst mis-rank one admission,
    // never mis-address a slot: the slot tables themselves are only mutated under this lock.
    // V13-AQ: close the tier to further fills (see fill_locked). Set after the load-time complement fill.
    bool ring_tier_closed_ = false;
    void close_for_ring() noexcept { ring_tier_closed_ = true; }

    // V13-AS: Strata keeps the part it could not cudaHostRegister RESIDENT with a working-set lock
    // (pinned.cu, the branch after the sliced registration). Without one, Windows trims those pages
    // and the feed reads them back cold - measured on this box: the same slots read 1.49 GB/s on the
    // first pass and 26.96 GB/s on the second, and every layer whose rows sit in the unregistered tail
    // costs 300-528 ms instead of 40. VirtualLock only works on COMMITTED pages, so this must run
    // after the fill, not with the allocator.
    std::uint64_t lock_remaining_in_ram() {
#if defined(_WIN32)
        if (arena_ == nullptr || arena_bytes_ <= pinned_bytes_) { return 0; }
        const std::uint64_t start = pinned_bytes_;
        std::uint64_t locked = 0;
        std::uint64_t step = 1ull << 30;
        while (start + locked < arena_bytes_) {
            const std::uint64_t want = std::min<std::uint64_t>(step, arena_bytes_ - start - locked);
            if (VirtualLock(arena_ + start + locked, static_cast<SIZE_T>(want)) != 0) {
                locked += want;
                continue;
            }
            (void)GetLastError();
            if (step > (32ull << 20)) {
                step /= 2;
                continue;
            }
            break;
        }
        std::fprintf(stderr,
                     "[host] working-set lock: %llu MiB of %llu MiB pageable remainder (step %llu MiB)\n",
                     static_cast<unsigned long long>(locked >> 20),
                     static_cast<unsigned long long>((arena_bytes_ - start) >> 20),
                     static_cast<unsigned long long>(step >> 20));
        std::fflush(stderr);
        return locked;
#else
        return 0;
#endif
    }
    void ensure_scored(ExpertBankId bank, std::span<const std::int32_t> experts,
                       const float* scores, bool static_fill = false) {
        // V10-85: the same read leg as ensure(), and the one the fused path calls (the split form
        // uses the plain fill). Timed here for the same reason.
        std::lock_guard<std::mutex> window(backfill_window_mutex_); // V13-BF: see ensure()
        const auto stage_begin = std::chrono::steady_clock::now();
        {
            std::lock_guard<std::mutex> guard(mutex_);
            fill_locked(bank, experts, nullptr, /*prefetch=*/false, scores, static_fill);
        }
        auto& stage = ninfer::core::expert_stage_stats();
        stage.read_seconds +=
            std::chrono::duration<double>(std::chrono::steady_clock::now() - stage_begin).count();
        ++stage.read_calls;
    }

    // Q53: where the admitted second-chance slots currently end, so the panel can say whether the region is
    // full (a full region is the only state in which admission is a comparison). A promoted slot is
    // returned to the region, not leaked: without that the region shrinks by one every promotion.
    [[nodiscard]] std::uint32_t second_chance_used() const noexcept {
        std::uint32_t total = 0;
        for (std::size_t bank = 0; bank < second_chance_used_.size(); ++bank) {
            total += second_chance_used_[bank] -
                     static_cast<std::uint32_t>(second_chance_free_[bank].size());
        }
        return total;
    }

    // port (sm_89): the read-ahead's entry point. Same fill, but every slot it claims is marked, so
    // that when the layer later routes to that expert the hit can be attributed to the read-ahead
    // and reported as usefulness. Nothing else changes: a marked slot is an ordinary slot, and the
    // expert is served from it whether the mark was set or not.
    void fill_prefetch(ExpertBankId bank, std::span<const std::int32_t> experts) {
        std::lock_guard<std::mutex> window(backfill_window_mutex_); // V13-BF: see ensure()
        std::lock_guard<std::mutex> guard(mutex_);
        fill_locked(bank, experts, nullptr, /*prefetch=*/true, nullptr);
    }

    // Routed experts that were served from a slot the read-ahead had filled, since the last call.
    // The consumer (ExpertStream) turns this into bytes and reports it to the queue's usefulness
    // gate; it is a count of experts, not bytes, so the tier stays the one that knows slot_bytes.
    [[nodiscard]] std::uint64_t take_prefetch_hits() {
        std::lock_guard<std::mutex> guard(mutex_);
        const auto taken = prefetch_hits_;
        prefetch_hits_   = 0;
        return taken;
    }

    // C5: the other consumer of the same evidence. On the split path the predicted experts go to the
    // Device pool, not to the CPU half, so no route ever reads their tier slot - the read-ahead's
    // bytes are used by the POOL's upload (ExpertCache::upload_one copies out of the arena when it
    // holds the expert) and `take_prefetch_hits()` therefore never sees them. This reports the same
    // fact from that consumer: of `experts`, how many sit in a slot the read-ahead filled. The mark is
    // cleared so one fill is credited once, exactly as a routed hit clears it.
    [[nodiscard]] std::uint32_t take_prefetch_marks(std::uint32_t bank,
                                                   std::span<const std::uint32_t> experts) {
        std::lock_guard<std::mutex> guard(mutex_);
        if (bank >= state_.size()) { return 0; }
        auto& slots = state_[bank].slot_of;
        std::uint32_t used = 0;
        for (const auto expert : experts) {
            if (expert >= slots.size()) { continue; }
            const auto slot = slots[expert];
            if (slot == kNone || slot >= prefetched_.size()) { continue; }
            if (prefetched_[slot] != 0) {
                prefetched_[slot] = 0;
                ++used;
            }
        }
        return used;
    }

    // Q69: the read-ahead's other target, and the reason it exists.
    //
    // The tier is 930 MiB of arena carved into slots, and a read-ahead that fills them competes with
    // the routes a layer actually needs - measured at 0.20 useful, i.e. four fifths of what it put in
    // the arena was never routed to. The OS already keeps every expert it has read in the page cache,
    // so there is a second, cheaper target: read the entry through the buffered handle into a scratch
    // buffer and let the page cache hold it. No slot is claimed, nothing can be evicted, and the fill
    // that follows a real miss is a memcpy out of RAM instead of a physical read - which is exactly
    // the 8.6 ms -> 0.2 ms this file already measured on the fill path.
    //
    // The scratch buffer is one slot, allocated on first use, so the cost of the mode is 1.8 MiB and
    // not a second arena.
    void warm(ExpertBankId bank, std::span<const std::int32_t> experts) {
        std::lock_guard<std::mutex> guard(mutex_);
        warm_locked(bank, experts);
    }

    void warm_locked(ExpertBankId bank, std::span<const std::int32_t> experts) {
        if (bank.index >= files_.size()) { return; }
        if (warm_scratch_.empty()) {
            warm_scratch_.resize(static_cast<std::size_t>(slot_bytes_));
        }
        auto& bits = warmed_[bank.index];
        if (bits.size() != files_[bank.index].experts.size()) {
            bits.assign(files_[bank.index].experts.size(), 0);
        }
        for (const auto value : experts) {
            if (value < 0 || static_cast<std::size_t>(value) >= bits.size()) { continue; }
            const auto expert = static_cast<std::size_t>(value);
            if (bits[expert] != 0) {
                ++stats_.warm_skips;
                continue;
            }
            const auto& entry = files_[bank.index].experts[expert];
            try {
                reader_->read_entry_cached(
                    entry, {warm_scratch_.data(), static_cast<std::size_t>(slot_bytes_)});
            } catch (const std::exception&) {
                // A read-ahead that could not read is not an error: the routed fill will read the
                // same bytes on demand and report the failure where it matters.
                continue;
            }
            bits[expert] = 1;
            stats_.warmed_bytes += entry.image_bytes;
        }
    }

    // Warmed experts that a routed fill has since loaded, since the last call. Same contract as
    // take_prefetch_hits(): a count of experts, turned into bytes by the consumer.
    [[nodiscard]] std::uint64_t take_warm_hits() {
        std::lock_guard<std::mutex> guard(mutex_);
        const auto taken = warm_hits_;
        warm_hits_       = 0;
        return taken;
    }

    // Ledger 112: one fill in three phases, so the artifact reads run side by side instead of one
    // expert after another.
    //
    //   1. claim  (locked)  every target is given a slot, committed, stamped and marked hot. The
    //                       spans are resolved here too: that is where a part file is opened for the
    //                       first time, and doing it serially is what makes phase 2 pure copies.
    //   2. read   (no lock) `fill_threads_` threads memcpy their slice of the resolved spans into
    //                       their own slots. Nothing in this phase touches a slot table: the claims
    //                       cannot move because no other fill runs (the layer thread is here), and
    //                       the uploader only marks in_flight_, it never evicts.
    //   3. bind   (locked)   the CPU-half offsets, the warm-hit credit and the byte counters, once.
    //
    // Phases 1 and 3 are the serial fill's own bookkeeping, unchanged; phase 2 is the only thing
    // that becomes concurrent, which is why the slot semantics are the same as fill_locked()'s.
    struct FillJob {
        std::uint32_t expert     = 0;
        std::uint32_t slot       = 0;
        std::uint32_t span_begin = 0;
        std::uint32_t span_count = 0;
        bool          cached     = false; // spans() could not name it: read_entry_cached in phase 3
    };

    void fill_parallel(ExpertBankId bank, std::span<const std::int32_t> experts,
                       const std::int32_t* resident_mask, bool speculative = false) {
        const auto index = bank.index;
        // The same early return fill_locked() takes: a bank addressed in place out of the artifact is
        // not this tier's to fill, and rewriting its offsets to arena addresses would hand the CPU
        // half another expert's bytes (or none at all).
        // V13-AQ: once the ring owns the tier, the tier is a closed set - it holds the whole complement
        // and nothing else may claim a seat in it. Every later claim (route targets, split targets,
        // read-ahead) would evict a complement row the ring is about to read, and with the tier full
        // it throws "every slot is in flight" instead. The load-time fill runs BEFORE this is set.
        if (ring_tier_closed_) { return; }
        static const bool skip_direct = std::getenv("NINFER_ARENA_SKIP_DIRECT") != nullptr;
        if ((skip_direct || !managed_even_in_place()) && index < direct_.size() && direct_[index]) {
            return;
        }
        fill_jobs_.clear();
        fill_spans_.clear();
        std::size_t hits_here = 0; // P3y: how many targets this fill found already resident
        std::uint64_t hits_bytes = 0; // P3y: the bytes those hits did NOT have to read
        {
            std::lock_guard<std::mutex> guard(mutex_);
            auto& s = state_[index];
            const auto class_slots   = dynamic_slots_[class_of_[index]];
            if (experts.size() > class_slots) {
                throw std::runtime_error(
                    "host expert arena: one fill needs " + std::to_string(experts.size()) +
                    " slots but the dynamic stripe holds " + std::to_string(class_slots));
            }
            (void)class_slots;
            if (fill_protect_.size() != slot_capacity_) { fill_protect_.assign(slot_capacity_, 0); }
            std::fill(fill_protect_.begin(), fill_protect_.end(), std::uint8_t{0});
            for (const auto value : experts) {
                if (resident_mask != nullptr && resident_mask[value] == 0) { continue; }
                const auto slot = s.slot_of[static_cast<std::uint32_t>(value)];
                if (slot != kNone && slot < fill_protect_.size()) { fill_protect_[slot] = 1; }
            }
            (void)arena(); // publish the Device alias, if this block has one, before any byte moves
            // The CPU op's bank view addresses the arena base; load() sets this on every expert, and
            // one assignment per fill is the same fact.
            s.gate_up_parent.data = arena_;
            s.down_parent.data    = arena_;
            for (const auto value : experts) {
                if (resident_mask != nullptr && resident_mask[value] == 0) { continue; }
                const auto expert = static_cast<std::uint32_t>(value);
                auto& slot        = s.slot_of[expert];
                bool promoted     = false;
                if (slot == kNone) {
                    ++stats_.misses;
                    if (speculative) {
                        // Ledger 117: an ahead fill is a guess about the next layer's set. A seat it
                        // cannot take (the class run full of slots the Device is still reading) is a
                        // drop, not a failure - the next layer's own routed fill re-asks, and that one
                        // reads the artifact only for what is really missing.
                        try {
                            slot = claim(index, expert, /*prefetch=*/false, nullptr, /*static_fill=*/false);
                        } catch (const std::runtime_error&) {
                            ++stats_.prefetch_drops;
                            continue;
                        }
                    } else {
                        slot = claim(index, expert, /*prefetch=*/false, nullptr, /*static_fill=*/false);
                    }
                    if (slot == kNone) {
                        // P4.6b: an armed seat partition is exact. A routed fill without a seat
                        // would leave the CPU half reading slot 0's bytes under another expert's
                        // name, which is the silent corruption the profile path died of. Fail
                        // loudly instead.
                        if (static_seats_ && seat_partition_active_ && !speculative &&
                            !host_legacy_static_seats_mode()) {
                            throw std::runtime_error(
                                "host static seats: routed expert " + std::to_string(expert) +
                                " has no seat in bank " + std::to_string(index));
                        }
                        continue;
                    }
                    commit(slot);
                    prefetched_[slot] = 0;
                } else {
                    ++stats_.hits;
                    ++hits_here;
                    hits_bytes += files_[index].experts[expert].image_bytes;
                    if (prefetched_[slot] != 0) {
                        prefetched_[slot] = 0;
                        ++prefetch_hits_;
                    }
                    if (second_chance_per_bank_ != 0 && slot >= second_chance_base_ &&
                        slot < prefetch_base_) {
                        ++stats_.second_chance_hits;
                        const auto before = slot;
                        slot = promote_second_chance(bank, expert, slot);
                        promoted = slot != before;   // a promotion moved the bytes to another slot
                    }
                    if (!promoted) {
                        // Ledger 117: a hit's bytes are already in that slot - the slot table is the
                        // only statement of what a slot holds, and this expert's offsets were written
                        // when it was claimed. So a hit is a re-stamp and nothing else: no job, no
                        // span, no copy. Ledger 113 D1 measured the opposite (fill 34.2 GB against
                        // upload 22.6 GB): every hit re-read its own slot's bytes, which is exactly
                        // the read this item exists to keep off the layer's critical path.
                        // `[host-fill] targets=/jobs=` now differ by the hit count.
                        slot_last_use_[slot] = ++epoch_;
                        continue;
                    }
                    // A promotion copied the image into the band's slot, so the offsets still have to
                    // be re-bound - that is what the job below does, and it is why this case does not
                    // take the early exit.
                }
                slot_last_use_[slot] = ++epoch_;
                FillJob job;
                job.expert = expert;
                job.slot   = slot;
                job.span_begin = static_cast<std::uint32_t>(fill_spans_.size());
                std::vector<ExpertBlobSpan> slices;
                if (reader_->spans(files_[index].experts[expert], slices) && !slices.empty()) {
                    fill_spans_.insert(fill_spans_.end(), slices.begin(), slices.end());
                    job.span_count = static_cast<std::uint32_t>(slices.size());
                } else {
                    job.cached = true;
                }
                fill_jobs_.push_back(job);
            }
            std::fill(fill_protect_.begin(), fill_protect_.end(), std::uint8_t{0});
            // V13-01: the coarse fill (a whole segment, 244 keys on this artifact) goes through this
            // function, not fill_locked(), so the occupancy window has to be sampled here too.
            static const bool slot_budget_probe = std::getenv("NINFER_SLOT_BUDGET") != nullptr;
            if (slot_budget_probe) { note_slot_usage_locked(); }
        }
        // Phase 2: the reads. Each thread owns a contiguous slice of `fill_jobs_`, so no two threads
        // ever write the same slot, and every destination is a slot phase 1 already gave this expert.
        std::atomic<bool> failed{false};
        std::string       failure;
        std::mutex        failure_mutex;
        const auto        copy_slice = [&](std::size_t begin, std::size_t end) {
            try {
                auto* base = arena_;
                for (std::size_t i = begin; i < end; ++i) {
                    const auto& job = fill_jobs_[i];
                    if (job.cached) { continue; }
                    auto* destination = base + slot_offset_[job.slot];
                    const auto stride = slot_stride_[job.slot];
                    for (std::uint32_t k = 0; k < job.span_count; ++k) {
                        const auto& span = fill_spans_[job.span_begin + k];
                        if (span.image_offset > stride || span.bytes > stride - span.image_offset) {
                            throw std::runtime_error("host expert slice lies outside its slot");
                        }
                        std::memcpy(destination + span.image_offset, span.source,
                                    static_cast<std::size_t>(span.bytes));
                    }
                }
            } catch (const std::exception& error) {
                failed.store(true);
                std::lock_guard<std::mutex> guard(failure_mutex);
                if (failure.empty()) { failure = error.what(); }
            }
        };
        const auto threads = std::min<std::size_t>(fill_threads_, fill_jobs_.size());
        // V13-AU follow-up: a worker that fails must not throw out of its std::thread. The
        // ArtifactTimeoutError raised by a stalled volume's lane read used to escape `deep_slice`
        // and reach std::terminate, so the preheat's fail-fast print never ran and the process died
        // with pending kernel I/O (an unkillable object on this box, STATUS_IN_PAGE_ERROR on
        // TerminateProcess) instead of failing the load cleanly. Capture the first exception per
        // worker and rethrow it on the calling thread after the join: the exception type survives,
        // so `is_io_timeout` still turns it into `[preheat] fatal: ...`.
        std::vector<std::exception_ptr> deep_failures(threads == 0 ? 1 : threads);
        // Ledger 113: the read itself is a deep queue per lane. Each worker resolves its slice into
        // (offset, slot bytes) and keeps `fill_depth_` overlapped reads in flight on handles only it
        // uses, so the device sees `threads` queues instead of one. The reads land in the tier's own
        // pinned slots - the same bytes the VRAM leg copies out of - so the two legs overlap without
        // a staging bounce. A source that cannot drive its own I/O (the Host replica) returns 0 and
        // the slice keeps the span memcpy below, which is exactly its right answer.
        const auto read_begin = std::chrono::steady_clock::now();
        std::atomic<std::uint64_t> deep_bytes{0};
        std::vector<std::uint8_t> cached_covered(fill_jobs_.size(), 0);
        const auto deep_slice = [&](std::size_t begin, std::size_t end, unsigned lane,
                                    std::size_t worker) {
            try {
                std::vector<const ExpertFileEntry*> entries;
                std::vector<std::byte*>             destinations;
                entries.reserve(end - begin);
                destinations.reserve(end - begin);
                std::uint64_t planned = 0;
                std::size_t   mapped_jobs = 0;
                for (std::size_t i = begin; i < end; ++i) {
                    const auto& job = fill_jobs_[i];
                    // V13-AV: cached jobs (spans() could not name them - a chunk that spans parts)
                    // take the same bounded lane queue as the mapped ones instead of phase 3's
                    // synchronous buffered ReadFile, which had no timeout and could wedge the
                    // preheat on a stalled volume without ever printing [preheat] fatal.
                    entries.push_back(&files_[index].experts[job.expert]);
                    destinations.push_back(arena_ + slot_offset_[job.slot]);
                    planned += files_[index].experts[job.expert].image_bytes;
                    if (!job.cached) { ++mapped_jobs; }
                }
                if (entries.empty()) { return; }
                if (reader_->fill_entries_deep(entries.data(), destinations.data(), entries.size(),
                                               lane, fill_depth_) == entries.size()) {
                    deep_bytes.fetch_add(planned);
                    for (std::size_t i = begin; i < end; ++i) {
                        if (fill_jobs_[i].cached) { cached_covered[i] = 1; }
                    }
                    return;
                }
                // The lane queue gave up on this slice. A bounded failure (its own 60 s timeout)
                // reaches the catch above; falling through here means the source could not drive
                // this range at all. The old answer was a memcpy out of the demand-paged mapping,
                // which is an uncancellable page fault when the volume has stopped: that is the
                // wedge P4.2i exists for. Refuse it by default; NINFER_HOST_FILL_STRICT=0 restores
                // the memcpy for sources whose mapping is known to be resident.
                static const bool strict = [] {
                    const char* value = std::getenv("NINFER_HOST_FILL_STRICT");
                    return value == nullptr || *value == '\0' || std::strtol(value, nullptr, 10) != 0;
                }();
                if (strict && mapped_jobs != 0) {
                    throw std::runtime_error(
                        "host fill: the lane queue could not read this slice and the mapped "
                        "memcpy fallback is disabled (NINFER_HOST_FILL_STRICT): fighting a "
                        "stalled volume with page faults is what wedged the box");
                }
                copy_slice(begin, end);
            } catch (...) {
                deep_failures[worker] = std::current_exception();
            }
        };
        if (threads <= 1 || fill_jobs_.size() < kParallelFillFloor) {
            deep_slice(0, fill_jobs_.size(), 0, 0);
        } else {
            std::vector<std::thread> pool;
            pool.reserve(threads);
            for (std::size_t t = 0; t < threads; ++t) {
                const auto begin = fill_jobs_.size() * t / threads;
                const auto end   = fill_jobs_.size() * (t + 1) / threads;
                pool.emplace_back(deep_slice, begin, end, static_cast<unsigned>(t), t);
            }
            for (auto& thread : pool) { thread.join(); }
        }
        for (const auto& failure : deep_failures) {
            if (failure != nullptr) { std::rethrow_exception(failure); }
        }
        const auto read_seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - read_begin).count();
        fill_io_bytes_   += deep_bytes.load();
        fill_io_seconds_ += read_seconds;
        {
            static const bool trace = std::getenv("NINFER_HOST_FILL_TRACE") != nullptr;
            if (trace) {
                const auto moved = deep_bytes.load();
                std::fprintf(stderr,
                             "[host-fill-io] bank=%u experts=%zu lanes=%zu depth=%u bytes=%.1fMB "
                             "ms=%.1f gbps=%.2f targets=%zu jobs=%zu hits=%zu hitmb=%.1f spec=%d "
                             "| cum bytes=%.1fMB ms=%.0f gbps=%.2f\n",
                             index, experts.size(), threads, fill_depth_,
                             static_cast<double>(moved) / (1024.0 * 1024.0),
                             read_seconds * 1000.0,
                             read_seconds > 0.0
                                 ? static_cast<double>(moved) / read_seconds / 1e9
                                 : 0.0,
                             experts.size(), fill_jobs_.size(), hits_here,
                             static_cast<double>(hits_bytes) / (1024.0 * 1024.0),
                             speculative ? 1 : 0,
                             static_cast<double>(fill_io_bytes_) / (1024.0 * 1024.0),
                             fill_io_seconds_ * 1000.0,
                             fill_io_seconds_ > 0.0
                                 ? static_cast<double>(fill_io_bytes_) / fill_io_seconds_ / 1e9
                                 : 0.0);
                std::fflush(stderr);
            }
        }
        if (failed.load()) { throw std::runtime_error(failure); }
        // Ledger 113: what this fill was asked for and what it placed, so a "no slot" at upload time
        // can be told apart from "was never a target".
        {
            static const bool detail = std::getenv("NINFER_UPLOAD_SRC_DETAIL") != nullptr;
            if (detail) {
                std::fprintf(stderr, "[host-fill] bank=%u targets=%zu jobs=%zu reads=%zu\n", index,
                             experts.size(), fill_jobs_.size(), fill_spans_.size());
                std::fflush(stderr);
            }
        }
        // Phase 3: everything the serial fill did after the bytes were in place.
        std::lock_guard<std::mutex> guard(mutex_);
        auto& s = state_[index];
        for (std::size_t job_i = 0; job_i < fill_jobs_.size(); ++job_i) {
            const auto& job   = fill_jobs_[job_i];
            const auto& entry = files_[index].experts[job.expert];
            ninfer::core::expert_stage_stats().read_bytes += entry.image_bytes;
            if (job.cached && cached_covered[job_i] == 0) {
                const auto stride = slot_stride_[job.slot];
                reader_->read_entry_cached(
                    entry, {arena_ + slot_offset_[job.slot], static_cast<std::size_t>(stride)});
            }
            if (index < warmed_.size() && job.expert < warmed_[index].size() &&
                warmed_[index][job.expert] != 0) {
                warmed_[index][job.expert] = 0;
                ++stats_.memcpy_hits;
            }
            const auto base           = slot_offset_[job.slot];
            s.gate_up_offsets[job.expert] = base + banks_[index].entry.codes.offset;
            s.down_offsets[job.expert]    = base + banks_[index].entry.down_codes.offset;
        }
    }

    // The SSD -> RAM producer. One job is one run's target list; the layer thread hands them over and
    // keeps going, and fill_barrier()/fill_barrier_front() are the only points where it waits.
    // Ledger 116: a job carries the promise its consumer waits on, so the step can take the runs one at
    // a time (fill_barrier_front) instead of joining the whole queue.
    struct FillTask {
        std::uint32_t bank = 0;
        std::vector<std::int32_t> experts;
        std::promise<void> done;
        bool ahead = false;   // ledger 117: belongs to a later step, never waited for by this one
    };

    void fill_worker_loop() {
        for (;;) {
            FillTask job;
            {
                std::unique_lock<std::mutex> guard(fill_mutex_);
                fill_cv_.wait(guard, [this] { return fill_stop_ || !fill_queue_.empty(); });
                if (fill_stop_ && fill_queue_.empty()) { return; }
                job = std::move(fill_queue_.front());
                fill_queue_.pop_front();
            }
            try {
                if (job.ahead) {
                    fill_ahead(ExpertBankId{job.bank}, std::span<const std::int32_t>(job.experts));
                } else {
                    ensure(ExpertBankId{job.bank}, std::span<const std::int32_t>(job.experts), nullptr);
                }
                job.done.set_value();
            } catch (...) {
                const auto failure = std::current_exception();
                // Ledger 117: an ahead job is a guess; its failure must not surface at the NEXT step's
                // barrier (fill_failure_ is rethrown there). It stays on its own future, which nothing
                // reads - the next layer's own routed fill re-asks for the bytes it really needs.
                if (!job.ahead) {
                    std::lock_guard<std::mutex> guard(fill_mutex_);
                    if (fill_failure_ == nullptr) { fill_failure_ = failure; }
                }
                job.done.set_exception(failure);
            }
            {
                std::lock_guard<std::mutex> guard(fill_mutex_);
                --fill_outstanding_;
                if (job.ahead) { --fill_ahead_outstanding_; } else { --fill_step_outstanding_; }
            }
            fill_done_cv_.notify_all();
        }
    }

    // Ledger 117: the `ahead` futures are kept only so a job of a later step can never be taken for
    // one of this step's; once they have landed they are dropped, so the deque stays one or two long.
    void prune_ahead_locked() {
        for (auto it = fill_ahead_order_.begin(); it != fill_ahead_order_.end();) {
            it = it->wait_for(std::chrono::seconds(0)) == std::future_status::ready
                     ? fill_ahead_order_.erase(it)
                     : std::next(it);
        }
    }

    void fill_locked(ExpertBankId bank, std::span<const std::int32_t> experts,
                     const std::int32_t* resident_mask, bool prefetch, const float* scores,
                     bool static_fill = false) {
        // A bank served straight out of the artifact mapping is backed by file pages the OS may
        // evict at any time, so it is a cold tier wearing a warm tier's address. A managed pinned
        // copy is therefore still worth keeping, and NINFER_ARENA_MANAGED asks for one even here:
        // that is what makes the warm tier a tier we control instead of a page cache we do not.
        // port (sm_89): F1 bisect, step 2. A bank addressed in place is built with file-based
        // offsets and a parent pointing at the artifact; turning the managed copy on makes ensure()
        // rewrite both to arena-based ones on the same object. NINFER_ARENA_SKIP_DIRECT restores the
        // old early return for exactly those banks, so if the crash disappears the mixing of the two
        // addressing schemes is the fault, and not the arena fill itself.
        // V13-AQ: once the ring owns the tier, the tier is a closed set - it holds the whole complement
        // and nothing else may claim a seat in it. Every later claim (route targets, split targets,
        // read-ahead) would evict a complement row the ring is about to read, and with the tier full
        // it throws "every slot is in flight" instead. The load-time fill runs BEFORE this is set.
        if (ring_tier_closed_) { return; }
        static const bool skip_direct = std::getenv("NINFER_ARENA_SKIP_DIRECT") != nullptr;
        if ((skip_direct || !managed_even_in_place()) && bank.index < direct_.size() &&
            direct_[bank.index]) {
            return;
        }
        auto& s = state_[bank.index];
        // Q53: what a fill is allowed to ask for is the SEGMENT's size, not the arena's. The old
        // check compared against the whole routed range, so a dynamic fill of 150 experts into a
        // 6-slot dynamic stripe passed the check and then evicted the slots it had just filled -
        // every offset handed back named another expert's bytes. That is silent corruption, and it
        // is what made a small D produce different tokens rather than a slowdown.
        const bool stripe_static =
            static_fill && static_per_bank_ != 0 && bank.index < static_used_.size();
        // Before the freeze the static stripe may overflow into the dynamic one, so the fill's
        // ceiling is the two together (they cover the complement exactly); after the freeze it is the
        // stripe alone, because a member that does not fit is a placement bug, not a miss.
        // Q53/L98: a dynamic fill may only evict inside its OWN class's slot run - the tier prices
        // each bank at its own width, so a victim from another class would be a memcpy of the wrong
        // length (and a displaced expert whose bytes do not fit the slot).
        const auto class_slots = dynamic_slots_[class_of_[bank.index]];
        const auto capacity =
            prefetch ? prefetch_per_bank_
                     : (stripe_static ? (static_frozen(bank.index) ? static_per_bank_
                                                                  : static_per_bank_ + class_slots)
                                      : class_slots);
        if (prefetch && prefetch_per_bank_ == 0) { return; } // read-ahead off: no pool to fill
        if (experts.size() > capacity) {
            throw std::runtime_error(
                "host expert arena: one fill needs " + std::to_string(experts.size()) +
                " slots but the " +
                (prefetch ? "read-ahead stripe holds " : (stripe_static ? "static stripe holds "
                                                                        : "dynamic stripe holds ")) +
                std::to_string(capacity) +
                "; raise the budget or lower the set size (S+D must cover a layer's working set)");
        }
        // P0: protect this fill's whole target set from its own evictions. A layer's targets are
        // filled in order; without this, a later target that needs a slot can evict an earlier
        // target that was already resident, and that route then has no address and falls to the CPU
        // half - a handful of routes a window, i.e. exactly the size of the residual C showed.
        if (fill_protect_.size() != slot_capacity_) { fill_protect_.assign(slot_capacity_, 0); }
        std::fill(fill_protect_.begin(), fill_protect_.end(), std::uint8_t{0});
        for (const auto value : experts) {
            if (resident_mask != nullptr && resident_mask[value] == 0) { continue; }
            const auto slot = s.slot_of[static_cast<std::uint32_t>(value)];
            if (slot != kNone && slot < fill_protect_.size()) { fill_protect_[slot] = 1; }
        }
        for (const auto value : experts) {
            if (resident_mask != nullptr && resident_mask[value] == 0) { continue; }
            const auto expert = static_cast<std::uint32_t>(value);
            auto& slot        = s.slot_of[expert];
            if (slot == kNone) {
                ++stats_.misses;
                slot = claim(bank.index, expert, prefetch, scores, static_fill);
                if (slot == kNone) {
                    // A speculative fill or a backfill that found no evictable slot: the expert
                    // simply is not there this time. A routed fill never returns kNone (claim throws
                    // instead), so the CPU half cannot read a stale offset.
                    if (static_seats_ && seat_partition_active_ && !prefetch &&
                        !host_legacy_static_seats_mode()) {
                        throw std::runtime_error(
                            "host static seats: routed expert " + std::to_string(expert) +
                            " has no seat in bank " + std::to_string(bank.index));
                    }
                    continue;
                }
                load(bank.index, expert, slot);
                // The mark lives with the slot, so an eviction clears it: a slot reused by a routed
                // expert is not "a prefetched expert that was used".
                prefetched_[slot] = prefetch ? 1 : 0;
            } else {
                ++stats_.hits;
                if (prefetched_[slot] != 0) {
                    prefetched_[slot] = 0;
                    ++prefetch_hits_;
                }
                // port (sm_89): Q53. A route that lands in the second-chance band is still a hit - the bytes
                // are in RAM - and it earns its way back by exchange with the coldest dynamic slot.
                // That is the "按概率分区" half: admission by repeated demand instead of first contact.
                if (second_chance_per_bank_ != 0 && slot >= second_chance_base_ &&
                    slot < prefetch_base_) {
                    ++stats_.second_chance_hits;
                    slot = promote_second_chance(bank, expert, slot);
                }
            }
            slot_last_use_[slot] = ++epoch_;
            const auto base      = slot_offset_[slot];
            s.gate_up_offsets[expert] = base + banks_[bank.index].entry.codes.offset;
            s.down_offsets[expert]    = base + banks_[bank.index].entry.down_codes.offset;
        }
        std::fill(fill_protect_.begin(), fill_protect_.end(), std::uint8_t{0});
        // V13-01: sample AFTER this fill has placed its set, which is the state claim() would have
        // seen if a caller asked for one more segment at this moment. Read-only and off by default.
        static const bool slot_budget_probe = std::getenv("NINFER_SLOT_BUDGET") != nullptr;
        if (slot_budget_probe) { note_slot_usage_locked(); }
    }

    [[nodiscard]] const ops::CpuSwiGLUExperts& experts(ExpertBankId bank) const {
        return state_[bank.index].view;
    }

    // Ledger 116: a pageable block is not locked, so a Device copy out of it is staged by the driver
    // in the caller's thread (measured 8.9 GB/s against 17.9-29 GB/s for the same memcpy here). The
    // uploader stages those ranges itself, into pinned memory, and the copy engine leaves from there.
    // `pinned_` is the same fact the Device alias is built from, so the two answers cannot disagree.
    [[nodiscard]] bool arena_dma_ready() const noexcept override { return pinned_; }
    // V13-AB: per-slot form. A partially pinned block answers true only for the slots inside the
    // registered prefix, so the uploader stages the pageable remainder instead of handing the driver
    // a pointer it would have to bounce anyway.
    [[nodiscard]] bool arena_image_dma_ready(std::uint32_t bank,
                                             std::uint32_t expert) const noexcept override {
        if (pinned_) { return true; }
        if (pinned_bytes_ == 0 || bank >= state_.size()) { return false; }
        const auto& table = state_[bank].slot_of;
        if (expert >= table.size()) { return false; }
        const auto slot = table[expert];
        if (slot == kNone || slot >= slot_offset_.size()) { return false; }
        return slot_offset_[slot] + slot_stride_[slot] <= pinned_bytes_;
    }

    // Compatibility raw-pointer form. upload_one and the ring no longer use it: upload_one takes
    // arena_image_copy() and the ring takes arena_lease_image()/arena_lease_image_device(). This
    // wrapper still obeys the lease contract under the reserved legacy token; uploads_settled()
    // releases only that token, never a ring or upload-turn lease.
    const std::byte* arena_image(std::uint32_t bank, std::uint32_t expert,
                                 std::uint64_t& bytes) const override {
        bytes = 0;
        const auto lease = arena_lease_image(bank, expert, kLegacyLeaseToken);
        if (!lease) { return nullptr; }
        bytes = lease->bytes;
        return lease->host_ptr;
    }

    // The uploader's safe source: a private snapshot taken under BOTH the fill window and the slot
    // mutex. The fill path's middle phase writes slot bytes while holding only the fill window (see
    // fill_parallel), so mutex_ alone does not make the bytes below stable - a fill can overwrite the
    // slot after arena_image() returned its raw pointer and before the uploader copied it. Taking the
    // window first waits that writer out; the slot is then validated as this key's live occupant
    // before the copy and the slot generation is checked again after it. No in-flight lease is
    // needed: the caller owns the bytes before either lock is released.
    bool arena_image_copy(std::uint32_t bank, std::uint32_t expert, std::byte* dst,
                          std::uint64_t capacity, std::uint64_t& bytes) const override {
        // task93 probe: split the snapshot cost into fill-window wait, slot-mutex wait, and the
        // actual memcpy. Gated so the shipped path is unchanged. NINFER_ARENA_COPY_STATS=1.
        static const bool copy_stats = std::getenv("NINFER_ARENA_COPY_STATS") != nullptr;
        const auto stats_now = [] { return std::chrono::steady_clock::now(); };
        std::chrono::steady_clock::time_point stats_t0{}, stats_t1{}, stats_t2{}, stats_t3{},
            stats_t4{};
        if (copy_stats) { stats_t0 = stats_now(); }
        bytes = 0;
        if (dst == nullptr || capacity == 0) { return false; }
        std::lock_guard<std::mutex> window(backfill_window_mutex_);
        if (copy_stats) { stats_t1 = stats_now(); }
        std::lock_guard<std::mutex> guard(mutex_);
        if (copy_stats) { stats_t2 = stats_now(); }
        static const bool no_read = std::getenv("NINFER_ARENA_NO_READ") != nullptr;
        if (no_read) { return false; }
        if (bank >= state_.size() || bank >= files_.size()) { return false; }
        const auto& s = state_[bank];
        if (expert >= s.slot_of.size() || expert >= files_[bank].experts.size()) { return false; }
        const auto slot = s.slot_of[expert];
        if (slot == kNone || slot >= slot_offset_.size() || slot >= slot_stride_.size()) {
            return false;
        }
        if (slot >= slot_bank_.size() || slot >= slot_expert_.size()) { return false; }
        if (slot_bank_[slot] != bank || slot_expert_[slot] != expert) { return false; }
        if (arena_ == nullptr || arena_device_pending_ != nullptr) { return false; }
        if (!managed_even_in_place() && bank < direct_.size() && direct_[bank]) { return false; }
        const auto image = files_[bank].experts[expert].image_bytes;
        if (image == 0 || image > capacity || image > slot_stride_[slot]) { return false; }
        const auto offset = slot_offset_[slot];
        if (offset > arena_bytes_ || image > arena_bytes_ - offset) { return false; }
        const auto generation = slot_generation_;
        if (copy_stats) { stats_t3 = stats_now(); }
        std::memcpy(dst, arena_ + offset, static_cast<std::size_t>(image));
        if (copy_stats) { stats_t4 = stats_now(); }
        if (slot_generation_ != generation) { return false; }
        // V13-BF: same use evidence the raw-pointer path stamped for the read side's reclaim.
        if (backfill_enabled()) { slot_last_use_[slot] = ++epoch_; }
        if (copy_stats) {
            using Clock = std::chrono::steady_clock;
            static std::atomic<std::uint64_t> calls{0}, nbytes{0}, win_ns{0}, mtx_ns{0}, copy_ns{0};
            const auto ns = [](Clock::time_point a, Clock::time_point b) {
                return static_cast<std::uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(b - a).count());
            };
            const auto n = calls.fetch_add(1, std::memory_order_relaxed) + 1;
            const auto b = nbytes.fetch_add(image, std::memory_order_relaxed) + image;
            win_ns.fetch_add(ns(stats_t0, stats_t1), std::memory_order_relaxed);
            mtx_ns.fetch_add(ns(stats_t1, stats_t2), std::memory_order_relaxed);
            copy_ns.fetch_add(ns(stats_t3, stats_t4), std::memory_order_relaxed);
            if (n == 1 || n % 8192 == 0) {
                const auto w = win_ns.load(std::memory_order_relaxed);
                const auto m = mtx_ns.load(std::memory_order_relaxed);
                const auto c = copy_ns.load(std::memory_order_relaxed);
                std::fprintf(stderr,
                             "[arena-copy] n=%llu bytes=%.2fMB avg=%.0fB wait_window=%.2fms "
                             "wait_mutex=%.2fms memcpy=%.2fms rate=%.2fGB/s (cumulative)\n",
                             static_cast<unsigned long long>(n),
                             static_cast<double>(b) / (1024.0 * 1024.0),
                             static_cast<double>(b) / static_cast<double>(n),
                             static_cast<double>(w) / static_cast<double>(n) / 1e6,
                             static_cast<double>(m) / static_cast<double>(n) / 1e6,
                             static_cast<double>(c) / static_cast<double>(n) / 1e6,
                             c > 0 ? static_cast<double>(b) / static_cast<double>(c) : 0.0);
                std::fflush(stderr);
            }
        }
        bytes = image;
        return true;
    }

    // --- task-94: token-owned arena leases ---------------------------------------------------
    // Both forms validate the same key/owner/generation/range/readiness conditions as
    // arena_image_copy() under window -> mutex, then take a counted lease on the slot. The slot is
    // unassignable and unwritable while the count is non-zero; release_leases(owner_token) drops
    // only this owner's leases after the event that covers its copies has landed.
    std::optional<ArenaLease> arena_lease_image(std::uint32_t bank, std::uint32_t expert,
                                                std::uint64_t owner_token) const override {
        if (owner_token == 0) { return std::nullopt; }
        std::lock_guard<std::mutex> window(backfill_window_mutex_);
        std::lock_guard<std::mutex> guard(mutex_);
        static const bool no_read = std::getenv("NINFER_ARENA_NO_READ") != nullptr;
        if (no_read) { return std::nullopt; }
        std::uint32_t slot = kNone;
        std::uint64_t image = 0;
        if (!arena_slot_locked(bank, expert, slot, image)) { return std::nullopt; }
        const auto generation = slot_generation_;
        std::optional<ArenaLease> lease;
        lease.emplace();
        lease->bank        = bank;
        lease->expert      = expert;
        lease->slot        = slot;
        lease->generation  = generation;
        lease->host_ptr    = arena_ + slot_offset_[slot];
        lease->bytes       = image;
        lease->owner_token = owner_token;
        add_lease_locked(slot, owner_token);
        if (backfill_enabled()) { slot_last_use_[slot] = ++epoch_; }
        return lease;
    }

    // V13 P3j: the device address of the same resident bytes, for the ring's direct feed. The
    // alias must already be published (arena_device_pending_ is cleared) and the slot must lie in
    // the DMA-ready pinned prefix; the lease count/peak are updated exactly like the host form.
    std::optional<ArenaLease> arena_lease_image_device(std::uint32_t bank, std::uint32_t expert,
                                                       std::uint64_t owner_token) const override {
        if (owner_token == 0) { return std::nullopt; }
        std::lock_guard<std::mutex> window(backfill_window_mutex_);
        std::lock_guard<std::mutex> guard(mutex_);
        static const bool no_read = std::getenv("NINFER_ARENA_NO_READ") != nullptr;
        if (no_read) { return std::nullopt; }
        if (arena_device_ == nullptr || !arena_image_dma_ready(bank, expert)) {
            return std::nullopt;
        }
        std::uint32_t slot = kNone;
        std::uint64_t image = 0;
        if (!arena_slot_locked(bank, expert, slot, image)) { return std::nullopt; }
        const auto generation = slot_generation_;
        std::optional<ArenaLease> lease;
        lease.emplace();
        lease->bank        = bank;
        lease->expert      = expert;
        lease->slot        = slot;
        lease->generation  = generation;
        lease->device_ptr  = arena_device_ + slot_offset_[slot];
        lease->bytes       = image;
        lease->owner_token = owner_token;
        add_lease_locked(slot, owner_token);
        if (backfill_enabled()) { slot_last_use_[slot] = ++epoch_; }
        return lease;
    }

    // Compatibility device-pointer form for anything outside the converted ring/probe paths.
    // Checked and counted identically to arena_lease_image_device(); release via uploads_settled().
    const void* arena_image_device(std::uint32_t bank, std::uint32_t expert,
                                   std::uint64_t& bytes) const override {
        bytes = 0;
        const auto lease = arena_lease_image_device(bank, expert, kLegacyLeaseToken);
        if (!lease) { return nullptr; }
        bytes = lease->bytes;
        return lease->device_ptr;
    }

    // The compatibility raw-pointer forms above are the only holders of this token. All internal
    // callers have been converted to explicit per-owner tokens; this is never a wholesale clear.
    void uploads_settled() override { release_leases(kLegacyLeaseToken); }

    void release_leases(std::uint64_t owner_token) override {
        if (owner_token == 0) { return; }
        std::lock_guard<std::mutex> guard(mutex_);
        const auto owner = lease_slots_.find(owner_token);
        if (owner == lease_slots_.end()) { return; }
        for (const auto slot : owner->second) {
            if (slot >= in_flight_.size() || in_flight_[slot] == 0) { continue; }
            if (--in_flight_[slot] == 0 && in_flight_count_ > 0) { --in_flight_count_; }
        }
        lease_slots_.erase(owner);
    }

    // Non-leasing existence probe for startup walks and the mirror-answer check. No lease count,
    // no in-flight peak, no last-use stamp: a probe must not pin a slot until some later settle.
    bool arena_probe_image(std::uint32_t bank, std::uint32_t expert,
                           std::uint64_t& bytes) const override {
        bytes = 0;
        std::lock_guard<std::mutex> guard(mutex_);
        std::uint32_t slot = kNone;
        std::uint64_t image = 0;
        if (!arena_slot_locked(bank, expert, slot, image)) { return false; }
        bytes = image;
        return true;
    }

    // V13-BF: whether the read side keeps what it read.
    //
    // auto (the default, V13-BF2): a read is kept only while the engine is driving more than one lane.
    // The criterion is the live lane count the engine publishes at the start of every scheduling pass,
    // not a process-wide switch: on one lane a kept image is a row the next step evicts to get back
    // (measured -2.55% at 400 tokens), while on several lanes the same missing expert is re-read once
    // per window (measured +10.3% at c=8). The count also covers prefill passes (one lane per pass, but
    // several live requests): that is where the tier the decode then hits gets prepopulated.
    // NINFER_TIER_BACKFILL=0/1 still forces either arm (a letter, not just a flag: the A/B needs both
    // arms from the same binary).
    enum class BackfillMode { kOff, kOn, kAuto };
    static BackfillMode backfill_mode() {
        static const BackfillMode value = [] {
            const char* setting = std::getenv("NINFER_TIER_BACKFILL");
            if (setting == nullptr || setting[0] == 'a' || setting[0] == 'A') {
                return BackfillMode::kAuto;
            }
            if (setting[0] == '0' || setting[0] == 'f' || setting[0] == 'F') {
                return BackfillMode::kOff;
            }
            return BackfillMode::kOn;
        }();
        return value;
    }

    // Dynamic on purpose: the width changes between rounds (a finishing request narrows the last
    // rounds of a burst, and a single stream starts with no round at all), so this is read per image -
    // one relaxed load against a memcpy of up to 1 MB.
    static bool backfill_enabled() {
        switch (backfill_mode()) {
        case BackfillMode::kOn: return true;
        case BackfillMode::kOff: return false;
        case BackfillMode::kAuto:
            return tier_backfill_rows().load(std::memory_order_relaxed) > 1;
        }
        return false;
    }

    // V13-BF: how many reads of one expert must pass before its bytes are kept.
    //
    // A first read is either a one-off miss (keeping it evicts a row the next step wants - measured as
    // +8.7% re-reads on a single stream) or the start of a hot run (at c=8 the same expert comes back
    // every window). Waiting for a second read separates the two: the single stream almost never
    // reads the same missing expert twice, the batched stream almost always does. 0 or 1 keeps the
    // first read, 2 (the default) waits for the re-read. Not a knob the numbers need: it is what makes
    // the backfill lossless on one stream and profitable on eight.
    static std::uint32_t backfill_min_reads() {
        static const std::uint32_t value = [] {
            const char* setting = std::getenv("NINFER_TIER_BACKFILL_MIN_READS");
            if (setting == nullptr) { return 2u; }
            const long parsed = std::strtol(setting, nullptr, 10);
            if (parsed <= 0) { return 0u; }
            return static_cast<std::uint32_t>(parsed);
        }();
        return value;
    }

    // V13-BF: the read side's write-back - the seat that turns a repeated artifact read into a hit.
    //
    // Why it is needed: the tier is sized to hold the whole complement after load, so it is FULL
    // before the first token. A route whose expert missed at load time therefore misses forever, and
    // the Device pool's re-seating drives the same expert back to the artifact every window
    // (measured: 3.2 GB of SSD per 200-token repetition at c=8, all of it re-reads of the 23,978
    // experts the tier does not hold). Nothing here makes the tier bigger; it makes the bytes the
    // uploader already paid for stay put, so the SECOND read is a memcpy.
    //
    // Contract: `image` is the staging slab the copy engine is also reading, so the copy below is the
    // whole operation - no pointer is kept and nothing is leased. Runs on the preparer thread, with
    // the layer thread blocked on the block this read completes (plus the window lock, which keeps
    // the parallel fill's unlocked middle phase out of the same bytes).
    //
    // Safety, in the order the code enforces it:
    //   1. `backfill_window_mutex_` excludes every fill (ensure/fill_ahead/ensure_scored/fill_prefetch
    //      take it first), so no phase-2 writer can be holding a slot this claim might reuse;
    //   2. `mutex_` excludes every reader and every slot-table mutation for the whole
    //      claim -> commit -> memcpy -> publish sequence;
    //   3. the mapping (`slot_of`, the two offsets, the parents) is written LAST, so no reader can
    //      see a slot before its bytes are there - and readers only exist under `mutex_` anyway;
    //   4. claim() already refuses to evict a slot in flight / Device-held / step-protected /
    //      fill-protected, and it clears the victim's old mapping, so a seat taken here cannot be one
    //      a copy is reading;
    //   5. a claim that cannot place the expert (every seat protected) is a DROP, never a throw: the
    //      read this call follows has already succeeded, and a backfill must not fail a step.
    bool backfill_image(std::uint32_t bank, std::uint32_t expert, const std::byte* image,
                        std::uint64_t bytes) override {
        if (!backfill_enabled()) { return false; }
        if (image == nullptr || bytes == 0) { return false; }
        // Bounds and the re-read gate run without either lock: no fill adds banks or experts after
        // load, and the counter is per expert, so the two are safe to read here and keep the common
        // "first read of a one-off miss" case out of the window mutex entirely.
        if (bank >= state_.size() || bank >= files_.size()) { return false; }
        if (expert >= state_[bank].slot_of.size() || expert >= files_[bank].experts.size()) {
            return false;
        }
        if (backfill_min_reads() > 1) {
            if (bank >= expert_base_.size() || expert_reads_ == nullptr) { return false; }
            auto& count = expert_reads_[expert_base_[bank] + expert];
            const unsigned seen = count.load(std::memory_order_relaxed);
            if (seen + 1 < backfill_min_reads()) {
                count.store(static_cast<std::uint8_t>(seen + 1), std::memory_order_relaxed);
                ++stats_.backfill_first_reads;
                return false; // first read: not evidence of a hot expert yet
            }
            if (seen < 255) {
                count.store(static_cast<std::uint8_t>(seen + 1), std::memory_order_relaxed);
            }
        }
        std::lock_guard<std::mutex> window(backfill_window_mutex_);
        std::lock_guard<std::mutex> guard(mutex_);
        auto& s = state_[bank];
        if (s.slot_of[expert] != kNone) { return true; } // already resident: nothing to place
        // A bank addressed in place has no arena copy to write (the same rule arena_image() holds).
        if (!managed_even_in_place() && bank < direct_.size() && direct_[bank]) { return false; }
        // The ring owns a closed set once it is loaded (see fill_locked): a seat taken here would evict
        // a complement row the ring is about to read.
        if (ring_tier_closed_) { return false; }
        if (arena_ == nullptr || slot_stride_.empty()) { return false; }
        if (class_of_.size() <= bank || dynamic_slots_[class_of_[bank]] == 0) { return false; }
        std::uint32_t slot = kNone;
        try {
            slot = claim(bank, expert, /*prefetch=*/false, nullptr, /*static_fill=*/false);
        } catch (const std::exception&) {
            ++stats_.backfill_drops; // every candidate seat is in use: not kept, not an error
            return false;
        }
        if (slot == kNone) {
            ++stats_.backfill_drops;
            return false;
        }
        try {
            commit(slot);
        } catch (const std::exception&) {
            ++stats_.backfill_drops;
            return false;
        }
        const auto stride = slot_stride_[slot];
        const auto copy   = std::min<std::uint64_t>(bytes, stride);
        std::memcpy(arena_ + slot_offset_[slot], image, static_cast<std::size_t>(copy));
        slot_last_use_[slot] = ++epoch_;
        prefetched_[slot]    = 0; // a routed seat, not a read-ahead mark
        s.slot_of[expert]       = slot;
        s.gate_up_offsets[expert] = slot_offset_[slot] + banks_[bank].entry.codes.offset;
        s.down_offsets[expert]    = slot_offset_[slot] + banks_[bank].entry.down_codes.offset;
        s.gate_up_parent.data     = arena_;
        s.down_parent.data        = arena_;
        ++stats_.backfills;
        stats_.backfill_bytes += copy;
        // Evidence for the A/B: one line per 512 seats (a run takes thousands, so this is ~a dozen
        // lines) and one at teardown. Counters, not decisions.
        static const bool trace = std::getenv("NINFER_TIER_BACKFILL_TRACE") != nullptr;
        if (trace || (stats_.backfills % 512) == 0) {
            std::fprintf(stderr,
                         "[tier-backfill] seats=%llu drops=%llu bytes=%.1fMB evictions=%llu first=%llu\n",
                         static_cast<unsigned long long>(stats_.backfills),
                         static_cast<unsigned long long>(stats_.backfill_drops),
                         static_cast<double>(stats_.backfill_bytes) / (1024.0 * 1024.0),
                         static_cast<unsigned long long>(stats_.evictions),
                         static_cast<unsigned long long>(stats_.backfill_first_reads));
            std::fflush(stderr);
        }
        return true;
    }
    // port (sm_89), ledger 98: the upper bound, not the layout. A slot owns `slot_stride(slot)`
    // bytes; this is the widest of them, kept because callers use it as "one slot at most".
    [[nodiscard]] std::uint64_t slot_bytes() const noexcept { return slot_bytes_; }
    // task-43: read-only byte facts for /control/state.tiers.ram. arena_bytes() is the block the
    // tier addresses; pinned_bytes() is the registered pinned prefix (equal to arena_bytes() for
    // a whole pinned block, a strict prefix for a pinned-prefix block, 0 for a pageable block).
    // The pageable tail is arena_bytes() - pinned_bytes(). No policy reads these.
    [[nodiscard]] std::uint64_t arena_bytes() const noexcept { return arena_bytes_; }
    [[nodiscard]] std::uint64_t pinned_bytes() const noexcept { return pinned_bytes_; }
    // The bytes one slot owns, and where it starts inside the arena. Both are per slot now: the
    // tier lays a bank out at its own width, so `slot * slot_bytes()` is no longer an address.
    [[nodiscard]] std::uint64_t slot_stride(std::uint32_t slot) const noexcept {
        return slot < slot_stride_.size() ? slot_stride_[slot] : slot_bytes_;
    }
    [[nodiscard]] std::uint64_t slot_offset(std::uint32_t slot) const noexcept {
        return slot < slot_offset_.size() ? slot_offset_[slot] : 0;
    }
    // The stride every slot of one bank owns: one class per bank, so this is the number a Device
    // table needs when it addresses the tier by slot id.
    [[nodiscard]] std::uint64_t stride_of_bank(std::uint32_t bank) const noexcept {
        return bank < class_of_.size() ? class_stride_[class_of_[bank]] : slot_bytes_;
    }
    // The whole slot -> byte-offset table, for a Device-side offset table (GH3's host leg): with
    // per-bank widths the offset is not `slot * stride`, so the tier publishes it.
    [[nodiscard]] std::span<const std::uint64_t> slot_offsets() const noexcept {
        return slot_offset_;
    }
    // Bumped whenever the geometry is rebuilt (construction, and configure_static_slots before the
    // first fill). A Device copy of slot_offsets() is only valid for the generation it took.
    [[nodiscard]] std::uint64_t layout_generation() const noexcept { return layout_generation_; }
    [[nodiscard]] std::uint32_t slot_capacity() const noexcept { return slot_capacity_; }
    // port (sm_89): the tier as the Device sees it, or null when the driver would not map the arena
    // (pageable fallback). This is Q20's second addressing leg: a route the pool cannot hold gets an
    // address here instead of an upload, so the layer itself needs no host round trip. Callers must
    // treat the bytes at an offset as valid only for a slot `claim()` currently names - the arena
    // moves slots, the address space does not.
    [[nodiscard]] const std::byte* arena_device_base() const noexcept { return arena_device_; }
    // Host-side base of the same arena (the source of a mapped-host expert image). Public so a
    // bounded prefill staging copy can read the exact bytes the Device alias names; materializes
    // the arena/alias on first use like materialize_arena().
    [[nodiscard]] std::byte* host_arena_base() { return arena(); }
    // Force the backing allocation now instead of on the first fill. The freeze route has to know
    // whether the Device can address the tier before it accepts the run; discovering it at the first
    // layer would make "no graph" a runtime surprise.
    void materialize_arena() {
        std::lock_guard<std::mutex> guard(mutex_);
        (void)arena();
    }

    // port (sm_89): Q20 second leg, host side. Three things the Device publisher needs, all read
    // under the same lock the fill path takes:
    //
    //   slot_planes    - the six (offset, bytes) spans of one bank's entry image, so the Device bases
    //                    are arena_device_base() + slot*slot_bytes() + offset and a slot can be
    //                    replicated plane by plane instead of as one block
    //   peek           - which slot an expert occupies RIGHT NOW, without filling it and without
    //                    marking it in flight. -1 means "not in RAM", and a caller that reads it
    //                    anyway would get another expert's bytes
    //   hold/release   - keep a slot from being evicted while the Device is reading it. The layer
    //                    reads asynchronously, so a claim() in the next layer can otherwise move the
    //                    bytes out from under a GEMM that has not run yet.
    struct SlotPlane {
        std::uint64_t offset = 0;
        std::uint64_t bytes  = 0;
    };
    // The tier stores ONE entry image per expert - the same image the Device pool stores (see the
    // class comment) - and prices every bank at the widest entry, while the pool prices each run at
    // its own stride. Offsets inside the image are therefore shared and only the stride differs,
    // which is what makes a per-plane copy between the two legal on the split form. `planes` is
    // ordered gate/up codes, high, scales, then down codes, high, scales: the entry's own order.
    // `entry_bytes` is the image's size, the most a destination stride has to hold.
    [[nodiscard]] bool plane_offsets(std::uint32_t bank, SlotPlane planes[6],
                                     std::uint64_t& entry_bytes) const {
        std::lock_guard<std::mutex> guard(mutex_);
        if (arena_device_ == nullptr || bank >= banks_.size()) { return false; }
        const auto& e = banks_[bank].entry;
        planes[0]     = {e.codes.offset, e.codes.bytes};
        planes[1]     = {e.high.offset, e.high.bytes};
        planes[2]     = {e.scales.offset, e.scales.bytes};
        planes[3]     = {e.down_codes.offset, e.down_codes.bytes};
        planes[4]     = {e.down_high.offset, e.down_high.bytes};
        planes[5]     = {e.down_scales.offset, e.down_scales.bytes};
        entry_bytes   = e.entry_bytes;
        return true;
    }
    [[nodiscard]] std::int64_t peek_slot(std::uint32_t bank, std::uint32_t expert) const {
        std::lock_guard<std::mutex> guard(mutex_);
        if (bank >= state_.size() || expert >= state_[bank].slot_of.size()) { return -1; }
        const auto slot = state_[bank].slot_of[expert];
        return slot == kNone ? -1 : static_cast<std::int64_t>(slot);
    }
    void hold_for_device(std::uint32_t bank, std::uint32_t expert) {
        std::lock_guard<std::mutex> guard(mutex_);
        if (bank >= state_.size() || expert >= state_[bank].slot_of.size()) { return; }
        const auto slot = state_[bank].slot_of[expert];
        if (slot != kNone && slot < device_held_.size()) { device_held_[slot] = 1; }
    }
    // port (sm_89): GH3. The publisher needs "where does the tier hold each expert" as one answer,
    // not 256 of them. peek_slot() per expert took the lock 256 times and could observe the tier
    // before one load and after the next, so a table built that way was never guaranteed to have
    // been true at any single instant. This returns one consistent snapshot instead, and the publisher
    // builds its placement word from it.
    //
    // kAbsentSlot means "not in RAM". A caller that names a slot in a Device table must keep the
    // entry in `held` for as long as that table is live: the bytes at a slot are only that expert's
    // until somebody else claims it.
    static constexpr std::uint32_t kAbsentSlot = 0xffffffffu;
    void snapshot_slots(std::uint32_t bank, std::span<std::uint32_t> slots) const {
        std::lock_guard<std::mutex> guard(mutex_);
        std::fill(slots.begin(), slots.end(), kAbsentSlot);
        if (bank >= state_.size()) { return; }
        const auto& state = state_[bank];
        const auto count  = std::min(slots.size(), state.slot_of.size());
        for (std::size_t expert = 0; expert < count; ++expert) {
            slots[expert] = state.slot_of[expert];
        }
    }
    // Hold a whole batch of slots under one lock. Used with the snapshot above: exactly the entries a
    // published table names are held, so the protection ends when the table does.
    void hold_slots(std::span<const std::uint32_t> slots) {
        std::lock_guard<std::mutex> guard(mutex_);
        for (const auto slot : slots) {
            if (slot < device_held_.size()) { device_held_[slot] = 1; }
        }
    }
    // task-70 candidate C (env NINFER_PUBLISH_FILL_WINDOW): publish_split_run snapshots the host
    // slots and then holds the slots its Device table names; between those two calls a fill (the
    // ahead-fill producer in particular) may re-claim a slot the table is about to name. This guard
    // takes the same fill window ensure()/fill_ahead() take, so no fill can run across
    // snapshot..hold. The caller releases it right after hold_slots().
    class FillWindowGuard {
    public:
        explicit FillWindowGuard(HostExpertResidency& host) noexcept : host_(host) {
            host_.backfill_window_mutex_.lock();
        }
        ~FillWindowGuard() { host_.backfill_window_mutex_.unlock(); }
        FillWindowGuard(const FillWindowGuard&) = delete;
        FillWindowGuard& operator=(const FillWindowGuard&) = delete;

    private:
        HostExpertResidency& host_;
    };
    // port (sm_89): two generations, not one. The Device reads asynchronously, and the next layer's
    // fill happens before the previous layer's GEMM has necessarily finished, so a single set cleared
    // at layer start would release exactly the slots that are still being read. Rotating means a slot
    // is protected for the layer that named it and the one after, and released only once a later
    // layer has waited on the stream.
    void begin_layer(cudaStream_t stream = nullptr) {
        std::lock_guard<std::mutex> guard(mutex_);
        // Q20/B: the fence. The fill runs on the CPU while the Device reads the previous layer's
        // host slots; a hold counted in layers only bounds how far ahead the CPU may run if the
        // GPU is actually keeping up. With the S/D split the dynamic range is smaller and the CPU
        // runs further ahead, which is why the partition produced different tokens on a long run.
        // One event per layer, recorded after the previous layer's kernels were enqueued; waiting
        // on the oldest of four guarantees the slots about to be dropped were consumed.
        static const bool fence = std::getenv("NINFER_HOST_FENCE") != nullptr;
        if (fence && stream != nullptr) {
            if (!fence_ready_) {
                for (auto& event : fence_events_) {
                    if (event == nullptr) {
                        (void)cudaEventCreateWithFlags(&event, cudaEventDisableTiming);
                    }
                }
                fence_ready_ = true;
            }
            // The generation dropped below was named at L-2; the event recorded at L-1 is ordered after
            // L-2's kernels, so this is the earliest wait that actually covers it.
            const auto oldest = (fence_cursor_ + fence_events_.size() - 1) % fence_events_.size();
            if (fence_events_[oldest] != nullptr) {
                (void)cudaEventSynchronize(fence_events_[oldest]);
            }
            if (fence_events_[fence_cursor_] != nullptr) {
                (void)cudaEventRecord(fence_events_[fence_cursor_], stream);
            }
            fence_cursor_ = (fence_cursor_ + 1) % fence_events_.size();
        }
        std::swap(device_held_, device_held_prev_);
        std::fill(device_held_.begin(), device_held_.end(), std::uint8_t{0});
    }
    void release_device_holds() {
        std::lock_guard<std::mutex> guard(mutex_);
        std::fill(device_held_.begin(), device_held_.end(), std::uint8_t{0});
        std::fill(device_held_prev_.begin(), device_held_prev_.end(), std::uint8_t{0});
    }
    // The two pools inside the arena (see claim()).
    [[nodiscard]] std::uint32_t routed_capacity() const noexcept { return routed_capacity_; }

    // V13-01 (read-only, no behaviour change): the fill side's own occupancy. 242 failed with
    // "every slot is in flight" and 243 established that the number being counted there is the set
    // of keys a fill handed to the uploader, not the bytes actually moving - so whether one more
    // segment can be prepared ahead is a ratio of that set against the arena's budget, and it has
    // to be measured before the scheduler is touched. `peak_*` are the highest values seen at the
    // END of a fill since the last reset, which is exactly the moment claim() would have refused.
    struct SlotBudget {
        std::uint64_t static_capacity = 0; // [0, dynamic_base_) when a static stripe is configured
        std::uint64_t routed_capacity = 0; // [dynamic_base_, routed_capacity_) is the routed range
        std::uint64_t occupied        = 0; // every slot currently naming an expert
        std::uint64_t in_flight       = 0; // every slot a copy was handed out for and not settled
        std::uint64_t peak_occupied   = 0;
        std::uint64_t peak_in_flight  = 0;
        std::uint64_t turns           = 0; // fills sampled since the last reset
    };
    [[nodiscard]] SlotBudget slot_budget() const {
        std::lock_guard<std::mutex> guard(mutex_);
        return slot_budget_locked();
    }
    // Starts a new window; the caller reports one line a layer and resets so the next line is that
    // layer's own peak rather than a running maximum.
    void reset_slot_budget_peak() {
        std::lock_guard<std::mutex> guard(mutex_);
        peak_slot_occupied_  = 0;
        peak_slot_in_flight_ = 0;
        slot_budget_turns_   = 0;
    }
    // Which lifetime a slot belongs to, so a caller can say WHICH region moved when a placement
    // table changes. Without this, "capt_ready is 97%" names a rate and not a cause.
    enum class SlotRegion : std::uint8_t { Absent, Static, Dynamic, SecondChance, Prefetch };
    [[nodiscard]] SlotRegion slot_region(std::uint32_t slot) const noexcept {
        if (slot == kNone || slot >= slot_capacity_) { return SlotRegion::Absent; }
        if (static_per_bank_ != 0 && slot < dynamic_base_) { return SlotRegion::Static; }
        if (slot >= dynamic_base_ && slot < routed_capacity_) { return SlotRegion::Dynamic; }
        if (slot >= second_chance_base_ && slot < prefetch_base_) {
            return SlotRegion::SecondChance;
        }
        if (slot >= prefetch_base_ && slot < slot_capacity_) { return SlotRegion::Prefetch; }
        return SlotRegion::Absent;
    }
    // Q20/B: the static set's own stripe. The routed grant is split into [0, banks * q) owned by
    // the banks' static sets and the rest, which is this bank's dynamic range. A static fill may
    // only evict inside its own stripe, so the layer that follows it cannot take the set away, and
    // a dynamic fill can never name a slot the frozen set holds. This is the arrangement the
    // second-chance band and the read-ahead already use: one range per lifetime, one budget each.
    //
    // Must be called before the first fill: the split changes where the dynamic bump pointer
    // starts, and moving it under a pointer that has advanced is exactly the "nothing to evict"
    // failure this class already paid for once.
    void configure_static_slots(std::uint32_t per_bank) {
        std::lock_guard<std::mutex> guard(mutex_);
        if (static_per_bank_ != 0 || per_bank == 0) { return; }
        // P4.1: the two opt-ins contradict each other - the static stripe and the static seats both
        // own the dynamic range, and the stripe path rebuilds the layout that the seats were carved
        // from. Refuse the seats, say so once, and keep today's window cache for the stripe fill.
        if (static_seats_) {
            static_seats_ = false;
            seat_reserved_.clear();
            seat_base_.clear();
            seat_count_.clear();
            seat_plan_.clear();
            seat_index_.clear();
            std::fprintf(stderr,
                         "[host] static seats: disabled by the static stripe; falling back to the "
                         "window cache\n");
            std::fflush(stderr);
        }
        const auto banks = static_cast<std::uint32_t>(state_.size());
        if (banks == 0) { return; }
        if (slot_generation_ != 0) {
            throw std::logic_error(
                "host expert arena: the static stripe must be configured before the first fill");
        }
        // The stripe costs each bank its OWN stride (ledger 98), so the room it needs is
        // per_bank * stride_sum_ - and it must leave at least one widest slot of demand behind, or
        // D would be a range no fill can use.
        if (static_cast<std::uint64_t>(per_bank) * stride_sum_ + slot_bytes_ > routed_bytes_) {
            static bool warned = false;
            if (!warned) {
                warned = true;
                std::fprintf(stderr,
                             "[warm] static stripe refused: %u slots/bank leaves no dynamic slot "
                             "(routed=%llu MiB, one bank-slot costs %llu KiB)\n",
                             per_bank, static_cast<unsigned long long>(routed_bytes_ >> 20),
                             static_cast<unsigned long long>(stride_sum_ >> 10));
                std::fflush(stderr);
            }
            return;
        }
        static_per_bank_ = per_bank;
        // S is per bank and frozen; D stays ONE range - now split per class inside it - because a
        // layer's working set is not the grant divided by forty. The old shared range is what let
        // 41 routes fit in a 480-slot tier, and splitting it per bank turned that into a 12-slot
        // ceiling and a hard failure. Rebuilding the geometry moves the dynamic bump pointers, so
        // they are reset to zero here (this call is refused after the first fill for that reason).
        rebuild_layout();
        static_used_.assign(banks, 0);
        std::fill(used_dynamic_.begin(), used_dynamic_.end(), std::uint32_t{0});
        static_frozen_bank_.assign(banks, 0);
    }
    // P1: per-bank. A stripe that is still warming may churn inside itself (the warm-up fill is a
    // normal working set); once the set is frozen the stripe may not evict at all, because every
    // eviction would invalidate a table a captured layer replays. Bank-local because the 40 layers
    // freeze at different calls and a global switch would drop the neighbours' warm-up fills.
    void set_static_frozen(std::uint32_t bank, bool frozen) {
        std::lock_guard<std::mutex> guard(mutex_);
        if (bank < static_frozen_bank_.size()) {
            static_frozen_bank_[bank] = frozen ? 1 : 0;
            // Unfreezing starts a new fill from the stripe base: the pointer has to move back, or
            // the rewritten set would be appended to the old one and overflow into the dynamic
            // range. The slots it walks are the stripe's own, and claim() clears the previous
            // owner's mapping before reusing them.
            if (!frozen && bank < static_used_.size()) { static_used_[bank] = 0; }
        }
    }
    [[nodiscard]] bool static_frozen(std::uint32_t bank) const noexcept {
        return bank < static_frozen_bank_.size() && static_frozen_bank_[bank] != 0;
    }
    // P1: rewrite a bank's static stripe from scratch. Called once at the freeze boundary, when the
    // warm-up working set is replaced by the chosen set. A slot the Device or a copy is still reading
    // is never cleared; the caller retries on its next layer instead (the holds rotate every layer,
    // so the retry always succeeds within two calls).
    bool reset_static_stripe(std::uint32_t bank) {
        std::lock_guard<std::mutex> guard(mutex_);
        if (bank >= state_.size() || static_per_bank_ == 0 || bank >= static_used_.size()) {
            return false;
        }
        const auto base = bank * static_per_bank_;
        for (std::uint32_t slot = base; slot < base + static_per_bank_; ++slot) {
            if (in_flight_[slot] != 0 || device_held_[slot] != 0 || device_held_prev_[slot] != 0) {
                return false;
            }
        }
        auto& slots = state_[bank].slot_of;
        for (std::uint32_t slot = base; slot < base + static_per_bank_; ++slot) {
            const auto expert = slot_expert_[slot];
            if (slot_bank_[slot] == bank && expert != kNone && expert < slots.size() &&
                slots[expert] == slot) {
                slots[expert] = kNone;
            }
            slot_bank_[slot]     = kNone;
            slot_expert_[slot]   = kNone;
            prefetched_[slot]    = 0;
            slot_last_use_[slot] = 0;
        }
        static_used_[bank] = 0;
        bump_bank_generation(bank);
        ++slot_generation_;
        return true;
    }
    [[nodiscard]] std::uint32_t static_slots_per_bank() const noexcept {
        return static_per_bank_;
    }
    [[nodiscard]] std::uint32_t dynamic_slots_per_bank() const noexcept {
        const auto banks = static_cast<std::uint32_t>(state_.size());
        return banks == 0 ? dynamic_capacity_ : dynamic_capacity_ / banks;
    }
    [[nodiscard]] std::uint32_t second_chance_per_bank() const noexcept {
        return second_chance_per_bank_;
    }
    [[nodiscard]] std::uint32_t prefetch_slots_per_bank() const noexcept {
        return prefetch_per_bank_;
    }
    // How many of this bank's static members currently own a slot. The backfill's progress is a
    // count, not a percentage: a layer is only capturable when this equals the configured set.
    [[nodiscard]] std::uint32_t static_present(std::uint32_t bank,
                                               std::span<const std::int32_t> members) const {
        std::lock_guard<std::mutex> guard(mutex_);
        if (bank >= state_.size()) { return 0; }
        std::uint32_t present = 0;
        const auto& slots = state_[bank].slot_of;
        for (const auto expert : members) {
            const auto id = static_cast<std::uint32_t>(expert);
            if (id < slots.size() && slots[id] != kNone && slots[id] < static_per_bank_ * (bank + 1) &&
                slots[id] >= bank * static_per_bank_) {
                ++present;
            }
        }
        return present;
    }
    // P1/P0: does the tier already hold this expert? The read-ahead asks before it copies bytes: a
    // prediction for an expert that is already in the static stripe is not a prediction, and filling
    // it would only move a slot. Locked because the prefetch worker runs off the layer thread.
    [[nodiscard]] bool holds(std::uint32_t bank, std::uint32_t expert) const {
        std::lock_guard<std::mutex> guard(mutex_);
        return bank < state_.size() && expert < state_[bank].slot_of.size() &&
               state_[bank].slot_of[expert] != kNone;
    }
    [[nodiscard]] std::uint32_t routed_slots_per_bank() const noexcept {
        const auto banks = static_cast<std::uint32_t>(state_.size());
        return banks == 0 ? routed_capacity_ : routed_capacity_ / banks;
    }
    // Ledger 112: the seats ONE bank can hold at once. The dynamic range is already split by stride
    // class, and a class's run is shared by every bank of that class, so a bank's own ceiling is its
    // class's run - not the whole routed range divided by the bank count, which amortises a 1 MiB
    // down slot against three 0.5 MiB gate/up slots and capped every prefill run at 349 seats while
    // the class it fills had 20k. A layer that needs 466 seats in one bank then reads the 117 it
    // could not place straight from the artifact on the upload path - the invariant this item fixes.
    [[nodiscard]] std::uint32_t routed_slots_for_bank(std::uint32_t bank) const noexcept {
        if (bank < class_of_.size()) { return dynamic_slots_[class_of_[bank]]; }
        const auto banks = static_cast<std::uint32_t>(state_.size());
        return banks == 0 ? routed_capacity_ : routed_capacity_ / banks;
    }
    [[nodiscard]] std::uint32_t prefetch_slots() const noexcept { return prefetch_slots_; }
    [[nodiscard]] std::uint32_t bank_count() const noexcept {
        return static_cast<std::uint32_t>(state_.size());
    }
    // Q20 static candidates: bumped whenever any slot->expert mapping moves. A Device-side candidate
    // table is only valid for the generation it was copied at, so the ring path checks this before
    // it names a host slot.
    [[nodiscard]] std::uint64_t slot_generation() const noexcept { return slot_generation_; }
    [[nodiscard]] std::uint64_t bank_slot_generation(std::uint32_t bank) const noexcept {
        return bank < bank_generation_.size() ? bank_generation_[bank] : 0;
    }

    // port (sm_89): what the arena actually did. A split run is only cheap when `miss` stops
    // growing: a miss is an artifact read, a hit is a byte range that was already in RAM. Reported
    // from the split timing line so "experts are not resident, so there is no cache" is a number
    // rather than an inference.
    struct Stats {
        std::uint64_t hits      = 0;
        std::uint64_t misses    = 0;
        std::uint64_t evictions = 0;
        // Q69: what the page-cache target did. `warmed_bytes` is what the read-ahead pulled through
        // the buffered handle without claiming an arena slot; `memcpy_hits` is how many of those
        // experts were later actually loaded, i.e. how much of the warming paid. Both are counters,
        // not judgements: the queue's usefulness gate decides.
        std::uint64_t warmed_bytes = 0;
        std::uint64_t memcpy_hits  = 0;
        std::uint64_t warm_skips   = 0; // asked to warm an expert that is already warm
        // Q53: what the second-chance band did. `second_chance_admissions` are evictions that became a copy instead
        // of a drop, `second_chance_hits` are routes answered from it, `second_chance_promotions` are the ones that
        // earned their way back into the routed range.
        std::uint64_t second_chance_admissions = 0;
        std::uint64_t second_chance_declines   = 0; // evictions the ranking refused to keep
        std::uint64_t second_chance_hits       = 0;
        std::uint64_t second_chance_promotions = 0;
        std::uint64_t second_chance_swaps      = 0; // promotions by exchange with a dynamic slot
        // Frozen-stripe health. Both must stay at zero while a layer is frozen: an eviction would
        // mean the set is not the set, and a drop would mean the backfill could not place a member.
        std::uint64_t static_drops      = 0;
        std::uint64_t prefetch_drops    = 0;
        // V13-BF: what the read side's write-back did. `backfills` is seats the uploader's artifact
        // read gave back to the tier, `backfill_bytes` the bytes that stopped being a re-read,
        // `backfill_drops` the reads the tier had no evictable seat for. Counters, not decisions.
        std::uint64_t backfills      = 0;
        std::uint64_t backfill_bytes = 0;
        std::uint64_t backfill_drops = 0;
        // V13-BF: reads the re-read gate turned away on purpose (a first read is not evidence).
        std::uint64_t backfill_first_reads = 0;
    };
    [[nodiscard]] const Stats& stats() const noexcept { return stats_; }

private:
    static constexpr std::uint32_t kNone = 0xffffffffu;

    // V13-01: counted under the same mutex the fill path already holds. slot_capacity_ is ~10k, so
    // one walk per fill costs nothing against the artifact read that fill just paid for.
    SlotBudget slot_budget_locked() const {
        SlotBudget budget;
        budget.static_capacity = dynamic_base_;
        budget.routed_capacity = routed_capacity_;
        const auto count = std::min<std::size_t>(slot_capacity_, slot_bank_.size());
        for (std::size_t slot = 0; slot < count; ++slot) {
            if (slot_bank_[slot] != kNone) { ++budget.occupied; }
        }
        // V13-01: the in-flight set is an O(1) counter, maintained where the uploader is handed a
        // pointer (arena_image) and cleared where the copies settle. Walking the slot table per
        // arena_image() would cost 244 * 9.5k per layer for a number that only ever goes up and down.
        budget.in_flight       = in_flight_count_;
        budget.peak_occupied   = peak_slot_occupied_;
        budget.peak_in_flight  = peak_slot_in_flight_;
        budget.turns           = slot_budget_turns_;
        return budget;
    }
    void note_slot_usage_locked() {
        const auto count = std::min<std::size_t>(slot_capacity_, slot_bank_.size());
        std::uint64_t occupied = 0;
        for (std::size_t slot = 0; slot < count; ++slot) {
            if (slot_bank_[slot] != kNone) { ++occupied; }
        }
        if (occupied > peak_slot_occupied_) { peak_slot_occupied_ = occupied; }
        if (in_flight_count_ > peak_slot_in_flight_) { peak_slot_in_flight_ = in_flight_count_; }
        ++slot_budget_turns_;
    }

    // Rewrite the plane offsets into the packed form the CPU op validates for host banks.
    static WeightBankLayout with_packed_planes(const WeightBankLayout& layout) {
        WeightBankLayout out = layout;
        out.codes.offset     = 0;
        out.high.offset      = out.codes.expert_bytes;
        out.scales.offset    = out.codes.expert_bytes + out.high.expert_bytes;
        return out;
    }

    static WeightBankLayout with_zero_planes(const WeightBankLayout& layout) {
        WeightBankLayout out = layout;
        out.codes.offset     = 0;
        out.high.offset      = 0;
        out.scales.offset    = 0;
        return out;
    }

    struct State {
        std::vector<std::uint32_t> slot_of;
        std::vector<std::uint64_t> gate_up_offsets;
        std::vector<std::uint64_t> down_offsets;
        std::vector<std::uint64_t> gu_codes, gu_high, gu_scales;
        std::vector<std::uint64_t> dn_codes, dn_high, dn_scales;
        WeightParent gate_up_parent;
        WeightParent down_parent;
        WeightBankView gate_up;
        WeightBankView down;
        ops::CpuSwiGLUExperts view;
    };

    // The tier does NOT allocate. Its block is allocated by the caller before the tier exists (see
    // HostArenaBlock), because the allocator is the only thing that knows what this box can map, and
    // the slot count is derived from the bytes it granted. A tier without a block is a construction
    // bug; the stand-ins this used to fall back to are gone on purpose - a pageable or unmapped
    // arena still runs, keeps every Device-side route an upload, and surfaces at the first attention
    // launch as cudaErrorLaunchOutOfResources, which reads as a kernel bug. Fail where the mistake is.
    std::byte* arena() {
        if (arena_ == nullptr) {
            throw std::runtime_error(
                "host expert arena: the tier was built without an allocated block (the caller owns "
                "the cudaHostAlloc; see allocate_host_arena in the engine)");
        }
        // The Device alias of a block the caller allocated is published here, on the tier's first
        // use - the same moment the lazy allocation used to create it. Publishing it at
        // construction instead is measurable: see the note on `arena_device_pending_`.
        // V13-AB: a partially pinned block must not publish an alias. The Device can only address
        // the registered prefix, and the placement path builds ONE base for the whole tier - a base
        // that would be silently wrong for every pageable slot. The alias is dropped here, on the
        // same rule that keeps a pageable block from publishing one.
        if (arena_device_pending_ != nullptr && pinned_bytes_ < arena_bytes_) {
            arena_device_pending_ = nullptr;
            std::fprintf(stderr,
                         "[host] arena alias withheld: only %.2f of %.2f GiB is registered, so host "
                         "routes go through the uploader (measured: 397.6 vs 968.6 tok/s prefill)\n",
                         static_cast<double>(pinned_bytes_) / 1073741824.0,
                         static_cast<double>(arena_bytes_) / 1073741824.0);
            std::fflush(stderr);
        }
        if (arena_device_pending_ != nullptr) {
            arena_device_         = arena_device_pending_;
            arena_device_pending_ = nullptr;
            bool known            = false;
            cudaPointerAttributes attributes{};
            known = cudaPointerGetAttributes(&attributes, arena_device_) == cudaSuccess;
            if (!known) { (void)cudaGetLastError(); }
            std::fprintf(stderr,
                         "[host] arena mapped bytes=%llu host=%p dev=%p device_accessible=%d "
                         "(preallocated)\n",
                         static_cast<unsigned long long>(arena_bytes_),
                         static_cast<const void*>(arena_),
                         static_cast<const void*>(arena_device_), known ? 1 : 0);
            std::fflush(stderr);
        }
        // Ledger 273 probe: the block is MEM_RESERVE + one MEM_COMMIT per slot, so the first fill of
        // each slot pays a zero-fill fault. Touching every page once here moves that cost to startup
        // and leaves the per-layer fill as a plain copy. Off unless asked.
        static const bool precommit_arena = std::getenv("NINFER_ARENA_PRECOMMIT") != nullptr;
        if (precommit_arena && !arena_precommitted_ && pinned_bytes_ >= arena_bytes_) {
            std::memset(arena_, 0, static_cast<std::size_t>(arena_bytes_));
            arena_precommitted_ = true;
            std::fprintf(stderr, "[host] arena precommitted %llu MiB\n",
                         static_cast<unsigned long long>(arena_bytes_ >> 20));
            std::fflush(stderr);
        }
        return arena_;
    }

    // port (sm_89), ledger 98: the distinct slot widths this artifact needs. A bank's image is
    // rounded up to the slot block, and a bank is priced and padded at that width instead of at
    // the widest bank's - which is the difference between asking 49024 MiB for this complement and
    // the 32018 MiB it costs (measured; ledger 98). Eight classes is the ceiling: every table
    // below is sized by it, and a ninth would be a slot table that lies about its own geometry.
    // P4.2c: the 32 KiB block of the static-seat mode splits this artifact into five widths (the
    // 128 KiB block happened to fold them into four), which is why the ceiling is eight.
    static constexpr std::uint32_t kMaxClasses = 8;
    // Ledger 112: below this many experts a fill is pure bookkeeping - the read is a few hundred
    // kilobytes and spinning threads up would cost more than it saves.
    static constexpr std::size_t kParallelFillFloor = 32;

    void build_classes() {
        class_count_ = 0;
        slot_bytes_  = 0;
        class_of_.assign(banks_.size(), 0);
        for (std::size_t i = 0; i < banks_.size(); ++i) {
            const auto stride = slot_bytes_for(banks_[i].entry.entry_bytes);
            std::uint32_t cls = class_count_;
            for (std::uint32_t c = 0; c < class_count_; ++c) {
                if (class_stride_[c] == stride) {
                    cls = c;
                    break;
                }
            }
            if (cls == class_count_) {
                if (class_count_ == kMaxClasses) {
                    throw std::runtime_error(
                        "host expert arena: more than " + std::to_string(kMaxClasses) +
                        " slot-width classes (" + std::to_string(stride) +
                        " bytes is a new one); the per-class dynamic split supports four");
                }
                class_stride_[class_count_++] = stride;
            }
            class_of_[i] = static_cast<std::uint8_t>(cls);
            slot_bytes_  = std::max(slot_bytes_, stride);
        }
        // The same sum the auxiliary budgets are divided by (stride_sum_for), from the same stride
        // formula: the tier cannot price a bank one way and lay it out another.
        stride_sum_ = stride_sum_for(banks_, [](const HostExpertBankDesc& bank) {
            return bank.entry.entry_bytes;
        });
        if (class_count_ == 0) {
            // No banks: nothing is ever addressed, but every division below needs a nonzero stride.
            class_stride_[0] = slot_bytes_ = slot_bytes_for(1);
            class_count_     = 1;
        }
    }

    // port (sm_89), ledger 98: the whole arena geometry, built once per (bytes, static stripe)
    // and both tables derived from it. Slot ids stay region-major - S, then D, then C, then P - so
    // every existing range check keeps its meaning; what changes is that a slot's byte offset is
    // now its own (slot_offset_) and so is the number of bytes it owns (slot_stride_).
    //
    // D is the one range that is split: a shared range cannot mix widths, because a fill's victim
    // scan and the second-chance swap both memcpy a whole slot and would truncate across classes.
    // Each class therefore owns a contiguous slot run inside D, sized from the dynamic byte budget
    // in proportion to that class's own demand (experts * its stride).
    void rebuild_layout() {
        const auto bank_count = static_cast<std::uint32_t>(banks_.size());
        std::array<std::uint64_t, kMaxClasses> demand{};
        // The experts still without a seat, per class. The byte demand is what the proportional
        // split divides; this is what the remainder pass below may still seat.
        std::array<std::uint64_t, kMaxClasses> unseated{};
        for (std::uint32_t b = 0; b < bank_count; ++b) {
            const auto c = class_of_[b];
            const std::uint64_t held = std::min<std::uint64_t>(banks_[b].resident, banks_[b].entry.count);
            const std::uint64_t missing = banks_[b].entry.count - held;
            demand[c] += class_stride_[c] * missing;
            unseated[c] += missing;
        }
        std::uint64_t demand_total = 0;
        for (std::uint32_t c = 0; c < class_count_; ++c) { demand_total += demand[c]; }
        const std::uint64_t static_bytes =
            static_cast<std::uint64_t>(static_per_bank_) * stride_sum_;
        const std::uint64_t dynamic_bytes =
            routed_bytes_ > static_bytes ? routed_bytes_ - static_bytes : 0;
        std::uint32_t cursor = static_per_bank_ * bank_count;
        dynamic_base_        = cursor;
        std::array<std::uint32_t, kMaxClasses> slots{};
        std::uint64_t used_bytes = 0;
        for (std::uint32_t c = 0; c < class_count_; ++c) {
            if (demand[c] != 0 && demand_total != 0) {
                // `all` first, then the demand share: demand is tens of GiB, so multiplying the two
                // raw numbers would overflow 64 bits.
                const auto all = dynamic_bytes / class_stride_[c];
                slots[c]       = static_cast<std::uint32_t>(std::min<std::uint64_t>(
                    all * demand[c] / demand_total, std::numeric_limits<std::uint32_t>::max()));
                // A class with demand must be able to hold at least one fill slot, or every claim()
                // on those banks would throw. Only reachable when rounding ate a class's share.
                if (slots[c] == 0 && dynamic_bytes >= class_stride_[c]) { slots[c] = 1; }
            }
            used_bytes += static_cast<std::uint64_t>(slots[c]) * class_stride_[c];
        }
        // A demand-proportional split floors once per class, so a tier sized for the
        // whole complement can end up one seat short in every class while its block still owns up
        // to one stride per class of unallocated bytes. Those seats are not cosmetic: an expert
        // without a slot answers "no slot" in arena_image(), so the tier can never serve it and it
        // is read from the artifact on every decode step that routes it. On this model the floors
        // cost 3 of 49,750 seats, which is the whole of `[plan] cold_range`. Spend the remainder on
        // the classes whose experts do not all have a seat.
        std::uint64_t spare = dynamic_bytes > used_bytes ? dynamic_bytes - used_bytes : 0;
        while (spare != 0) {
            bool granted = false;
            for (std::uint32_t c = 0; c < class_count_; ++c) {
                if (spare < class_stride_[c] || slots[c] >= unseated[c]) { continue; }
                ++slots[c];
                spare -= class_stride_[c];
                granted = true;
            }
            if (!granted) { break; }
        }
        for (std::uint32_t c = 0; c < class_count_; ++c) {
            d_base_[c]        = cursor;
            dynamic_slots_[c] = slots[c];
            cursor += slots[c];
        }
        dynamic_capacity_    = cursor - dynamic_base_;
        // routed_capacity_ stays the end of D, which is what every range check in this file reads.
        routed_capacity_     = cursor;
        second_chance_base_  = cursor;
        second_chance_slots_ = second_chance_per_bank_ * bank_count;
        cursor += second_chance_slots_;
        prefetch_base_       = cursor;
        prefetch_slots_      = prefetch_per_bank_ * bank_count;
        cursor += prefetch_slots_;
        slot_capacity_       = cursor;

        slot_offset_.assign(slot_capacity_, 0);
        slot_stride_.assign(slot_capacity_, 0);
        std::uint64_t bytes = 0;
        const auto    lay   = [&](std::uint32_t slot, std::uint64_t stride) {
            slot_offset_[slot] = bytes;
            slot_stride_[slot] = stride;
            bytes += stride;
        };
        for (std::uint32_t b = 0; b < bank_count; ++b) {
            const auto stride = class_stride_[class_of_[b]];
            for (std::uint32_t i = 0; i < static_per_bank_; ++i) {
                lay(b * static_per_bank_ + i, stride);
            }
        }
        for (std::uint32_t c = 0; c < class_count_; ++c) {
            for (std::uint32_t i = 0; i < dynamic_slots_[c]; ++i) {
                lay(d_base_[c] + i, class_stride_[c]);
            }
        }
        for (std::uint32_t b = 0; b < bank_count; ++b) {
            const auto stride = class_stride_[class_of_[b]];
            for (std::uint32_t i = 0; i < second_chance_per_bank_; ++i) {
                lay(second_chance_base_ + b * second_chance_per_bank_ + i, stride);
            }
        }
        for (std::uint32_t b = 0; b < bank_count; ++b) {
            const auto stride = class_stride_[class_of_[b]];
            for (std::uint32_t i = 0; i < prefetch_per_bank_; ++i) {
                lay(prefetch_base_ + b * prefetch_per_bank_ + i, stride);
            }
        }
        arena_bytes_ = bytes;
        ++layout_generation_;
    }

    // P4.1 (NINFER_HOST_STATIC_SEATS): give every expert the Device pool does not hold a permanent
    // page in the host tier, once, before the first fill. The pool keeps its home run, so the
    // complement has no seat that may move; this mode makes the mirror of that true on the host
    // side, which is what lets snapshot_slots() stop changing after the first decode step.
    //
    // The seats live in D, not in a new region: the routed grant is already sized to the complement
    // (measured: 49024 routed slots, 49024 experts without a pool seat), so no byte of the block
    // moves and the capacity accounting above stays true. One class that cannot hold its banks'
    // whole complement is the one case the caller asked to refuse: fall back to the window cache
    // and say so once, rather than silently degrade to evictions inside a "static" mode.
    void plan_static_seats() {
        static const bool enabled = [] {
            const char* value = std::getenv("NINFER_HOST_STATIC_SEATS");
        // P3.7: the pool half being frozen implies the host half is too - a static pool that still
        // churns the tier would move half the addresses.
        if (value == nullptr && std::getenv("NINFER_PLACE_STATIC") != nullptr) { value = "1"; }
            return value != nullptr && !(value[0] == '0' && value[1] == '\0');
        }();
        if (!enabled) { return; }
        const auto bank_count = static_cast<std::uint32_t>(banks_.size());
        std::array<std::uint64_t, kMaxClasses> class_seats{};
        std::uint64_t total_seats = 0;
        std::uint32_t seat_banks  = 0;
        for (std::uint32_t b = 0; b < bank_count; ++b) {
            const std::uint64_t held =
                std::min<std::uint64_t>(banks_[b].resident, banks_[b].entry.count);
            const std::uint64_t missing = banks_[b].entry.count - held;
            if (missing != 0) { ++seat_banks; }
            class_seats[class_of_[b]] += missing;
            total_seats += missing;
        }
        for (std::uint32_t c = 0; c < class_count_; ++c) {
            if (class_seats[c] > dynamic_slots_[c]) {
                std::fprintf(stderr,
                             "[host] static seats: disabled, class %u holds %u slots for %llu "
                             "complement experts; falling back to the window cache\n",
                             c, dynamic_slots_[c],
                             static_cast<unsigned long long>(class_seats[c]));
                std::fflush(stderr);
                return;
            }
            seat_class_total_[c] = static_cast<std::uint32_t>(class_seats[c]);
        }
        seat_base_.assign(bank_count, 0);
        seat_count_.assign(bank_count, 0);
        seat_reserved_.assign(slot_capacity_, 0);
        seat_plan_.assign(bank_count, {});
        seat_index_.assign(bank_count, {});
        std::array<std::uint32_t, kMaxClasses> cursor{};
        for (std::uint32_t c = 0; c < class_count_; ++c) { cursor[c] = d_base_[c]; }
        for (std::uint32_t b = 0; b < bank_count; ++b) {
            const auto cls = class_of_[b];
            const std::uint32_t held = static_cast<std::uint32_t>(
                std::min<std::uint64_t>(banks_[b].resident, banks_[b].entry.count));
            const std::uint32_t missing = static_cast<std::uint32_t>(banks_[b].entry.count) - held;
            seat_base_[b]  = cursor[cls];
            seat_count_[b] = missing;
            for (std::uint32_t i = 0; i < missing; ++i) { seat_reserved_[seat_base_[b] + i] = 1; }
            cursor[cls] += missing;
        }
        // Fresh claims of anything outside the complement start after the reserved prefix, so a
        // class with spare seats (not the gate budget) can still churn in the tail. In the gate
        // budget these are equal: D is exactly the seats, and a non-complement fill is declined by
        // claim() instead.
        for (std::uint32_t c = 0; c < class_count_; ++c) {
            used_dynamic_[c] = static_cast<std::uint32_t>(class_seats[c]);
        }
        static_seats_ = true;
        std::fprintf(stderr,
                     "[host] static seats: %llu experts pinned to fixed slots, %u banks, refused=0\n",
                     static_cast<unsigned long long>(total_seats), seat_banks);
        std::fflush(stderr);
    }

    void commit(std::uint32_t slot) {
        if (pinned_) { return; } // a locked arena is fully committed at allocation
        // V13-AB: the registered prefix was committed before it was registered, so a slot inside it
        // needs nothing on first fill.
        if (slot_offset_[slot] + slot_stride_[slot] <= pinned_bytes_) { return; }
#if defined(_WIN32)
        if (VirtualAlloc(arena_ + slot_offset_[slot], slot_stride_[slot], MEM_COMMIT,
                         PAGE_READWRITE) == nullptr) {
            throw std::runtime_error("host expert arena: commit failed");
        }
#else
        (void)slot;
#endif
    }

    // port (sm_89): three ranges, one arena - routed [0, routed_capacity_), second-chance
    // [routed, second_chance_end), read-ahead [second_chance_end, slot_capacity_). Each range has
    // its own budget, so nothing can evict what another range just filled and no auxiliary range can
    // take a routed slot.
    // A bank's table is only invalidated by a change to a slot its experts occupy: its own fill, or
    // another bank's fill that evicted one of its slots. The global counter made every bank stale on
    // every layer; this one lets an untouched bank keep its table, which is what a capture needs.
    void bump_bank_generation(std::uint32_t bank) {
        if (bank >= bank_generation_.size()) { bank_generation_.resize(bank + 1, 0); }
        ++bank_generation_[bank];
    }

    [[nodiscard]] bool planned_index_valid(std::uint32_t bank, std::uint32_t index) const noexcept {
        return bank < seat_count_.size() && index < seat_count_[bank];
    }

    std::uint32_t claim(std::uint32_t bank, std::uint32_t expert, bool prefetch,
                        const float* scores, bool static_fill) {
        // P4.1: static seats. A complement expert keeps the page assigned to it at construction:
        // claim() hands it back on every miss, evicts nothing, and never moves it. Requests for an
        // expert the pool does hold are not part of the static partition; they fall through to the
        // dynamic range below, and when that range is exactly the seats (the gate budget) there is
        // nothing to hand out - the fill gets "no slot" and the upload reads the artifact instead.
        if (static_seats_ && seat_partition_active_ && !prefetch && bank < seat_base_.size()) {
            // P4.2: a bank with an explicit seat plan (profile complement, see
            // plan_static_seat_lists) takes the expert's reserved page from that plan. The id-prefix
            // default stays for callers that never installed one.
            std::uint32_t seat_index = kAbsentSlot;
            bool planned = false;
            if (bank < seat_index_.size() && !seat_index_[bank].empty() &&
                expert < seat_index_[bank].size() && seat_index_[bank][expert] != kAbsentSlot) {
                seat_index = seat_index_[bank][expert];
                planned    = true;
            } else if (bank >= seat_index_.size() || seat_index_[bank].empty()) {
                const auto held = static_cast<std::uint32_t>(
                    std::min<std::uint64_t>(banks_[bank].resident, banks_[bank].entry.count));
                if (expert >= held && expert < banks_[bank].entry.count) {
                    seat_index = expert - held;
                    planned    = true;
                }
            }
            if (planned && planned_index_valid(bank, seat_index)) {
                const auto seat = seat_base_[bank] + seat_index;
                if (seat < slot_capacity_) {
                    // A fill writes the slot again even when the owner tag already matches, so a
                    // leased seat is not handed out; the caller retries on a later layer.
                    if (in_flight_[seat] != 0) { return kNone; }
                    if (slot_bank_[seat] != bank || slot_expert_[seat] != expert) {
                        if (slot_bank_[seat] != kNone) {
                            auto& other = state_[slot_bank_[seat]].slot_of[slot_expert_[seat]];
                            if (other == seat) { other = kNone; }
                            bump_bank_generation(slot_bank_[seat]);
                        }
                        slot_bank_[seat]   = bank;
                        slot_expert_[seat] = expert;
                        bump_bank_generation(bank);
                        ++slot_generation_;
                    }
                    return seat;
                }
            }
        }
        // A stripe that was never configured falls back to the dynamic range: the allocation must
        // never point at a slot the arena does not have.
        bool stripe_static = static_fill && static_per_bank_ != 0 && bank < static_used_.size();
        // Before the set is frozen the static stripe is a warm-up working set, so a fill that
        // overflows it continues into the dynamic stripe instead of failing: together they cover the
        // whole complement, which is all a layer can ask for. After the freeze the stripe may not
        // churn and the dynamic range takes the overflow.
        if (stripe_static && static_used_[bank] >= static_per_bank_ && !static_frozen(bank)) {
            stripe_static = false;
        }
        const auto cls       = class_of_[bank];
        const std::uint32_t slots_per_bank =
            prefetch ? prefetch_per_bank_ : (stripe_static ? static_per_bank_ : dynamic_slots_[cls]);
        const std::uint32_t base =
            prefetch ? prefetch_base_ + bank * prefetch_per_bank_
                     : (stripe_static ? bank * static_per_bank_ : d_base_[cls]);
        std::uint32_t& used = prefetch ? used_prefetch_[bank]
                                       : (stripe_static ? static_used_[bank] : used_dynamic_[cls]);
        if (used < slots_per_bank) {
            // While a prefill partition is disarmed the dynamic window shares the routed class
            // range with the permanent seats. Never hand out a reserved seat as a churn slot,
            // even when the caller did not set NINFER_SEAT_PRESERVE.
            if (static_seats_ && seat_preserve_ && !stripe_static && base == d_base_[cls]) {
                while (used < slots_per_bank && used < seat_reserved_.size() - base &&
                       seat_reserved_[base + used] != 0) {
                    ++used;
                }
            }
            // task-94: a fresh/rewound bump slot may still be leased by a ring or upload DMA.
            // Skip every leased entry; if the window has none left the eviction scan below decides.
            while (used < slots_per_bank && in_flight_[base + used] != 0) { ++used; }
            if (used >= slots_per_bank) { /* fall through to the dynamic eviction path */ }
            else {
            const auto slot    = base + used++;
            // A rewrite of the static stripe starts from its base again, so the slot may still name
            // the expert it held before the freeze. Clear that mapping first: one slot names one
            // expert, and a stale offset is how this tier has handed out another expert's bytes.
            if (slot_bank_[slot] != kNone &&
                !(slot_bank_[slot] == bank && slot_expert_[slot] == expert)) {
                auto& other = state_[slot_bank_[slot]].slot_of[slot_expert_[slot]];
                if (other == slot) { other = kNone; }
                bump_bank_generation(slot_bank_[slot]);
            }
            slot_bank_[slot]   = bank;
            slot_expert_[slot] = expert;
            bump_bank_generation(bank);
            ++slot_generation_;
            return slot;
            }
        }
        std::uint32_t victim  = kNone;
        std::uint64_t coldest = ~std::uint64_t{0};
        for (std::uint32_t s = base; s < base + slots_per_bank; ++s) {
            // A slot a copy is reading is not a candidate, whatever its age. Evicting it would hand
            // the Device another expert's bytes with no error anywhere - the crash this protection
            // exists to prevent (a read-ahead issued after wait_for_progress() freed the slot an
            // in-flight copy was reading).
            if (in_flight_[s] != 0) { continue; }
            // A slot this same fill already placed is not a candidate either: evicting it would
            // leave a route of the layer being filled with no address.
            if (s < fill_protect_.size() && fill_protect_[s] != 0) { continue; }
            // A slot the Device is reading is not a candidate either, and for the same reason: the
            // GEMM runs asynchronously, so claim() in the next layer can free a slot whose bytes are
            // still being consumed. Released once per layer, after the stream has been waited on.
            if (device_held_[s] != 0 || device_held_prev_[s] != 0) { continue; }
            // Ledger 112: a seat another run of THIS step already took is not a victim. The three
            // runs are installed together and read by one upload turn, so evicting one of them here
            // would leave that route with no address and send the upload back to the artifact - the
            // failure this item exists to remove. A past layer's seats are fair game, which is what
            // keeps the tier following the layer instead of caching forty of them.
            const auto owner = slot_bank_[s];
            if (owner != kNone && owner != bank && owner < step_protect_.size() &&
                step_protect_[owner] != 0) {
                continue;
            }
            // P4.1: a static seat is never a victim, whatever its age. Its page and its placement
            // are permanent in this mode; evicting one would be exactly the every-step churn the
            // mode exists to remove.
            // Seats are permanent even while a prefill chunk has disarmed the partition. Letting
            // a prefill window evict them made a runtime-enabled profile lose part of its
            // complement before the next decode pivot (the 4k/32k recipe regression, docs 250).
            if ((seat_partition_active_ || seat_preserve_) && s < seat_reserved_.size() &&
                seat_reserved_[s] != 0) {
                continue;
            }
            if (slot_last_use_[s] < coldest) {
                coldest = slot_last_use_[s];
                victim  = s;
            }
        }
        if (victim == kNone || coldest == 0) {
            // A speculative fill has nothing to prove: dropping one is the correct answer when the
            // segment is full of slots the Device is still reading. A routed fill cannot drop - the
            // CPU half would read another expert's bytes - so it fails loudly. A frozen static
            // stripe is the third case: a member that is not there after the freeze is a placement
            // bug, and moving a member out would silently break the set a captured table names.
            if (prefetch || (stripe_static && static_frozen(bank))) {
                if (prefetch) { ++stats_.prefetch_drops; } else { ++stats_.static_drops; }
                return kNone;
            }
            // P4.1: in static-seat mode the dynamic range IS the seats, so a routed fill for an
            // expert outside the complement has no churn space to take. Declining it sends the
            // upload to the artifact (expert_cache.cpp already supports a null arena image), which
            // is correct and leaves every seat where it was.
            if (static_seats_ && !stripe_static) { return kNone; }
            throw std::runtime_error(victim == kNone
                                         ? "host expert arena: every slot is in flight"
                                         : "host expert arena: nothing to evict");
        }
        ++stats_.evictions;
        // Q53: the victim's bytes are still the expert that owned them, and that expert was hot a
        // moment ago - so a dynamic eviction moves to this bank's second-chance band (a memcpy
        // inside the same pinned arena) instead of leaving the arena. The band has its own budget;
        // it never takes a routed slot, and the static stripe has no edge at all: a frozen member is
        // never demoted, because moving it would silently break the set a captured table names.
        const auto previous_bank = slot_bank_[victim];
        if (!prefetch && !stripe_static && !demote_second_chance(victim, scores)) {
            if (previous_bank < state_.size()) {
                state_[previous_bank].slot_of[slot_expert_[victim]] = kNone;
            }
        } else if (!prefetch && stripe_static && previous_bank != kNone) {
            // The victim of a static fill is an old member of this bank's stripe (or of the dynamic
            // range, before the freeze). Its mapping must go with the bytes; demote() does that for
            // the dynamic case, and this covers the stripe.
            auto& other = state_[previous_bank].slot_of[slot_expert_[victim]];
            if (other == victim) { other = kNone; }
        }
        prefetched_[victim]  = 0; // the slot now holds another expert, so the mark dies with it
        slot_bank_[victim]   = bank;
        slot_expert_[victim] = expert;
        if (previous_bank != kNone) { bump_bank_generation(previous_bank); }
        bump_bank_generation(bank);
        ++slot_generation_;
        return victim;
    }

    // port (sm_89): Q53, the two movements of the second-chance band. `demote_second_chance` runs inside
    // claim(), on a slot that has already been chosen as a victim; `promote_second_chance` runs on a band hit
    // while the routed range still has room. Both are copies inside the arena - no artifact read,
    // no upload - and neither changes the band's budget: a promoted slot goes to `second_chance_free_`.
    //
    // Q53 second take: admission is a comparison, not "eviction means second chance". Measured with the
    // previous rule, the band was a net loss (+33% ens, -29% tps): it kept every evicted expert,
    // including the ones the ranking had just decided were not worth a routed slot, and the copy
    // displaced an expert that had been asked for more recently. The region now admits an evicted
    // expert only when its decayed score beats the coldest score already in the region; otherwise
    // the eviction is a drop, exactly as it was before the region existed. With `scores == nullptr`
    // (a caller that does not rank) the old mechanical rule is the fallback.
    bool demote_second_chance(std::uint32_t slot, const float* scores) {
        if (second_chance_per_bank_ == 0 || slot < dynamic_base_ || slot >= routed_capacity_) {
            return false;
        }
        const auto bank   = slot_bank_[slot];
        const auto expert = slot_expert_[slot];
        if (bank == kNone || expert == kNone || bank >= state_.size()) { return false; }
        const auto cbase    = second_chance_base_ + bank * second_chance_per_bank_;
        // The dynamic range is shared by every bank, so the evictee here usually belongs to another
        // bank than the one whose fill chose this victim - and `scores` is the REQUESTING bank's
        // vector. Reading `scores[expert]` scored the evictee on the wrong bank's scale: expert ids
        // are only meaningful per bank, so the comparison must use the evictee's own bank. Policy
        // only (the bytes are the same either way), but a policy that compares across banks admits
        // by noise. `scores == nullptr` keeps the old mechanical rule as the fallback.
        const auto incoming = scores != nullptr ? score_of(bank, expert) : 0.0F;
        std::uint32_t target = kNone;
        auto& free           = second_chance_free_[bank];
        // A slot a promotion handed back may still be named by the previous layer's Device table.
        // Reusing it here writes over bytes a queued GEMM is reading - the same class of fault the
        // in-flight check exists for, and the reason a promoted slot is held for two layers.
        while (!free.empty()) {
            const auto candidate = free.back();
            free.pop_back();
            if (in_flight_[candidate] == 0 && device_held_[candidate] == 0 &&
                device_held_prev_[candidate] == 0) {
                target = candidate;
                break;
            }
        }
        if (target != kNone) {
            // taken from the returned list; nothing else to decide
        } else if (second_chance_used_[bank] < second_chance_per_bank_) {
            target = cbase + second_chance_used_[bank]++;
        } else {
            float coldest = std::numeric_limits<float>::max();
            for (std::uint32_t candidate = cbase;
                 candidate < cbase + second_chance_per_bank_; ++candidate) {
                if (slot_bank_[candidate] == kNone || in_flight_[candidate] != 0 ||
                    device_held_[candidate] != 0 || device_held_prev_[candidate] != 0) {
                    continue;
                }
                const auto other_expert = slot_expert_[candidate];
                const auto value        = other_expert < banks_[bank].entry.count
                                              ? score_of(bank, other_expert)
                                              : 0.0F;
                if (value < coldest) {
                    coldest = value;
                    target  = candidate;
                }
            }
            if (target == kNone) { return false; }
            // Strictly hotter. A tie is not evidence that the newcomer is worth displacing what is
            // already there, and the score is decayed, so an unused expert sinks on its own.
            if (scores != nullptr && incoming <= coldest) {
                ++stats_.second_chance_declines;
                return false;
            }
        }
        // Whatever the target held stops being addressable: that slot is about to hold another
        // expert, and a stale mapping would hand a route the wrong bytes - the failure this tier has
        // already paid for once.
        if (const auto previous = slot_bank_[target]; previous != kNone && previous < state_.size()) {
            auto& other = state_[previous].slot_of[slot_expert_[target]];
            if (other == target) { other = kNone; }
            bump_bank_generation(previous);
        }
        auto* base   = arena();
        // The band is per bank and the evictee comes from the same bank's class run, so the two ends
        // have the same stride by construction. Checked anyway: a copy between two classes would
        // move the wrong number of bytes and truncate the image silently.
        const auto stride = slot_stride_[slot];
        if (slot_stride_[target] != stride) {
            throw std::logic_error("host expert arena: second-chance copy across slot classes");
        }
        // The band's slots are not necessarily filled yet: on a reserve-only arena (the Windows
        // fallback when a large pinned request is refused) a slot's pages become writable only when
        // it is committed, and a demotion into a never-filled slot would write into PAGE_NOACCESS.
        commit(target);
        std::memcpy(base + slot_offset_[target], base + slot_offset_[slot],
                    static_cast<std::size_t>(stride));
        slot_bank_[target]     = bank;
        slot_expert_[target]   = expert;
        slot_last_use_[target] = slot_last_use_[slot];
        prefetched_[target]    = 0;
        state_[bank].slot_of[expert] = target;
        bump_bank_generation(bank);
        ++slot_generation_;
        ++stats_.second_chance_admissions;
        return true;
    }

    // The score of an expert in ITS OWN bank. The band is per bank, but the dynamic range it is
    // demoted from is shared, so an admission routinely holds an evictee of one bank and an occupant
    // of the same band belonging to a different traffic history; both sides of the comparison must
    // be read on the bank that owns the expert, not the bank that happened to fill.
    [[nodiscard]] float score_of(std::uint32_t bank, std::uint32_t expert) const noexcept {
        constexpr std::uint32_t kMaxBanks = 64;
        if (bank >= kMaxBanks || score_bank_[bank] == nullptr) { return 0.0F; }
        if (expert >= score_count_[bank]) { return 0.0F; }
        return score_bank_[bank][expert];
    }
public:
    // P4.6a: whether the seat plan partitioned the tier. plan_static_seats() gives each bank the id
    // complement of the pool's home run as permanent pages, so `claim()` addresses a seat as
    // `seat_base_ + (expert - held)`. That is only the right page while the pool really holds
    // `[0, held)`; a stream attached to this tier therefore has to keep its placement set equal to
    // that home run instead of a heat ranking. The plan is made in the constructor, before any
    // stream attaches, so the flag is read without the lock.
    [[nodiscard]] bool static_seats() const noexcept { return static_seats_; }
    // Geometry feasibility decided before any preheat/seat plan: a static host-leg partition
    // needs every non-pool expert to own a permanent host page. When the host tier cannot hold
    // the whole complement (native 262k), the scene stays on dynamic window placement.
    [[nodiscard]] bool static_host_leg_feasible() const noexcept {
        return static_host_leg_feasible_;
    }
    void set_static_host_leg_feasible(bool feasible) noexcept {
        static_host_leg_feasible_ = feasible;
    }
    // P4.6b: arm / disarm the static-seat partition. It is decode-only: a prefill chunk releases the
    // reserved pages back to the ordinary dynamic window cache (used_dynamic_ = 0, no reserved-page
    // protection), and the first decode step arms it again. Arming keeps a mapping only when it is
    // the plan's own expert in the expert's own seat; every mapping a prefill chunk put into the
    // dynamic range is dropped, because those pages are reserved again. Without this a chunk's
    // spill routes (not the profile complement) had no seat - host->ensure() declined them and the
    // CPU half read gate/up/down at offset 0.
    void set_seat_partition(bool active) {
        std::lock_guard<std::mutex> guard(mutex_);
        if (!static_seats_ || seat_partition_active_ == active) { return; }
        if (prefill_full_resident_) {
            // NINFER_PREFILL_HOST_FULL: the load-time fill left every expert of every bank mapped
            // (the complement in its plan seat, the core in the dynamic range). Keep both the
            // mappings and the bump pointer: the decode arm's old drop would throw the core
            // pages away and the next request's first prefill chunk would re-read the artifact.
            // Every route is already resident, so no claim() runs in either mode and the
            // disjoint seat/core split stays valid.
            seat_partition_active_ = active;
            return;
        }
        seat_partition_active_ = active;
        if (!active) {
            // NINFER_SEAT_PRESERVE (A/B): a prefill chunk must not reuse the pages reserved for
            // the decode seat plan. Give the dynamic window a larger pinned arena and start its
            // bump pointer after the reserved seats, so the complement mappings survive prefill
            // and the first decode pivot still sees an exact host complement.
            const bool preserve = std::getenv("NINFER_SEAT_PRESERVE") != nullptr &&
                                  std::getenv("NINFER_SEAT_PRESERVE")[0] != '0';
            for (std::uint32_t c = 0; c < class_count_; ++c) {
                used_dynamic_[c] = preserve ? seat_class_total_[c] : 0;
            }
            return;
        }
        for (std::uint32_t c = 0; c < class_count_; ++c) { used_dynamic_[c] = seat_class_total_[c]; }
        const auto dyn_lo = dynamic_base_;
        const auto dyn_hi = routed_capacity_;
        // A disarmed prefill window may have pointed an expert's table entry at its dynamic copy
        // while its permanent seat still holds the same bytes. Re-own every intact seat first;
        // the dynamic range is about to be cleared.
        if (seat_preserve_) {
            for (std::size_t b = 0; b < state_.size() && b < seat_index_.size(); ++b) {
                auto& table = state_[b].slot_of;
                for (std::uint32_t e = 0; e < table.size() && e < seat_index_[b].size(); ++e) {
                    if (seat_index_[b][e] == kAbsentSlot) { continue; }
                    const auto seat = seat_base_[b] + seat_index_[b][e];
                    if (seat < slot_bank_.size() && slot_bank_[seat] == b &&
                        slot_expert_[seat] == e) {
                        table[e] = seat;
                    }
                }
            }
        }
        for (std::size_t b = 0; b < state_.size(); ++b) {
            auto& table = state_[b].slot_of;
            for (std::uint32_t e = 0; e < table.size(); ++e) {
                const auto slot = table[e];
                if (slot < dyn_lo || slot >= dyn_hi) { continue; }
                const bool own_seat =
                    b < seat_index_.size() && e < seat_index_[b].size() &&
                    seat_index_[b][e] != kAbsentSlot && b < seat_base_.size() &&
                    slot == seat_base_[b] + seat_index_[b][e] && slot_bank_[slot] == b &&
                    slot_expert_[slot] == e;
                // task-94: a leased slot keeps its mapping/owner through the pivot. The lease
                // count makes the fresh/victim paths skip it until its owner releases it.
                if (!own_seat && in_flight_[slot] == 0) { table[e] = kNone; }
            }
        }
        for (std::uint32_t slot = dyn_lo; slot < dyn_hi; ++slot) {
            if (in_flight_[slot] != 0) { continue; }
            slot_bank_[slot]   = kNone;
            slot_expert_[slot] = kNone;
        }
        for (std::size_t b = 0; b < state_.size(); ++b) {
            const auto& table = state_[b].slot_of;
            for (std::uint32_t e = 0; e < table.size(); ++e) {
                const auto slot = table[e];
                if (slot >= dyn_lo && slot < dyn_hi) {
                    slot_bank_[slot]   = static_cast<std::uint32_t>(b);
                    slot_expert_[slot] = e;
                }
            }
        }
        ++slot_generation_;
        for (auto& generation : bank_generation_) { ++generation; }
    }
    // P4.2: replace the id-prefix default with an explicit per-bank seat plan (typically the profile
    // complement: the experts the Device pool does not keep). Must be called after construction and
    // before the first fill. The bank set sizes cannot change - the seats themselves are already
    // reserved by plan_static_seats() - only which expert owns which page.
    bool plan_static_seat_lists(const std::vector<std::vector<std::uint32_t>>& experts) {
        if (!static_seats_ || experts.size() != seat_base_.size()) { return false; }
        std::vector<std::vector<std::uint32_t>> plan(experts.size());
        std::vector<std::vector<std::uint32_t>> index(experts.size());
        for (std::size_t b = 0; b < experts.size(); ++b) {
            if (experts[b].size() != seat_count_[b]) { return false; }
            index[b].assign(static_cast<std::size_t>(banks_[b].entry.count), kAbsentSlot);
            plan[b] = experts[b];
            for (std::uint32_t i = 0; i < experts[b].size(); ++i) {
                const auto expert = experts[b][i];
                if (expert >= banks_[b].entry.count || index[b][expert] != kAbsentSlot) {
                    return false;
                }
                index[b][expert] = i;
            }
        }
        seat_plan_  = std::move(plan);
        seat_index_ = std::move(index);
        // NINFER_PREFILL_HOST_FULL=1 (default off): with the seat plan installed and the arena
        // sized to hold the whole expert set (NINFER_EXPERT_HOST_ARENA_MB), fill EVERY expert of
        // every bank at load time instead of only the pool complement. The prefill chunks route a
        // ~180-256-expert union per bank and their `wanted` set is released by the decode seat
        // partition at the first decode step, so without this the next request's first chunk
        // re-reads ~15.7 GB from the artifact per 2048 columns (measured: 45-52 ms/layer ensure
        // against 2.3 ms warm). The fill happens before the engine is ready, so its one-time read
        // is outside TTFT; the default `NINFER_HOST_PRELOAD` complement preheat still runs after
        // this and finds its targets already resident (hits, no bytes).
        const char* prefill_full = std::getenv("NINFER_PREFILL_HOST_FULL");
        if (prefill_full != nullptr && prefill_full[0] != '\0' && prefill_full[0] != '0') {
            std::uint64_t needed = 0;
            for (const auto& bank : banks_) { needed += bank.entry.count; }
            if (needed > static_cast<std::uint64_t>(slot_capacity_)) {
                std::fprintf(stderr,
                             "[prefill-full] host arena holds %u slots, all banks need %llu: raise "
                             "NINFER_EXPERT_HOST_ARENA_MB (nothing filled)\n",
                             slot_capacity_, static_cast<unsigned long long>(needed));
                std::fflush(stderr);
            } else {
                const auto began = std::chrono::steady_clock::now();
                std::vector<std::int32_t> all;
                std::uint64_t filled = 0;
                for (std::uint32_t b = 0; b < static_cast<std::uint32_t>(banks_.size()); ++b) {
                    const auto count = banks_[b].entry.count;
                    all.resize(count);
                    for (std::uint32_t e = 0; e < count; ++e) {
                        all[static_cast<std::size_t>(e)] = static_cast<std::int32_t>(e);
                    }
                    ensure(ExpertBankId{b}, std::span<const std::int32_t>(all), nullptr);
                    filled += count;
                }
                prefill_full_resident_ = true;
                const double seconds =
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
                std::fprintf(stderr,
                             "[prefill-full] %llu experts (all banks) filled at load in %.2f s "
                             "(%.2f GB/s)\n",
                             static_cast<unsigned long long>(filled), seconds,
                             seconds > 0.0 ? static_cast<double>(arena_bytes_) / 1e9 / seconds
                                           : 0.0);
                std::fflush(stderr);
            }
        }
        return true;
    }
    // P4.2: whether an explicit seat plan was installed (see plan_static_seat_lists). The default
    // id-prefix partition has no plan and answers false.
    [[nodiscard]] bool seat_plan_installed() const noexcept { return !seat_plan_.empty(); }
    [[nodiscard]] std::uint32_t static_profile_bank_count() const noexcept {
        return static_cast<std::uint32_t>(banks_.size());
    }
    // Whether the current host tier can be converted to a runtime static-seat plan without
    // losing the startup-static prefill reservoir. Recipe prefill-full needs every bank's whole
    // expert set in the pinned arena; when that fill was unavailable (or owns the mappings), the
    // state machine must stay on the dynamic bootstrap path instead of partially seating.
    [[nodiscard]] bool runtime_static_seats_supported() const noexcept {
        if (!static_host_leg_feasible_) { return false; }
        const char* full = std::getenv("NINFER_PREFILL_HOST_FULL");
        if (full == nullptr || full[0] == '\0' || full[0] == '0') { return true; }
        if (prefill_full_resident_) { return false; }
        std::uint64_t needed = 0;
        for (const auto& bank : banks_) { needed += bank.entry.count; }
        return needed <= static_cast<std::uint64_t>(slot_capacity_);
    }
    [[nodiscard]] std::uint32_t static_profile_expert_count(std::uint32_t bank) const noexcept {
        return bank < banks_.size() ? banks_[bank].entry.count : 0;
    }
    // Pool-held experts per bank = count - permanent host seats. A runtime hot-set switch keeps
    // the seat count fixed and changes only which experts own the permanent pages.
    [[nodiscard]] std::uint32_t static_profile_held_count(std::uint32_t bank) const noexcept {
        if (bank >= banks_.size() || bank >= seat_count_.size()) { return 0; }
        const auto count = banks_[bank].entry.count;
        return seat_count_[bank] <= count ? count - seat_count_[bank] : 0;
    }
    // Runtime task-11 re-seat: rows are [bank][expert] scores (e.g. online route counts or a
    // profile file). Only the permanent seat list changes; seat_count_/pool geometry stay fixed.
    bool plan_static_seat_lists_from_scores(const std::vector<float>& rows,
                                            std::uint32_t experts) {
        if (!static_seats_ || experts == 0 || banks_.empty()) { return false; }
        if (rows.size() / experts < banks_.size()) { return false; }
        std::vector<std::vector<std::uint32_t>> plan(banks_.size());
        std::vector<std::uint32_t> order(experts);
        for (std::size_t b = 0; b < banks_.size(); ++b) {
            const auto count = banks_[b].entry.count;
            if (count > experts) { return false; }
            const std::uint32_t held =
                b < seat_count_.size() && seat_count_[b] <= count ? count - seat_count_[b] : 0;
            std::iota(order.begin(), order.end(), 0U);
            const float* row = rows.data() + b * static_cast<std::size_t>(experts);
            std::stable_sort(order.begin(), order.end(), [row](std::uint32_t a, std::uint32_t c) {
                return row[a] > row[c];
            });
            std::vector<std::uint32_t> desired(order.begin() + static_cast<std::ptrdiff_t>(held),
                                                order.begin() + static_cast<std::ptrdiff_t>(count));
            std::sort(desired.begin(), desired.end());
            // Preserve the seat index of experts that remain in the complement: a hot-set change
            // usually moves a handful of experts, and reordering the sorted list would reload
            // every preserved expert's bytes into a different page. Only vacated seats load the
            // newly selected complement.
            plan[b].assign(seat_count_[b], kAbsentSlot);
            bool preserved = false;
            if (b < seat_plan_.size() && seat_plan_[b].size() == seat_count_[b]) {
                std::vector<std::uint8_t> wanted(experts, 0);
                for (const auto expert : desired) wanted[expert] = 1;
                std::uint32_t next_free = 0;
                for (std::uint32_t i = 0; i < seat_count_[b]; ++i) {
                    const auto old = seat_plan_[b][i];
                    if (old < wanted.size() && wanted[old] != 0) {
                        plan[b][i] = old;
                        wanted[old] = 0;
                    }
                }
                for (const auto expert : desired) {
                    if (wanted[expert] == 0) continue;
                    while (next_free < plan[b].size() && plan[b][next_free] != kAbsentSlot) ++next_free;
                    if (next_free >= plan[b].size()) { return false; }
                    plan[b][next_free] = expert;
                    wanted[expert] = 0;
                }
                preserved = true;
                static_cast<void>(preserved);
            }
            if (!preserved) { plan[b] = desired; }
        }
        return plan_static_seat_lists(plan);
    }
    // Runtime state-machine transition: turn the existing dynamic host tier into the static-seat
    // layout without allocating or growing the pinned arena. The routed class slots that dynamic
    // windows used become the banks' permanent complement pages (checked against dynamic_slots_);
    // all old dynamic mappings are dropped and the learned profile is installed. Caller holds the
    // engine idle contract, then preloads/fills the new complement and repivots.
    bool enable_static_seats_from_scores(const std::vector<float>& rows, std::uint32_t experts,
                                         const std::vector<std::uint32_t>& held_by_bank) {
        std::unique_lock<std::mutex> guard(mutex_);
        if (!static_host_leg_feasible_ || static_seats_ ||
            rows.size() / std::max(1U, experts) < banks_.size() ||
            held_by_bank.size() != banks_.size()) {
            return false;
        }
        // Re-seating drops every mapping; never do that while an arena lease (ring/upload DMA) is
        // live. The runtime state machine applies this at an idle boundary, when all are released.
        if (in_flight_count_ != 0) { return false; }
        std::array<std::uint32_t, kMaxClasses> class_seats{};
        for (std::size_t b = 0; b < banks_.size(); ++b) {
            const auto count = banks_[b].entry.count;
            if (count > experts) { return false; }
            const auto held = std::min(held_by_bank[b], count);
            const auto missing = count - held;
            if (class_seats[class_of_[b]] > dynamic_slots_[class_of_[b]] ||
                missing > dynamic_slots_[class_of_[b]] - class_seats[class_of_[b]]) {
                return false;
            }
            class_seats[class_of_[b]] += missing;
        }
        // Drop every dynamic mapping and slot owner; the seats are renumbered inside the same
        // dynamic class ranges, so no arena bytes or addresses move outside the grant.
        for (std::size_t b = 0; b < banks_.size(); ++b) {
            const auto count = banks_[b].entry.count;
            const auto held = std::min(held_by_bank[b], count);
            banks_[b].resident = held;
            state_[b].slot_of.assign(count, kNone);
            state_[b].gate_up_offsets.assign(count, 0);
            state_[b].down_offsets.assign(count, 0);
        }
        std::fill(slot_bank_.begin(), slot_bank_.end(), kNone);
        std::fill(slot_expert_.begin(), slot_expert_.end(), kNone);
        std::fill(slot_last_use_.begin(), slot_last_use_.end(), 0);
        std::fill(prefetched_.begin(), prefetched_.end(), std::uint8_t{0});
        std::fill(in_flight_.begin(), in_flight_.end(), 0);
        std::fill(device_held_.begin(), device_held_.end(), 0);
        std::fill(device_held_prev_.begin(), device_held_prev_.end(), 0);
        std::fill(used_dynamic_.begin(), used_dynamic_.end(), 0);
        std::fill(used_prefetch_.begin(), used_prefetch_.end(), 0);
        static_used_.assign(banks_.size(), 0);
        second_chance_used_.assign(banks_.size(), 0);
        for (auto& list : second_chance_free_) { list.clear(); }
        static_frozen_bank_.assign(banks_.size(), 0);
        seat_reserved_.assign(slot_capacity_, 0);
        seat_base_.assign(banks_.size(), 0);
        seat_count_.assign(banks_.size(), 0);
        seat_plan_.assign(banks_.size(), {});
        seat_index_.assign(banks_.size(), {});
        std::array<std::uint32_t, kMaxClasses> cursor{};
        for (std::uint32_t c = 0; c < class_count_; ++c) { cursor[c] = d_base_[c]; }
        for (std::size_t b = 0; b < banks_.size(); ++b) {
            const auto count = banks_[b].entry.count;
            const auto held = std::min(held_by_bank[b], count);
            const auto missing = count - held;
            const auto cls = class_of_[b];
            seat_base_[b] = cursor[cls];
            seat_count_[b] = missing;
            for (std::uint32_t i = 0; i < missing; ++i) {
                seat_reserved_[seat_base_[b] + i] = 1;
            }
            cursor[cls] += missing;
        }
        for (std::uint32_t c = 0; c < class_count_; ++c) {
            seat_class_total_[c] = class_seats[c];
            used_dynamic_[c] = class_seats[c];
        }
        static_seats_ = true;
        seat_partition_active_ = true;
        // A startup prefill-full fill owns a full all-expert mapping that no longer matches the
        // learned seat plan; we just dropped all slot owners, so leave that special mode. The
        // dynamic tail still serves pool-core experts.
        prefill_full_resident_ = false;
        // plan_static_seat_lists_from_scores may perform the configured prefill-full fill, which
        // calls ensure() and takes mutex_: release it first or the idle worker deadlocks.
        guard.unlock();
        const bool planned = plan_static_seat_lists_from_scores(rows, experts);
        guard.lock();
        if (!planned) {
            static_seats_ = false;
            seat_partition_active_ = false;
            seat_reserved_.clear();
            seat_base_.clear();
            seat_count_.clear();
            seat_plan_.clear();
            seat_index_.clear();
            std::fill(used_dynamic_.begin(), used_dynamic_.end(), 0);
            return false;
        }
        ++slot_generation_;
        ++layout_generation_;
        for (auto& generation : bank_generation_) { ++generation; }
        std::fprintf(stderr,
                     "[host] runtime static seats enabled from learned profile: %zu banks, "
                     "dynamic_slots=%u\n",
                     banks_.size(), dynamic_capacity_);
        std::fflush(stderr);
        return true;
    }
    // Runtime fallback: release the permanent seats and return to the pure dynamic window tier
    // (the same shape as a clean no-profile startup). No arena bytes move; slot owners reset.
    void disable_static_seats_runtime() {
        std::lock_guard<std::mutex> guard(mutex_);
        if (!static_seats_) return;
        if (in_flight_count_ != 0) return; // never drop mappings/bytes under a live lease
        for (std::size_t b = 0; b < banks_.size(); ++b) {
            state_[b].slot_of.assign(banks_[b].entry.count, kNone);
            state_[b].gate_up_offsets.assign(banks_[b].entry.count, 0);
            state_[b].down_offsets.assign(banks_[b].entry.count, 0);
        }
        std::fill(slot_bank_.begin(), slot_bank_.end(), kNone);
        std::fill(slot_expert_.begin(), slot_expert_.end(), kNone);
        std::fill(slot_last_use_.begin(), slot_last_use_.end(), 0);
        std::fill(prefetched_.begin(), prefetched_.end(), std::uint8_t{0});
        std::fill(in_flight_.begin(), in_flight_.end(), 0);
        std::fill(device_held_.begin(), device_held_.end(), 0);
        std::fill(device_held_prev_.begin(), device_held_prev_.end(), 0);
        std::fill(used_dynamic_.begin(), used_dynamic_.end(), 0);
        std::fill(used_prefetch_.begin(), used_prefetch_.end(), 0);
        static_used_.assign(banks_.size(), 0);
        second_chance_used_.assign(banks_.size(), 0);
        static_frozen_bank_.assign(banks_.size(), 0);
        seat_reserved_.clear();
        seat_base_.clear();
        seat_count_.clear();
        seat_plan_.clear();
        seat_index_.clear();
        seat_class_total_.fill(0);
        static_seats_ = false;
        seat_partition_active_ = false;
        prefill_full_resident_ = false;
        static_per_bank_ = 0;
        ++slot_generation_;
        ++layout_generation_;
        for (auto& generation : bank_generation_) { ++generation; }
        std::fprintf(stderr,
                     "[host] runtime static seats disabled -> dynamic placement fallback\n");
        std::fflush(stderr);
    }
    // WDDM pool shrink changed per-bank resident capacities while a profile was active. Rebuild
    // the seat count/base from the new held vector in the same arena (no bytes move); if the
    // new complement does not fit the host tier the caller needs false and falls back dynamic.
    bool replan_static_seats_from_scores(const std::vector<float>& rows, std::uint32_t experts,
                                         const std::vector<std::uint32_t>& held_by_bank) {
        if (!static_host_leg_feasible_) return false;
        if (!static_seats_) return enable_static_seats_from_scores(rows, experts, held_by_bank);
        disable_static_seats_runtime();
        return enable_static_seats_from_scores(rows, experts, held_by_bank);
    }
    // The experts the plan keeps in this bank's seats, in seat order (empty for the default prefix).
    [[nodiscard]] std::span<const std::uint32_t> static_seat_experts(std::uint32_t bank) const {
        if (bank >= seat_plan_.size()) { return {}; }
        return std::span<const std::uint32_t>(seat_plan_[bank].data(), seat_plan_[bank].size());
    }
    // Each stream registers its own score vector once, at attach. Borrowed, not owned.
    void attach_scores(std::uint32_t bank, const float* scores, std::uint32_t count) {
        constexpr std::uint32_t kMaxBanks = 64;
        if (bank >= kMaxBanks) { return; }
        std::lock_guard<std::mutex> guard(mutex_);
        score_bank_[bank]  = scores;
        score_count_[bank] = count;
    }
private:

    // Shared validation for the lease/probe forms: the caller holds mutex_ (and the fill window
    // where the bytes may be handed out). Requires the live slot key and owner tag to agree with
    // the expert's mapping, the arena to be published, and the image to fit both its slot and the
    // allocated arena range.
    [[nodiscard]] bool arena_slot_locked(std::uint32_t bank, std::uint32_t expert,
                                         std::uint32_t& slot, std::uint64_t& image) const noexcept {
        if (bank >= state_.size() || bank >= files_.size()) { return false; }
        const auto& s = state_[bank];
        if (expert >= s.slot_of.size() || expert >= files_[bank].experts.size()) { return false; }
        slot = s.slot_of[expert];
        if (slot == kNone || slot >= slot_offset_.size() || slot >= slot_stride_.size()) {
            return false;
        }
        if (slot >= slot_bank_.size() || slot >= slot_expert_.size()) { return false; }
        if (slot_bank_[slot] != bank || slot_expert_[slot] != expert) { return false; }
        if (arena_ == nullptr || arena_device_pending_ != nullptr) { return false; }
        if (!managed_even_in_place() && bank < direct_.size() && direct_[bank]) { return false; }
        image = files_[bank].experts[expert].image_bytes;
        if (image == 0 || image > slot_stride_[slot]) { return false; }
        const auto offset = slot_offset_[slot];
        if (offset > arena_bytes_ || image > arena_bytes_ - offset) { return false; }
        return true;
    }

    void add_lease_locked(std::uint32_t slot, std::uint64_t owner_token) const {
        if (in_flight_[slot] == 0) {
            ++in_flight_count_;
            if (in_flight_count_ > peak_slot_in_flight_) { peak_slot_in_flight_ = in_flight_count_; }
        }
        ++in_flight_[slot];
        lease_slots_[owner_token].push_back(slot);
    }

    std::uint32_t promote_second_chance(ExpertBankId bank, std::uint32_t expert, std::uint32_t from) {
        const auto b = bank.index;
        if (slot_bank_.empty() || second_chance_per_bank_ == 0) { return from; }
        // A promotion rewrites/clears `from` (and possibly a victim); never move a leased source.
        if (in_flight_[from] != 0) { return from; }
        const auto promoted_use = slot_last_use_[from];
        // The promotion's whole target range is this bank's class run inside D: a promotion into
        // another class would hand the expert a slot narrower than its image, and the swap below
        // would copy the wrong number of bytes in both directions.
        const auto cls          = static_cast<std::uint32_t>(class_of_[b]);
        const auto dbase        = d_base_[cls];
        const auto dslots       = dynamic_slots_[cls];
        const auto stride       = class_stride_[cls];
        auto* base              = arena();
        std::uint32_t target    = kNone;
        bool moved_into_from    = false;
        if (used_dynamic_[cls] < dslots) {
            // task-94: the bump pointer may name slots a live lease still owns. Skip them; if the
            // run has no unleased room left, take the exchange path below instead.
            while (used_dynamic_[cls] < dslots &&
                   in_flight_[dbase + used_dynamic_[cls]] != 0) {
                ++used_dynamic_[cls];
            }
        }
        if (used_dynamic_[cls] < dslots) {
            target = dbase + used_dynamic_[cls]++;
            // Same reason as demote_second_chance(): a slot this process never filled has no pages
            // behind it on a reserve-only arena.
            commit(target);
            std::memcpy(base + slot_offset_[target], base + slot_offset_[from],
                        static_cast<std::size_t>(stride));
        } else {
            // No room in the dynamic range: exchange with its coldest slot. The old bump-only
            // promotion could never run once the range was full - which is the normal state - so
            // the band was a parking lot that only ever filled.
            //
            // Two conditions make the exchange safe. The source slot must not be one the previous
            // layer's Device table still names (it is about to be overwritten with the displaced
            // expert), and the displaced expert moves into the band rather than being dropped - a
            // promotion must not make an expert that is part of this layer's route set disappear.
            if (in_flight_[from] != 0 || device_held_[from] != 0 || device_held_prev_[from] != 0) {
                return from;
            }
            std::uint32_t victim  = kNone;
            std::uint64_t coldest = ~std::uint64_t{0};
            for (std::uint32_t s = dbase; s < dbase + dslots; ++s) {
                if (slot_bank_[s] == kNone || in_flight_[s] != 0 || device_held_[s] != 0 ||
                    device_held_prev_[s] != 0) {
                    continue;
                }
                if (slot_last_use_[s] < coldest) {
                    coldest = slot_last_use_[s];
                    victim  = s;
                }
            }
            if (victim == kNone) { return from; }
            const auto victim_expert = slot_expert_[victim];
            if (victim_expert == kNone || score_of(b, expert) <= score_of(b, victim_expert)) {
                ++stats_.second_chance_declines;
                return from;
            }
            if (swap_scratch_.size() < stride) {
                swap_scratch_.resize(static_cast<std::size_t>(stride));
            }
            std::memcpy(swap_scratch_.data(), base + slot_offset_[victim],
                        static_cast<std::size_t>(stride));
            std::memcpy(base + slot_offset_[victim], base + slot_offset_[from],
                        static_cast<std::size_t>(stride));
            std::memcpy(base + slot_offset_[from], swap_scratch_.data(),
                        static_cast<std::size_t>(stride));
            state_[b].slot_of[victim_expert] = from;
            slot_bank_[from]                 = b;
            slot_expert_[from]               = victim_expert;
            slot_last_use_[from]             = slot_last_use_[victim];
            prefetched_[from]                = 0;
            target                           = victim;
            moved_into_from                  = true;
            ++stats_.second_chance_swaps;
        }
        if (target != from && !moved_into_from && slot_bank_[from] == b) {
            slot_bank_[from]     = kNone;
            slot_expert_[from]   = kNone;
            slot_last_use_[from] = 0;
            second_chance_free_[b].push_back(from);
        }
        slot_bank_[target]     = b;
        slot_expert_[target]   = expert;
        slot_last_use_[target] = promoted_use;
        prefetched_[target]    = 0;
        state_[b].slot_of[expert] = target;
        bump_bank_generation(b);
        ++slot_generation_;
        ++stats_.second_chance_promotions;
        return target;
    }

    void load(std::uint32_t bank, std::uint32_t expert, std::uint32_t slot) {
        auto* base = arena();
        commit(slot);
        const auto stride = slot_stride_[slot];
        auto* destination = base + slot_offset_[slot];
        const auto& entry = files_[bank].experts[expert];
        // port (sm_89): how many bytes the artifact->tier leg actually moves. `read_seconds` beside it
        // is the same leg's time, so the two together give the rate the prefill phase is bound by -
        // measured there as 0.1% GPU against a 24-36 s wall, which only a byte count can settle.
        ninfer::core::expert_stage_stats().read_bytes += entry.image_bytes;
        if (std::getenv("NINFER_HOST_DEBUG") && expert < 2) {
            std::fprintf(stderr, "[host-chunk] bank=%u expert=%u n=%zu", bank, expert,
                         entry.chunks.size());
            for (std::size_t i = 0; i < entry.chunks.size() && i < 6; ++i) {
                std::fprintf(stderr, " [%zu:file=%u off=%llu bytes=%llu image=%llu]", i,
                             entry.chunks[i].file_index,
                             static_cast<unsigned long long>(entry.chunks[i].file_offset),
                             static_cast<unsigned long long>(entry.chunks[i].bytes),
                             static_cast<unsigned long long>(entry.chunks[i].image_offset));
            }
            std::fprintf(stderr, "\n");
        }
        // The Device path uploads through spans() and only falls back to read_entry; use the same
        // proven route so both tiers build identical slot images.
        std::vector<ExpertBlobSpan> slices;
        if (reader_->spans(entry, slices) && !slices.empty()) {
            for (const auto& slice : slices) {
                if (slice.image_offset > stride || slice.bytes > stride - slice.image_offset) {
                    throw std::runtime_error("host expert slice lies outside its slot");
                }
                std::memcpy(destination + slice.image_offset, slice.source,
                            static_cast<std::size_t>(slice.bytes));
            }
        } else {
            // port (sm_89): the arena is the first-level cache and the OS page cache is the second.
            // Reading around the cache made every miss a physical read (8.6 ms per 1.8 MiB slot),
            // which was the whole cost of a split decode step; through the cache the same miss is a
            // memcpy out of RAM (0.2 ms). Measured 14 ms per token of ensure against 560-830 ms.
            reader_->read_entry_cached(entry, {destination, static_cast<std::size_t>(stride)});
        }
        // Q69: this fill is what the read-ahead was for. Either path above reads through the page
        // cache (spans() is an mmap memcpy, read_entry_cached is a buffered read), so an expert the
        // warming pass already touched costs no physical read here. Counted once: the bit is cleared
        // so a second fill of the same expert is not credited twice.
        if (bank < warmed_.size() && expert < warmed_[bank].size() && warmed_[bank][expert] != 0) {
            warmed_[bank][expert] = 0;
            // Two counters, one event: the cumulative one is what the panel prints, the pending one
            // is what the consumer drains into the usefulness gate. Keeping them apart is what lets
            // the panel show the total after the drain has zeroed the delta.
            ++stats_.memcpy_hits;
            ++warm_hits_;
        }
        // One arena base for every bank; the per-plane tables carry the slot origin.
        state_[bank].gate_up_parent.data = base;
        state_[bank].down_parent.data    = base;
        if (std::getenv("NINFER_HOST_VERIFY")) {
            static std::uint32_t verified = 0;
            if (verified++ < 4) {
                // One-shot check of the slot image: the same slices read back must match what was
                // copied. A mismatch means the description and the reader disagree about offsets,
                // which is invisible until a miss actually runs on the CPU.
                std::vector<ExpertBlobSpan> again;
                std::size_t compared = 0, different = 0;
                if (reader_->spans(entry, again)) {
                    for (const auto& slice : again) {
                        const auto* written = destination + slice.image_offset;
                        const auto* expected_source = static_cast<const std::byte*>(slice.source);
                        for (std::uint64_t i = 0; i < slice.bytes; ++i) {
                            ++compared;
                            if (written[i] != expected_source[i]) { ++different; }
                        }
                    }
                }
                std::fprintf(
                    stderr, "[host-verify] bank=%u expert=%u chunks=%zu slices=%zu diff=%zu\n", bank,
                    expert, entry.chunks.size(), again.size(),
                    static_cast<std::size_t>(different));
            }
        }
    }

    // Declared first so it is destroyed last: the block outlives every slot table and view in this
    // object, and the caller gets the pinned bytes back (V10-73).
    HostArenaOwner arena_owner_;
    std::vector<HostExpertBankDesc> banks_;
    std::vector<ExpertFileBank> files_;
    const ExpertBlobReader* reader_ = nullptr;
    std::vector<State> state_;
    std::uint64_t slot_bytes_    = 0;
    std::uint64_t arena_bytes_   = 0;
    // V13-AB: bytes at the start of the block that are committed and locked. zero when the tier has
    // no registered prefix; equal to arena_bytes_ only for a whole-block cudaHostAlloc.
    std::uint64_t pinned_bytes_  = 0;
    bool arena_precommitted_     = false;
    std::byte* arena_            = nullptr;
    // Device-visible alias of `arena_`, same bytes (cudaHostGetDevicePointer). Null on the pageable
    // fallback; see arena_device_base().
    std::byte* arena_device_     = nullptr;
    // A block handed in by the caller carries its alias here until the tier's first use. The split
    // path decides "Device can address this tier" from `arena_device_base()` BEFORE a layer fills, so
    // an alias that is already visible at construction makes that layer's routes Device-direct
    // instead of CPU-leg ones - a different accumulation order, and a different PPL (measured
    // 6.017490 vs 6.024313 on ppl114 at the same 17203 slots). Publishing it in `arena()` keeps the
    // timing the lazy allocation always had.
    std::byte* arena_device_pending_ = nullptr;
    bool pinned_                 = false;
    std::uint32_t slot_capacity_ = 0;
    // Four ranges. S [0, banks*s) is per bank and frozen; D [dynamic_base_, routed_capacity_) is the
    // working set, split per slot-width class; C [second_chance_base_, prefetch_base_) and P
    // [prefetch_base_, slot_capacity_) are per bank. S/C/P are the lifetimes a freeze can name; D is
    // the only range a layer's demand may churn, so it is the only one that is shared across banks.
    std::uint32_t routed_capacity_        = 0;
    std::uint32_t static_per_bank_        = 0;
    // S is per bank and frozen. D is the range above it, and a layer's working set is not the grant
    // divided by forty: the shared form is what keeps a tier able to hold a 41-route prefill layer.
    std::uint32_t dynamic_base_           = 0;
    std::uint32_t dynamic_capacity_       = 0;
    std::uint32_t second_chance_base_     = 0;
    std::uint32_t prefetch_base_          = 0;
    std::uint32_t prefetch_per_bank_      = 0;
    std::uint32_t second_chance_per_bank_ = 0;
    std::uint32_t prefetch_slots_         = 0;
    std::uint32_t second_chance_slots_    = 0;
    // port (sm_89), ledger 98: the slot-width classes and the arena geometry they imply.
    //   class_of_[bank]      which of class_stride_ this bank's slots are laid out at
    //   class_stride_[c]     the slot width of class c (slot_bytes_for(bank.entry.entry_bytes))
    //   stride_sum_          what one slot per bank costs - the divisor every byte budget uses
    //   d_base_/dynamic_slots_  the class's contiguous run inside D
    //   used_dynamic_        that run's bump pointer (was one global pointer in a uniform arena)
    //   slot_offset_/slot_stride_  per slot: byte offset in the arena, bytes it owns
    std::uint32_t class_count_ = 0;
    std::vector<std::uint8_t> class_of_;
    std::array<std::uint64_t, kMaxClasses> class_stride_{};
    std::uint64_t stride_sum_ = 0;
    // The routed grant, in bytes. The block trim and configure_static_slots both scale it, so it is
    // kept rather than recovered from routed_capacity_ * a stride that no longer exists.
    std::uint64_t routed_bytes_ = 0;
    std::array<std::uint32_t, kMaxClasses> d_base_{};
    std::array<std::uint32_t, kMaxClasses> dynamic_slots_{};
    std::array<std::uint32_t, kMaxClasses> used_dynamic_{};
    std::vector<std::uint64_t> slot_offset_;
    std::vector<std::uint64_t> slot_stride_;
    std::uint64_t layout_generation_ = 0;
    std::vector<std::uint32_t> static_used_;
    std::vector<std::uint32_t> used_prefetch_;
    // Per bank: the static set has been frozen. A frozen stripe never evicts (see claim()).
    std::vector<std::uint8_t> static_frozen_bank_;
    // P4.1: opt-in static host seats (NINFER_HOST_STATIC_SEATS=1). When static_seats_ is set,
    // seat_base_[bank] is the first page of the bank's permanent seats inside its class run and
    // seat_reserved_ marks every one of them; claim() returns seat_base_[bank] + (expert - held)
    // for the complement, and the victim scan never picks a reserved page. Off by default, in
    // which case all four members are empty or false and the tier behaves exactly as before.
    bool static_seats_ = false;
    // P4.6b: the partition is armed only for decode (see set_seat_partition).
    bool seat_partition_active_ = true;
    // NINFER_PREFILL_HOST_FULL: the load-time fill placed every expert of every bank in the
    // arena. When set, set_seat_partition() only flips the predicate: the mappings and the
    // bump pointer stay where the fill left them, so the decode arm cannot drop the prefill's
    // core-expert pages (which would make the next request read the artifact again).
    bool prefill_full_resident_ = false;
    bool static_host_leg_feasible_ = true;
    bool seat_preserve_ = false;
    std::array<std::uint32_t, kMaxClasses> seat_class_total_{};
    std::vector<std::uint32_t> seat_base_;
    std::vector<std::uint32_t> seat_count_;
    std::vector<std::uint8_t> seat_reserved_;
    // P4.2: optional explicit seat plan (seat -> expert) and its inverse (expert -> seat index). Empty
    // for the default id-prefix partition.
    std::vector<std::vector<std::uint32_t>> seat_plan_;
    std::vector<std::vector<std::uint32_t>> seat_index_;
    // Per-bank second-chance accounting: how many of the bank's band slots were ever filled, and the
    // slots a promotion handed back (reused before the bump pointer).
    std::vector<std::uint32_t> second_chance_used_;
    std::vector<std::vector<std::uint32_t>> second_chance_free_;
    std::uint64_t slot_generation_ = 0;
    std::vector<std::uint64_t> bank_generation_;
    // One slot of scratch, allocated on the first exchange promotion. A swap needs a third image;
    // keeping it here costs 1.9 MiB and only when the band is on.
    std::vector<std::byte> swap_scratch_;
    // Q53: each bank's decayed route scores, registered by its stream. Borrowed pointers; see
    // score_of(). kMaxBanks is the same bound the bank ids already carry.
    std::array<const float*, 64> score_bank_{};
    std::array<std::uint32_t, 64> score_count_{};
    std::vector<bool> direct_; // bank addressed in place, no arena copy
    // When set, an in-place bank still gets a managed pinned copy. Off by default so a run that
    // never asks for the warm tier behaves exactly as before.
    //
    // NINFER_HOST_TIER implies this: asking for the warm tier means asking for a tier we control
    // rather than a page cache we do not. Without the pairing the consumer call was inert - every
    // bank on this artifact resolves in place, so ensure() returned before touching the arena and the
    // counter read hits=0 misses=0 - which is exactly how "the tier is never filled" survived a
    // switch that looked connected.
    static bool managed_even_in_place() {
        // port (sm_89): back on by default, with the 2026-10-31 hang accounted for.
        //
        // That failure was reached with a 1.25 GiB tier (1004 slots over 144 banks, ~7 per bank)
        // while the Device uploader read the arena through arena_image(). Two things have changed
        // since: claim() now refuses to evict a slot that is in flight or held by a queued GEMM
        // (in_flight_ / device_held_ / device_held_prev_, see claim() and begin_layer()), and the
        // budget is sized from the model's complement rather than two layers. A bank addressed in
        // place still means the CPU half reads file pages the OS may evict at any time - the exact
        // "cold tier wearing a warm tier's address" this switch exists to end - so the default is
        // the controlled tier. NINFER_ARENA_MANAGED=0 restores the old behaviour for an A/B arm.
        static const bool value = [] {
            const char* off = std::getenv("NINFER_ARENA_MANAGED");
            return !(off != nullptr && off[0] == '0');
        }();
        return value;
    }
    std::vector<std::uint32_t> slot_bank_, slot_expert_;
    // mutable: arena_image() is const (it is the uploader's view) but V13-BF stamps use there.
    mutable std::vector<std::uint64_t> slot_last_use_;
    // Per-slot lease count: how many live arena leases name this slot. mutable because the lease
    // forms are the uploader's/ring's const view. slot_last_use_ stamps and lease counts are
    // protected by mutex_.
    mutable std::vector<std::uint32_t> in_flight_;
    // Owner token -> the slots it leased (release_leases drops only this owner's counts).
    mutable std::unordered_map<std::uint64_t, std::vector<std::uint32_t>> lease_slots_;
    // Slots the Device is addressing this layer (Q20 second leg). Kept apart from in_flight_: that
    // one covers a copy the uploader is reading, this one covers a GEMM that has been queued but may
    // not have run. Both make a slot un-evictable; they end at different times.
    mutable std::vector<std::uint8_t> device_held_;
    mutable std::vector<std::uint8_t> device_held_prev_;
    // One event per layer for the host-slot fence; see begin_layer().
    std::array<cudaEvent_t, 4> fence_events_{};
    std::uint32_t fence_cursor_ = 0;
    bool fence_ready_ = false;
    // Slots the read-ahead filled and a routed layer has not consumed yet (D4's numerator).
    std::vector<std::uint8_t> prefetched_;
    // Slots of the fill in progress; claim() may not evict them (see fill_locked).
    std::vector<std::uint8_t> fill_protect_;
    std::uint64_t prefetch_hits_ = 0;
    // Q69: experts whose bytes the read-ahead pulled through the page cache, per bank, and the one
    // scratch slot that pass reads into. Guarded by the same mutex as the slot tables.
    std::vector<std::vector<std::uint8_t>> warmed_;
    std::vector<std::byte> warm_scratch_;
    std::uint64_t warm_hits_ = 0;
    // Serialises ensure() with the uploader's arena_image()/uploads_settled(): the first mutates slot
    // tables, the others read them, and D1 runs the fill on its own thread.
    mutable std::mutex mutex_;
    // V13-BF: the exclusive window of a whole fill (claim -> read -> publish), so the read side's
    // backfill never lands between a parallel fill's unlocked claim and its locked publish. Order is
    // always window -> mutex_; no fill entry point holds mutex_ before taking this.
    // mutable: arena_image_copy() is the uploader's const view but must take this writer window.
    mutable std::mutex backfill_window_mutex_;
    // V13-BF: flat expert index base per bank plus the per-expert saturating read counter the re-read
    // gate uses. Both sized once with the slot tables; the counter is atomic because the preparer's
    // read lanes call the gate concurrently. No lock is taken to read them.
    std::vector<std::uint32_t> expert_base_;
    std::unique_ptr<std::atomic<std::uint8_t>[]> expert_reads_;
    std::uint32_t expert_reads_count_ = 0;
    // mutable: stamped by arena_image() when the backfill is on (V13-BF).
    mutable std::uint64_t epoch_ = 0;
    Stats stats_{};
    // V13-01: the fill side's occupancy window (see slot_budget()). Written only under mutex_.
    // Both are mutable because arena_image() is the uploader's const view but is where the in-flight
    // set grows (the same reason in_flight_ is mutable).
    mutable std::uint64_t peak_slot_in_flight_ = 0;
    mutable std::uint64_t in_flight_count_     = 0;
    std::uint64_t peak_slot_occupied_  = 0;
    std::uint64_t slot_budget_turns_   = 0;
    // Ledger 112: the parallel fill (see fill_parallel) and the SSD -> RAM producer. `fill_jobs_` and
    // `fill_spans_` are per-call scratch, used only between the claim and bind phases, so they never
    // overlap between two fills; the queue below is the one thing the layer thread and the producer
    // share.
    std::uint32_t fill_threads_ = 4;
    // Ledger 113: how many reads one lane keeps in flight (NINFER_HOST_FILL_DEPTH, default 32).
    std::uint32_t fill_depth_ = 32;
    // Ledger 113: what the deep leg actually moved and how long it took, summed over every fill
    // (NINFER_HOST_FILL_TRACE prints both). Counters, not decisions: nothing reads them.
    std::uint64_t fill_io_bytes_   = 0;
    double        fill_io_seconds_ = 0.0;
    std::vector<FillJob> fill_jobs_;
    std::vector<ExpertBlobSpan> fill_spans_;
    std::vector<std::uint8_t> step_protect_;
    std::mutex fill_mutex_;
    std::condition_variable fill_cv_;
    std::condition_variable fill_done_cv_;
    std::deque<FillTask> fill_queue_;
    std::deque<std::shared_future<void>> fill_order_;
    // Ledger 117: the jobs of later steps. Kept apart from fill_order_ (this step's) because the two
    // waits answer different questions: "the bytes this step consumes" versus "the read leg's queue".
    std::deque<std::shared_future<void>> fill_ahead_order_;
    std::atomic<std::uint32_t> fill_outstanding_{0};
    std::atomic<std::uint32_t> fill_step_outstanding_{0};
    std::atomic<std::uint64_t> fill_ahead_outstanding_{0};
    std::exception_ptr fill_failure_{};
    bool fill_stop_ = false;
    std::thread fill_worker_;
};

} // namespace ninfer::models::text_arch::execution
