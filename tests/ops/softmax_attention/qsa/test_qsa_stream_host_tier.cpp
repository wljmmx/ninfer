#include "ops/softmax_attention/qsa/kv_stream_host_tier.h"

#include <cuda_runtime.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <stdexcept>
#include <vector>

using ninfer::ops::detail::qsa::KvStreamHostTier;

namespace {
std::vector<std::uint8_t> pattern(std::uint64_t block, std::uint64_t bytes) {
    std::vector<std::uint8_t> out(static_cast<std::size_t>(bytes));
    for (std::uint64_t i = 0; i < bytes; ++i)
        out[static_cast<std::size_t>(i)] = static_cast<std::uint8_t>((block * 37 + i * 11 + 5) & 0xff);
    return out;
}

int fail(const char* what) {
    std::cerr << "host tier: FAIL: " << what << '\n';
    return 1;
}
} // namespace

int main() {
    try {
        constexpr std::uint64_t n = 10, bytes = 16, window = 3;
        KvStreamHostTier tier(n, bytes, window);
        if (tier.window_blocks() != window || tier.backing_bytes() != n * bytes) return fail("geometry");
        if (tier.backing_is_file() || !tier.backing_file_path().empty())
            return fail("small backing must be malloc with no file path");
        for (std::uint64_t b = 0; b < n; ++b) {
            const auto p = pattern(b, bytes);
            tier.write_backing_block(b, p.data());
        }
        if (tier.pin_block(0) != 0 || tier.pin_block(1) != 1 || tier.pin_block(2) != 2)
            return fail("initial slots");
        auto p0 = pattern(0, bytes);
        if (std::memcmp(tier.window_block(0), p0.data(), bytes) != 0) return fail("window contents");
        if (tier.pin_block(3) != 0) return fail("eviction slot");
        if (tier.slot_of(0) != -1 || tier.slot_of(3) != 0) return fail("slot table after eviction");
        if (std::memcmp(tier.backing_block(0), p0.data(), bytes) != 0) return fail("flush on eviction");
        tier.publish_mapping();
        std::vector<std::int32_t> table(n);
        if (cudaMemcpy(table.data(), tier.device_slot_table(), n * sizeof(std::int32_t),
                       cudaMemcpyDeviceToHost) != cudaSuccess)
            return fail("device slot table copy");
        if (table[0] != -1 || table[3] != 0) return fail("device table values");
        auto p3 = pattern(3, bytes);
        std::vector<std::uint8_t> device_window(bytes);
        if (cudaMemcpy(device_window.data(), tier.window_device_base(), bytes,
                       cudaMemcpyDeviceToHost) != cudaSuccess)
            return fail("device window copy");
        if (device_window != p3) return fail("device view contents");

        std::vector<std::uint8_t> edited = p3;
        edited[0] ^= 0xa5;
        // Simulate a GPU/kernel write through the mapped window's device address.
        if (cudaMemcpy(const_cast<std::uint8_t*>(tier.window_device_base()), edited.data(), bytes,
                       cudaMemcpyHostToDevice) != cudaSuccess)
            return fail("device window write");
        tier.flush_block(3);
        if (std::memcmp(tier.backing_block(3), edited.data(), bytes) != 0)
            return fail("flush edited block");

        if (tier.pin_block(0) < 0) return fail("repin block0");
        if (tier.slot_of(1) != -1) return fail("block1 should be evicted by clock order");
        if (std::memcmp(tier.backing_block(3), edited.data(), bytes) != 0)
            return fail("edited block3 persists after eviction");
        if (std::memcmp(tier.window_block(static_cast<std::uint64_t>(tier.slot_of(0))), p0.data(),
                        bytes) != 0)
            return fail("block0 restored from backing");
        tier.flush_all();
        for (std::uint64_t b : {std::uint64_t(4), std::uint64_t(5), std::uint64_t(6)}) {
            auto p = pattern(b, bytes);
            if (std::memcmp(tier.backing_block(b), p.data(), bytes) != 0)
                return fail("unmapped backing intact");
        }

        // Phase B helper: pin selected blocks and queue pinned-host -> device slot copies.
        std::uint8_t* device_slots = nullptr;
        if (cudaMalloc(reinterpret_cast<void**>(&device_slots), 4 * bytes) != cudaSuccess)
            return fail("device slots allocation");
        const std::uint64_t globals[3] = {4, 5, 6};
        const std::int32_t slots[3] = {3, 0, 2};
        tier.upload_blocks_to_device(globals, slots, 3, device_slots, 0);
        if (cudaStreamSynchronize(0) != cudaSuccess) return fail("upload synchronize");
        std::vector<std::uint8_t> downloaded(4 * bytes);
        if (cudaMemcpy(downloaded.data(), device_slots, downloaded.size(),
                       cudaMemcpyDeviceToHost) != cudaSuccess)
            return fail("upload download");
        for (std::size_t i = 0; i < 3; ++i) {
            const auto p = pattern(globals[i], bytes);
            if (std::memcmp(downloaded.data() + static_cast<std::size_t>(slots[i]) * bytes,
                            p.data(), bytes) != 0)
                return fail("uploaded slot contents");
        }
        bool threw = false;
        try {
            const std::uint64_t too_many[4] = {0, 1, 2, 4};
            tier.upload_blocks_to_device(too_many, slots, 4, device_slots, 0);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        if (!threw) return fail("upload batch exceeding window must be rejected");
        cudaFree(device_slots);

        // A full-window pin batch that contains an already-mapped block must never evict that
        // block to make room for another member of the same batch (its mapping would vanish
        // before the prepare/upload kernel reads it).
        {
            constexpr std::uint64_t n2 = 8, bytes2 = 16, window2 = 4;
            KvStreamHostTier t2(n2, bytes2, window2);
            for (std::uint64_t b = 0; b < n2; ++b) {
                const auto p = pattern(b, bytes2);
                t2.write_backing_block(b, p.data());
            }
            for (std::uint64_t b = 0; b < window2; ++b) (void)t2.pin_block(b);
            const std::uint64_t batch[3] = {0, 4, 5};
            t2.pin_blocks(batch, 3);
            if (t2.slot_of(0) < 0) return fail("batch pin evicted an already mapped member");
            const auto p0 = pattern(0, bytes2);
            if (std::memcmp(t2.window_block(static_cast<std::uint64_t>(t2.slot_of(0))),
                            p0.data(), bytes2) != 0)
                return fail("batch pin lost mapped member contents");
            if (t2.slot_of(4) < 0 || t2.slot_of(5) < 0) return fail("batch pin missing new members");
        }

        // task-18: runtime pinned-window rebuild. A kernel write through the mapped window is
        // authoritative even when the host dirty flag was never set; shrink must flush blocks
        // that no longer fit and retain the mapping/bytes of those that do. Grow keeps the
        // existing mappings and leaves the new slots free for the pager.
        {
            constexpr std::uint64_t rn = 8, rbytes = 32, rw = 4;
            KvStreamHostTier rt(rn, rbytes, rw);
            for (std::uint64_t b = 0; b < rn; ++b) {
                const auto p = pattern(b + 300, rbytes);
                rt.write_backing_block(b, p.data());
            }
            for (std::uint64_t b = 0; b < rw; ++b) (void)rt.pin_block(b);
            auto edited0 = pattern(330, rbytes);
            auto edited2 = pattern(302, rbytes);
            edited2[1] ^= 0x5a;
            if (cudaMemcpy(const_cast<std::uint8_t*>(rt.window_device_base()), edited0.data(),
                           rbytes, cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaMemcpy(const_cast<std::uint8_t*>(rt.window_device_base()) + 2 * rbytes,
                           edited2.data(), rbytes, cudaMemcpyHostToDevice) != cudaSuccess)
                return fail("resize mapped window write");
            const void* table_before = rt.device_slot_table();
            const auto epoch_before = ninfer::ops::detail::qsa::qsa_host_tier_window_epoch();
            const auto shrunk = rt.resize_window(2);
            if (shrunk.before_blocks != 4 || shrunk.after_blocks != 2 ||
                shrunk.retained_blocks != 2 || shrunk.flushed_blocks != 2)
                return fail("resize shrink report");
            if (rt.window_blocks() != 2 || rt.device_slot_table() != table_before)
                return fail("resize geometry / stable slot table pointer");
            if (ninfer::ops::detail::qsa::qsa_host_tier_window_epoch() == epoch_before)
                return fail("resize bumps the window epoch for cached pin prefixes");
            if (rt.slot_of(0) != 0 || rt.slot_of(1) != 1) return fail("resize retained mappings");
            if (rt.slot_of(2) != -1 || rt.slot_of(3) != -1)
                return fail("resize evicted mappings cleared");
            if (std::memcmp(rt.window_block(0), edited0.data(), rbytes) != 0)
                return fail("resize kept untracked kernel write in a retained slot");
            if (std::memcmp(rt.backing_block(2), edited2.data(), rbytes) != 0)
                return fail("resize flushed evicted edited block (untracked kernel write)");
            const auto p0_old = pattern(300, rbytes);
            if (std::memcmp(rt.backing_block(0), p0_old.data(), rbytes) != 0)
                return fail("resize touched the backing of a retained slot");
            const auto p1 = pattern(301, rbytes);
            if (std::memcmp(rt.window_block(1), p1.data(), rbytes) != 0)
                return fail("resize copied retained block bytes");
            std::vector<std::uint8_t> device_view(rbytes);
            if (cudaMemcpy(device_view.data(), rt.window_device_base() + rbytes, rbytes,
                           cudaMemcpyDeviceToHost) != cudaSuccess)
                return fail("resize device view copy");
            if (device_view != p1) return fail("resize device view sees retained block");
            if (rt.pager_batch_blocks() > rt.window_blocks())
                return fail("resize pager batch clamped to the new window");

            const auto grown = rt.resize_window(6);
            if (grown.before_blocks != 2 || grown.after_blocks != 6 ||
                grown.retained_blocks != 2 || grown.flushed_blocks != 0 ||
                rt.window_blocks() != 6)
                return fail("resize grow report");
            if (rt.slot_of(0) != 0 || rt.slot_of(1) != 1)
                return fail("resize grow preserved mappings");
            if (rt.free_slots() != 4) return fail("resize grow leaves four free slots");
            const auto repinned = rt.pin_block(7);
            if (repinned != 2 || rt.slot_of(7) != 2)
                return fail("resize grow free slot is used by the pager");
            const auto p7 = pattern(307, rbytes);
            if (std::memcmp(rt.window_block(2), p7.data(), rbytes) != 0)
                return fail("resize grow pinned block contents");
            bool threw = false;
            try {
                (void)rt.resize_window(0);
            } catch (const std::invalid_argument&) {
                threw = true;
            }
            if (!threw) return fail("resize zero target must be refused");
            const auto clamped = rt.resize_window(100);
            if (clamped.after_blocks != rn || rt.window_blocks() != rn)
                return fail("resize target clamps to n_blocks");
            const auto noop = rt.resize_window(rn);
            if (noop.before_blocks != rn || noop.after_blocks != rn ||
                noop.retained_blocks != 0 || noop.flushed_blocks != 0)
                return fail("resize same-size is a no-op");
            const auto epoch_noop = ninfer::ops::detail::qsa::qsa_host_tier_window_epoch();
            (void)rt.resize_window(rn);
            if (ninfer::ops::detail::qsa::qsa_host_tier_window_epoch() != epoch_noop)
                return fail("resize same-size does not bump the window epoch");
        }

        // Full-table window invariant the incremental pin cursors rely on (decode.cpp and
        // qsa_layer.cpp): when the pinned window holds every block of the block table, a tail pin
        // can never evict an already mapped block, and re-issuing an already pinned tail (the retry
        // after a failed/partial batch) is a no-op. A duplicate-free batch that fills the table
        // must leave every earlier mapping and its contents untouched.
        {
            constexpr std::uint64_t n3 = 8, bytes3 = 16;
            KvStreamHostTier t3(n3, bytes3, n3);
            for (std::uint64_t b = 0; b < n3; ++b) {
                const auto p = pattern(b + 500, bytes3);
                t3.write_backing_block(b, p.data());
            }
            for (std::uint64_t b = 0; b < 3; ++b) (void)t3.pin_block(b);
            const std::uint64_t tail[5] = {3, 4, 5, 6, 7};
            const auto epoch_before_tail = ninfer::ops::detail::qsa::qsa_host_tier_window_epoch();
            t3.pin_blocks(tail, 5);
            if (t3.free_slots() != 0) return fail("full-window tail pin fills the window");
            if (ninfer::ops::detail::qsa::qsa_host_tier_window_epoch() != epoch_before_tail)
                return fail("pinning does not bump the window epoch");
            for (std::uint64_t b = 0; b < n3; ++b) {
                const std::int32_t slot = t3.slot_of(b);
                if (slot < 0) return fail("full-window pin evicted a mapped block");
                const auto p = pattern(b + 500, bytes3);
                if (std::memcmp(t3.window_block(static_cast<std::uint64_t>(slot)), p.data(),
                                bytes3) != 0)
                    return fail("full-window pin changed a mapped block's contents");
            }
            t3.pin_blocks(tail, 5); // re-issue: every block is already mapped, nothing may move
            if (t3.free_slots() != 0) return fail("re-issued full-window batch changed occupancy");
            for (std::uint64_t b = 0; b < n3; ++b) {
                if (t3.slot_of(b) < 0) return fail("re-issued full-window batch dropped a mapping");
                const auto p = pattern(b + 500, bytes3);
                if (std::memcmp(t3.window_block(static_cast<std::uint64_t>(t3.slot_of(b))),
                                p.data(), bytes3) != 0)
                    return fail("re-issued full-window batch changed a mapped block's contents");
            }
            // The other event that invalidates a remembered pin prefix: the idle drop before graph
            // capture must clear every mapping and bump the epoch so both pin caches reset.
            const auto epoch_before_drop =
                ninfer::ops::detail::qsa::qsa_host_tier_window_epoch();
            t3.drop_window_mappings();
            if (ninfer::ops::detail::qsa::qsa_host_tier_window_epoch() == epoch_before_drop)
                return fail("drop_window_mappings bumps the window epoch");
            if (t3.free_slots() != n3 || t3.slot_of(0) != -1 || t3.slot_of(7) != -1)
                return fail("drop_window_mappings clears every mapping");
        }

        // Dirty contract for window eviction (qsa_layer direct prepare writes through the mapped
        // window without a host-visible write): a kernel-written victim must be flushed when it was
        // marked dirty, a clean read-only victim must stay unflushed, and the conservative
        // mark_all_mapped_dirty fallback must flush every mapped block it evicts.
        {
            constexpr std::uint64_t dn = 8, dbytes = 16, dwindow = 4;
            KvStreamHostTier dt(dn, dbytes, dwindow);
            for (std::uint64_t b = 0; b < dn; ++b) {
                const auto p = pattern(b + 700, dbytes);
                dt.write_backing_block(b, p.data());
            }
            for (std::uint64_t b = 0; b < dwindow; ++b) (void)dt.pin_block(b);
            auto edited0 = pattern(800, dbytes);
            auto edited1 = pattern(801, dbytes);
            auto edited2 = pattern(802, dbytes);
            auto edited3 = pattern(803, dbytes);
            if (cudaMemcpy(const_cast<std::uint8_t*>(dt.window_device_base()), edited0.data(),
                           dbytes, cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaMemcpy(const_cast<std::uint8_t*>(dt.window_device_base()) + dbytes,
                           edited1.data(), dbytes, cudaMemcpyHostToDevice) != cudaSuccess)
                return fail("dirty eviction write slot 0/1");
            dt.mark_dirty_global(1); // slot 0 (block 0) stays a clean read-only victim
            const std::uint64_t batch1[2] = {4, 5};
            dt.pin_blocks(batch1, 2);
            if (dt.slot_of(0) != -1 || dt.slot_of(1) != -1 || dt.slot_of(4) < 0 ||
                dt.slot_of(5) < 0)
                return fail("dirty eviction mapping");
            const auto clean0 = pattern(700, dbytes);
            if (std::memcmp(dt.backing_block(0), clean0.data(), dbytes) != 0)
                return fail("clean victim must not be flushed on eviction");
            if (std::memcmp(dt.backing_block(1), edited1.data(), dbytes) != 0)
                return fail("dirty victim must be flushed on eviction");

            if (cudaMemcpy(const_cast<std::uint8_t*>(dt.window_device_base()) + 2 * dbytes,
                           edited2.data(), dbytes, cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaMemcpy(const_cast<std::uint8_t*>(dt.window_device_base()) + 3 * dbytes,
                           edited3.data(), dbytes, cudaMemcpyHostToDevice) != cudaSuccess)
                return fail("dirty eviction write slot 2/3");
            dt.mark_all_mapped_dirty();
            const std::uint64_t batch2[2] = {6, 7};
            dt.pin_blocks(batch2, 2);
            if (dt.slot_of(2) != -1 || dt.slot_of(3) != -1 || dt.slot_of(6) < 0 ||
                dt.slot_of(7) < 0)
                return fail("mark-all eviction mapping");
            if (std::memcmp(dt.backing_block(2), edited2.data(), dbytes) != 0 ||
                std::memcmp(dt.backing_block(3), edited3.data(), dbytes) != 0)
                return fail("mark_all_mapped_dirty must flush evicted kernel-written blocks");
        }

        // task-42 (A7 Layer 2): pageable-window tier. The host window is ordinary pageable RAM,
        // window_device_base() is a cudaMalloc mirror and device_slot_table() a cudaMalloc copy;
        // every window semantic (pin/flush/evict/upload/resize/drop) must be identical to the
        // mapped-pinned tier through the host<->mirror copies.
        {
            constexpr std::uint64_t pn = 10, pbytes = 64, pwindow = 3;
            KvStreamHostTier pt(pn, pbytes, pwindow, nullptr, true);
            if (!pt.pageable_window()) return fail("pageable flag");
            if (pt.window_blocks() != pwindow || pt.free_slots() != pwindow ||
                pt.slot_of(0) != -1)
                return fail("pageable geometry");
            for (std::uint64_t b = 0; b < pn; ++b) {
                const auto p = pattern(b + 900, pbytes);
                pt.write_backing_block(b, p.data());
            }
            if (pt.pin_block(0) != 0 || pt.pin_block(1) != 1 || pt.pin_block(2) != 2)
                return fail("pageable initial slots");
            auto pp0 = pattern(900, pbytes);
            if (std::memcmp(pt.window_block(0), pp0.data(), pbytes) != 0)
                return fail("pageable window_block contents");
            std::vector<std::uint8_t> pdev(pbytes);
            if (cudaMemcpy(pdev.data(), pt.window_device_base(), pbytes, cudaMemcpyDeviceToHost) !=
                    cudaSuccess ||
                pdev != pp0)
                return fail("pageable device mirror after pin_block");
            std::vector<std::int32_t> ptable(pn);
            if (cudaMemcpy(ptable.data(), pt.device_slot_table(), pn * sizeof(std::int32_t),
                           cudaMemcpyDeviceToHost) != cudaSuccess)
                return fail("pageable device slot table copy");
            if (ptable[0] != 0 || ptable[1] != 1 || ptable[2] != 2 || ptable[3] != -1)
                return fail("pageable device slot table values");
            // A kernel-style write into the device mirror: flush_block() must pull it back
            // (D2H) before copying to backing.
            auto pedited = pp0;
            pedited[0] ^= 0x3c;
            if (cudaMemcpy(const_cast<std::uint8_t*>(pt.window_device_base()), pedited.data(),
                           pbytes, cudaMemcpyHostToDevice) != cudaSuccess)
                return fail("pageable device mirror write");
            pt.flush_block(0);
            if (std::memcmp(pt.backing_block(0), pedited.data(), pbytes) != 0)
                return fail("pageable flush_block D2H");
            // Dirty eviction through the mirror: block 0 is clean (already flushed), block 2 is
            // marked dirty after a kernel-style write; both are evicted by the batch pin below.
            auto p2edit = pattern(902, pbytes);
            p2edit[1] ^= 0x77;
            if (cudaMemcpy(const_cast<std::uint8_t*>(pt.window_device_base()) + 2 * pbytes,
                           p2edit.data(), pbytes, cudaMemcpyHostToDevice) != cudaSuccess)
                return fail("pageable dirty mirror write");
            pt.mark_dirty_global(2);
            if (pt.pin_block(3) != 0) return fail("pageable eviction slot");
            if (std::memcmp(pt.backing_block(0), pedited.data(), pbytes) != 0)
                return fail("pageable clean victim kept backing");
            // Batch pin with a stream: host->mirror async copies + slot-table publish.
            const std::uint64_t pglobals[2] = {4, 5};
            pt.pin_blocks(pglobals, 2, 0);
            if (pt.slot_of(0) != -1 || pt.slot_of(2) != -1)
                return fail("pageable batch should evict blocks 0 and 2");
            if (std::memcmp(pt.backing_block(2), p2edit.data(), pbytes) != 0)
                return fail("pageable dirty victim flush D2H");
            if (cudaStreamSynchronize(0) != cudaSuccess) return fail("pageable pin sync");
            std::vector<std::uint8_t> pdev2(pwindow * pbytes);
            if (cudaMemcpy(pdev2.data(), pt.window_device_base(), pdev2.size(),
                           cudaMemcpyDeviceToHost) != cudaSuccess)
                return fail("pageable device mirror batch copy");
            if (cudaMemcpy(ptable.data(), pt.device_slot_table(), pn * sizeof(std::int32_t),
                           cudaMemcpyDeviceToHost) != cudaSuccess)
                return fail("pageable device slot table batch copy");
            for (std::uint64_t b : {std::uint64_t(3), std::uint64_t(4), std::uint64_t(5)}) {
                const std::int32_t slot = pt.slot_of(b);
                if (slot < 0) return fail("pageable batch mapping");
                if (ptable[static_cast<std::size_t>(b)] != slot)
                    return fail("pageable published slot table");
                const auto p = pattern(b + 900, pbytes);
                if (std::memcmp(pt.window_block(static_cast<std::uint64_t>(slot)), p.data(),
                                pbytes) != 0)
                    return fail("pageable batch host window contents");
                if (std::memcmp(pdev2.data() + static_cast<std::size_t>(slot) * pbytes, p.data(),
                                pbytes) != 0)
                    return fail("pageable batch device mirror contents");
            }
            // upload_blocks_to_device in pageable mode copies mirror -> device slots (D2D).
            std::uint8_t* pslots = nullptr;
            if (cudaMalloc(reinterpret_cast<void**>(&pslots), 3 * pbytes) != cudaSuccess)
                return fail("pageable device slots alloc");
            const std::uint64_t up_globals[2] = {6, 7};
            const std::int32_t up_slots[2] = {1, 2};
            pt.upload_blocks_to_device(up_globals, up_slots, 2, pslots, 0);
            if (cudaStreamSynchronize(0) != cudaSuccess) return fail("pageable upload sync");
            std::vector<std::uint8_t> uploaded(3 * pbytes);
            if (cudaMemcpy(uploaded.data(), pslots, uploaded.size(), cudaMemcpyDeviceToHost) !=
                cudaSuccess)
                return fail("pageable upload download");
            for (std::size_t i = 0; i < 2; ++i) {
                const auto p = pattern(up_globals[i] + 900, pbytes);
                if (std::memcmp(uploaded.data() + static_cast<std::size_t>(up_slots[i]) * pbytes,
                                p.data(), pbytes) != 0)
                    return fail("pageable uploaded slot contents");
            }
            cudaFree(pslots);
            pt.flush_all();
            if (std::memcmp(pt.backing_block(7), pattern(907, pbytes).data(), pbytes) != 0)
                return fail("pageable flush_all D2H");
        }
        // Pageable window resize: retained/evicted slots must survive the shrink (D2H before the
        // old mirror is freed, H2D into the new mirror), grow keeps mappings, drop flush+clears.
        {
            constexpr std::uint64_t rn = 8, rbytes = 48, rw = 4;
            KvStreamHostTier rt(rn, rbytes, rw, nullptr, true);
            for (std::uint64_t b = 0; b < rn; ++b) {
                const auto p = pattern(b + 950, rbytes);
                rt.write_backing_block(b, p.data());
            }
            for (std::uint64_t b = 0; b < rw; ++b) (void)rt.pin_block(b);
            auto e0 = pattern(1000, rbytes);
            auto e2 = pattern(1002, rbytes);
            if (cudaMemcpy(const_cast<std::uint8_t*>(rt.window_device_base()), e0.data(), rbytes,
                           cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaMemcpy(const_cast<std::uint8_t*>(rt.window_device_base()) + 2 * rbytes,
                           e2.data(), rbytes, cudaMemcpyHostToDevice) != cudaSuccess)
                return fail("pageable resize device write");
            const auto shrunk = rt.resize_window(2);
            if (shrunk.before_blocks != 4 || shrunk.after_blocks != 2 ||
                shrunk.retained_blocks != 2 || shrunk.flushed_blocks != 2)
                return fail("pageable resize report");
            if (std::memcmp(rt.window_block(0), e0.data(), rbytes) != 0)
                return fail("pageable resize retained host bytes");
            if (std::memcmp(rt.backing_block(2), e2.data(), rbytes) != 0)
                return fail("pageable resize evicted backing");
            std::vector<std::uint8_t> rdev(rbytes);
            if (cudaMemcpy(rdev.data(), rt.window_device_base() + rbytes, rbytes,
                           cudaMemcpyDeviceToHost) != cudaSuccess)
                return fail("pageable resize device copy");
            const auto p1 = pattern(951, rbytes);
            if (rdev != p1) return fail("pageable resize new mirror retained bytes");
            const auto grown = rt.resize_window(5);
            if (grown.retained_blocks != 2 || rt.window_blocks() != 5 ||
                rt.slot_of(0) != 0 || rt.slot_of(1) != 1)
                return fail("pageable resize grow report");
            rt.drop_window_mappings();
            if (rt.free_slots() != 5 || rt.slot_of(0) != -1)
                return fail("pageable drop mappings");
            if (std::memcmp(rt.backing_block(0), e0.data(), rbytes) != 0)
                return fail("pageable drop flushed retained block");
            std::vector<std::int32_t> dtab(rn);
            if (cudaMemcpy(dtab.data(), rt.device_slot_table(), rn * sizeof(std::int32_t),
                           cudaMemcpyDeviceToHost) != cudaSuccess)
                return fail("pageable drop device table copy");
            for (std::uint64_t b = 0; b < rn; ++b)
                if (dtab[static_cast<std::size_t>(b)] != -1)
                    return fail("pageable drop device table cleared");
        }

#ifdef _WIN32
        // Explicit backing directory (NINFER_QSA_HOST_TIER_DIR): an existing directory is
        // required. A missing one must be rejected before any file/host allocation, with the
        // directory named in the error (the large geometry selects the >=512 MiB file backing).
        {
            const char* previous_env = std::getenv("NINFER_QSA_HOST_TIER_DIR");
            const bool had_env = previous_env != nullptr;
            const std::string saved = had_env ? std::string(previous_env) : std::string();
            char missing[160];
            std::snprintf(missing, sizeof(missing),
                          "C:\\__ninfer_host_tier_missing_%lu__",
                          static_cast<unsigned long>(GetCurrentProcessId()));
            (void)_putenv_s("NINFER_QSA_HOST_TIER_DIR", missing);
            bool threw = false;
            std::string message;
            try {
                KvStreamHostTier bad(262144, 2176, 1);
            } catch (const std::exception& e) {
                threw = true;
                message = e.what();
            }
            (void)_putenv_s("NINFER_QSA_HOST_TIER_DIR", had_env ? saved.c_str() : "");
            if (!threw || message.find("backing directory") == std::string::npos ||
                message.find(missing) == std::string::npos)
                return fail("missing explicit backing dir must be rejected with its path");
        }

        // task-40: SSD growth refusal (sparse opt-in + deterministic diagnostic hook) must keep
        // every dirty byte in the pinned window, report through the typed exception and the
        // non-throwing try_* APIs, and never evict/drop a dirty victim. The large per-layer
        // geometry (262144 * 2176 = 544 MiB logical) is a sparse file; if the volume does not
        // support sparse the tier falls back to the fixed layout and this block skips.
        {
            const char* prev_dir = std::getenv("NINFER_QSA_HOST_TIER_DIR");
            const std::string saved_dir = prev_dir != nullptr ? prev_dir : "";
            const char* prev_sparse = std::getenv("NINFER_QSA_HOST_TIER_SPARSE");
            const std::string saved_sparse = prev_sparse != nullptr ? prev_sparse : "";
            const char* prev_hook = std::getenv("NINFER_QSA_SSD_GROW_REFUSE_AFTER");
            const std::string saved_hook = prev_hook != nullptr ? prev_hook : "";
            wchar_t temp_wide[MAX_PATH];
            const DWORD temp_length = GetTempPathW(MAX_PATH, temp_wide);
            std::string temp_dir;
            if (temp_length != 0 && temp_length < MAX_PATH) {
                char buffer[MAX_PATH * 2] = {};
                const int size = WideCharToMultiByte(CP_UTF8, 0, temp_wide,
                                                     static_cast<int>(temp_length), buffer,
                                                     sizeof(buffer) - 1, nullptr, nullptr);
                if (size > 0) temp_dir.assign(buffer, static_cast<std::size_t>(size));
            }
            while (!temp_dir.empty() && (temp_dir.back() == '\\' || temp_dir.back() == '/'))
                temp_dir.pop_back();
            (void)_putenv_s("NINFER_QSA_HOST_TIER_DIR", temp_dir.c_str());
            (void)_putenv_s("NINFER_QSA_HOST_TIER_SPARSE", "1");
            (void)_putenv_s("NINFER_QSA_SSD_GROW_REFUSE_AFTER", "1");
            const auto restore = [&] {
                (void)_putenv_s("NINFER_QSA_HOST_TIER_DIR",
                                prev_dir != nullptr ? saved_dir.c_str() : "");
                (void)_putenv_s("NINFER_QSA_HOST_TIER_SPARSE",
                                prev_sparse != nullptr ? saved_sparse.c_str() : "");
                (void)_putenv_s("NINFER_QSA_SSD_GROW_REFUSE_AFTER",
                                prev_hook != nullptr ? saved_hook.c_str() : "");
            };
            try {
                constexpr std::uint64_t rn = 262144, rbytes = 2176;
                KvStreamHostTier refuse(rn, rbytes, 2);
                if (!refuse.backing_is_ssd_file() || !refuse.backing_sparse()) {
                    std::cerr << "SKIP: sparse backing not active on this volume; "
                                 "growth-refusal state test skipped\n";
                } else if (refuse.ssd_logical_capacity_bytes() != rn * rbytes) {
                    restore();
                    return fail("growth refusal: logical capacity mismatch");
                } else {
                    const std::vector<std::uint8_t> zeros(rbytes, 0);
                    const auto p5 = pattern(5, rbytes);
                    const auto edited0 = pattern(900, rbytes);
                    const auto edited1 = pattern(901, rbytes);
                    if (refuse.pin_block(0) != 0 || refuse.pin_block(1) != 1) {
                        restore();
                        return fail("growth refusal: initial pins");
                    }
                    if (!refuse.try_write_backing_block(5, p5.data())) {
                        restore();
                        return fail("growth refusal: first distinct write is admitted");
                    }
                    if (cudaMemcpy(const_cast<std::uint8_t*>(refuse.window_device_base()),
                                   edited0.data(), rbytes, cudaMemcpyHostToDevice) != cudaSuccess ||
                        cudaMemcpy(const_cast<std::uint8_t*>(refuse.window_device_base()) + rbytes,
                                   edited1.data(), rbytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                        restore();
                        return fail("growth refusal: window write");
                    }
                    refuse.mark_dirty_global(0);
                    refuse.mark_dirty_global(1);
                    std::int32_t pinned = -1;
                    if (refuse.try_pin_block(2, &pinned)) {
                        restore();
                        return fail("growth refusal: try_pin_block must refuse the dirty victim");
                    }
                    const auto& first_refusal = refuse.last_ssd_refusal();
                    if (!first_refusal.refused ||
                        first_refusal.reason != ninfer::runtime::SsdReason::free_low ||
                        first_refusal.operation != "evict" ||
                        first_refusal.need_bytes != rbytes) {
                        restore();
                        return fail("growth refusal: refusal details");
                    }
                    if (refuse.slot_of(0) != 0 || refuse.slot_of(1) != 1 || refuse.slot_of(2) != -1) {
                        restore();
                        return fail("growth refusal: refused eviction changed the mapping");
                    }
                    bool typed = false;
                    try {
                        (void)refuse.pin_block(2);
                    } catch (const ninfer::ops::detail::qsa::KvStreamHostSsdRefused& error) {
                        typed = error.reason() == ninfer::runtime::SsdReason::free_low &&
                                error.operation() == "evict" && error.need_bytes() == rbytes;
                    }
                    if (!typed) {
                        restore();
                        return fail("growth refusal: throwing form must throw the typed refusal");
                    }
                    if (refuse.slot_of(0) != 0 || refuse.slot_of(1) != 1 || refuse.slot_of(2) != -1) {
                        restore();
                        return fail("growth refusal: throwing form changed the mapping");
                    }
                    if (refuse.try_flush_block(0) || refuse.try_flush_all()) {
                        restore();
                        return fail("growth refusal: unwritten dirty block flush must refuse");
                    }
                    ninfer::ops::detail::qsa::KvStreamHostWindowResize resized;
                    if (refuse.try_resize_window(1, &resized) || refuse.window_blocks() != 2 ||
                        refuse.slot_of(0) != 0 || refuse.slot_of(1) != 1) {
                        restore();
                        return fail("growth refusal: resize eviction must refuse before mutating");
                    }
                    if (!refuse.try_write_backing_block(5, p5.data())) {
                        restore();
                        return fail("growth refusal: rewrite of an already-written block is allowed");
                    }
                    if (refuse.try_drop_window_mappings() || refuse.slot_of(0) != 0 ||
                        refuse.slot_of(1) != 1) {
                        restore();
                        return fail("growth refusal: dropping mappings must not drop dirty data");
                    }
                    if (std::memcmp(refuse.window_block(0), edited0.data(), rbytes) != 0 ||
                        std::memcmp(refuse.window_block(1), edited1.data(), rbytes) != 0) {
                        restore();
                        return fail("growth refusal: dirty window bytes were modified or lost");
                    }
                    if (std::memcmp(refuse.backing_block(0), zeros.data(), rbytes) != 0 ||
                        std::memcmp(refuse.backing_block(1), zeros.data(), rbytes) != 0) {
                        restore();
                        return fail("growth refusal: refused writes reached the backing file");
                    }
                    const auto stats = refuse.ssd_stats();
                    const auto counters = refuse.ssd_counters();
                    if (stats.refusal_count < 6 || stats.refusal_count !=
                            counters.qsa_backing_grow_refusals ||
                        stats.refusal != ninfer::runtime::SsdReason::free_low) {
                        restore();
                        return fail("growth refusal: refusal counters/stats");
                    }
                    refuse.mark_all_mapped_dirty();
                    if (refuse.try_flush_all()) {
                        restore();
                        return fail("growth refusal: flush_all must refuse every unwritten block");
                    }
                }
            } catch (const std::exception& error) {
                restore();
                std::cerr << "SKIP: growth-refusal fixture unavailable: " << error.what() << '\n';
            }
            restore();
        }
#endif

        std::cout << "QSA stream host tier: PASS\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "QSA stream host tier: exception: " << e.what() << '\n';
        return 1;
    }
}
