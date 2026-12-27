#pragma once

#include "core/arena.h"
#include "core/layout.h"
#include "core/paged_kv_storage.h"
#include "core/tensor.h"
#include "core/transfer_work.h"

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <type_traits>
#include <vector>

namespace ninfer {

inline constexpr std::int32_t kPagedKVPageSize = 64;

/** Non-owning, single-sequence view consumed by growing-cache Ops. */
struct PagedKVLayerView {
    Tensor k_pages;
    Tensor v_pages;
    Tensor k_scale_pages;
    Tensor v_scale_pages;
    Tensor block_table;
    // P6 2c relevance counters of the one row this view binds, addressed exactly like block_table
    // (same logical-page index space). Empty when the caller supplies no counter buffer.
    Tensor page_score;
    // P6 2c peak scores of the same row: the second statistic's plane (see page_score_codec.cuh).
    // The two statistics carry different units and one execution step can produce both, so they must
    // not share cells (appendices DD/DE). Empty when the caller supplies no counter buffer.
    Tensor page_score_peak;
    // P6 2c the same count statistic restricted to the call's newest rows (appendix DN). Together with
    // `page_score` (every row) it gives the contrast D = A - B that the selector ranks distant pages
    // by. Empty - and untouched - unless a row span is requested.
    Tensor page_score_recent;
    std::int32_t head_dim     = 0;
    std::int32_t num_kv_heads = 0;
    KvCacheStorage storage    = KvCacheStorage::BFloat16;
};

/** Non-owning multi-sequence view consumed by batched growing-cache Ops. */
struct PagedKVBatchLayerView {
    Tensor k_pages;
    Tensor v_pages;
    Tensor k_scale_pages;
    Tensor v_scale_pages;
    Tensor block_tables;
    // P6 2c relevance-counter matrix, one row per execution row, addressed with the same stride as
    // block_tables. Empty when the caller supplies no counter buffer.
    Tensor page_scores;
    // P6 2c peak-score matrix: the twin of `page_scores`, same shape and addressing.
    Tensor page_scores_peak;
    // P6 2c newest-rows count matrix: the twin of `page_scores`, same shape and addressing.
    Tensor page_scores_recent;
    std::int32_t head_dim     = 0;
    std::int32_t num_kv_heads = 0;
    KvCacheStorage storage    = KvCacheStorage::BFloat16;
};

/** Rebinds one checked single-sequence table row as a one-row batched view. */
[[nodiscard]] PagedKVBatchLayerView single_row_paged_kv_batch_view(const PagedKVLayerView& cache);

// A plane is storage-only. Target code assigns K/V/layer meaning to plane indices.
struct KVPlaneGeometry {
    DType dtype                 = DType::BF16;
    std::int32_t leading_extent = 0;
    std::int32_t head_extent    = 0;
    std::size_t alignment       = 256;

    friend bool operator==(const KVPlaneGeometry&, const KVPlaneGeometry&) = default;
};

enum class PagedKVPlaneOrder : std::uint8_t {
    PageMajor,
    HeadMajor,
};

struct KVPageGeometry {
    std::uint32_t page_tokens            = kPagedKVPageSize;
    PagedKVPlaneOrder device_plane_order = PagedKVPlaneOrder::PageMajor;
    std::vector<KVPlaneGeometry> planes;

    friend bool operator==(const KVPageGeometry&, const KVPageGeometry&) = default;
};

struct DeviceKVPagePoolSpec {
    std::uint32_t page_group_count = 0;
    KVPageGeometry geometry;
};

struct KVExecutionTableSpec {
    std::uint32_t logical_page_capacity = 0;
    std::int32_t table_rows             = 0;
};

struct DeviceKVPlaneLayout {
    KVPlaneGeometry geometry;
    TensorRegion storage;
};

struct DeviceKVPagePoolLayout {
    DeviceKVPagePoolSpec spec;
    std::vector<DeviceKVPlaneLayout> planes;

    [[nodiscard]] std::size_t payload_bytes() const noexcept;
};

struct KVExecutionTableLayout {
    KVExecutionTableSpec spec;
    TensorRegion block_tables;
    // P6 2c relevance counters: one row per execution row, one column per logical page. This is
    // sequence-lifetime state, so it lives with the tables rather than in the per-phase workspace
    // scratch that `work.reset()` clears (appendix BO/BQ/BS).
    TensorRegion page_score;
    // P6 2c peak scores: the twin of `page_score` for the second statistic. Two planes, because one
    // step can run a prefill call (hit counts) and a decode call (peak logits) against the same
    // execution row, and conflating the two units is what appendix DE.2 caught.
    TensorRegion page_score_peak;
    // P6 2c newest-rows counts: the third plane, same geometry again. The selector needs the every-row
    // and the newest-row counts of the SAME call, so they have to be recorded in one pass (appendix DN).
    TensorRegion page_score_recent;

    [[nodiscard]] std::size_t metadata_bytes() const noexcept;
};

[[nodiscard]] DeviceKVPagePoolLayout plan_device_kv_page_pool(LayoutBuilder& builder,
                                                              const DeviceKVPagePoolSpec& spec);

[[nodiscard]] KVExecutionTableLayout plan_kv_execution_tables(LayoutBuilder& builder,
                                                              const KVExecutionTableSpec& spec);

class DeviceKVPagePool;
class KVExecutionTablePool;
class HostKVAllocationView;
class HostKVAllocationConstView;

/** Copyable, non-owning physical-page capability minted by one DeviceKVPagePool. */
class DeviceKVPageHandle {
public:
    DeviceKVPageHandle() noexcept = default;

    [[nodiscard]] bool valid() const noexcept { return owner_ != nullptr; }

private:
    friend class DeviceKVPagePool;
    friend class DeviceKVPageLease;
    friend class KVExecutionTablePool;

    DeviceKVPageHandle(const DeviceKVPagePool* owner, std::int32_t index,
                       std::uint32_t generation) noexcept
        : owner_(owner), index_(index), generation_(generation) {}

    const DeviceKVPagePool* owner_ = nullptr;
    std::int32_t index_            = -1;
    std::uint32_t generation_      = 0;
};

/** Move-only owner of one complete Device page-group replica. */
class DeviceKVPageLease {
public:
    DeviceKVPageLease() noexcept = default;
    ~DeviceKVPageLease();

    DeviceKVPageLease(const DeviceKVPageLease&)            = delete;
    DeviceKVPageLease& operator=(const DeviceKVPageLease&) = delete;
    DeviceKVPageLease(DeviceKVPageLease&& other) noexcept;
    DeviceKVPageLease& operator=(DeviceKVPageLease&& other) noexcept;

    [[nodiscard]] bool valid() const noexcept { return owner_ != nullptr; }

    [[nodiscard]] DeviceKVPageHandle handle() const noexcept;
    [[nodiscard]] bool belongs_to(const DeviceKVPagePool& pool) const noexcept;
    bool release() noexcept;

private:
    friend class DeviceKVPagePool;

    DeviceKVPageLease(DeviceKVPagePool& owner, std::int32_t index,
                      std::uint32_t generation) noexcept
        : owner_(&owner), index_(index), generation_(generation) {}

    DeviceKVPagePool* owner_  = nullptr;
    std::int32_t index_       = -1;
    std::uint32_t generation_ = 0;
};

/** Move-only reservation of capacity not yet associated with physical page IDs. */
class DeviceKVPageReservation {
public:
    DeviceKVPageReservation() noexcept = default;
    ~DeviceKVPageReservation();

    DeviceKVPageReservation(const DeviceKVPageReservation&)            = delete;
    DeviceKVPageReservation& operator=(const DeviceKVPageReservation&) = delete;
    DeviceKVPageReservation(DeviceKVPageReservation&& other) noexcept;
    DeviceKVPageReservation& operator=(DeviceKVPageReservation&& other) noexcept;

    [[nodiscard]] bool valid() const noexcept { return owner_ != nullptr; }

    [[nodiscard]] std::uint32_t pages() const noexcept { return pages_; }

    [[nodiscard]] bool belongs_to(const DeviceKVPagePool& pool) const noexcept;
    void clear() noexcept;
    void release() noexcept;

private:
    friend class DeviceKVPagePool;

    DeviceKVPageReservation(DeviceKVPagePool& owner, std::uint32_t pages) noexcept
        : owner_(&owner), pages_(pages) {}

    DeviceKVPagePool* owner_ = nullptr;
    std::uint32_t pages_     = 0;
};

class DeviceKVPagePool {
public:
    DeviceKVPagePool(DeviceSpan backing, const DeviceKVPagePoolLayout& layout);

    DeviceKVPagePool(const DeviceKVPagePool&)            = delete;
    DeviceKVPagePool& operator=(const DeviceKVPagePool&) = delete;
    DeviceKVPagePool(DeviceKVPagePool&&)                 = delete;
    DeviceKVPagePool& operator=(DeviceKVPagePool&&)      = delete;

    [[nodiscard]] const KVPageGeometry& geometry() const noexcept { return spec_.geometry; }

    [[nodiscard]] std::uint32_t capacity_pages() const noexcept;
    [[nodiscard]] std::uint32_t allocated_pages() const noexcept;
    [[nodiscard]] std::uint32_t reserved_pages() const noexcept;
    [[nodiscard]] std::uint32_t available_pages() const noexcept;
    // The capacity the pool was laid out with. It is the hard upper edge of a runtime grow: the
    // planes, the generation/occupancy vectors and the free-run table were all sized for exactly
    // this many page groups, and nothing above it can be handed out without a new layout.
    [[nodiscard]] std::uint32_t construction_capacity_pages() const noexcept {
        return page_group_limit_;
    }
    // 13.4: runtime shrink. Lowers the usable capacity; pages above `target` must be free, and the
    // request is refused (not partially applied) otherwise. Physical backing stays mapped - the
    // driver reservation is not returned - so this is an admission-control shrink, and growing back
    // is possible as long as no page above the new capacity was reused.
    [[nodiscard]] std::uint32_t shrink_capacity(std::uint32_t target_pages);
    // The complement of shrink_capacity: hands pages [capacity, target) back to the free list.
    // Legal up to construction_capacity_pages() and only while every owned page sits below the
    // current edge - which the shrink invariant already guarantees, because the allocator can
    // only pick from the free list and a shrink trims that list at the edge. Refused (not
    // partially applied) otherwise.
    [[nodiscard]] std::uint32_t grow_capacity(std::uint32_t target_pages);
    [[nodiscard]] std::size_t plane_count() const noexcept;
    [[nodiscard]] const Tensor& plane(std::size_t index) const;

    [[nodiscard]] std::optional<DeviceKVPageReservation> reserve(std::uint32_t pages) noexcept;

    [[nodiscard]] DeviceKVPageReservation make_empty_reservation() noexcept {
        return DeviceKVPageReservation(*this, 0);
    }

    [[nodiscard]] bool can_resize_reservation(const DeviceKVPageReservation& reservation,
                                              std::uint32_t new_reserved_pages) const noexcept;
    void resize_reservation(DeviceKVPageReservation& reservation, std::uint32_t new_reserved_pages);

    // Grows destination to target_page_count without host allocation or a second capacity check.
    void materialize(DeviceKVPageReservation& reservation, std::uint32_t target_page_count,
                     std::vector<DeviceKVPageLease>& destination,
                     std::optional<DeviceKVPageHandle> preferred_predecessor = std::nullopt);
    // Single-page forms for fixed-capacity logical stores which do not own a growable lease vector.
    [[nodiscard]] DeviceKVPageLease materialize_one(DeviceKVPageReservation& reservation);
    // Returns trailing leases to the reservation, keeping their capacity reserved.
    void dematerialize(DeviceKVPageReservation& reservation, std::uint32_t target_page_count,
                       std::vector<DeviceKVPageLease>& source);
    void dematerialize_one(DeviceKVPageReservation& reservation, DeviceKVPageLease&& page);

    void zero_pages(std::span<const DeviceKVPageHandle> pages, cudaStream_t stream = nullptr) const;
    TransferWork copy_page(DeviceKVPageHandle source, DeviceKVPageHandle destination,
                           cudaStream_t stream = nullptr) const;

    // One run assumes contiguous Host records and contiguous Device page IDs. Before Device
    // allocation, sum this work over known Host runs as a nominal transfer estimate.
    [[nodiscard]] TransferWork host_transfer_run_work(std::uint32_t pages) const;
    [[nodiscard]] TransferWork device_copy_work(std::uint32_t pages) const;

    TransferWork copy_to_host(std::span<const DeviceKVPageHandle> source,
                              HostKVAllocationView destination,
                              cudaStream_t stream = nullptr) const;
    TransferWork copy_from_host(HostKVAllocationConstView source,
                                std::span<const DeviceKVPageHandle> destination,
                                cudaStream_t stream = nullptr) const;

    // Read-only public form of the pool's physical page number. Page-major planes that live beside
    // the KV payload (the QSA index tensors) are addressed by this index, so a checkpoint export
    // has to name the page it copied without being a friend of the pool.
    [[nodiscard]] std::int32_t page_index(DeviceKVPageHandle handle) const {
        return physical_index(handle);
    }

private:
    friend class DeviceKVPageLease;
    friend class DeviceKVPageReservation;
    friend class KVExecutionTablePool;

    [[nodiscard]] bool valid_handle(DeviceKVPageHandle handle) const noexcept;
    [[nodiscard]] std::int32_t physical_index(DeviceKVPageHandle handle) const;
    void validate_distinct_pages(std::span<const DeviceKVPageHandle> pages,
                                 const char* duplicate_message) const;
    void consume_free_run(std::size_t run_index, std::int32_t begin, std::uint32_t count) noexcept;
    void release_free_page(std::int32_t index) noexcept;
    void release_page(std::int32_t index, std::uint32_t generation) noexcept;
    void release_reservation(std::uint32_t pages) noexcept;

    void initialize_host_transfer_plan();
    template <bool ToHost>
    TransferWork copy_host_pages(std::span<const DeviceKVPageHandle> pages,
                                 std::conditional_t<ToHost, std::byte*, const std::byte*> host,
                                 cudaStream_t stream) const;

    struct HostTransferPlane {
        std::size_t host_offset    = 0;
        std::size_t page_bytes     = 0;
        std::size_t head_bytes     = 0;
        std::uint32_t heads        = 0;
        bool page_copies_supported = false;

        [[nodiscard]] bool copy_by_page(std::size_t pages) const noexcept {
            return page_copies_supported && pages < heads;
        }
    };

    struct HostTransferGroup {
        std::size_t first_plane  = 0;
        std::size_t plane_count  = 1;
        std::size_t device_pitch = 0;
        std::size_t host_pitch   = 0;

        [[nodiscard]] bool copy_by_page(std::size_t pages) const noexcept {
            return pages < plane_count;
        }
    };

    struct FreePageRun {
        std::int32_t begin  = 0;
        std::uint32_t count = 0;
    };

    DeviceKVPagePoolSpec spec_;
    std::vector<Tensor> planes_;
    std::vector<HostTransferPlane> host_transfer_planes_;
    std::vector<HostTransferGroup> host_transfer_groups_;
    // Index is min(run pages, size - 1); the last entry covers the ordinary long-run route.
    std::vector<std::uint32_t> host_transfer_operations_;
    std::size_t host_page_stride_         = 0;
    std::uint64_t page_payload_bytes_     = 0;
    std::size_t maximum_host_plane_group_ = 1;
    // The geometry's page_group_count. Held apart from spec_ because spec_ carries the LIVE edge
    // (shrink/grow move it) while this one is what the layout was built for.
    std::uint32_t page_group_limit_        = 0;
    std::vector<FreePageRun> free_page_runs_;
    std::vector<std::uint32_t> page_generations_;
    std::vector<bool> page_allocated_;
    mutable std::vector<std::uint32_t> validation_marks_;
    mutable std::uint32_t validation_stamp_ = 0;
    std::uint32_t allocated_pages_          = 0;
    std::uint32_t reserved_pages_           = 0;
};

struct DeviceKVPageReservationRequest {
    DeviceKVPagePool* pool = nullptr;
    std::uint32_t pages    = 0;
};

// Reserves every distinct physical pool or leaves every pool unchanged.
[[nodiscard]] std::vector<DeviceKVPageReservation>
reserve_device_kv_page_bundle(std::span<const DeviceKVPageReservationRequest> requests);

class KVExecutionRowHandle {
public:
    KVExecutionRowHandle() noexcept = default;

    [[nodiscard]] bool valid() const noexcept { return owner_ != nullptr; }

    [[nodiscard]] std::int32_t row_index() const noexcept { return row_; }

private:
    friend class KVExecutionTablePool;
    friend class KVExecutionRowLease;

    KVExecutionRowHandle(const KVExecutionTablePool* owner, std::int32_t row,
                         std::uint32_t generation) noexcept
        : owner_(owner), row_(row), generation_(generation) {}

    const KVExecutionTablePool* owner_ = nullptr;
    std::int32_t row_                  = -1;
    std::uint32_t generation_          = 0;
};

class KVExecutionRowLease {
public:
    KVExecutionRowLease() noexcept = default;
    ~KVExecutionRowLease();

    KVExecutionRowLease(const KVExecutionRowLease&)            = delete;
    KVExecutionRowLease& operator=(const KVExecutionRowLease&) = delete;
    KVExecutionRowLease(KVExecutionRowLease&& other) noexcept;
    KVExecutionRowLease& operator=(KVExecutionRowLease&& other) noexcept;

    [[nodiscard]] bool valid() const noexcept { return owner_ != nullptr; }

    [[nodiscard]] KVExecutionRowHandle handle() const noexcept;

    [[nodiscard]] std::int32_t row_index() const noexcept { return row_; }

    [[nodiscard]] bool belongs_to(const KVExecutionTablePool& pool) const noexcept;
    bool release() noexcept;

private:
    friend class KVExecutionTablePool;

    KVExecutionRowLease(KVExecutionTablePool& owner, std::int32_t row,
                        std::uint32_t generation) noexcept
        : owner_(&owner), row_(row), generation_(generation) {}

    KVExecutionTablePool* owner_ = nullptr;
    std::int32_t row_            = -1;
    std::uint32_t generation_    = 0;
};

class KVExecutionTablePool {
public:
    KVExecutionTablePool(DeviceSpan backing, const KVExecutionTableLayout& layout,
                         const DeviceKVPagePool& pages);

    KVExecutionTablePool(const KVExecutionTablePool&)            = delete;
    KVExecutionTablePool& operator=(const KVExecutionTablePool&) = delete;
    KVExecutionTablePool(KVExecutionTablePool&&)                 = delete;
    KVExecutionTablePool& operator=(KVExecutionTablePool&&)      = delete;

    [[nodiscard]] std::uint32_t logical_page_capacity() const noexcept;
    [[nodiscard]] std::int32_t row_count() const noexcept;
    [[nodiscard]] KVExecutionRowLease acquire(std::int32_t row);
    // task-74: graph recapture may coexist with resident lanes; report unbound execution rows so
    // the capture dry run can pick rows that do not collide with live sequences.
    [[nodiscard]] std::vector<std::int32_t> free_rows() const;

    void publish(KVExecutionRowHandle row, std::uint32_t logical_begin,
                 std::span<const DeviceKVPageHandle> pages, cudaStream_t stream);
    void publish(KVExecutionRowHandle row, std::uint32_t logical_begin,
                 std::span<const DeviceKVPageLease> pages, cudaStream_t stream);
    void publish_repeated(KVExecutionRowHandle row, DeviceKVPageHandle page, std::uint32_t count,
                          cudaStream_t stream);

    // appendix FL (M3 3.3, option (c)): retire logical pages from the address. Sets their host
    // shadow entry AND the device row entry to the absent sentinel. Needed because the shadow is
    // the published mapping (written by publish() from a page handle) and dropping a Device replica
    // does not touch it - so without this an address whose replica the release took away is still
    // named by apply_absent_window(), and the kernel reads a physical page the pool has handed on.
    // Distinct from apply_absent_window(): that re-derives a whole row from the keep rule and never
    // touches the shadow, so it cannot express "this page's replica is gone for good".
    void mark_absent(KVExecutionRowHandle row, std::span<const std::uint32_t> logical_pages,
                     cudaStream_t stream);

    // Overwrite the device remap of the first `live_pages` logical pages so that only pages in
    // [0, sink_pages) and the last `window_pages` pages stay addressed: every other entry becomes
    // the absent sentinel that the causal attention masks out. The logical mapping and the host
    // shadow are never modified, so the write is idempotent and appending a *new* page is
    // unaffected. window_pages == 0 leaves the row untouched (the default), which keeps results
    // bit-identical.
    void apply_absent_window(KVExecutionRowHandle row, std::uint32_t live_pages,
                             std::uint32_t sink_pages, std::uint32_t window_pages,
                             std::span<const std::uint32_t> keep_pages, cudaStream_t stream);

    // appendix GE (O2): the interval form. The evicted prefix is monotone, so between two
    // decisions the only entries that can change are the pages that just fell out of the window,
    // and every one of them becomes the sentinel. Writing [first_page, end_page) therefore
    // produces the same row as the whole-row rebuild above, without re-deriving and uploading
    // live_pages entries. Only valid where the caller knows the prefix below first_page is
    // already correct (the O1 frontier round).
    void apply_absent_interval(KVExecutionRowHandle row, std::uint32_t first_page,
                               std::uint32_t end_page, cudaStream_t stream);

    [[nodiscard]] Tensor row(KVExecutionRowHandle handle) const;

    [[nodiscard]] const Tensor& matrix() const noexcept { return block_tables_; }

    // P6 2c: the counter matrix of the whole pool, addressed with the block-table stride.
    [[nodiscard]] const Tensor& page_score_matrix() const noexcept { return page_score_; }

    // P6 2c: the relevance-counter row bound to this execution row. Zero-initialised when the pool
    // is constructed; the INT8 tiled attention accumulates into it once the score hook lands
    // (appendix BL/BM step 1.2).
    [[nodiscard]] Tensor page_score_row(KVExecutionRowHandle handle) const;

    // P6 2c: the peak-score matrix / row, the twin of page_score_matrix() / page_score_row().
    [[nodiscard]] const Tensor& page_score_peak_matrix() const noexcept { return page_score_peak_; }
    [[nodiscard]] Tensor page_score_peak_row(KVExecutionRowHandle handle) const;

    // P6 2c: the newest-rows count matrix / row.
    [[nodiscard]] const Tensor& page_score_recent_matrix() const noexcept {
        return page_score_recent_;
    }
    [[nodiscard]] Tensor page_score_recent_row(KVExecutionRowHandle handle) const;

    // P6 2c: zero ALL THREE score planes of one execution row. Called when a sequence (re)starts and
    // after every dump, because the planes accumulate and a reused row must not inherit the previous
    // sequence. The two planes are cleared together so a per-call reader can never see one statistic
    // from this call sitting beside the other statistic from the last call.
    void reset_page_scores(KVExecutionRowHandle handle, cudaStream_t stream);

private:
    friend class KVExecutionRowLease;

    [[nodiscard]] bool valid_handle(KVExecutionRowHandle handle) const noexcept;
    bool release_row(std::int32_t row, std::uint32_t generation) noexcept;
    void publish_indices(KVExecutionRowHandle row, std::uint32_t logical_begin,
                         std::span<const std::int32_t> indices, cudaStream_t stream);

    KVExecutionTableSpec spec_;
    const DeviceKVPagePool* pages_ = nullptr;
    Tensor block_tables_;
    Tensor page_score_;
    Tensor page_score_peak_;
    Tensor page_score_recent_;
    PinnedHostBuffer host_shadow_;
    std::vector<bool> row_in_use_;
    std::vector<std::uint32_t> row_generations_;
};

} // namespace ninfer
