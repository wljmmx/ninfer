#include "models/common/text_arch/state/qsa_stream_runtime.h"

#include "core/controller_mode.h"
#include "models/common/text_arch/execution/tree16_state.h"
#include "ops/softmax_attention/qsa/kv_stream.h"
#include "ops/softmax_attention/qsa/kv_stream_host_tier.h"
#include "ops/softmax_attention/qsa/kv_stream_pin_fallback.h"
#include "ops/softmax_attention/qsa/qsa_index_layout.h"
#include "ops/softmax_attention/qsa/qsa_tree16_ops.h"
#include "ops/softmax_attention/qsa/qsa_tier_policy.h"
#include "ops/softmax_attention/qsa/qsa_tier_stats.h"
#include "ops/softmax_attention/qsa/sparse_gqa_stream.h"
#include "runtime/engine/ssd_tier_runtime.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace ninfer::models::text_arch {
namespace {

#ifdef _WIN32
// Diagnostic only: the QSA host tier keeps its pinned allocations bounded; the 42.5 GiB backing
// is a reclaimable file mapping, so the remaining available physical memory on a healthy host
// still has room for the OS/pagefile and the other host arenas. Record it at startup.
void log_host_physical_memory(double pinned_host_total_mib) {
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof(status);
    if (!GlobalMemoryStatusEx(&status)) return;
    const double avail_mib = static_cast<double>(status.ullAvailPhys) / 1048576.0;
    const double total_mib = static_cast<double>(status.ullTotalPhys) / 1048576.0;
    std::fprintf(stderr,
                 "[qsa-stream] host_mem avail_phys_mib=%.1f total_phys_mib=%.1f "
                 "qsa_pinned_host_mib=%.1f (bounded pinned set; backing pages are reclaimable "
                 "page cache)\n",
                 avail_mib, total_mib, pinned_host_total_mib);
    if (avail_mib >= 0.0 && avail_mib < 1024.0) {
        std::fprintf(stderr,
                     "[qsa-stream] warning: only %.1f MiB host physical memory is available after "
                     "the QSA pinned allocations; close other host memory users before long "
                     "context runs (the 42.5 GiB backing stays on disk and is reclaimable)\n",
                     avail_mib);
    }
    std::fflush(stderr);
}
#endif

int index_key_bits_enabled() {
    const auto on = [](const char* name) {
        const char* value = std::getenv(name);
        return value != nullptr && *value != '\0' && std::string(value) != "0";
    };
    if (on("NINFER_QSA_INDEX_Q4")) return 4;
    if (on("NINFER_QSA_INDEX_FP8")) return 1;
    if (on("NINFER_QSA_INDEX_Q8")) return 8;
    return 0;
}

bool index_coarse_enabled() {
    const char* value = std::getenv("NINFER_QSA_INDEX_COARSE");
    return value != nullptr && *value != '\0' && std::string(value) != "0";
}

bool index_leaf_host_enabled() {
    const char* value = std::getenv("NINFER_QSA_INDEX_LEAF_HOST");
    return value != nullptr && *value != '\0' && std::string(value) != "0";
}

// Opt-in: put the superblock (coarse) index plane in mapped pinned host memory. At 1M context
// it is 660 MiB of device memory; moving it to host leaves the device headroom that the
// streamed sparse GQA kernel needs (measured: free_after 0 -> 10-100x slow state).
bool index_coarse_host_enabled() {
    const char* value = std::getenv("NINFER_QSA_INDEX_COARSE_HOST");
    return value != nullptr && *value != '\0' && std::string(value) != "0";
}

std::int64_t env_positive(const char* name) {
    const char* value = std::getenv(name);
    if (value == nullptr || *value == '\0') return 0;
    char* end = nullptr;
    const long long parsed = std::strtoll(value, &end, 10);
    if (end == value || *end != '\0' || parsed <= 0)
        throw std::invalid_argument(std::string(name) + ": expected a positive integer");
    return static_cast<std::int64_t>(parsed);
}

// task-28: budget envs are in MiB; unset/empty -> `default_mib`; an explicit 0 means "no budget"
// (not an error); negative or malformed values are rejected.
std::uint64_t env_mib_bytes(const char* name, std::uint64_t default_mib) {
    const char* value = std::getenv(name);
    if (value == nullptr || *value == '\0') return default_mib << 20;
    char* end = nullptr;
    const long long parsed = std::strtoll(value, &end, 10);
    if (end == value || *end != '\0' || parsed < 0)
        throw std::invalid_argument(std::string(name) + ": expected a non-negative MiB integer");
    return static_cast<std::uint64_t>(parsed) << 20;
}

std::uint64_t next_tier_window(std::uint64_t current) {
    for (const std::uint64_t candidate : {std::uint64_t(262144), std::uint64_t(131072),
                                          std::uint64_t(65536), std::uint64_t(32768),
                                          std::uint64_t(16384), std::uint64_t(8192),
                                          std::uint64_t(4096)}) {
        if (candidate < current) return candidate;
    }
    return 0;
}

// T16 task-73: per-round host cache for the streamed tree accept commit metadata. The helper
// runs once per indexed layer for the same accepted tree round (identical accepted counts,
// table rows and base positions) and used to copy those batch-sized vectors back from the
// device with a cudaStreamSynchronize for every layer. Cache the host copy and the derived
// tiered-window target blocks while the compact layer ordinal strictly increases
// (Tree16RoundMetaCache in execution/tree16_state.h); layer 0 of a new round always reloads.
struct QsaStreamTreeCommitMeta {
    const QsaStreamRuntime* runtime = nullptr;
    cudaStream_t stream = nullptr;
    const std::int32_t* licensed_counts = nullptr;
    const std::int32_t* table_rows = nullptr;
    const std::int32_t* base_positions = nullptr;
    int batch = 0;
    int columns = 0;
    std::int64_t blocks_per_row = 0;
    std::vector<std::int32_t> base;
    std::vector<std::int32_t> counts;
    std::vector<std::int32_t> rows;
    std::vector<std::uint64_t> targets;
};

execution::Tree16RoundMetaCache<QsaStreamTreeCommitMeta>& qsa_stream_tree_commit_cache() {
    static thread_local execution::Tree16RoundMetaCache<QsaStreamTreeCommitMeta> cache;
    return cache;
}

// NINFER_QSA_TREE_TIMING=1 (diagnostic, default off): per-layer host-side attribution of the
// streamed tree accept commit helper ([qsa-tree-commit-t]).
bool qsa_stream_tree_commit_timing_enabled() {
    static const bool on = [] {
        const char* value = std::getenv("NINFER_QSA_TREE_TIMING");
        return value != nullptr && *value != '\0' && std::strtol(value, nullptr, 10) != 0;
    }();
    return on;
}

struct QsaIndexPlaneSet {
    std::uint8_t* keys = nullptr;
    float* scales = nullptr;
    std::uint8_t* coarse_keys = nullptr;
    float* coarse_scales = nullptr;
    bool keys_host = false;
    bool scales_host = false;
    bool coarse_host = false;
};

void release_index_plane_set(QsaIndexPlaneSet& planes) noexcept {
    if (planes.keys != nullptr) {
        (void)(planes.keys_host ? cudaFreeHost(planes.keys) : cudaFree(planes.keys));
        planes.keys = nullptr;
    }
    if (planes.scales != nullptr) {
        (void)(planes.scales_host ? cudaFreeHost(planes.scales) : cudaFree(planes.scales));
        planes.scales = nullptr;
    }
    if (planes.coarse_keys != nullptr) {
        (void)(planes.coarse_host ? cudaFreeHost(planes.coarse_keys) : cudaFree(planes.coarse_keys));
        planes.coarse_keys = nullptr;
    }
    if (planes.coarse_scales != nullptr) {
        (void)(planes.coarse_host ? cudaFreeHost(planes.coarse_scales)
                                  : cudaFree(planes.coarse_scales));
        planes.coarse_scales = nullptr;
    }
}

struct QsaIndexPlaneGuard {
    QsaIndexPlaneSet* planes = nullptr;
    explicit QsaIndexPlaneGuard(QsaIndexPlaneSet* set) noexcept : planes(set) {}
    ~QsaIndexPlaneGuard() {
        if (planes != nullptr) release_index_plane_set(*planes);
    }
    QsaIndexPlaneGuard(const QsaIndexPlaneGuard&) = delete;
    QsaIndexPlaneGuard& operator=(const QsaIndexPlaneGuard&) = delete;
};

// R4b: allocate one layer's leaf/coarse index planes for `blocks` physical index blocks. The
// placement flags mirror the constructor: leaf keys+scales share one host/device flag; coarse
// keys+scales share the independent coarse-host flag. Every plane is zero-filled so newly active
// rows after an index resize start cold.
QsaIndexPlaneSet allocate_index_plane_set(std::uint64_t blocks, int bits, bool leaf_host,
                                          bool coarse_enabled, bool coarse_host) {
    if (blocks == 0) {
        throw std::invalid_argument("QSA stream runtime: zero index block geometry");
    }
    QsaIndexPlaneSet planes;
    QsaIndexPlaneGuard guard{&planes};
    planes.keys_host = leaf_host;
    planes.scales_host = leaf_host;
    planes.coarse_host = coarse_host;
    const std::size_t per_block = bits == 0 ? (128U * 2U) : (bits == 4 ? 64U : 128U);
    if (blocks > std::numeric_limits<std::size_t>::max() / per_block)
        throw std::overflow_error("QSA stream runtime: index-key plane is too large");
    const std::size_t bytes = static_cast<std::size_t>(blocks) * per_block;
    if (leaf_host) {
        void* mapped = nullptr;
        if (cudaHostAlloc(&mapped, bytes, cudaHostAllocMapped) != cudaSuccess)
            throw std::runtime_error("QSA stream runtime: host index-key allocation failed");
        planes.keys = static_cast<std::uint8_t*>(mapped);
        std::memset(planes.keys, 0, bytes);
    } else {
        if (cudaMalloc(reinterpret_cast<void**>(&planes.keys), bytes) != cudaSuccess)
            throw std::runtime_error("QSA stream runtime: index-key allocation failed");
        if (cudaMemset(planes.keys, 0, bytes) != cudaSuccess)
            throw std::runtime_error("QSA stream runtime: index-key clear failed");
    }
    if (bits != 0) {
        if (blocks > std::numeric_limits<std::size_t>::max() / sizeof(float))
            throw std::overflow_error("QSA stream runtime: index-key scales are too large");
        const std::size_t scale_count =
            static_cast<std::size_t>(blocks) * (bits == 4 ? 4U : 1U);
        const std::size_t scale_bytes = scale_count * sizeof(float);
        if (leaf_host) {
            void* mapped = nullptr;
            if (cudaHostAlloc(&mapped, scale_bytes, cudaHostAllocMapped) != cudaSuccess)
                throw std::runtime_error(
                    "QSA stream runtime: host index-key scale allocation failed");
            planes.scales = static_cast<float*>(mapped);
            std::memset(planes.scales, 0, scale_bytes);
        } else {
            if (cudaMalloc(reinterpret_cast<void**>(&planes.scales), scale_bytes) != cudaSuccess)
                throw std::runtime_error("QSA stream runtime: index-key scale allocation failed");
            if (cudaMemset(planes.scales, 0, scale_bytes) != cudaSuccess)
                throw std::runtime_error("QSA stream runtime: index-key scale clear failed");
        }
    }
    if (coarse_enabled) {
        if (bits != 8 || (blocks & 3U) != 0)
            throw std::invalid_argument(
                "QSA stream runtime: coarse index needs int8 keys and blocks_per_row % 4 == 0");
        const std::uint64_t coarse_blocks = blocks / 4;
        if (coarse_blocks > std::numeric_limits<std::size_t>::max() / 128U)
            throw std::overflow_error("QSA stream runtime: coarse index plane is too large");
        const std::size_t coarse_bytes = static_cast<std::size_t>(coarse_blocks) * 128U;
        if (coarse_host) {
            void* mapped = nullptr;
            if (cudaHostAlloc(&mapped, coarse_bytes, cudaHostAllocMapped) != cudaSuccess)
                throw std::runtime_error("QSA stream runtime: coarse index host allocation failed");
            planes.coarse_keys = static_cast<std::uint8_t*>(mapped);
            std::memset(planes.coarse_keys, 0, coarse_bytes);
        } else {
            if (cudaMalloc(reinterpret_cast<void**>(&planes.coarse_keys), coarse_bytes) !=
                cudaSuccess)
                throw std::runtime_error("QSA stream runtime: coarse index allocation failed");
            if (cudaMemset(planes.coarse_keys, 0, coarse_bytes) != cudaSuccess)
                throw std::runtime_error("QSA stream runtime: coarse index clear failed");
        }
        const std::size_t coarse_scale_bytes =
            static_cast<std::size_t>(coarse_blocks) * sizeof(float);
        if (coarse_host) {
            void* mapped = nullptr;
            if (cudaHostAlloc(&mapped, coarse_scale_bytes, cudaHostAllocMapped) != cudaSuccess)
                throw std::runtime_error(
                    "QSA stream runtime: coarse index scale host allocation failed");
            planes.coarse_scales = static_cast<float*>(mapped);
            std::memset(planes.coarse_scales, 0, coarse_scale_bytes);
        } else {
            if (cudaMalloc(reinterpret_cast<void**>(&planes.coarse_scales), coarse_scale_bytes) !=
                cudaSuccess)
                throw std::runtime_error("QSA stream runtime: coarse index scale allocation failed");
            if (cudaMemset(planes.coarse_scales, 0, coarse_scale_bytes) != cudaSuccess)
                throw std::runtime_error("QSA stream runtime: coarse index scale clear failed");
        }
    }
    guard.planes = nullptr;
    return planes;
}

struct QsaIndexPlanePointers {
    std::uint8_t* keys = nullptr;
    float* scales = nullptr;
    std::uint8_t* coarse_keys = nullptr;
    float* coarse_scales = nullptr;
};

QsaIndexPlanePointers index_plane_pointers(const QsaStreamLayerRuntime& layer) noexcept {
    return {layer.index_keys, layer.index_key_scales, layer.index_coarse_keys,
            layer.index_coarse_scales};
}

QsaIndexPlanePointers index_plane_pointers(QsaIndexPlaneSet& planes) noexcept {
    return {planes.keys, planes.scales, planes.coarse_keys, planes.coarse_scales};
}

// One physical index row's worth of every plane a layer owns. Both sides are CUDA-visible, so a
// single cudaMemcpyDefault covers device->device and mapped-host<->device moves.
void copy_index_row_planes(int bits, std::int64_t blocks_per_row,
                           const QsaIndexPlanePointers& src, const QsaIndexPlanePointers& dst,
                           std::uint64_t src_row, std::uint64_t dst_row) {
    if (blocks_per_row <= 0) throw std::logic_error("QSA stream runtime: invalid index row stride");
    const std::uint64_t row_blocks = static_cast<std::uint64_t>(blocks_per_row);
    const std::size_t per_block = bits == 0 ? 256U : (bits == 4 ? 64U : 128U);
    const std::size_t scales_per_block = bits == 4 ? 4U : 1U;
    const auto copy = [](void* destination, const void* source, std::size_t bytes) {
        if (bytes == 0) return;
        if (cudaMemcpy(destination, source, bytes, cudaMemcpyDefault) != cudaSuccess)
            throw std::runtime_error("QSA stream runtime: index row migration copy failed");
    };
    if (src.keys != nullptr) {
        if (dst.keys == nullptr) throw std::logic_error("QSA stream runtime: missing leaf plane");
        copy(dst.keys + dst_row * row_blocks * per_block,
             src.keys + src_row * row_blocks * per_block,
             static_cast<std::size_t>(row_blocks) * per_block);
    }
    if (src.scales != nullptr) {
        if (dst.scales == nullptr)
            throw std::logic_error("QSA stream runtime: missing leaf scale plane");
        copy(dst.scales + dst_row * row_blocks * scales_per_block,
             src.scales + src_row * row_blocks * scales_per_block,
             static_cast<std::size_t>(row_blocks) * scales_per_block * sizeof(float));
    }
    if (src.coarse_keys != nullptr || src.coarse_scales != nullptr) {
        if ((row_blocks & 3U) != 0U)
            throw std::logic_error("QSA stream runtime: coarse index row is not 4-block aligned");
        const std::uint64_t coarse_blocks = row_blocks / 4U;
        if (src.coarse_keys != nullptr) {
            if (dst.coarse_keys == nullptr)
                throw std::logic_error("QSA stream runtime: missing coarse key plane");
            copy(dst.coarse_keys + dst_row * coarse_blocks * 128U,
                 src.coarse_keys + src_row * coarse_blocks * 128U,
                 static_cast<std::size_t>(coarse_blocks) * 128U);
        }
        if (src.coarse_scales != nullptr) {
            if (dst.coarse_scales == nullptr)
                throw std::logic_error("QSA stream runtime: missing coarse scale plane");
            copy(dst.coarse_scales + dst_row * coarse_blocks,
                 src.coarse_scales + src_row * coarse_blocks,
                 static_cast<std::size_t>(coarse_blocks) * sizeof(float));
        }
    }
}

void replace_index_planes(QsaStreamLayerRuntime& layer, QsaIndexPlaneSet& fresh) noexcept {
    // The fresh planes were allocated and migrated before this call; releasing the old planes is
    // the only remaining step. Placement flags are re-derived from the fresh allocation.
    if (layer.index_keys != nullptr)
        (void)(layer.index_keys_host ? cudaFreeHost(layer.index_keys) : cudaFree(layer.index_keys));
    if (layer.index_key_scales != nullptr)
        (void)(layer.index_key_scales_host ? cudaFreeHost(layer.index_key_scales)
                                           : cudaFree(layer.index_key_scales));
    if (layer.index_coarse_keys != nullptr)
        (void)(layer.index_coarse_host ? cudaFreeHost(layer.index_coarse_keys)
                                       : cudaFree(layer.index_coarse_keys));
    if (layer.index_coarse_scales != nullptr)
        (void)(layer.index_coarse_host ? cudaFreeHost(layer.index_coarse_scales)
                                       : cudaFree(layer.index_coarse_scales));
    layer.index_keys = fresh.keys;
    layer.index_key_scales = fresh.scales;
    layer.index_coarse_keys = fresh.coarse_keys;
    layer.index_coarse_scales = fresh.coarse_scales;
    layer.index_keys_host = fresh.keys_host;
    layer.index_key_scales_host = fresh.scales_host;
    layer.index_coarse_host = fresh.coarse_host;
    fresh.keys = nullptr;
    fresh.scales = nullptr;
    fresh.coarse_keys = nullptr;
    fresh.coarse_scales = nullptr;
}

} // namespace

QsaStreamLayerRuntime::QsaStreamLayerRuntime(std::uint64_t n_blocks, std::int32_t n_slots,
                                             std::uint64_t block_bytes, bool tiered,
                                             std::uint64_t tier_window_blocks,
                                             bool device_resident_mode,
                                             const ops::detail::qsa::KvStreamHostTier::SsdConfig* ssd,
                                             bool pageable_window,
                                             std::uint64_t index_n_blocks)
    : host(device_resident_mode || tiered
               ? nullptr
               : std::make_unique<ops::detail::qsa::KvStreamHostPool>(n_blocks, block_bytes)),
      host_tier(!device_resident_mode && tiered
                    ? std::make_unique<ops::detail::qsa::KvStreamHostTier>(n_blocks, block_bytes,
                                                                           tier_window_blocks,
                                                                           ssd, pageable_window)
                    : nullptr),
      state(std::make_unique<ops::detail::qsa::KvStreamDeviceState>(
          static_cast<std::int32_t>(n_blocks),
          device_resident_mode ? static_cast<std::int32_t>(n_blocks) : n_slots, block_bytes,
          !device_resident_mode)),
      device_resident(device_resident_mode) {
    const int bits = index_key_bits_enabled();
    index_key_bits = static_cast<std::uint8_t>(bits);
    const std::uint64_t index_blocks = index_n_blocks == 0 ? n_blocks : index_n_blocks;
    // The hierarchical path keeps only the superblock plane on the device; the full-resolution
    // leaf keys and their scales live in mapped host memory and are read by the refinement only
    // for its candidate blocks.
    const bool host_leaf = index_coarse_enabled() && index_leaf_host_enabled();
    const bool coarse_enabled = index_coarse_enabled();
    const bool coarse_host = coarse_enabled && index_coarse_host_enabled();
    QsaIndexPlaneSet planes =
        allocate_index_plane_set(index_blocks, bits, host_leaf, coarse_enabled, coarse_host);
    index_keys = planes.keys;
    index_key_scales = planes.scales;
    index_coarse_keys = planes.coarse_keys;
    index_coarse_scales = planes.coarse_scales;
    index_keys_host = planes.keys_host;
    index_key_scales_host = planes.scales_host;
    index_coarse_host = planes.coarse_host;
    planes.keys = nullptr;
    planes.scales = nullptr;
    planes.coarse_keys = nullptr;
    planes.coarse_scales = nullptr;
    if (index_coarse_host) {
        std::fprintf(stderr, "[qsa-stream] coarse_index_host=1 (mapped pinned host memory)\n");
        std::fflush(stderr);
    }
    if (device_resident) {
        // task-22 (A7 fallback): every 4-token block already owns its device slot; publish the
        // identity residency map before any streamed op can run against this layer.
        state->reset_identity(nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess)
            throw std::runtime_error(
                "QSA stream runtime: device-resident identity map init failed");
    }
}

QsaStreamLayerRuntime::~QsaStreamLayerRuntime() {
    if (index_keys != nullptr) (void)(index_keys_host ? cudaFreeHost(index_keys) : cudaFree(index_keys));
    if (index_key_scales != nullptr)
        (void)(index_key_scales_host ? cudaFreeHost(index_key_scales)
                                     : cudaFree(index_key_scales));
    if (index_coarse_keys != nullptr)
        (void)(index_coarse_host ? cudaFreeHost(index_coarse_keys) : cudaFree(index_coarse_keys));
    if (index_coarse_scales != nullptr)
        (void)(index_coarse_host ? cudaFreeHost(index_coarse_scales)
                                 : cudaFree(index_coarse_scales));
}

QsaStreamRuntime::QsaStreamRuntime(std::uint32_t indexed_layers, std::uint32_t max_context,
                                   std::int32_t kv_heads, KvCacheStorage storage,
                                   std::int32_t table_rows,
                                   std::uint32_t index_max_concurrency,
                                   std::uint32_t index_active_lanes) {
    if (!qsa_streamed_enabled(controller_mode(), max_context) || indexed_layers == 0) return;
    if (max_context == 0 || kv_heads <= 0 || table_rows <= 0)
        throw std::invalid_argument("QSA stream runtime: invalid cache geometry");
    if (storage != KvCacheStorage::BFloat16 &&
        storage != KvCacheStorage::RotatedInt4KeyInt4ValueGroup64)
        throw std::invalid_argument(
            "QSA stream runtime: streamed fork supports only bf16 and rk4v4 KV storage");

    // Default ceiling stays 262144; the opt-in NINFER_QSA_VISIBLE_TOKENS experiment extends the
    // same one-row block-id geometry up to 1M so the index/workspace architecture can be measured.
    const std::uint32_t visible_ceiling = ops::qsa_visible_token_ceiling();
    if (max_context > visible_ceiling) {
        throw std::invalid_argument(
            "QSA stream runtime: max_context exceeds the visible-token ceiling (" +
            std::to_string(max_context) + " > " + std::to_string(visible_ceiling) +
            "); set NINFER_QSA_VISIBLE_TOKENS up to 1048576 before requesting >262k context, "
            "otherwise block addressing would exceed the allocated index/host geometry");
    }
    const std::uint64_t visible_cap = max_context;
    blocks_per_row_ = static_cast<std::int64_t>((visible_cap + 3U) / 4U);
    block_bytes_ = ops::detail::qsa::sparse_gqa_stream_layout(storage, kv_heads).block_bytes;
    if (blocks_per_row_ <= 0 || block_bytes_ == 0) {
        blocks_per_row_ = 0;
        throw std::invalid_argument("QSA stream runtime: invalid stream block geometry");
    }
    if (table_rows > std::numeric_limits<std::int32_t>::max() / blocks_per_row_)
        blocks_per_row_ = 0;
    if (blocks_per_row_ == 0)
        throw std::overflow_error("QSA stream runtime: block-id capacity overflows I32");
    n_blocks_ = static_cast<std::int64_t>(table_rows) * blocks_per_row_;
    if (n_blocks_ > std::numeric_limits<std::int32_t>::max())
        throw std::overflow_error("QSA stream runtime: block-id capacity overflows I32");
    // R4b: physical index-plane geometry. index_rows_/index_blocks_ default to the historical full
    // table; the opt-in compact path derives them from the startup StateImage active base lanes.
    // The logical n_blocks_ (KV ids, slot tables, window/backing) is never reduced.
    index_rows_ = static_cast<std::uint64_t>(table_rows);
    index_blocks_ = static_cast<std::uint64_t>(n_blocks_);
    if (index_max_concurrency > 0 &&
        index_max_concurrency <= static_cast<std::uint32_t>(table_rows) &&
        table_rows % static_cast<std::int32_t>(index_max_concurrency) == 0) {
        index_max_concurrency_ = index_max_concurrency;
    }
    if (ops::detail::qsa::qsa_index_compact_rows_requested()) {
        // Coarse superblocks are addressed as compact_block >> 2; that row-local mapping only
        // holds when every row's block stride is itself a multiple of four.
        const bool coarse_alignment_ok =
            !(index_coarse_enabled() && index_key_bits_enabled() == 8 &&
              (static_cast<std::uint64_t>(blocks_per_row_) & 3ULL) != 0ULL);
        if (index_max_concurrency_ == 0 || index_active_lanes == 0 || !coarse_alignment_ok) {
            std::fprintf(stderr,
                         "[qsa-stream] compact_index=0 reason=no_valid_startup_lane_geometry "
                         "(index_max_concurrency=%u index_active_lanes=%u table_rows=%d "
                         "blocks_per_row=%lld coarse_alignment_ok=%d); "
                         "keeping full index rows\n",
                         index_max_concurrency, index_active_lanes, table_rows,
                         static_cast<long long>(blocks_per_row_), coarse_alignment_ok ? 1 : 0);
            std::fflush(stderr);
        } else {
            index_active_lanes_ = ops::detail::qsa::qsa_index_bucket_lanes(
                std::min(index_active_lanes, index_max_concurrency_), index_max_concurrency_);
            index_loop_passes_ =
                static_cast<std::uint32_t>(table_rows / index_max_concurrency_);
            index_rows_ = static_cast<std::uint64_t>(index_loop_passes_) * index_active_lanes_;
            index_blocks_ = index_rows_ * static_cast<std::uint64_t>(blocks_per_row_);
        }
    }
    if (index_compact_enabled()) {
        std::fprintf(stderr,
                     "[qsa-stream] compact_index=1 physical index rows=%llu/%llu "
                     "mapped_lanes(bucket)=%u max_concurrency=%u loop_passes=%u (state lane "
                     "changes resize the index rows through their own controlled paths)\n",
                     static_cast<unsigned long long>(index_rows_),
                     static_cast<unsigned long long>(static_cast<std::uint64_t>(table_rows)),
                     index_active_lanes_, index_max_concurrency_, index_loop_passes_);
        std::fflush(stderr);
    }

    // task-28 (three-tier design §3.1/§4): budget-aware residency selection. Explicit operator
    // envs win; per-mode policy caps the pinned window (performance may raise it within an
    // explicit pinned-RAM budget); n_slots may rise from the historical 32768 default toward the
    // visible demand as far as the VRAM slot budget allows, so a 262K single-row prefill can be
    // direct instead of falling back to the demand path, while C8-scale contexts keep the
    // demand + window path. The actual unified solver (task-33 TierBudgetPlan) can hand budgets
    // in through NINFER_QSA_SLOT_BUDGET_MIB / NINFER_QSA_PINNED_BUDGET_MIB; without them the VRAM
    // slot budget is derived from current device free minus reserve minus the 1024 MiB headroom.
    const auto controller = ninfer::controller_mode();
    const ops::detail::qsa::QsaTierMode tier_mode =
        controller == ControllerMode::Stable         ? ops::detail::qsa::QsaTierMode::Stable
        : controller == ControllerMode::Performance  ? ops::detail::qsa::QsaTierMode::Performance
                                                     : ops::detail::qsa::QsaTierMode::Auto;
    const std::uint64_t tier_reserve_bytes = env_mib_bytes("NINFER_QSA_TIER_RESERVE_MIB", 1300);
    std::uint64_t vram_slot_budget_bytes = env_mib_bytes("NINFER_QSA_SLOT_BUDGET_MIB", 0);
    if (vram_slot_budget_bytes == 0) {
        std::size_t free_bytes = 0, total_bytes = 0;
        if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess) {
            const std::uint64_t auto_reserve = tier_reserve_bytes + (1024ULL << 20);
            if (free_bytes > auto_reserve) vram_slot_budget_bytes = free_bytes - auto_reserve;
        } else {
            (void)cudaGetLastError(); // WDDM may report no free figure; then no raise happens.
        }
    }
    ops::detail::qsa::QsaResidencyPlanInputs residency_inputs;
    residency_inputs.n_blocks = n_blocks_;
    residency_inputs.blocks_per_row = blocks_per_row_;
    residency_inputs.block_bytes = block_bytes_;
    residency_inputs.layers = indexed_layers;
    residency_inputs.mode = tier_mode;
    residency_inputs.explicit_slots = env_positive("NINFER_QSA_STREAM_SLOTS");
    residency_inputs.explicit_window =
        static_cast<std::uint64_t>(env_positive("NINFER_QSA_HOST_TIER_WINDOW"));
    residency_inputs.mode_window_cap = static_cast<std::uint64_t>(
        ninfer::qsa_host_tier_window_cap(controller, static_cast<std::uint64_t>(n_blocks_)));
    residency_inputs.vram_budget_bytes = vram_slot_budget_bytes;
    residency_inputs.pinned_budget_bytes = env_mib_bytes("NINFER_QSA_PINNED_BUDGET_MIB", 0);
    const auto residency = ops::detail::qsa::qsa_plan_stream_residency(residency_inputs);
    n_slots_ = static_cast<std::int32_t>(residency.slots);
    {
        const char* mode_name = tier_mode == ops::detail::qsa::QsaTierMode::Stable
                                    ? "stable"
                                : tier_mode == ops::detail::qsa::QsaTierMode::Performance
                                    ? "performance"
                                    : "auto";
        std::fprintf(stderr,
                     "[qsa-tier-plan] mode=%s slots=%lld slots_source=%s slots_mib=%.1f "
                     "visible_need_blocks=%lld slots_cover_visible=%d window=%llu "
                     "window_source=%s window_mib=%.1f vram_budget_mib=%.1f "
                     "pinned_budget_mib=%.1f reserve_mib=%.1f demand_expected=%d\n",
                     mode_name, static_cast<long long>(residency.slots),
                     residency.slots_source,
                     static_cast<double>(residency.slots_bytes) / 1048576.0,
                     static_cast<long long>(residency.visible_need),
                     residency.slots_cover_visible ? 1 : 0,
                     static_cast<unsigned long long>(residency.window_blocks),
                     residency.window_source,
                     static_cast<double>(residency.window_bytes) / 1048576.0,
                     static_cast<double>(vram_slot_budget_bytes) / 1048576.0,
                     static_cast<double>(residency_inputs.pinned_budget_bytes) / 1048576.0,
                     static_cast<double>(tier_reserve_bytes) / 1048576.0,
                     residency.slots_cover_visible ? 0 : 1);
        std::fflush(stderr);
    }
    storage_ = storage;
    kv_heads_ = kv_heads;
    const int index_bits = index_key_bits_enabled();

    // task-37: unified SSD-tier startup GC runs before any backing file is planned or created.
    (void)ninfer::runtime::run_ssd_tier_startup_gc();

    layers_.reserve(indexed_layers);
    const bool host_tiered = env_positive("NINFER_QSA_HOST_TIER") > 0;
    const auto residency_policy = ops::detail::qsa::kv_stream_residency_policy_from_env();
    // task-37: total-logical SSD admission for the file-backed host tier (all layers at once)
    // before the first layer creates its file. The per-layer constructor no longer checks its
    // own file: with sparse backing that check would see the same free space for every layer.
    ops::detail::qsa::KvStreamHostTier::SsdConfig ssd_config;
    const ops::detail::qsa::KvStreamHostTier::SsdConfig* ssd_config_ptr = nullptr;
    if (host_tiered && !residency_policy.use_device_resident_from_start()) {
        const auto plan = ops::detail::qsa::plan_kv_stream_host_tier_backing(
            static_cast<std::uint64_t>(n_blocks_), block_bytes_, indexed_layers);
        ssd_dir_ = plan.directory;
        ssd_requested_bytes_ = plan.requested_bytes;
        ssd_headroom_bytes_ = plan.headroom_bytes;
        ssd_free_known_ = plan.free_known;
        ssd_free_bytes_ = plan.free_bytes;
        ssd_dir_source_ = plan.dir_source;
        ssd_plan_reason_ = plan.reason;
        ssd_spill_reserved_bytes_ = plan.spill_reserved ? plan.spill_reserved_bytes : 0;
        if (plan.requested) {
            if (!plan.ok) {
                throw std::runtime_error(plan.detail.empty()
                                             ? "QSA stream runtime: SSD backing admission failed"
                                             : plan.detail);
            }
            ssd_config.preplanned = true;
            ssd_config.directory = plan.directory;
            ssd_config.sparse_requested = plan.sparse_requested;
            ssd_config.dir_source = plan.dir_source;
            ssd_config_ptr = &ssd_config;
            std::fprintf(stderr,
                         "[tier-plan] ssd store=qsa dir=%s dir_source=%s free_known=%d "
                         "free_mib=%.1f headroom_mib=%.0f usable_mib=%.1f qsa_req_mib=%.1f "
                         "qsa_grant_mib=%.1f reason=%s sparse_req=%d spill_reserved_mib=%.1f\n",
                         plan.directory.c_str(),
                         ninfer::runtime::ssd_dir_source_name(plan.dir_source),
                         plan.free_known ? 1 : 0,
                         static_cast<double>(plan.free_bytes) / 1048576.0,
                         static_cast<double>(plan.headroom_bytes) / 1048576.0,
                         static_cast<double>(plan.usable_bytes) / 1048576.0,
                         static_cast<double>(plan.requested_bytes) / 1048576.0,
                         static_cast<double>(plan.granted_bytes) / 1048576.0,
                         ninfer::runtime::ssd_reason_name(plan.reason),
                         plan.sparse_requested ? 1 : 0,
                         static_cast<double>(ssd_spill_reserved_bytes_) / 1048576.0);
            std::fflush(stderr);
        }
    }
    std::uint64_t attempt_window = residency.window_blocks;
    // task-22 (port of Strata 71d0c1038 A7 part 3, #10942): when the OS/driver refuses to pin the
    // host copy of the streamed KV (cudaHostAllocMapped / mapped slot table / mapped resolver
    // control block), the runtime used to abort startup. Retry once with the KV fully resident in
    // device slots instead: n_slots = n_blocks, every block owns its slot (identity residency
    // map), no host pool, no host tier, no pinned control block. Only attempted when it can help
    // and the operator has not pinned the geometry:
    //   * NINFER_QSA_DEVICE_RESIDENT=1      forces the device-resident mode from the start;
    //   * NINFER_QSA_HOST_PIN_FALLBACK=0    disables the automatic retry (default on);
    //   * explicit NINFER_QSA_STREAM_SLOTS / NINFER_QSA_HOST_TIER_WINDOW win: no silent override.
    // A failed retry (e.g. the device cannot hold every block resident) rethrows the original
    // pin-refusal error with the retry failure appended.
    // task-42 (A7 Layer 2): pageable-window host tier. When the pinned window allocation or its
    // UVA registration is refused, the window-shrink ladder is tried first; at its floor the
    // layer is rebuilt with a pageable host window + device mirror (same window/slot-table/backing
    // semantics) before the all-VRAM device-resident retry. Explicit operator envs win:
    // NINFER_QSA_HOST_TIER_PAGEABLE=1 forces the pageable mode from the start; =0/off disables the
    // automatic fallback; NINFER_QSA_HOST_PIN_FALLBACK=0 or an explicit slot/window geometry keep
    // the historical no-auto-fallback behavior.
    const auto pageable_policy = ops::detail::qsa::kv_stream_pageable_policy_from_env();
    // task-42 (A7 Layer 3 hook): an automatic Program replan (non-streamed paged KV) is only
    // hinted when no explicit operator storage/geometry env was set.
    const bool auto_replan_allowed = ops::detail::qsa::qsa_stream_auto_replan_allowed_from_env();
    bool pin_fallback_pending = false;
    bool pageable_active = false;
    std::string pin_failure;
    const auto build_pageable_layers = [&](std::uint64_t window, std::string* error) {
        layers_.clear();
        layers_.reserve(indexed_layers);
        try {
            for (std::uint32_t layer = 0; layer < indexed_layers; ++layer) {
                layers_.push_back(std::make_unique<QsaStreamLayerRuntime>(
                    static_cast<std::uint64_t>(n_blocks_), n_slots_, block_bytes_, host_tiered,
                    window, false, ssd_config_ptr, true, index_blocks_));
            }
            return true;
        } catch (const std::exception& e) {
            layers_.clear();
            if (error != nullptr) *error = e.what();
            return false;
        }
    };
    if (!residency_policy.use_device_resident_from_start()) {
        if (host_tiered && pageable_policy.forced) {
            std::string pageable_error;
            if (!build_pageable_layers(attempt_window, &pageable_error)) {
                throw QsaStreamTierUnavailable(
                    "QSA stream runtime: NINFER_QSA_HOST_TIER_PAGEABLE=1 pageable host tier "
                    "failed: " +
                        pageable_error,
                    false);
            }
            pageable_active = true;
            std::fprintf(stderr,
                         "[qsa-stream] host-tier pageable=1 reason=env_override window=%llu "
                         "window_mib=%.1f mirror_mib=%.1f layers=%u\n",
                         static_cast<unsigned long long>(attempt_window),
                         static_cast<double>(attempt_window) * static_cast<double>(block_bytes_) *
                             static_cast<double>(indexed_layers) / 1048576.0,
                         static_cast<double>(attempt_window) * static_cast<double>(block_bytes_) *
                             static_cast<double>(indexed_layers) / 1048576.0,
                         indexed_layers);
            std::fflush(stderr);
        } else
        for (std::uint32_t layer = 0; layer < indexed_layers; ++layer) {
            for (;;) {
                try {
                    layers_.push_back(std::make_unique<QsaStreamLayerRuntime>(
                        static_cast<std::uint64_t>(n_blocks_), n_slots_, block_bytes_, host_tiered,
                        attempt_window, false, ssd_config_ptr, false, index_blocks_));
                    break;
                } catch (const std::exception& error) {
                    // A smaller pinned window cannot fix a backing-store (directory/free-space) or
                    // host temp-path failure; report it directly instead of retrying the same
                    // geometry twice with misleading "retrying with window=..." lines.
                    const std::string what = error.what();
                    const bool pin_refused =
                        dynamic_cast<const ops::detail::qsa::KvStreamHostPinRefused*>(&error) !=
                        nullptr;
                    const bool window_floor =
                        !host_tiered ||
                        attempt_window <= ops::detail::qsa::kQsaTierWindowFloorBlocks;
                    if (pin_refused && window_floor) {
                        // The window-halving retries are exhausted (or there was no host tier).
                        // Layer 2 first: retry every layer with the pageable-window tier at the
                        // same (floor) window when the policy permits it. It preserves n_slots and
                        // the current (ladder-reduced) window, so an operator-pinned slot count /
                        // window does not by itself block it; only explicit pageable=0 /
                        // HOST_PIN_FALLBACK=0 (or the forced modes) do.
                        std::string pageable_failure;
                        if (host_tiered &&
                            pageable_policy.auto_fallback_allowed(residency_policy)) {
                            std::fprintf(stderr,
                                         "[qsa-stream] host-tier pinned window refused at "
                                         "window=%llu on layer=%u (%s); retrying with pageable/file "
                                         "host tier (window=%llu)\n",
                                         static_cast<unsigned long long>(attempt_window), layer,
                                         what.c_str(),
                                         static_cast<unsigned long long>(attempt_window));
                            std::fflush(stderr);
                            std::string pageable_error;
                            if (build_pageable_layers(attempt_window, &pageable_error)) {
                                pageable_active = true;
                                std::fprintf(stderr,
                                             "[qsa-stream] host-tier pageable=1 "
                                             "reason=pin_refused window=%llu window_mib=%.1f "
                                             "mirror_mib=%.1f layers=%u\n",
                                             static_cast<unsigned long long>(attempt_window),
                                             static_cast<double>(attempt_window) *
                                                 static_cast<double>(block_bytes_) *
                                                 static_cast<double>(indexed_layers) / 1048576.0,
                                             static_cast<double>(attempt_window) *
                                                 static_cast<double>(block_bytes_) *
                                                 static_cast<double>(indexed_layers) / 1048576.0,
                                             indexed_layers);
                                std::fflush(stderr);
                                break;
                            }
                            pageable_failure = pageable_error;
                            std::fprintf(stderr,
                                         "[qsa-stream] host-tier pageable fallback failed (%s); %s\n",
                                         pageable_error.c_str(),
                                         residency_policy.allow_pin_fallback()
                                             ? "continuing with the A7 device-resident retry"
                                             : "no automatic device-resident retry allowed "
                                               "(explicit geometry or HOST_PIN_FALLBACK=0)");
                            std::fflush(stderr);
                        }
                        // Layer 3 hook: the all-VRAM device-resident retry replaces n_slots with
                        // n_blocks, so it stays gated by allow_pin_fallback() (no explicit
                        // geometry, no HOST_PIN_FALLBACK=0).
                        if (residency_policy.allow_pin_fallback()) {
                            pin_fallback_pending = true;
                            pin_failure = what +
                                          (pageable_failure.empty()
                                               ? std::string()
                                               : "; pageable fallback failed: " + pageable_failure);
                            break;
                        }
                        if (!pageable_failure.empty()) {
                            // Every permitted in-runtime fallback failed: surface the typed error
                            // so the Program planner can replan as non-streamed paged KV when the
                            // operator env allows it.
                            throw QsaStreamTierUnavailable(
                                what + "; pageable fallback failed: " + pageable_failure,
                                auto_replan_allowed);
                        }
                        // Pageable disabled/not attempted and device-resident not allowed: keep
                        // the original pin-refusal error.
                        throw;
                    }
                    if (!host_tiered ||
                        attempt_window <= ops::detail::qsa::kQsaTierWindowFloorBlocks ||
                        what.find("backing") != std::string::npos ||
                        what.find("temp directory") != std::string::npos)
                        throw;
                    const std::uint64_t next = next_tier_window(attempt_window);
                    std::fprintf(stderr,
                                 "[qsa-stream] host-tier window=%llu failed on layer=%u (%s); "
                                 "retrying with window=%llu\n",
                                 static_cast<unsigned long long>(attempt_window), layer,
                                 error.what(), static_cast<unsigned long long>(next));
                    std::fflush(stderr);
                    attempt_window = next;
                }
            }
            if (pin_fallback_pending || pageable_active) break;
        }
    }
    if (!pageable_active &&
        (residency_policy.use_device_resident_from_start() || pin_fallback_pending)) {
        layers_.clear();
        const std::uint64_t resident_bytes = ops::detail::qsa::kv_stream_device_resident_bytes(
            static_cast<std::uint64_t>(n_blocks_), block_bytes_, indexed_layers);
        // A7 layered fallback (three-tier design §3.1): the all-VRAM device-resident KV retry is
        // only allowed when the VRAM budget can hold every block resident while keeping the
        // reserve band (default 1300 MiB). Forced NINFER_QSA_DEVICE_RESIDENT=1 is the explicit
        // operator override and attempts the allocation directly. With C8 262K (~21.8 GiB) or a
        // tight 4090 scene the check fails and the caller sees the pin error plus the reason;
        // the Program-level replan to non-streamed paged KV (host KV + SSD spill) is the next
        // layer and lives in model_instance.cpp (outside this module; see the design doc patch).
        if (!residency_policy.use_device_resident_from_start()) {
            const char* deny_reason = nullptr;
            std::uint64_t free_bytes_now = 0;
            if (residency_policy.device_resident_disabled) {
                deny_reason = "disabled by NINFER_QSA_DEVICE_RESIDENT=0";
            } else {
                std::size_t free_bytes = 0, total_bytes = 0;
                if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess) {
                    free_bytes_now = static_cast<std::uint64_t>(free_bytes);
                    if (!ops::detail::qsa::qsa_device_resident_fits(
                            resident_bytes, free_bytes_now, tier_reserve_bytes))
                        deny_reason = "VRAM budget";
                } else {
                    (void)cudaGetLastError();
                    deny_reason = "device free memory unavailable";
                }
            }
            if (deny_reason != nullptr) {
                throw QsaStreamTierUnavailable(
                    "QSA stream runtime: host pin refused (" + pin_failure +
                    "); device-resident KV needs " +
                    std::to_string(resident_bytes / 1048576ULL) + " MiB + " +
                    std::to_string(tier_reserve_bytes / 1048576ULL) + " MiB reserve, free " +
                    std::to_string(free_bytes_now / 1048576ULL) + " MiB; all-VRAM fallback denied (" +
                    deny_reason + "). Use the demand+window host tier, or replan to non-streamed "
                    "paged KV (host KV + SSD spill) at the Program planning layer",
                    auto_replan_allowed);
            }
        }
        std::fprintf(stderr,
                     "[qsa-stream] %s; retrying with KV fully resident in device slots: "
                     "n_slots=n_blocks=%lld layers=%u slot_bytes_mib=%.1f\n",
                     pin_fallback_pending ? "KV host pin refused (A7 fallback)"
                                          : "NINFER_QSA_DEVICE_RESIDENT forced",
                     static_cast<long long>(n_blocks_), indexed_layers,
                     static_cast<double>(resident_bytes) / 1048576.0);
        std::fflush(stderr);
        try {
            for (std::uint32_t layer = 0; layer < indexed_layers; ++layer) {
                layers_.push_back(std::make_unique<QsaStreamLayerRuntime>(
                    static_cast<std::uint64_t>(n_blocks_),
                    static_cast<std::int32_t>(n_blocks_), block_bytes_, false, 0, true, nullptr,
                    false, index_blocks_));
            }
        } catch (const std::exception& error) {
            layers_.clear();
            throw QsaStreamTierUnavailable(
                "QSA stream runtime: device-resident KV retry failed: " +
                std::string(error.what()) +
                    (pin_fallback_pending ? " (host pin failure: " + pin_failure + ")" : ""),
                pin_fallback_pending && auto_replan_allowed);
        }
        n_slots_ = static_cast<std::int32_t>(n_blocks_);
        device_resident_ = true;
    }
    if (pageable_active) {
        pageable_host_tier_ = true;
        ops::detail::qsa::qsa_tier_stats_add(
            ops::detail::qsa::qsa_tier_counters().pageable_tier_layers, indexed_layers);
        if (!pageable_policy.forced) {
            ops::detail::qsa::qsa_tier_stats_add(
                ops::detail::qsa::qsa_tier_counters().pageable_fallbacks);
        }
    }
    std::fprintf(stderr,
                 "[qsa-stream] layers=%u blocks_per_row=%lld n_blocks=%lld n_slots=%d "
                 "block_bytes=%llu host_tiered=%d host_total_mib=%.1f slots_total_mib=%.1f "
                 "index_total_mib=%.1f index_rows=%llu/%llu mapped_lanes=%u max_concurrency=%u "
                 "compact=%d window_mode=%s\n",
                 indexed_layers, static_cast<long long>(blocks_per_row_),
                 static_cast<long long>(n_blocks_), n_slots_,
                 static_cast<unsigned long long>(block_bytes_),
                 (host_tiered && !device_resident_) ? 1 : 0,
                 double(indexed_layers) * double(n_blocks_) * double(block_bytes_) / 1048576.0,
                 double(indexed_layers) * double(n_slots_) * double(block_bytes_) / 1048576.0,
                 double(indexed_layers) * double(index_blocks_) *
                     (index_bits == 0 ? 256.0 : (index_bits == 4 ? 80.0 : 132.0)) /
                     1048576.0,
                 static_cast<unsigned long long>(index_rows_),
                 static_cast<unsigned long long>(static_cast<std::uint64_t>(table_rows)),
                 index_active_lanes_, index_max_concurrency_, index_compact_enabled() ? 1 : 0,
                 pageable_host_tier_ ? "pageable" : (device_resident_ ? "device-resident" : "default"));
    const bool coarse_index = index_coarse_enabled() && index_bits == 8;
    if (coarse_index)
        std::fprintf(stderr,
                     "[qsa-stream] coarse_index_total_mib=%.1f superblock_leaf_blocks=4\n",
                     double(indexed_layers) * double(index_blocks_ / 4) * 132.0 / 1048576.0);
    if (coarse_index && index_leaf_host_enabled())
        std::fprintf(stderr,
                     "[qsa-stream] leaf_index_host=1 mapped_pinned_leaf_mib=%.1f\n",
                     double(indexed_layers) * double(index_blocks_) * 132.0 / 1048576.0);
    if (coarse_index) {
        // task-68 diagnostics: make the index-plane placement explicit for prefill/decode
        // attribution. Host-mapped leaf/coarse planes are read by the streamed indexer/refine
        // kernels (and written by prepare) over PCIe; device planes use VRAM instead.
        std::fprintf(stderr,
                     "[qsa-stream] index_planes leaf=%s coarse=%s (host=mapped pinned UVA over "
                     "PCIe; device=VRAM; leaf_host_env=%d coarse_host_env=%d)\n",
                     index_leaf_host_enabled() ? "host" : "device",
                     index_coarse_host_enabled() ? "host" : "device",
                     index_leaf_host_enabled() ? 1 : 0, index_coarse_host_enabled() ? 1 : 0);
    }
    if (host_tiered && !device_resident_) {
        const auto mode = ninfer::controller_mode();
        const auto policy = ninfer::qsa_host_tier_policy(mode);
        std::fprintf(stderr,
                     "[qsa-policy] controller=%s window_cap=%llu large_cap=%llu "
                     "demand=%d batch_blocks=%u\n",
                     ninfer::controller_mode_name(mode),
                     static_cast<unsigned long long>(policy.window_cap_blocks),
                     static_cast<unsigned long long>(policy.large_geometry_window_cap_blocks),
                     policy.demand_paging ? 1 : 0, policy.pager_batch_blocks);
        if (!layers_.empty() && layers_.front() != nullptr && layers_.front()->host_tier != nullptr) {
            const auto capacity = qsa_stream_capacity();
            const auto& tier0 = *layers_.front()->host_tier;
            // Totals across every indexed layer's pinned window (same unit as slot_table_mib /
            // leaf_host_mib / coarse_host_mib below): each layer owns window_blocks * block_bytes.
            const double window_min_mib =
                double(indexed_layers) * double(capacity.window_blocks_min) *
                double(block_bytes_) / 1048576.0;
            const double window_max_mib =
                double(indexed_layers) * double(capacity.window_blocks_max) *
                double(block_bytes_) / 1048576.0;
            const double slot_table_mib =
                double(indexed_layers) * double(n_blocks_) * double(sizeof(std::int32_t)) /
                1048576.0;
            const bool coarse_host_planes =
                coarse_index && index_coarse_host_enabled();
            const bool leaf_host_planes =
                coarse_index && index_leaf_host_enabled();
            const double leaf_host_mib =
                leaf_host_planes
                    ? double(indexed_layers) * double(index_blocks_) * 132.0 / 1048576.0
                    : 0.0;
            const double coarse_host_mib =
                coarse_host_planes
                    ? double(indexed_layers) * double(index_blocks_ / 4) * 132.0 / 1048576.0
                    : 0.0;
            // Pinned host authority is bounded: working window + mapped slot table + optional
            // host index planes (the 42.5 GiB backing is a disk mapping whose resident pages are
            // reclaimable OS page cache, not locked RAM). task-42: in the pageable-window tier the
            // window and slot table are ordinary RAM + device mirrors and are reported separately
            // (pageable_window_mib / pageable_slot_table_mib); pinned_host_total_mib then counts
            // only the still-pinned host index planes.
            const bool tier_pageable = tier0.pageable_window();
            const double pinned_window_max_mib = tier_pageable ? 0.0 : window_max_mib;
            const double pinned_slot_table_mib = tier_pageable ? 0.0 : slot_table_mib;
            const double pinned_host_total_mib =
                pinned_window_max_mib + pinned_slot_table_mib + leaf_host_mib + coarse_host_mib;
            std::fprintf(stderr,
                         "[qsa-stream] host_tier window_blocks=%llu..%llu pinned_window_mib=%.1f.."
                         "%.1f slot_table_mib=%.1f leaf_host_mib=%.1f coarse_host_mib=%.1f "
                         "pinned_host_total_mib=%.1f backing=%s window_mode=%s "
                         "pageable_window_mib=%.1f pageable_slot_table_mib=%.1f",
                         static_cast<unsigned long long>(capacity.window_blocks_min),
                         static_cast<unsigned long long>(capacity.window_blocks_max),
                         tier_pageable ? 0.0 : window_min_mib, pinned_window_max_mib,
                         slot_table_mib, leaf_host_mib, coarse_host_mib, pinned_host_total_mib,
                         tier0.backing_is_file() ? "file" : "ram",
                         tier_pageable ? "pageable" : "pinned",
                         tier_pageable ? window_max_mib : 0.0,
                         tier_pageable ? slot_table_mib : 0.0);
            if (tier0.backing_is_file())
                std::fprintf(stderr, " path=%s", tier0.backing_file_path().c_str());
            if (tier0.backing_is_ssd_file()) {
                std::fprintf(stderr,
                             " sparse=%d grow=%s dir_source=%s qsa_logical_mib=%.1f free_mib=%.1f",
                             tier0.backing_sparse() ? 1 : 0,
                             ninfer::runtime::ssd_growth_mode_name(
                                 tier0.ssd_stats().growth_mode),
                             ninfer::runtime::ssd_dir_source_name(ssd_dir_source_),
                             static_cast<double>(tier0.ssd_logical_capacity_bytes()) *
                                 static_cast<double>(indexed_layers) / 1048576.0,
                             ssd_free_known_
                                 ? static_cast<double>(ssd_free_bytes_) / 1048576.0
                                 : -1.0);
            }
            std::fprintf(stderr, "\n");
#ifdef _WIN32
            log_host_physical_memory(pinned_host_total_mib);
#endif
        }
    }
    std::fflush(stderr);
    {
        // QSA streamed allocations live outside the persistent KV/StateImage layout the startup
        // planner prices. Report the plane size and the driver's reported free count: on this card
        // the count is 0 for both thrashing and healthy runs, so it is a record, not a verdict.
        std::size_t free_device = 0, total_device = 0;
        if (cudaMemGetInfo(&free_device, &total_device) == cudaSuccess) {
            const std::uint64_t nb = static_cast<std::uint64_t>(n_blocks_);
            const std::uint64_t ns = static_cast<std::uint64_t>(n_slots_);
            const std::uint64_t index_unit = index_bits == 0
                                                 ? (128ULL * 2ULL)
                                                 : (index_bits == 4 ? (64ULL + 16ULL)
                                                                    : (128ULL + 4ULL));
            const std::uint64_t index_nb = index_blocks_;
            const std::uint64_t coarse_unit =
                coarse_index ? (index_nb / 4ULL) * (128ULL + 4ULL) : 0ULL;
            const std::uint64_t leaf_unit =
                (coarse_index && index_leaf_host_enabled()) ? 0ULL : index_nb * index_unit;
            const std::uint64_t per_layer = leaf_unit + coarse_unit + ns * block_bytes_ +
                                            nb * (2ULL * 4ULL) + ns * (3ULL * 4ULL);
            const std::uint64_t streamed_bytes = per_layer * indexed_layers;
            std::fprintf(stderr,
                         "[qsa-stream] streamed_device_mib=%.1f free_after_mib=%.1f"
                         " (weights and runtime already resident)\n",
                         static_cast<double>(streamed_bytes) / 1048576.0,
                         static_cast<double>(free_device) / 1048576.0);
            std::fflush(stderr);
            // NINFER_MIN_FREE_AFTER_MIB: the measured WDDM slow state (prefill ~409 tok/s with
            // host 0.0% windows, 10-minute TTFT for a 262k batch) appears at a few hundred MiB of
            // free VRAM; a run at 586 MiB still fell into it, and one at 155 MiB did so on the
            // current build. 600-700 is the campaign's working margin, not a guarantee. The engine
            // cannot give device memory back after the pools are built, so this is a guard: warn,
            // and with NINFER_MIN_FREE_AFTER_MIB_STRICT=1 fail startup before a request stalls.
            const char* min_free_text = std::getenv("NINFER_MIN_FREE_AFTER_MIB");
            if (min_free_text != nullptr && *min_free_text != '\0') {
                const double min_free = std::atof(min_free_text);
                const double free_mib = static_cast<double>(free_device) / 1048576.0;
                if (min_free > 0.0 && free_mib < min_free) {
                    std::fprintf(stderr,
                                 "[wddm-guard] free_after_mib=%.1f < NINFER_MIN_FREE_AFTER_MIB=%.1f"
                                 " | measured slow-state range: prefill ~409 tok/s, common 0.0%% "
                                 "host windows, many-second hang lines. Tighten the scene: "
                                 "NINFER_EXPERT_CACHE_MB=15700, NINFER_QSA_STREAM_SLOTS=49152, "
                                 "NINFER_STATE_IMAGE_DEVICE_SLOTS=1, or keep another CUDA process "
                                 "off the card. NINFER_MIN_FREE_AFTER_MIB_STRICT=1 fails startup.\n",
                                 free_mib, min_free);
                    std::fflush(stderr);
                    if (std::getenv("NINFER_MIN_FREE_AFTER_MIB_STRICT") != nullptr) {
                        throw std::runtime_error(
                            "WDDM free-memory guard: free_after_mib below NINFER_MIN_FREE_AFTER_MIB");
                    }
                }
            }
        }
    }
    // KvStreamDeviceState's constructor resets its map on the default stream. Do not let graph
    // capture or the compute stream race that first reset.
    if (cudaDeviceSynchronize() != cudaSuccess)
        throw std::runtime_error("QSA stream runtime: initial map reset failed");
    // task-45 (A7 Layer 3 deterministic test hook): NINFER_QSA_TEST_FORCE_REPLAN=1. Parsed once
    // per process (and only used after every runtime fallback has already succeeded). When set,
    // throw the typed Layer-3 signal with replan_allowed=true so the Program planner's
    // non-streamed paged-KV replan path can be exercised on GPU without a real pin/budget
    // failure. The hook is a test override: replan_allowed is true regardless of explicit operator
    // envs (the Program catch handler only checks replan_allowed()). Off by default.
    static const bool qsa_test_force_replan = [] {
        return ops::detail::qsa::kv_stream_test_force_replan_from_env();
    }();
    if (qsa_test_force_replan) {
        const char* first_mode =
            device_resident_ ? "device-resident"
                             : (pageable_host_tier_ ? "pageable"
                                                    : (host_tiered ? "pinned-host-tier" : "host-pool"));
        std::fprintf(stderr,
                     "[qsa-stream] test_hook=NINFER_QSA_TEST_FORCE_REPLAN first_attempt_mode=%s "
                     "layers=%u n_slots=%d: throwing QsaStreamTierUnavailable(replan_allowed=1) "
                     "for deterministic Layer-3 replan\n",
                     first_mode, indexed_layers, n_slots_);
        std::fflush(stderr);
        throw QsaStreamTierUnavailable(
            std::string("QSA stream runtime: NINFER_QSA_TEST_FORCE_REPLAN=1 forced Layer-3 replan "
                        "after all runtime fallbacks succeeded (test hook; simulated pin/budget "
                        "exhaustion); first_attempt_mode=") +
                first_mode,
            true);
    }
}

QsaStreamRuntime::~QsaStreamRuntime() = default;

QsaStreamRuntime::CapacitySnapshot QsaStreamRuntime::qsa_stream_capacity(
    std::uint32_t active_base_slots, std::uint32_t loop_passes) const noexcept {
    CapacitySnapshot out;
    if (layers_.empty()) return out;
    out.slots = n_slots_;
    out.table_rows = table_rows();
    out.n_blocks = static_cast<std::uint64_t>(n_blocks_);
    out.block_bytes = block_bytes_;
    out.layers = static_cast<std::uint32_t>(layers_.size());
    out.window_blocks_min = std::numeric_limits<std::uint64_t>::max();
    out.window_blocks_max = 0;
    out.index_rows = index_rows_;
    out.index_active_lanes = index_active_lanes_;
    out.index_max_concurrency = index_max_concurrency_;
    out.index_loop_passes = index_loop_passes_;
    for (const auto& layer : layers_) {
        if (layer == nullptr) continue;
        // task-102/R3/R4b: index plane bytes per layer from the ACTUAL allocated index blocks
        // (compact active rows when enabled, full table otherwise). Leaf and coarse planes each
        // carry keys+scales and share their host/device placement flag.
        const auto& l = *layer;
        const std::size_t blocks = static_cast<std::size_t>(index_blocks_);
        const std::size_t per_block =
            l.index_key_bits == 0 ? 256U : (l.index_key_bits == 4 ? 64U : 128U);
        std::size_t leaf_bytes = 0;
        if (l.index_keys != nullptr) leaf_bytes += blocks * per_block;
        if (l.index_key_scales != nullptr) {
            const std::size_t scales_per_block = l.index_key_bits == 4 ? 4U : 1U;
            leaf_bytes += blocks * scales_per_block * sizeof(float);
        }
        std::size_t coarse_bytes = 0;
        if (l.index_coarse_keys != nullptr) coarse_bytes += (blocks / 4U) * 128U;
        if (l.index_coarse_scales != nullptr) coarse_bytes += (blocks / 4U) * sizeof(float);
        out.index_leaf_bytes += leaf_bytes;
        out.index_coarse_bytes += coarse_bytes;
        if (l.index_keys_host) {
            out.index_host_bytes += leaf_bytes;
        } else {
            out.index_device_bytes += leaf_bytes;
        }
        if (l.index_coarse_host) {
            out.index_host_bytes += coarse_bytes;
        } else {
            out.index_device_bytes += coarse_bytes;
        }
        if (layer == nullptr || layer->host_tier == nullptr) continue;
        const std::uint64_t window = layer->host_tier->window_blocks();
        out.window_blocks_min = std::min(out.window_blocks_min, window);
        out.window_blocks_max = std::max(out.window_blocks_max, window);
    }
    if (out.window_blocks_max == 0) out.window_blocks_min = 0;
    const std::uint64_t passes = loop_passes == 0 ? 1ULL : static_cast<std::uint64_t>(loop_passes);
    const std::uint64_t lanes =
        active_base_slots == 0
            ? out.table_rows
            : std::min<std::uint64_t>(active_base_slots, out.table_rows);
    out.active_table_rows = std::min<std::uint64_t>(out.table_rows, lanes * passes);
    return out;
}

ninfer::runtime::SsdStoreStats QsaStreamRuntime::ssd_stats() const {
    ninfer::runtime::SsdStoreStats out;
    out.store = ninfer::runtime::SsdStoreKind::qsa_backing;
    out.dir = ssd_dir_;
    out.dir_source = ssd_dir_source_;
    out.requested_capacity_bytes = ssd_requested_bytes_;
    out.free_known = ssd_free_known_;
    out.free_bytes = ssd_free_bytes_;
    out.refusal = ssd_plan_reason_;
    bool first = true;
    bool all_sparse = true;
    for (const auto& layer : layers_) {
        if (layer == nullptr || layer->host_tier == nullptr) { continue; }
        const ninfer::runtime::SsdStoreStats layer_stats = layer->host_tier->ssd_stats();
        if (layer_stats.logical_capacity_bytes == 0 && !layer_stats.enabled) { continue; }
        if (first) {
            out.dir = layer_stats.dir;
            out.path = layer_stats.path;
            out.dir_source = layer_stats.dir_source;
            out.growth_mode = layer_stats.growth_mode;
            if (layer_stats.free_known) {
                out.free_known = true;
                out.free_bytes = layer_stats.free_bytes;
            }
            first = false;
        }
        out.enabled = true;
        out.file_created = out.file_created || layer_stats.file_created;
        all_sparse = all_sparse && layer_stats.sparse;
        out.logical_capacity_bytes += layer_stats.logical_capacity_bytes;
        out.allocated_bytes += layer_stats.allocated_bytes;
        out.written_bytes += layer_stats.written_bytes;
        out.refusal_count += layer_stats.refusal_count;
        if (layer_stats.refusal != ninfer::runtime::SsdReason::none &&
            out.refusal == ninfer::runtime::SsdReason::none) {
            out.refusal = layer_stats.refusal;
        }
    }
    out.sparse = out.enabled && all_sparse;
    return out;
}

ninfer::runtime::SsdCounters QsaStreamRuntime::ssd_counters() const {
    ninfer::runtime::SsdCounters out;
    for (const auto& layer : layers_) {
        if (layer == nullptr || layer->host_tier == nullptr) { continue; }
        const ninfer::runtime::SsdCounters layer_counters = layer->host_tier->ssd_counters();
        out.qsa_backing_reads += layer_counters.qsa_backing_reads;
        out.qsa_backing_writes += layer_counters.qsa_backing_writes;
        out.qsa_backing_bytes_read += layer_counters.qsa_backing_bytes_read;
        out.qsa_backing_bytes_written += layer_counters.qsa_backing_bytes_written;
        out.qsa_backing_grow_refusals += layer_counters.qsa_backing_grow_refusals;
    }
    return out;
}

QsaStreamRuntime::CapacitySnapshot
QsaStreamRuntime::resize_capacity(std::int32_t new_slots, std::uint64_t new_window_blocks) {
    if (!enabled()) throw std::logic_error("QSA stream runtime: resize on a disabled runtime");
    if (device_resident_) {
        // task-22 (A7): device-resident KV has an identity residency map and no host window;
        // changing the slot count or window would break that contract.
        if (new_slots == 0 && new_window_blocks == 0) return qsa_stream_capacity();
        throw std::logic_error(
            "QSA stream runtime: device-resident KV keeps every block in its own slot; resize is "
            "not supported in this mode");
    }
    if (new_slots < 0 || new_slots > n_blocks_)
        throw std::invalid_argument("QSA stream runtime: slot target out of range");
    const std::size_t layer_count = layers_.size();
    if (new_slots == 0 && new_window_blocks == 0) return qsa_stream_capacity();
    if (new_window_blocks > static_cast<std::uint64_t>(n_blocks_))
        new_window_blocks = static_cast<std::uint64_t>(n_blocks_);
    const CapacitySnapshot before = qsa_stream_capacity();

    // Idle contract: the device can still be executing kernels that read the old window or the
    // old device slots. Drain it before anything is freed or replaced. (Each window resize also
    // synchronizes; doing it here covers the slots-only path and the state destructors below.)
    if (cudaDeviceSynchronize() != cudaSuccess)
        throw std::runtime_error("QSA stream runtime: resize device synchronize failed");
    const bool resize_debug = [] {
        const char* v = std::getenv("NINFER_QSA_RESIZE_DEBUG");
        return v != nullptr && *v != '\0' && std::strcmp(v, "0") != 0;
    }();
    const auto free_mib = [] {
        std::size_t free_bytes = 0, total_bytes = 0;
        if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) return -1.0;
        return static_cast<double>(free_bytes) / 1048576.0;
    };
    if (resize_debug) {
        std::fprintf(stderr, "[qsa-stream] resize debug free_before=%.1f MiB\n", free_mib());
    }

    // Window rebuilds are individually atomic but the runtime is not: if layer k fails, put the
    // earlier layers back to their previous window so the layer set never holds two policies.
    // Windows are rebuilt before the device states: a pinned-host allocation does not enter
    // cudaMemGetInfo, and a failed window step then leaves the device slot pool untouched.
    std::vector<std::pair<std::uint32_t, std::uint64_t>> resized_windows;
    if (new_window_blocks != 0) {
        try {
            for (std::uint32_t i = 0; i < static_cast<std::uint32_t>(layer_count); ++i) {
                auto& layer = *layers_[i];
                if (layer.host_tier == nullptr) continue;
                const std::uint64_t before = layer.host_tier->window_blocks();
                if (before == new_window_blocks) continue;
                (void)layer.host_tier->resize_window(new_window_blocks);
                resized_windows.emplace_back(i, before);
            }
        } catch (...) {
            for (auto it = resized_windows.rbegin(); it != resized_windows.rend(); ++it) {
                try {
                    (void)layers_[it->first]->host_tier->resize_window(it->second);
                } catch (...) {
                    std::fprintf(stderr,
                                 "[qsa-stream] resize rollback failed on layer=%u to window=%llu\n",
                                 it->first, static_cast<unsigned long long>(it->second));
                }
            }
            throw;
        }
    }
    if (resize_debug) {
        std::fprintf(stderr, "[qsa-stream] resize debug free_after_window=%.1f MiB\n", free_mib());
    }

    // task-87: replace the device-slot states ONE LAYER AT A TIME (allocate the new state, swap,
    // destroy the old state immediately). The cudaMemGetInfo peak is then the net slot delta plus
    // one old layer instead of the whole new slot pool (16384->32768: ~374 MiB instead of 1020 MiB).
    // A failure on layer k rolls the already-swapped layers back to the old slot count (cold,
    // rebuilt states; the resize already discards the residency map by design) and restores the
    // resized windows, so the runtime never holds two slot geometries under one n_slots_.
    const std::int32_t old_slots = n_slots_;
    std::vector<std::uint32_t> swapped_layers;
    const bool slots_changed = new_slots != 0 && new_slots != old_slots;
    if (slots_changed) {
        swapped_layers.reserve(layer_count);
        try {
            for (std::uint32_t i = 0; i < static_cast<std::uint32_t>(layer_count); ++i) {
                auto replacement = std::make_unique<ops::detail::qsa::KvStreamDeviceState>(
                    static_cast<std::int32_t>(n_blocks_), new_slots, block_bytes_);
                layers_[i]->state = std::move(replacement); // destroys the layer's old state here
                swapped_layers.push_back(i);
            }
        } catch (...) {
            for (auto it = swapped_layers.rbegin(); it != swapped_layers.rend(); ++it) {
                try {
                    // Release the larger replacement first so the smaller old geometry can be
                    // rebuilt under the same OOM: holding both would repeat the failed peak.
                    layers_[*it]->state.reset();
                    auto restored = std::make_unique<ops::detail::qsa::KvStreamDeviceState>(
                        static_cast<std::int32_t>(n_blocks_), old_slots, block_bytes_);
                    layers_[*it]->state = std::move(restored);
                } catch (...) {
                    std::fprintf(stderr,
                                 "[qsa-stream] resize rollback failed on layer=%u to slots=%d\n",
                                 *it, old_slots);
                }
            }
            for (auto it = resized_windows.rbegin(); it != resized_windows.rend(); ++it) {
                try {
                    (void)layers_[it->first]->host_tier->resize_window(it->second);
                } catch (...) {
                    std::fprintf(stderr,
                                 "[qsa-stream] resize rollback failed on layer=%u to window=%llu\n",
                                 it->first, static_cast<unsigned long long>(it->second));
                }
            }
            throw;
        }
        n_slots_ = new_slots;
    } else if (!resized_windows.empty()) {
        // task-92/R1: a window-only resize leaves the device slot capacity unchanged, but the
        // host window's pinned-slot layout changed. The device residency map must not keep
        // serving blocks from slots uploaded against the old window layout: put every layer's
        // map back to cold (the post-resize cudaDeviceSynchronize below makes the reset visible).
        // The host window/backing preserved and flushed by resize_window stays authoritative; the
        // resolver re-uploads on demand.
        reset_replay_state(nullptr);
    }
    // KvStreamDeviceState's constructor resets its map on the default stream; make that visible
    // before any streamed op can run against the rebuilt state (same reason as the ctor's fence).
    if (cudaDeviceSynchronize() != cudaSuccess)
        throw std::runtime_error("QSA stream runtime: post-resize device synchronize failed");
    if (resize_debug) {
        std::fprintf(stderr, "[qsa-stream] resize debug free_after=%.1f MiB\n", free_mib());
    }
    const auto after = qsa_stream_capacity();
    std::fprintf(stderr,
                 "[qsa-stream] runtime resize: slots %d -> %d, window %llu-%llu -> %llu-%llu "
                 "(layers=%zu)\n",
                 before.slots, after.slots,
                 static_cast<unsigned long long>(before.window_blocks_min),
                 static_cast<unsigned long long>(before.window_blocks_max),
                 static_cast<unsigned long long>(after.window_blocks_min),
                 static_cast<unsigned long long>(after.window_blocks_max), layer_count);
    std::fflush(stderr);
    return after;
}

QsaStreamRuntime::CapacitySnapshot
QsaStreamRuntime::resize_index_rows(std::uint32_t active_lanes) {
    if (!enabled())
        throw std::logic_error("QSA stream runtime: index resize on a disabled runtime");
    if (!index_compact_enabled()) return qsa_stream_capacity();
    if (index_max_concurrency_ == 0 || index_active_lanes_ == 0 || active_lanes == 0 ||
        active_lanes > index_max_concurrency_) {
        throw std::invalid_argument(
            "QSA stream runtime: index active lane target out of range");
    }
    // R4b bucket policy: the mapped lane capacity is next_power_of_two(active) clamped to
    // max_concurrency. Same bucket => identical row geometry, mapping and pointers: no work.
    const std::uint32_t requested_active_lanes = active_lanes;
    const std::uint32_t target_bucket = ops::detail::qsa::qsa_index_bucket_lanes(
        active_lanes, index_max_concurrency_);
    if (target_bucket == index_active_lanes_) return qsa_stream_capacity();

    const std::uint32_t old_active = index_active_lanes_;
    const std::uint32_t new_active = target_bucket;
    const std::uint64_t passes = static_cast<std::uint64_t>(index_loop_passes_);
    const std::uint64_t old_rows = index_rows_;
    const std::uint64_t new_rows = passes * static_cast<std::uint64_t>(new_active);
    const std::uint64_t old_blocks = index_blocks_;
    const std::uint64_t new_blocks =
        new_rows * static_cast<std::uint64_t>(blocks_per_row_);
    if (new_blocks > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max()))
        throw std::overflow_error("QSA stream runtime: compact index block id overflows I32");

    // Controlled-window contract: StateImage lane changes call this from their own
    // execution/queue-locked quiescent or idle window with captured graphs released; drain anything
    // still queued so no kernel can observe a freed index page during the per-layer swaps.
    if (cudaDeviceSynchronize() != cudaSuccess)
        throw std::runtime_error("QSA stream runtime: index resize synchronize failed");

    const std::uint32_t common_lanes = std::min(old_active, new_active);
    const auto migrate = [&](int bits, const QsaIndexPlanePointers& src,
                             const QsaIndexPlanePointers& dst, std::uint32_t src_active,
                             std::uint32_t dst_active) {
        for (std::uint64_t pass = 0; pass < passes; ++pass) {
            for (std::uint32_t lane = 0; lane < common_lanes; ++lane) {
                const std::uint64_t src_row =
                    pass * static_cast<std::uint64_t>(src_active) + lane;
                const std::uint64_t dst_row =
                    pass * static_cast<std::uint64_t>(dst_active) + lane;
                copy_index_row_planes(bits, blocks_per_row_, src, dst, src_row, dst_row);
            }
        }
    };

    std::vector<std::uint32_t> swapped;
    swapped.reserve(layers_.size());
    try {
        for (std::uint32_t i = 0; i < layers_.size(); ++i) {
            auto& layer = *layers_[i];
            const bool coarse_enabled =
                layer.index_coarse_keys != nullptr || layer.index_coarse_scales != nullptr;
            // Allocate the replacement first (old planes stay live), migrate the overlap, then
            // swap and free the old layer immediately: the peak is T(new) + one old layer.
            QsaIndexPlaneSet fresh = allocate_index_plane_set(
                new_blocks, layer.index_key_bits, layer.index_keys_host, coarse_enabled,
                layer.index_coarse_host);
            QsaIndexPlaneGuard guard{&fresh};
            migrate(layer.index_key_bits, index_plane_pointers(layer), index_plane_pointers(fresh),
                    old_active, new_active);
            replace_index_planes(layer, fresh);
            guard.planes = nullptr;
            swapped.push_back(i);
        }
    } catch (...) {
        // Best-effort reverse migration for the layers already swapped to the new geometry. The
        // failing layer never swapped (its fresh planes are freed by the guard), and the runtime's
        // published index geometry below is not updated on this path.
        for (auto it = swapped.rbegin(); it != swapped.rend(); ++it) {
            const std::uint32_t i = *it;
            auto& layer = *layers_[i];
            try {
                const bool coarse_enabled =
                    layer.index_coarse_keys != nullptr || layer.index_coarse_scales != nullptr;
                QsaIndexPlaneSet restored = allocate_index_plane_set(
                    old_blocks, layer.index_key_bits, layer.index_keys_host, coarse_enabled,
                    layer.index_coarse_host);
                QsaIndexPlaneGuard guard{&restored};
                migrate(layer.index_key_bits, index_plane_pointers(layer),
                        index_plane_pointers(restored), new_active, old_active);
                replace_index_planes(layer, restored);
                guard.planes = nullptr;
            } catch (const std::exception& rollback_error) {
                std::fprintf(stderr,
                             "[qsa-stream] index resize rollback failed on layer=%u to rows=%llu: "
                             "%s\n",
                             i, static_cast<unsigned long long>(old_rows),
                             rollback_error.what());
            } catch (...) {
                std::fprintf(stderr,
                             "[qsa-stream] index resize rollback failed on layer=%u to rows=%llu\n",
                             i, static_cast<unsigned long long>(old_rows));
            }
        }
        std::fflush(stderr);
        throw;
    }
    index_rows_ = new_rows;
    index_blocks_ = new_blocks;
    index_active_lanes_ = new_active;
    if (cudaDeviceSynchronize() != cudaSuccess)
        throw std::runtime_error("QSA stream runtime: post-index-resize synchronize failed");
    std::fprintf(stderr,
                 "[qsa-stream] runtime index resize: rows %llu -> %llu, mapped_lanes(bucket) %u -> "
                 "%u (requested_active_lanes=%u max_concurrency=%u loop_passes=%llu layers=%zu)\n",
                 static_cast<unsigned long long>(old_rows),
                 static_cast<unsigned long long>(new_rows), old_active, new_active,
                 requested_active_lanes, index_max_concurrency_,
                 static_cast<unsigned long long>(passes), layers_.size());
    std::fflush(stderr);
    return qsa_stream_capacity(index_active_lanes_, index_loop_passes_);
}

bool QsaStreamRuntime::drop_host_tier_window_mappings() {
    bool dropped = true;
    for (std::size_t i = 0; i < layers_.size(); ++i) {
        auto& layer = layers_[i];
        if (layer == nullptr || layer->host_tier == nullptr) { continue; }
        // task-57: per-layer non-throwing drop. A sparse SSD growth refusal (flush_all ->
        // reserve_backing_growth) leaves this layer's mapped window and dirty blocks intact; the
        // other layers still flush and drop their mappings. Report false so the graph recapture
        // path stays eager instead of capturing against a window it could not empty.
        if (!layer->host_tier->try_drop_window_mappings()) {
            std::fprintf(stderr,
                         "[qsa-stream] drop_host_tier_window_mappings refused layer=%zu: sparse "
                         "SSD backing growth refused; window mapping kept, remaining layers "
                         "continue\n",
                         i);
            std::fflush(stderr);
            dropped = false;
        }
    }
    return dropped;
}



void QsaStreamRuntime::reset_replay_state(cudaStream_t stream) {
    for (const auto& layer : layers_) {
        if (layer == nullptr || layer->state == nullptr) { continue; }
        if (layer->device_resident) {
            // task-22 (A7): the identity map is the device-resident residency contract; a cold
            // reset would turn every block into a host-fallback read.
            layer->state->reset_identity(stream);
        } else {
            layer->state->reset(stream);
        }
    }
}

namespace {
constexpr std::size_t replay_snap_aligned(std::size_t value) noexcept {
    return (value + 15U) & ~std::size_t{15};
}
void replay_snap_copy(void* destination, const void* source, std::size_t bytes,
                      cudaStream_t stream, const char* what) {
    if (bytes == 0) { return; }
    if (cudaMemcpyAsync(destination, source, bytes, cudaMemcpyDeviceToDevice, stream) !=
        cudaSuccess) {
        throw std::runtime_error(std::string("QSA stream replay snapshot copy failed: ") + what);
    }
}
} // namespace

std::size_t QsaStreamRuntime::replay_snapshot_bytes() const noexcept {
    std::size_t total = 0;
    for (const auto& layer : layers_) {
        if (layer == nullptr || layer->state == nullptr) { continue; }
        const auto map = layer->state->map();
        const std::size_t blocks = static_cast<std::size_t>(map.n_blocks) * sizeof(std::int32_t);
        const std::size_t slots  = static_cast<std::size_t>(map.n_slots) * sizeof(std::int32_t);
        const std::size_t payload = static_cast<std::size_t>(map.n_slots) * layer->state->block_bytes();
        total = replay_snap_aligned(total + blocks);
        total = replay_snap_aligned(total + blocks);
        total = replay_snap_aligned(total + slots);
        total = replay_snap_aligned(total + slots);
        total = replay_snap_aligned(total + slots);
        total = replay_snap_aligned(total + 8U * sizeof(std::int32_t));
        total = replay_snap_aligned(total + slots);
        total = replay_snap_aligned(total + slots);
        total = replay_snap_aligned(total + payload);
    }
    return total;
}

void QsaStreamRuntime::copy_replay_snapshot_to(void* destination, cudaStream_t stream) const {
    auto* out = static_cast<std::byte*>(destination);
    std::size_t offset = 0;
    for (const auto& layer : layers_) {
        if (layer == nullptr || layer->state == nullptr) { continue; }
        const auto map = layer->state->map();
        const std::size_t blocks = static_cast<std::size_t>(map.n_blocks) * sizeof(std::int32_t);
        const std::size_t slots  = static_cast<std::size_t>(map.n_slots) * sizeof(std::int32_t);
        const std::size_t payload =
            static_cast<std::size_t>(map.n_slots) * layer->state->block_bytes();
        const std::pair<void*, std::size_t> arrays[] = {
            {map.page_table, blocks}, {map.seen_stamp, blocks},
            {map.slot_block, slots},  {map.slot_ref, slots},
            {map.slot_stamp, slots},  {map.ctl, 8U * sizeof(std::int32_t)},
            {map.miss_block, slots},  {map.miss_slot, slots},
            {layer->state->slots(), payload},
        };
        for (const auto& [pointer, bytes] : arrays) {
            replay_snap_copy(out + offset, pointer, bytes, stream, "snapshot");
            offset = replay_snap_aligned(offset + bytes);
        }
    }
}

void QsaStreamRuntime::copy_replay_snapshot_from(const void* source, cudaStream_t stream) {
    const auto* in = static_cast<const std::byte*>(source);
    std::size_t offset = 0;
    for (const auto& layer : layers_) {
        if (layer == nullptr || layer->state == nullptr) { continue; }
        const auto map = layer->state->map();
        const std::size_t blocks = static_cast<std::size_t>(map.n_blocks) * sizeof(std::int32_t);
        const std::size_t slots  = static_cast<std::size_t>(map.n_slots) * sizeof(std::int32_t);
        const std::size_t payload =
            static_cast<std::size_t>(map.n_slots) * layer->state->block_bytes();
        const std::pair<void*, std::size_t> arrays[] = {
            {map.page_table, blocks}, {map.seen_stamp, blocks},
            {map.slot_block, slots},  {map.slot_ref, slots},
            {map.slot_stamp, slots},  {map.ctl, 8U * sizeof(std::int32_t)},
            {map.miss_block, slots},  {map.miss_slot, slots},
            {layer->state->slots(), payload},
        };
        for (const auto& [pointer, bytes] : arrays) {
            replay_snap_copy(pointer, in + offset, bytes, stream, "restore");
            offset = replay_snap_aligned(offset + bytes);
        }
    }
}


namespace {
struct IndexPlane {
    void* pointer;
    std::size_t bytes;
};
template <class Fn>
void visit_index_planes(const QsaStreamRuntime& runtime, Fn&& visit) {
    // R4b: debug snapshots cover the ACTUAL allocated index planes (compact rows when enabled), so a
    // snapshot buffer created under one active-lane geometry must not be restored into another.
    const auto blocks = static_cast<std::size_t>(runtime.index_blocks());
    for (std::uint32_t index = 0; index < runtime.layers(); ++index) {
        const auto& layer = runtime.layer(index);
        const int bits = layer.index_key_bits;
        if (layer.index_keys != nullptr) {
            const std::size_t per_block = bits == 0 ? 256U : (bits == 4 ? 64U : 128U);
            visit(IndexPlane{layer.index_keys, blocks * per_block});
        }
        if (layer.index_key_scales != nullptr) {
            const std::size_t scale_count = blocks * (bits == 4 ? 4U : 1U);
            visit(IndexPlane{layer.index_key_scales, scale_count * sizeof(float)});
        }
        if (layer.index_coarse_keys != nullptr) {
            visit(IndexPlane{layer.index_coarse_keys, (blocks / 4U) * 128U});
        }
        if (layer.index_coarse_scales != nullptr) {
            visit(IndexPlane{layer.index_coarse_scales, (blocks / 4U) * sizeof(float)});
        }
    }
}
std::size_t index_snap_aligned(std::size_t value) noexcept {
    return (value + 15U) & ~std::size_t{15};
}
void index_snap_copy(void* destination, const void* source, std::size_t bytes,
                     cudaStream_t stream) {
    if (bytes == 0 || destination == nullptr || source == nullptr) { return; }
    if (cudaMemcpyAsync(destination, source, bytes, cudaMemcpyDefault, stream) != cudaSuccess) {
        throw std::runtime_error("QSA index snapshot copy failed");
    }
}
} // namespace

std::size_t QsaStreamRuntime::index_snapshot_bytes() const noexcept {
    std::size_t total = 0;
    visit_index_planes(*this, [&](const IndexPlane& plane) {
        total = index_snap_aligned(total + plane.bytes);
    });
    return total;
}

void QsaStreamRuntime::copy_index_snapshot_to(void* destination, cudaStream_t stream) const {
    auto* out = static_cast<std::byte*>(destination);
    std::size_t offset = 0;
    visit_index_planes(*this, [&](const IndexPlane& plane) {
        index_snap_copy(out + offset, plane.pointer, plane.bytes, stream);
        offset = index_snap_aligned(offset + plane.bytes);
    });
}

void QsaStreamRuntime::copy_index_snapshot_from(const void* source, cudaStream_t stream) {
    const auto* in = static_cast<const std::byte*>(source);
    std::size_t offset = 0;
    visit_index_planes(*this, [&](const IndexPlane& plane) {
        index_snap_copy(plane.pointer, in + offset, plane.bytes, stream);
        offset = index_snap_aligned(offset + plane.bytes);
    });
}

namespace {
// One layer's slice of the per-row checkpoint index plane. Mirrors visit_index_planes' order and
// 16-byte alignment, but only for `blocks` blocks of one table row.
std::size_t checkpoint_index_layer_bytes(const QsaStreamLayerRuntime& layer,
                                         std::uint32_t blocks) noexcept {
    const int bits = layer.index_key_bits;
    const std::size_t per_block = bits == 0 ? 256U : (bits == 4 ? 64U : 128U);
    const std::size_t scales_per_block = bits == 4 ? 4U : 1U;
    const std::size_t coarse = (static_cast<std::size_t>(blocks) + 3U) / 4U;
    std::size_t total = 0;
    if (layer.index_keys != nullptr) {
        total = index_snap_aligned(total + static_cast<std::size_t>(blocks) * per_block);
    }
    if (layer.index_key_scales != nullptr) {
        total = index_snap_aligned(total + static_cast<std::size_t>(blocks) *
                                                   scales_per_block * sizeof(float));
    }
    if (layer.index_coarse_keys != nullptr) {
        total = index_snap_aligned(total + coarse * 128U);
    }
    if (layer.index_coarse_scales != nullptr) {
        total = index_snap_aligned(total + coarse * sizeof(float));
    }
    return total;
}

void checkpoint_index_copy(void* destination, const void* source, std::size_t bytes,
                           cudaStream_t stream) {
    if (bytes == 0) { return; }
    if (cudaMemcpyAsync(destination, source, bytes, cudaMemcpyDefault, stream) != cudaSuccess) {
        throw std::runtime_error("QSA checkpoint row index copy failed");
    }
}
} // namespace

std::size_t QsaStreamRuntime::checkpoint_row_kv_bytes(std::uint32_t blocks) const noexcept {
    return static_cast<std::size_t>(layers_.size()) * static_cast<std::size_t>(blocks) *
           static_cast<std::size_t>(block_bytes_);
}

std::size_t QsaStreamRuntime::checkpoint_row_index_bytes(std::uint32_t blocks) const noexcept {
    std::size_t total = 0;
    for (const auto& layer : layers_) {
        if (layer == nullptr) { continue; }
        total += checkpoint_index_layer_bytes(*layer, blocks);
    }
    return total;
}

void QsaStreamRuntime::copy_checkpoint_row_kv_to(std::uint32_t row, std::uint32_t blocks,
                                                 void* destination) {
    if (!enabled() || blocks > static_cast<std::uint32_t>(blocks_per_row_) ||
        static_cast<std::uint64_t>(row) >= table_rows()) {
        throw std::out_of_range("QSA checkpoint row: block count or row is out of range");
    }
    auto* out = static_cast<std::byte*>(destination);
    const std::size_t base =
        static_cast<std::size_t>(row) * static_cast<std::size_t>(blocks_per_row_);
    for (const auto& layer : layers_) {
        for (std::uint32_t g = 0; g < blocks; ++g) {
            const std::uint64_t global = base + g;
            if (layer->device_resident) {
                // task-22 (A7): the device slot payload is the only authority (identity map:
                // slot = global block).
                if (cudaMemcpy(out, layer->state->slots() + global * block_bytes_,
                               static_cast<std::size_t>(block_bytes_), cudaMemcpyDeviceToHost) !=
                    cudaSuccess)
                    throw std::runtime_error(
                        "QSA checkpoint row: device-resident KV copy failed");
            } else {
                const std::byte* source = nullptr;
                if (layer->host_tier) {
                    // The pinned window may hold the only up-to-date copy of this block.
                    layer->host_tier->flush_block(global);
                    source =
                        reinterpret_cast<const std::byte*>(layer->host_tier->backing_block(global));
                } else if (layer->host) {
                    source = reinterpret_cast<const std::byte*>(layer->host->block(global));
                } else {
                    throw std::logic_error("QSA checkpoint row: layer has no host authority");
                }
                std::memcpy(out, source, static_cast<std::size_t>(block_bytes_));
            }
            out += block_bytes_;
        }
    }
}

void QsaStreamRuntime::copy_checkpoint_row_kv_from(std::uint32_t row, std::uint32_t blocks,
                                                   const void* source) {
    if (!enabled() || blocks > static_cast<std::uint32_t>(blocks_per_row_) ||
        static_cast<std::uint64_t>(row) >= table_rows()) {
        throw std::out_of_range("QSA checkpoint row: block count or row is out of range");
    }
    const auto* in = static_cast<const std::byte*>(source);
    const std::size_t base =
        static_cast<std::size_t>(row) * static_cast<std::size_t>(blocks_per_row_);
    for (const auto& layer : layers_) {
        for (std::uint32_t g = 0; g < blocks; ++g) {
            const std::uint64_t global = base + g;
            if (layer->device_resident) {
                if (cudaMemcpy(layer->state->slots() + global * block_bytes_, in,
                               static_cast<std::size_t>(block_bytes_), cudaMemcpyHostToDevice) !=
                    cudaSuccess)
                    throw std::runtime_error(
                        "QSA checkpoint row: device-resident KV restore failed");
            } else if (layer->host_tier) {
                // Backing is the authority; write_backing_block also refreshes the pinned window
                // when this global is currently mapped.
                layer->host_tier->write_backing_block(
                    global, reinterpret_cast<const std::uint8_t*>(in));
            } else if (layer->host) {
                std::memcpy(layer->host->block(global), in,
                            static_cast<std::size_t>(block_bytes_));
            } else {
                throw std::logic_error("QSA checkpoint row: layer has no host authority");
            }
            in += block_bytes_;
        }
    }
}

void QsaStreamRuntime::copy_checkpoint_row_index_to(std::uint32_t row, std::uint32_t blocks,
                                                    void* destination,
                                                    cudaStream_t stream) const {
    if (!enabled() || blocks > static_cast<std::uint32_t>(blocks_per_row_) ||
        static_cast<std::uint64_t>(row) >= table_rows()) {
        throw std::out_of_range("QSA checkpoint row: block count or row is out of range");
    }
    auto* out = static_cast<std::byte*>(destination);
    std::uint64_t base64 = 0;
    if (!ops::detail::qsa::qsa_index_row_base(row, table_rows(), index_max_concurrency_,
                                              index_active_lanes_, blocks_per_row_, base64)) {
        throw std::out_of_range(
            "QSA checkpoint row: logical row names an inactive compact-index lane");
    }
    // Checkpoint rows stay in the logical external format; only the runtime-internal plane offset
    // uses the compact physical row.
    const std::size_t base = static_cast<std::size_t>(base64);
    if ((base & 3U) != 0U) {
        throw std::logic_error("QSA checkpoint row: coarse index base is not 4-block aligned");
    }
    const std::size_t coarse_base = base / 4U;
    const std::size_t coarse_count = (static_cast<std::size_t>(blocks) + 3U) / 4U;
    std::size_t offset = 0;
    for (const auto& layer : layers_) {
        const int bits = layer->index_key_bits;
        const std::size_t per_block = bits == 0 ? 256U : (bits == 4 ? 64U : 128U);
        const std::size_t scales_per_block = bits == 4 ? 4U : 1U;
        const std::size_t leaf_bytes = static_cast<std::size_t>(blocks) * per_block;
        const std::size_t scale_bytes =
            static_cast<std::size_t>(blocks) * scales_per_block * sizeof(float);
        if (layer->index_keys != nullptr) {
            checkpoint_index_copy(out + offset, layer->index_keys + base * per_block, leaf_bytes,
                                  stream);
            offset = index_snap_aligned(offset + leaf_bytes);
        }
        if (layer->index_key_scales != nullptr) {
            checkpoint_index_copy(out + offset, layer->index_key_scales + base * scales_per_block,
                                  scale_bytes, stream);
            offset = index_snap_aligned(offset + scale_bytes);
        }
        if (layer->index_coarse_keys != nullptr) {
            checkpoint_index_copy(out + offset, layer->index_coarse_keys + coarse_base * 128U,
                                  coarse_count * 128U, stream);
            offset = index_snap_aligned(offset + coarse_count * 128U);
        }
        if (layer->index_coarse_scales != nullptr) {
            checkpoint_index_copy(out + offset, layer->index_coarse_scales + coarse_base,
                                  coarse_count * sizeof(float), stream);
            offset = index_snap_aligned(offset + coarse_count * sizeof(float));
        }
    }
}

void QsaStreamRuntime::copy_checkpoint_row_index_from(std::uint32_t row, std::uint32_t blocks,
                                                      const void* source, cudaStream_t stream) {
    if (!enabled() || blocks > static_cast<std::uint32_t>(blocks_per_row_) ||
        static_cast<std::uint64_t>(row) >= table_rows()) {
        throw std::out_of_range("QSA checkpoint row: block count or row is out of range");
    }
    const auto* in = static_cast<const std::byte*>(source);
    std::uint64_t base64 = 0;
    if (!ops::detail::qsa::qsa_index_row_base(row, table_rows(), index_max_concurrency_,
                                              index_active_lanes_, blocks_per_row_, base64)) {
        throw std::out_of_range(
            "QSA checkpoint row: logical row names an inactive compact-index lane");
    }
    const std::size_t base = static_cast<std::size_t>(base64);
    if ((base & 3U) != 0U) {
        throw std::logic_error("QSA checkpoint row: coarse index base is not 4-block aligned");
    }
    const std::size_t coarse_base = base / 4U;
    const std::size_t coarse_count = (static_cast<std::size_t>(blocks) + 3U) / 4U;
    std::size_t offset = 0;
    for (const auto& layer : layers_) {
        const int bits = layer->index_key_bits;
        const std::size_t per_block = bits == 0 ? 256U : (bits == 4 ? 64U : 128U);
        const std::size_t scales_per_block = bits == 4 ? 4U : 1U;
        const std::size_t leaf_bytes = static_cast<std::size_t>(blocks) * per_block;
        const std::size_t scale_bytes =
            static_cast<std::size_t>(blocks) * scales_per_block * sizeof(float);
        if (layer->index_keys != nullptr) {
            checkpoint_index_copy(layer->index_keys + base * per_block, in + offset, leaf_bytes,
                                  stream);
            offset = index_snap_aligned(offset + leaf_bytes);
        }
        if (layer->index_key_scales != nullptr) {
            checkpoint_index_copy(layer->index_key_scales + base * scales_per_block,
                                  in + offset, scale_bytes, stream);
            offset = index_snap_aligned(offset + scale_bytes);
        }
        if (layer->index_coarse_keys != nullptr) {
            checkpoint_index_copy(layer->index_coarse_keys + coarse_base * 128U, in + offset,
                                  coarse_count * 128U, stream);
            offset = index_snap_aligned(offset + coarse_count * 128U);
        }
        if (layer->index_coarse_scales != nullptr) {
            checkpoint_index_copy(layer->index_coarse_scales + coarse_base, in + offset,
                                  coarse_count * sizeof(float), stream);
            offset = index_snap_aligned(offset + coarse_count * sizeof(float));
        }
    }
}

QsaStreamLayerRuntime& QsaStreamRuntime::layer(std::uint32_t index) {
    if (index >= layers_.size()) throw std::out_of_range("QSA stream runtime: layer index");
    return *layers_[index];
}

const QsaStreamLayerRuntime& QsaStreamRuntime::layer(std::uint32_t index) const {
    if (index >= layers_.size()) throw std::out_of_range("QSA stream runtime: layer index");
    return *layers_[index];
}

bool qsa_stream_tree_commit(QsaStreamRuntime& runtime, int layer,
                            const QsaStreamTreeCommitArgs& args, cudaStream_t stream) {
    if (!runtime.enabled() || layer < 0 || static_cast<std::uint32_t>(layer) >= runtime.layers())
        return false;
    QsaStreamLayerRuntime& sl = runtime.layer(static_cast<std::uint32_t>(layer));
    const auto info = ops::detail::qsa::qsa_tree16_stream_info();
    // task-89: info.columns is the active verify width W of the most recent tree scratch
    // acquisition (Tree-16 trim: W = T <= k+1, batch == 1; W = k+1 untrimmed). The commit
    // kernels read the path with this row stride and the staged columns are laid out with the
    // same W, so args.columns must be exactly W; the metadata cache below is keyed on it too.
    if (!info.ready || info.storage != runtime.storage() || info.kv_heads != runtime.kv_heads() ||
        info.layers <= layer || args.path == nullptr || args.licensed_counts == nullptr ||
        args.table_rows == nullptr || args.columns <= 0 || args.columns != info.columns ||
        info.batch < 1) {
        return false;
    }
    const int batch = info.batch;
    const std::int64_t blocks_per_row = runtime.blocks_per_row();
    const std::int64_t table_rows_total = runtime.table_rows();
    const bool tree_commit_timing = qsa_stream_tree_commit_timing_enabled();
    using TreeCommitClock = std::chrono::steady_clock;
    const TreeCommitClock::time_point commit_t0 =
        tree_commit_timing ? TreeCommitClock::now() : TreeCommitClock::time_point{};
    TreeCommitClock::time_point commit_t_meta = commit_t0;
    TreeCommitClock::time_point commit_t_pin = commit_t0;
    TreeCommitClock::time_point commit_t_kv = commit_t0;
    TreeCommitClock::time_point commit_t_tail = commit_t0;
    auto& meta_cache = qsa_stream_tree_commit_cache();
    const bool meta_hit =
        meta_cache.hits(layer) && meta_cache.payload.runtime == &runtime &&
        meta_cache.payload.stream == stream &&
        meta_cache.payload.licensed_counts == args.licensed_counts &&
        meta_cache.payload.table_rows == args.table_rows &&
        meta_cache.payload.base_positions == info.base_positions &&
        meta_cache.payload.batch == batch && meta_cache.payload.columns == args.columns &&
        meta_cache.payload.blocks_per_row == blocks_per_row;
    if (!meta_hit) {
        QsaStreamTreeCommitMeta payload{};
        payload.runtime = &runtime;
        payload.stream = stream;
        payload.licensed_counts = args.licensed_counts;
        payload.table_rows = args.table_rows;
        payload.base_positions = info.base_positions;
        payload.batch = batch;
        payload.columns = args.columns;
        payload.blocks_per_row = blocks_per_row;
        payload.base.resize(static_cast<std::size_t>(batch));
        payload.counts.resize(static_cast<std::size_t>(batch));
        payload.rows.resize(static_cast<std::size_t>(batch));
        if (cudaMemcpyAsync(payload.base.data(), info.base_positions,
                            static_cast<std::size_t>(batch) * sizeof(std::int32_t),
                            cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
            cudaMemcpyAsync(payload.counts.data(), args.licensed_counts,
                            static_cast<std::size_t>(batch) * sizeof(std::int32_t),
                            cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
            cudaMemcpyAsync(payload.rows.data(), args.table_rows,
                            static_cast<std::size_t>(batch) * sizeof(std::int32_t),
                            cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess) {
            return false;
        }
        payload.targets.reserve(static_cast<std::size_t>(batch) *
                                static_cast<std::size_t>(args.columns));
        for (int b = 0; b < batch; ++b) {
            const int count = payload.counts[static_cast<std::size_t>(b)];
            const int base = payload.base[static_cast<std::size_t>(b)];
            const int table_row = payload.rows[static_cast<std::size_t>(b)];
            if (count < 0 || count > args.columns || base < 0 || table_row < 0 ||
                table_row >= table_rows_total) {
                return false;
            }
            for (int k = 0; k < count; ++k) {
                const std::int64_t pos = static_cast<std::int64_t>(base) + k;
                const std::int64_t g = pos >> 2;
                if (g < 0 || g >= blocks_per_row) return false;
                payload.targets.push_back(static_cast<std::uint64_t>(table_row) * blocks_per_row +
                                          g);
            }
        }
        std::sort(payload.targets.begin(), payload.targets.end());
        payload.targets.erase(std::unique(payload.targets.begin(), payload.targets.end()),
                              payload.targets.end());
        meta_cache.store(layer, payload);
    } else {
        meta_cache.touch(layer);
    }
    if (tree_commit_timing) commit_t_meta = TreeCommitClock::now();
    if (sl.tiered() && !meta_cache.payload.targets.empty()) {
        sl.host_tier->pin_blocks(meta_cache.payload.targets.data(),
                                 meta_cache.payload.targets.size(), stream);
        for (const std::uint64_t global : meta_cache.payload.targets)
            sl.host_tier->mark_dirty_global(global);
    }
    if (tree_commit_timing) commit_t_pin = TreeCommitClock::now();
    ops::detail::qsa::QsaTree16StreamCommitKvArgs kv{};
    kv.layer = layer;
    kv.storage = runtime.storage();
    kv.path = args.path;
    kv.licensed_counts = args.licensed_counts;
    kv.table_rows = args.table_rows;
    kv.blocks_per_row = blocks_per_row;
    if (sl.tiered()) {
        kv.host_blocks = const_cast<std::uint8_t*>(sl.host_tier->window_device_base());
        kv.host_slot_table = sl.host_tier->device_slot_table();
    } else if (!sl.device_resident && sl.host) {
        kv.host_blocks = static_cast<std::uint8_t*>(sl.host->device_view());
    }
    if (sl.state != nullptr) {
        kv.device_slots = sl.state->slots();
        kv.device_slot_table = sl.state->map().page_table;
    }
    kv.kv_k_rows = args.kv_k_rows;
    kv.kv_v_rows = args.kv_v_rows;
    kv.kv_layer_stride_bytes = args.kv_layer_stride_bytes;
    if (!ops::detail::qsa::qsa_tree16_stream_commit_kv(kv, stream)) return false;
    if (tree_commit_timing) commit_t_kv = TreeCommitClock::now();

    ops::detail::qsa::QsaTree16StreamIndexTailArgs index{};
    index.layer = layer;
    index.path = args.path;
    index.licensed_counts = args.licensed_counts;
    index.table_rows = args.table_rows;
    index.blocks_per_row = blocks_per_row;
    index.index_keys = sl.index_keys;
    index.index_key_scales = sl.index_key_scales;
    index.index_key_bits = sl.index_key_bits;
    index.coarse_keys = sl.index_coarse_keys;
    index.coarse_scales = sl.index_coarse_scales;
    // R4b: only the index planes use the compact mapping; the KV commit/pin targets above stay on
    // the logical table row.
    index.index_max_concurrency = runtime.index_max_concurrency();
    index.index_active_lanes = runtime.index_active_lanes();
    index.before = args.before;
    index.after = args.after;
    if (!ops::detail::qsa::qsa_tree16_stream_commit_index_tail(index, stream)) return false;
    if (tree_commit_timing) commit_t_tail = TreeCommitClock::now();
    if (sl.tiered()) {
        // Window slots were written by the commit kernels on `stream`; make later pin/evict wait
        // for those writes before reusing the slots.
        sl.host_tier->record_window_release(stream);
    }
    if (tree_commit_timing) {
        const auto commit_ms = [](TreeCommitClock::time_point a,
                                  TreeCommitClock::time_point b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        const TreeCommitClock::time_point commit_t_end = TreeCommitClock::now();
        std::fprintf(stderr,
                     "[qsa-tree-commit-t] layer=%d batch=%d columns=%d meta=%.3f pin=%.3f "
                     "kv=%.3f tail=%.3f release=%.3f total=%.3f ms meta_reused=%d targets=%zu\n",
                     layer, batch, args.columns,
                     commit_ms(commit_t0, commit_t_meta), commit_ms(commit_t_meta, commit_t_pin),
                     commit_ms(commit_t_pin, commit_t_kv),
                     commit_ms(commit_t_kv, commit_t_tail),
                     commit_ms(commit_t_tail, commit_t_end),
                     commit_ms(commit_t0, commit_t_end), meta_hit ? 1 : 0,
                     meta_cache.payload.targets.size());
        std::fflush(stderr);
    }
    return true;
}

} // namespace ninfer::models::text_arch
