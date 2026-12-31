#include "ops/softmax_attention/qsa/sparse_gqa_plan.h"
#include "ops/softmax_attention/qsa/sparse_gqa_prefill.cuh"
#include "ops/softmax_attention/qsa/sparse_gqa_simt.cuh"
#include "ops/softmax_attention/qsa/sparse_gqa_stream.h"
#include "ops/softmax_attention/qsa/rk4v4_i8.h"
#include "ops/softmax_attention/qsa/qsa_tier_stats.h"
#include "ops/softmax_attention/qsa/storage.h"
#include "core/paged_kv_storage.h"

#include <cassert>
#include <cstdio>
#include <cstdlib>

namespace ninfer::ops::detail::qsa {
namespace {
// Describes the kernel family the dispatcher actually launched. It is filled only when the caller
// passes a non-null pointer (NINFER_QSA_TIME on the streamed prompt path) and never feeds a
// decision: the launch branches below are unchanged whether or not it is recorded.
struct SparseGqaLaunchVariant {
    const char* kind    = "none";  // "mma" | "simt" | "all_select"
    const char* load    = "-";     // "direct" | "inplace" | "staged"
    const char* storage = "?";
    int keys            = 0;       // key rows per tile
    int warps           = 0;       // warps per CTA
    int slices          = 0;       // output split count (z extent)
    int single_kv       = 0;       // R0 single K/V buffer
    int streamed        = 0;
    int cache           = 0;       // vector (128-bit) cache route
    int partial         = 0;
    int z               = 1;
};

// The output route is fixed by the plan before the launch, so it is a template argument rather than
// a run-time test: each kernel then carries one epilogue instead of both, which halves its body and
// keeps the other route out of its register allocation.
// The sparse MMA runs a 16-key/one-warp CTA on the prefill-sized grids: its storage is 16 KiB
// (against the 32 KiB of the 32-key/two-warp form), which is small enough for four resident chains
// per SM, and the extra independent chains hide the staging and QK latency that the per-query chain
// otherwise pays. Measured on the q4native 4K prefill: five interleaved pairs read 1.079, 1.137,
// 1.111, 1.144 and 1.104 (mean +11.5%) for the small-chain geometry, the long-context PPL over the
// 4K text is identical at 22.264098, and decode-shaped grids keep the two-warp form because their
// parallelism comes from the split count. NINFER_QSA_GEOM=3 forces the small chain and =4 forces the
// old one, for A/B.
inline bool mma_small_chain(int queries) {
    static const int geom = [] {
        const char* value = std::getenv("NINFER_QSA_GEOM");
        if (value == nullptr || *value == '\0') { return 0; }
        return static_cast<int>(std::strtol(value, nullptr, 10));
    }();
    return geom == 3 || (geom == 0 && queries >= 256);
}

inline bool mma_single_slice(int queries) {
    static const int slice_override = [] {
        const char* value = std::getenv("NINFER_QSA_SLICES");
        if (value == nullptr || *value == '\0') { return 0; }
        return static_cast<int>(std::strtol(value, nullptr, 10));
    }();
    return slice_override == 1 || (slice_override == 0 && mma_small_chain(queries));
}

inline int mma_kernel_key_rows(int queries) {
    return (mma_small_chain(queries) || mma_single_slice(queries)) ? 16 : 32;
}

template <KvCacheStorage Storage, bool VectorCache, SparseGqaLoad Load, int Slices, bool Streamed>
void launch_mma_slice(SparseGqaArguments a, SparseGqaPlan plan, int queries, unsigned z,
                      DeviceExecutionView execution, SparseGqaLaunchVariant* variant) {
    const bool small_chain = mma_small_chain(queries);
    const auto grid = dim3(queries * a.kv_heads, a.splits, z);
    // The small chain already keeps one CTA per (query, kv head), so the grid is large enough to
    // fill the SMs on its own: the output split only repeats the QK pass for the same query. The
    // single-slice form therefore runs on the prefill-sized grids (measured +2.9% over the split
    // form, bit-identical PPL), while the split schedule stays one env away for A/B
    // (NINFER_QSA_SLICES=2) and decode-shaped grids keep their split geometry.
    const bool single_slice = mma_single_slice(queries);
    // The small-chain instantiations below read 16-key tiles even though the shared plan
    // descriptor carries the generic 32-key width. `work().tiles` and the split bounds are
    // derived from `a.key_rows` on the device, so it must describe the kernel actually launched.
    a.key_rows = mma_kernel_key_rows(queries);
    if (variant != nullptr) {
        variant->kind      = "mma";
        variant->storage   = qsa_storage_name(Storage);
        variant->load      = Load == SparseGqaLoad::Direct     ? "direct"
                             : Load == SparseGqaLoad::InPlace ? "inplace"
                                                              : "staged";
        variant->keys      = a.key_rows;
        variant->warps     = (single_slice || small_chain) ? 1 : 2;
        variant->slices    = single_slice ? 1 : Slices;
        variant->single_kv = 0;
        variant->streamed  = Streamed ? 1 : 0;
        variant->cache     = VectorCache ? 1 : 0;
        variant->partial   = plan.partial ? 1 : 0;
        variant->z         = int(z);
    }
    if (single_slice) {
        assert(a.key_rows == 16);
        const auto shared = sizeof(SparseGqaStorage<Storage, 16, 1, Load>);
        const auto grid1  = dim3(queries * a.kv_heads, a.splits, 1);
        if (plan.partial)
            sparse_gqa_mma_kernel<Storage, 16, 1, VectorCache, Load, false, 1, Streamed>
                <<<grid1, 32, shared, execution.stream>>>(a);
        else
            sparse_gqa_mma_kernel<Storage, 16, 1, VectorCache, Load, true, 1, Streamed>
                <<<grid1, 32, shared, execution.stream>>>(a);
        return;
    }
    if (small_chain) {
        assert(a.key_rows == 16);
        const auto shared = sizeof(SparseGqaStorage<Storage, 16, 1, Load>);
        if (plan.partial)
            sparse_gqa_mma_kernel<Storage, 16, 1, VectorCache, Load, false, Slices, Streamed>
                <<<grid, 32, shared, execution.stream>>>(a);
        else
            sparse_gqa_mma_kernel<Storage, 16, 1, VectorCache, Load, true, Slices, Streamed>
                <<<grid, 32, shared, execution.stream>>>(a);
        return;
    }
    assert(a.key_rows == 32);
    const auto shared = sizeof(SparseGqaStorage<Storage, 32, 2, Load>);
    if (plan.partial)
        sparse_gqa_mma_kernel<Storage, 32, 2, VectorCache, Load, false, Slices, Streamed>
            <<<grid, 64, shared, execution.stream>>>(a);
    else
        sparse_gqa_mma_kernel<Storage, 32, 2, VectorCache, Load, true, Slices, Streamed>
            <<<grid, 64, shared, execution.stream>>>(a);
}

template <KvCacheStorage Storage, bool VectorCache, SparseGqaLoad Load, bool Streamed>
void launch_mma(SparseGqaArguments a, SparseGqaPlan plan, int queries,
                DeviceExecutionView execution, SparseGqaLaunchVariant* variant) {
    if constexpr (!kSparseSlicedValue<Storage>) {
        launch_mma_slice<Storage, VectorCache, Load, 1, Streamed>(a, plan, queries, 1u, execution,
                                                                  variant);
        return;
    }
    // An extra slice repeats the QK pass but shortens each block's chain, so it only pays while the
    // grid is well inside the machine. The plan's split count is an upper bound; what the kernel
    // actually launches is min(plan.splits, tiles), and the selection caps the tiles.
    // Measured on sm_89 with the effective count: four slices win below one block per SM and lose
    // at it (T=64 with 128 effective blocks: 13.3 us at two slices, 15.4 at four). Eight slices
    // were measured too and bought nothing - T=1 keeps 10.2 us, and T=8 with five splits regresses
    // to 13.3 from 12.3 because the QK pass is then repeated eight times per tile.
    const int key_rows = mma_kernel_key_rows(queries);
    const auto tiles   = std::max(1, (a.selected * 4 + 3 + key_rows - 1) / key_rows);
    const auto splits = std::min(a.splits, tiles);
    const auto blocks = std::int64_t(queries) * a.kv_heads * splits;
    if (blocks < execution.multiprocessor_count)
        launch_mma_slice<Storage, VectorCache, Load, 4, Streamed>(a, plan, queries, 4u, execution,
                                                                  variant);
    else
        launch_mma_slice<Storage, VectorCache, Load, 2, Streamed>(a, plan, queries, 2u, execution,
                                                                  variant);
}

// R0 single-buffer experiment: the K and V planes time-share one N*256 shared tile. This only
// instantiates for the 16-key/1-warp/single-slice small-chain geometry selected above.
template <KvCacheStorage Storage, bool VectorCache, SparseGqaLoad Load, bool Streamed>
void launch_mma_single_kv(SparseGqaArguments a, SparseGqaPlan plan, int queries,
                          DeviceExecutionView execution, SparseGqaLaunchVariant* variant) {
    // This is a 16-key/one-warp instantiation regardless of the generic plan descriptor.
    a.key_rows = 16;
    assert(a.key_rows == 16);
    if (variant != nullptr) {
        variant->kind      = "mma";
        variant->storage   = qsa_storage_name(Storage);
        variant->load      = Load == SparseGqaLoad::Direct     ? "direct"
                             : Load == SparseGqaLoad::InPlace ? "inplace"
                                                              : "staged";
        variant->keys      = 16;
        variant->warps     = 1;
        variant->slices    = 1;
        variant->single_kv = 1;
        variant->streamed  = Streamed ? 1 : 0;
        variant->cache     = VectorCache ? 1 : 0;
        variant->partial   = plan.partial ? 1 : 0;
        variant->z         = 1;
    }
    const auto shared = sizeof(SparseGqaStorage<Storage, 16, 1, Load, true>);
    const auto grid1  = dim3(queries * a.kv_heads, a.splits, 1);
    if (plan.partial)
        sparse_gqa_mma_kernel<Storage, 16, 1, VectorCache, Load, false, 1, Streamed, true>
            <<<grid1, 32, shared, execution.stream>>>(a);
    else
        sparse_gqa_mma_kernel<Storage, 16, 1, VectorCache, Load, true, 1, Streamed, true>
            <<<grid1, 32, shared, execution.stream>>>(a);
}

template <KvCacheStorage Storage, bool VectorCache, bool Streamed>
void launch(SparseGqaArguments a, SparseGqaPlan plan, int queries, DeviceExecutionView execution,
            SparseGqaLaunchVariant* variant) {
    // rk planes keep codes and scales in separate regions, so the packed-row staging routes do not
    // describe them; the direct read path decodes straight from the two planes.
    constexpr bool Async = kSparseQuantized<Storage> && VectorCache && !kSparseRk<Storage>;
    // V11-07 cuts the output row across z slices; a rotated-value block owns the whole row.
    constexpr unsigned Z = kSparseSlicedValue<Storage> ? 2u : 1u;
    const auto note      = [&](const char* kind, const char* load_name, int keys, int warps,
                               int slices, int single_kv, int z_extent) {
        if (variant == nullptr) { return; }
        variant->kind      = kind;
        variant->storage   = qsa_storage_name(Storage);
        variant->load      = load_name;
        variant->keys      = keys;
        variant->warps     = warps;
        variant->slices    = slices;
        variant->single_kv = single_kv;
        variant->streamed  = Streamed ? 1 : 0;
        variant->cache     = VectorCache ? 1 : 0;
        variant->partial   = plan.partial ? 1 : 0;
        variant->z         = z_extent;
    };
    if (plan.instance == SparseGqaInstance::FullPrefix) {
        constexpr auto load   = Async ? SparseGqaLoad::InPlace : SparseGqaLoad::Direct;
        note("all_select", load == SparseGqaLoad::InPlace ? "inplace" : "direct", 64, 4, int(Z), 0,
             int(Z));
        constexpr auto kernel =
            sparse_gqa_all_select_kernel<Storage, 64, 4, VectorCache, load, Streamed>;
        constexpr int bytes =
            (sizeof(SparseGqaStorage<Storage, 64, 4, load>) + 15) / 16 * 16 + 4 * 16 * 256 * 2;
        static_assert(bytes <= 99 * 1024);
        static const auto status =
            cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
        CUDA_CHECK(status);
        kernel<<<dim3((queries + 3) / 4 * a.kv_heads, 1, Z), 128, bytes, execution.stream>>>(a);
    } else if (plan.instance == SparseGqaInstance::Simt) {
        note("simt", "direct", 8, 8, 1, 0, 1);
        sparse_gqa_simt_kernel<Storage, 8, VectorCache, Streamed>
            <<<dim3(queries * a.query_heads, a.splits), 256, 0, execution.stream>>>(a);
    } else if constexpr (Async) {
        const auto blocks = std::int64_t(queries) * a.kv_heads * a.splits;
        const auto sms    = execution.multiprocessor_count;
        // In-place staging retains three CTAs/SM but adds expansion barriers. Use it when
        // that residency removes a CTA wave; otherwise the separate slot has lower latency.
        // NINFER_QSA_LOAD: 0 = the measured heuristic (default), 1 = force in-place staging,
        // 2 = force the separate slot. Staging order only, so the arithmetic is unchanged.
        static const int qsa_load = [] {
            const char* v = std::getenv("NINFER_QSA_LOAD");
            if (v == nullptr || *v == '\0') { return 0; }
            return static_cast<int>(std::strtol(v, nullptr, 10));
        }();
        // Measured on this box: the in-place route keeps three CTAs/SM but its expansion barriers
        // dominate once the prefill grid is large - chunk 2048 measured 364 tok/s with in-place
        // against 914 with the separate slot (chunk 1024 is neutral: 3700/3710). So prefill-sized
        // grids take the separate slot; decode-sized grids keep the occupancy heuristic.
        const bool inplace =
            qsa_load != 0 ? qsa_load == 1
                          : (queries < 256 && (blocks + 3 * sms - 1) / (3 * sms) <
                                                   (blocks + 2 * sms - 1) / (2 * sms));
        if (inplace)
            launch_mma<Storage, VectorCache, SparseGqaLoad::InPlace, Streamed>(a, plan, queries,
                                                                              execution, variant);
        else
            launch_mma<Storage, VectorCache, SparseGqaLoad::Staged, Streamed>(a, plan, queries,
                                                                            execution, variant);
    } else if constexpr (Streamed && kSparseQuantized<Storage> && VectorCache &&
                         !kSparseRotatedValue<Storage>) {
        // R0 is the default for the streamed rk4v4 prefill small-chain path: one 8.3 KB K/V
        // buffer so theoretical occupancy goes 10.4% -> 20.8% (168 regs, no spill), with the
        // cp.async InPlace loader (ncu 43.15 -> 37.02 ms, wall 51.4 -> 48.8 s at 95k).
        // NINFER_QSA_SINGLE_KV=0 restores the original 16.5 KB Direct path for A/B;
        // explicit GEOM/SLICES ablations also keep the original path.
        static const int single_kv = [] {
            const char* v = std::getenv("NINFER_QSA_SINGLE_KV");
            if (v != nullptr && *v != '\0') return static_cast<int>(std::strtol(v, nullptr, 10));
            if (std::getenv("NINFER_QSA_GEOM") != nullptr ||
                std::getenv("NINFER_QSA_SLICES") != nullptr)
                return 0;
            return 2;
        }();
        if (single_kv == 1 && plan.instance == SparseGqaInstance::Mma && queries >= 256)
            launch_mma_single_kv<Storage, VectorCache, SparseGqaLoad::Direct, Streamed>(
                a, plan, queries, execution, variant);
        else if (single_kv == 2 && plan.instance == SparseGqaInstance::Mma && queries >= 256)
            launch_mma_single_kv<Storage, VectorCache, SparseGqaLoad::InPlace, Streamed>(
                a, plan, queries, execution, variant);
        else if (single_kv == 3 && plan.instance == SparseGqaInstance::Mma && queries >= 256)
            launch_mma_single_kv<Storage, VectorCache, SparseGqaLoad::Staged, Streamed>(
                a, plan, queries, execution, variant);
        else
            launch_mma<Storage, VectorCache, SparseGqaLoad::Direct, Streamed>(a, plan, queries,
                                                                              execution, variant);
    } else {
        launch_mma<Storage, VectorCache, SparseGqaLoad::Direct, Streamed>(a, plan, queries,
                                                                          execution, variant);
    }
    if (plan.partial)
        sparse_gqa_merge_kernel<Storage><<<queries * a.query_heads, 128, 0, execution.stream>>>(a);
}
} // namespace

SparseGqaStreamLayout sparse_gqa_stream_layout(KvCacheStorage storage, std::int32_t kv_heads) {
    if (kv_heads <= 0) { throw std::invalid_argument("sparse GQA stream layout: KV heads"); }
    const auto formats = paged_kv_storage_layout(storage, 256);
    const auto data_bytes = [](const PagedKVVectorLayout& p) -> std::uint64_t {
        return std::uint64_t(p.data_leading_extent) * dtype_size(p.data_dtype);
    };
    const auto scale_bytes = [](const PagedKVVectorLayout& p) -> std::uint64_t {
        return p.has_scale() ? std::uint64_t(p.scale_leading_extent) * dtype_size(p.scale_dtype)
                             : 0;
    };
    const auto align16 = [](std::uint64_t n) { return (n + 15U) & ~std::uint64_t(15U); };
    const auto key_row = data_bytes(formats.key), value_row = data_bytes(formats.value);
    const auto key_scale_row = scale_bytes(formats.key);
    const auto value_scale_row = scale_bytes(formats.value);
    const std::uint64_t heads = static_cast<std::uint64_t>(kv_heads);
    const std::uint64_t key_plane = heads * 4U * key_row;
    const std::uint64_t value_plane = heads * 4U * value_row;
    const std::uint64_t key_scale_plane = heads * 4U * key_scale_row;
    const std::uint64_t value_scale_plane = heads * 4U * value_scale_row;
    SparseGqaStreamLayout l;
    l.key_offset = 0;
    l.value_offset = static_cast<std::int64_t>(align16(key_plane));
    l.key_scale_offset = static_cast<std::int64_t>(
        align16(static_cast<std::uint64_t>(l.value_offset) + value_plane));
    l.value_scale_offset = static_cast<std::int64_t>(
        align16(static_cast<std::uint64_t>(l.key_scale_offset) + key_scale_plane));
    l.block_bytes = align16(static_cast<std::uint64_t>(l.value_scale_offset) +
                            value_scale_plane);
    l.key_row = static_cast<std::int64_t>(key_row);
    l.key_head = static_cast<std::int64_t>(4U * key_row);
    l.key_page = static_cast<std::int64_t>(l.block_bytes);
    l.value_row = static_cast<std::int64_t>(value_row);
    l.value_head = static_cast<std::int64_t>(4U * value_row);
    l.value_page = static_cast<std::int64_t>(l.block_bytes);
    l.key_scale_row = static_cast<std::int64_t>(key_scale_row);
    l.key_scale_head = static_cast<std::int64_t>(4U * key_scale_row);
    l.key_scale_page = static_cast<std::int64_t>(l.block_bytes);
    l.value_scale_row = static_cast<std::int64_t>(value_scale_row);
    l.value_scale_head = static_cast<std::int64_t>(4U * value_scale_row);
    l.value_scale_page = static_cast<std::int64_t>(l.block_bytes);
    return l;
}

void launch_sparse_gqa(const Tensor& query, const Tensor& gate, const PagedKVBatchLayerView& cache,
                       const QsaBatchView& batch, const QsaBlockSelection& selected,
                       SparseGqaPlan plan, const SparseGqaWorkspace& scratch, Tensor& out,
                       DeviceExecutionView execution) {
    const auto i32  = [](const Tensor& t) { return static_cast<const int*>(t.data); };
    const auto page = [](const Tensor& t) {
        return SparseGqaPage{static_cast<const std::uint8_t*>(t.data), t.nb[1], t.nb[2], t.nb[3]};
    };
    const auto aligned = [](const Tensor& t) {
        return reinterpret_cast<std::uintptr_t>(t.data) % 16 == 0 && t.nb[1] % 16 == 0 &&
               t.nb[2] % 16 == 0 && t.nb[3] % 16 == 0;
    };
    SparseGqaArguments a{static_cast<const __nv_bfloat16*>(query.data),
                         static_cast<const __nv_bfloat16*>(gate.data),
                         static_cast<__nv_bfloat16*>(out.data),
                         page(cache.k_pages),
                         page(cache.v_pages),
                         page(cache.k_scale_pages),
                         page(cache.v_scale_pages),
                         i32(batch.positions),
                         i32(batch.valid_columns),
                         i32(batch.table_rows),
                         i32(cache.block_tables),
                         i32(selected.block_ids),
                         i32(selected.block_counts),
                         cache.block_tables.nb[1] / 4,
                         static_cast<float*>(scratch.numerator.data),
                         static_cast<float*>(scratch.maximum.data),
                         static_cast<float*>(scratch.sum.data),
                         query.ne[2],
                         query.ne[3],
                         plan.splits,
                         plan.key_rows,
                         0,
                          query.ne[1],
                          cache.num_kv_heads,
                          static_cast<int>(selected.block_ids.ne[0])};
    // NINFER_QSA_TIME=1: the sparse kernel's device time as the engine itself sees it (one event
    // pair per launch, first 22 launches). nsys and ncu disagreed by 10x on this kernel for one
    // artifact/configuration combination (audit 182), so the launch-adjacent measurement decides
    // which of them is describing the real run.
    static const bool time_debug = [] {
        const char* value = std::getenv("NINFER_QSA_TIME");
        return value != nullptr && *value != '\0';
    }();
    cudaEvent_t time_begin = nullptr;
    cudaEvent_t time_end   = nullptr;
    if (time_debug) {
        (void)cudaEventCreate(&time_begin);
        (void)cudaEventCreate(&time_end);
        (void)cudaEventRecord(time_begin, execution.stream);
    }
    const bool vector_cache = aligned(cache.k_pages) && aligned(cache.v_pages);
    // NINFER_QSA_ARGS=1: one artifact/configuration combination was measured with this kernel 20x
    // slower than the same instantiation on another artifact (audit 182.6), and the launch
    // arguments and buffer classes are the only inputs that can differ. Print them for the first
    // six calls with the pointer classification, so the two runs can be diffed field by field.
    // Diagnostic only: nothing here changes allocation, addressing or arithmetic.
    static const bool args_debug = [] {
        const char* value = std::getenv("NINFER_QSA_ARGS");
        return value != nullptr && *value != '\0';
    }();
    const auto kp  = page(cache.k_pages);
    const auto vp  = page(cache.v_pages);
    const auto ksp = page(cache.k_scale_pages);
    const auto vsp = page(cache.v_scale_pages);
    if (args_debug) {
        static int calls = 0;
        // The first chunk of a prefill is the dense FullPrefix plan; the sparse (Mma) calls start
        // on the next chunk, so the window has to span the first chunk's ten layers plus the Mma.
        if (++calls <= 22) {
            const auto cls = [](const void* p) {
                if (p == nullptr) { return -1; }
                cudaPointerAttributes attrs{};
                if (cudaPointerGetAttributes(&attrs, p) != cudaSuccess) {
                    (void)cudaGetLastError();
                    return -2;
                }
                return int(attrs.type);
            };
            int counts[4] = {0, 0, 0, 0};
            int valid[2]  = {0, 0};
            int pos[2]    = {0, 0};
            int rows[2]   = {0, 0};
            const int n_counts = std::min(a.tokens, 4);
            const int n_batch  = std::min(a.batch, 2);
            if (a.counts != nullptr) {
                (void)cudaMemcpy(counts, a.counts, std::size_t(n_counts) * sizeof(int),
                                 cudaMemcpyDeviceToHost);
            }
            if (a.valid != nullptr) {
                (void)cudaMemcpy(valid, a.valid, std::size_t(n_batch) * sizeof(int),
                                 cudaMemcpyDeviceToHost);
            }
            if (a.positions != nullptr) {
                (void)cudaMemcpy(pos, a.positions, std::size_t(n_batch) * sizeof(int),
                                 cudaMemcpyDeviceToHost);
            }
            if (a.table_rows != nullptr) {
                (void)cudaMemcpy(rows, a.table_rows, std::size_t(n_batch) * sizeof(int),
                                 cudaMemcpyDeviceToHost);
            }
            std::fprintf(
                stderr,
                "[qsa-args] call=%d tokens=%d batch=%d qh=%d kvh=%d splits=%d key_rows=%d "
                "selected_cap=%d table_stride=%lld begin=%lld queries=%lld vector=%d "
                "plan={rows=%d splits=%d inst=%d partial=%d} | "
                "key=%p/%lld/%lld/%lld c=%d value=%p/%lld/%lld/%lld c=%d "
                "kscale=%p c=%d vscale=%p c=%d | query=%p c=%d gate=%p c=%d out=%p c=%d | "
                "counts=[%d %d %d %d] valid=[%d %d] pos=[%d %d] rows=[%d %d]\n",
                calls - 1, a.tokens, a.batch, a.query_heads, a.kv_heads, a.splits, a.key_rows,
                a.selected, static_cast<long long>(a.table_stride),
                static_cast<long long>(a.begin),
                static_cast<long long>(std::int64_t(a.tokens) * a.batch),
                vector_cache ? 1 : 0, plan.key_rows, plan.splits, int(plan.instance),
                plan.partial ? 1 : 0, static_cast<const void*>(kp.data),
                static_cast<long long>(kp.row), static_cast<long long>(kp.head),
                static_cast<long long>(kp.page), cls(kp.data),
                static_cast<const void*>(vp.data), static_cast<long long>(vp.row),
                static_cast<long long>(vp.head), static_cast<long long>(vp.page), cls(vp.data),
                static_cast<const void*>(ksp.data), cls(ksp.data),
                static_cast<const void*>(vsp.data), cls(vsp.data),
                static_cast<const void*>(a.query), cls(a.query),
                static_cast<const void*>(a.gate), cls(a.gate),
                static_cast<const void*>(a.out), cls(a.out), counts[0], counts[1], counts[2],
                counts[3], valid[0], valid[1], pos[0], pos[1], rows[0], rows[1]);
            std::fflush(stderr);
        }
    }
    // NINFER_QSA_COUNTS=1: sample the per-query selection counts and positions across the batch.
    // A single-chunk prefill walks sparse attention from position 0, and the launch was measured
    // tens of times slower there than on a later chunk (audit 185); the sample separates "more
    // keys selected per query" from "the same work done slowly".
    static const bool counts_debug = [] {
        const char* value = std::getenv("NINFER_QSA_COUNTS");
        return value != nullptr && *value != '\0';
    }();
    if (counts_debug && a.counts != nullptr) {
        static int count_calls = 0;
        if (++count_calls <= 22) {
            int counts[9] = {0};
            int pos_s[9]  = {0};
            const int idxs[9] = {0, 1, 2, 3, a.tokens / 8, a.tokens / 4, a.tokens / 2,
                                 (3 * a.tokens) / 4, a.tokens - 1};
            for (int s = 0; s < 9; ++s) {
                const int idx = std::min(std::max(idxs[s], 0), a.tokens - 1);
                (void)cudaMemcpy(&counts[s], a.counts + idx, sizeof(int), cudaMemcpyDeviceToHost);
                if (a.positions != nullptr) {
                    (void)cudaMemcpy(&pos_s[s], a.positions + idx, sizeof(int),
                                     cudaMemcpyDeviceToHost);
                }
            }
            std::fprintf(
                stderr,
                "[qsa-counts] call=%d tokens=%d plan_inst=%d | counts@[0,1,2,3,T/8,T/4,T/2,3T/4,"
                "T-1]=[%d %d %d %d %d %d %d %d %d] pos=[%d %d %d %d %d %d %d %d %d]\n",
                count_calls - 1, a.tokens, int(plan.instance), counts[0], counts[1], counts[2],
                counts[3], counts[4], counts[5], counts[6], counts[7], counts[8], pos_s[0],
                pos_s[1], pos_s[2], pos_s[3], pos_s[4], pos_s[5], pos_s[6], pos_s[7], pos_s[8]);
            std::fflush(stderr);
        }
    }
    const auto queries      = std::int64_t(a.tokens) * a.batch;
    // This slab only bounds grid.x (including the per-head merge); scratch/output indexing
    // stays global and T is not a semantic launch limit.
    constexpr int slab = 1 << 24;
    for (a.begin = 0; a.begin < queries; a.begin += slab) {
        const int n         = int(std::min<std::int64_t>(slab, queries - a.begin));
        const auto dispatch = [&]<KvCacheStorage Storage>() {
            if (vector_cache)
                launch<Storage, true, false>(a, plan, n, execution, nullptr);
            else
                launch<Storage, false, false>(a, plan, n, execution, nullptr);
        };
        switch (cache.storage) {
        case KvCacheStorage::BFloat16:
            dispatch.template operator()<KvCacheStorage::BFloat16>();
            break;
        case KvCacheStorage::Fp8E4M3Row256:
            dispatch.template operator()<KvCacheStorage::Fp8E4M3Row256>();
            break;
        case KvCacheStorage::Int8Group64:
            dispatch.template operator()<KvCacheStorage::Int8Group64>();
            break;
        case KvCacheStorage::Nvfp4Group16:
            dispatch.template operator()<KvCacheStorage::Nvfp4Group16>();
            break;
        case KvCacheStorage::Fp8KeyNvfp4Value:
            dispatch.template operator()<KvCacheStorage::Fp8KeyNvfp4Value>();
            break;
        case KvCacheStorage::RotatedInt8KeyInt4ValueGroup64:
            dispatch.template operator()<KvCacheStorage::RotatedInt8KeyInt4ValueGroup64>();
            break;
        case KvCacheStorage::RotatedInt4KeyInt4ValueGroup64:
            dispatch.template operator()<KvCacheStorage::RotatedInt4KeyInt4ValueGroup64>();
            break;
        case KvCacheStorage::RK4V4E8:
            dispatch.template operator()<KvCacheStorage::RK4V4E8>();
            break;
        case KvCacheStorage::RK2V4E8:
            dispatch.template operator()<KvCacheStorage::RK2V4E8>();
            break;
        case KvCacheStorage::RK4V2E8:
            dispatch.template operator()<KvCacheStorage::RK4V2E8>();
            break;
        default:
            break; // Validated by the public wrapper.
        }
    }
    CUDA_CHECK(cudaGetLastError());
    if (time_debug) {
        (void)cudaEventRecord(time_end, execution.stream);
        (void)cudaEventSynchronize(time_end);
        float elapsed_ms = 0.0f;
        (void)cudaEventElapsedTime(&elapsed_ms, time_begin, time_end);
        static int time_calls = 0;
        if (++time_calls <= 22) {
            std::fprintf(
                stderr,
                "[qsa-time] call=%d tokens=%d batch=%d queries=%lld plan={rows=%d splits=%d "
                "inst=%d partial=%d} vector=%d ms=%.3f\n",
                time_calls - 1, a.tokens, a.batch,
                static_cast<long long>(std::int64_t(a.tokens) * a.batch), plan.key_rows, plan.splits,
                int(plan.instance), plan.partial ? 1 : 0, vector_cache ? 1 : 0,
                static_cast<double>(elapsed_ms));
            std::fflush(stderr);
        }
        (void)cudaEventDestroy(time_begin);
        (void)cudaEventDestroy(time_end);
    }
}

void launch_sparse_gqa_streamed(const Tensor& query, const Tensor& gate,
                                const QsaSparseGqaStreamCache& cache, const QsaBatchView& batch,
                                const QsaBlockSelection& selected, SparseGqaPlan plan,
                                const SparseGqaWorkspace& scratch, Tensor& out,
                                DeviceExecutionView execution) {
    const auto i32 = [](const Tensor& t) { return static_cast<const int*>(t.data); };
    const auto layout = sparse_gqa_stream_layout(cache.storage, cache.num_kv_heads);
    if (layout.block_bytes == 0 || cache.num_slots <= 0 || cache.blocks_per_row <= 0 ||
        cache.slot_table == nullptr || cache.slot_data == nullptr || cache.host_data == nullptr) {
        throw std::invalid_argument("qsa_sparse_gqa_streamed: invalid stream cache view");
    }
    const auto page = [&](const void* data, std::int64_t row, std::int64_t head,
                          std::int64_t stride) {
        return SparseGqaPage{static_cast<const std::uint8_t*>(data), row, head, stride};
    };
    const auto plane = [&](std::int64_t offset, bool present, std::int64_t row,
                           std::int64_t head, std::int64_t stride) -> SparseGqaPage {
        return present ? page(cache.slot_data + offset, row, head, stride) : SparseGqaPage{};
    };
    const auto host_plane = [&](std::int64_t offset, bool present, std::int64_t row,
                                std::int64_t head, std::int64_t stride) -> SparseGqaPage {
        return present ? page(cache.host_data + offset, row, head, stride) : SparseGqaPage{};
    };
    const bool key_scale = layout.key_scale_row != 0, value_scale = layout.value_scale_row != 0;
    SparseGqaArguments a{static_cast<const __nv_bfloat16*>(query.data),
                         static_cast<const __nv_bfloat16*>(gate.data),
                         static_cast<__nv_bfloat16*>(out.data),
                         plane(layout.key_offset, true, layout.key_row, layout.key_head,
                               layout.key_page),
                         plane(layout.value_offset, true, layout.value_row, layout.value_head,
                               layout.value_page),
                         plane(layout.key_scale_offset, key_scale, layout.key_scale_row,
                               layout.key_scale_head, layout.key_scale_page),
                         plane(layout.value_scale_offset, value_scale, layout.value_scale_row,
                               layout.value_scale_head, layout.value_scale_page),
                         i32(batch.positions),
                         i32(batch.valid_columns),
                         i32(batch.table_rows),
                         nullptr,
                         i32(selected.block_ids),
                         i32(selected.block_counts),
                         0,
                         static_cast<float*>(scratch.numerator.data),
                         static_cast<float*>(scratch.maximum.data),
                         static_cast<float*>(scratch.sum.data),
                         query.ne[2],
                         query.ne[3],
                         plan.splits,
                         plan.key_rows,
                         0,
                         query.ne[1],
                         cache.num_kv_heads,
                         static_cast<int>(selected.block_ids.ne[0]),
                         cache.slot_table,
                         cache.blocks_per_row,
                         host_plane(layout.key_offset, true, layout.key_row, layout.key_head,
                                    layout.key_page),
                         host_plane(layout.value_offset, true, layout.value_row,
                                    layout.value_head, layout.value_page),
                         host_plane(layout.key_scale_offset, key_scale, layout.key_scale_row,
                                    layout.key_scale_head, layout.key_scale_page),
                         host_plane(layout.value_scale_offset, value_scale,
                                    layout.value_scale_row, layout.value_scale_head,
                                    layout.value_scale_page)};
    // Env-gated by the caller (QsaSparseGqaStreamCache::host_slot_table is only set when
    // NINFER_QSA_SAFE_HOST_FALLBACK=1). Null keeps the previous fallback addressing.
    a.stream_host_slots = cache.host_slot_table;
    // Diagnostic (NINFER_QSA_FALLBACK_PROBE): how many block addresses in a streamed GQA launch
    // take the slot < 0 host fallback (UVA reads, "slow by design"). A non-zero count in a slow
    // window would blame the residency map; zero keeps the suspicion on the kernel/machine state.
    unsigned long long* fallback_probe = nullptr;
    if (std::getenv("NINFER_QSA_FALLBACK_PROBE") != nullptr) {
        static unsigned long long* counter = nullptr;
        if (counter == nullptr &&
            cudaMalloc(reinterpret_cast<void**>(&counter), sizeof(unsigned long long)) != cudaSuccess) {
            counter = nullptr;
            (void)cudaGetLastError();
        }
        if (counter != nullptr) {
            (void)cudaMemsetAsync(counter, 0, sizeof(unsigned long long), execution.stream);
            a.debug_fallback_reads = counter;
            fallback_probe = counter;
        }
    }
    const auto vector_cache = reinterpret_cast<std::uintptr_t>(cache.slot_data) % 16 == 0 &&
                              layout.block_bytes % 16 == 0 && layout.key_row % 16 == 0 &&
                              layout.value_row % 16 == 0 && layout.key_page % 16 == 0 &&
                              layout.value_page % 16 == 0;
    const int queries = int(query.ne[2]) * int(query.ne[3]);
    // NINFER_QSA_TIME=1: read-only kernel timing for the streamed fork. The paged launcher above
    // has carried this probe since audit 182; the live rk4v4 prompt path goes through this
    // launcher, so the "how much of the 262K prefill is QSA prompt attention" question needs the
    // same measurement here. Only prompt-shaped launches (queries >= the direct-query threshold,
    // i.e. the same bound that selects the sparse small-chain prefill geometry) are timed, so
    // decode passes and the T2 capture never see an event or a synchronize. The probe does
    // synchronize the stream, so run it with --no-cuda-graph. Default off; no launch changes.
    static const bool time_debug = [] {
        const char* value = std::getenv("NINFER_QSA_TIME");
        return value != nullptr && *value != '\0';
    }();
    const bool time_this = time_debug && queries >= kSparseGqaDirectQueries;
    cudaEvent_t time_begin = nullptr, time_end = nullptr;
    if (time_this) {
        (void)cudaEventCreate(&time_begin);
        (void)cudaEventCreate(&time_end);
        (void)cudaEventRecord(time_begin, execution.stream);
    }
    SparseGqaLaunchVariant variant;
    // NINFER_QSA_RK4V4_I8 is reserved for the native INT8 IMMA prompt kernel designed in
    // docs/maintainer/qsa-rk4v4-int8-prompt-attention-plan-2026-12-31.md. That kernel is not
    // wired in this pass: a request is reported once (rk4v4 streamed calls only) and the launch
    // below stays the FP16 R0 path. Default (unset) prints nothing.
    {
        static const bool i8_requested = rk4v4_i8::rk4v4_i8_requested();
        static bool i8_notified         = false;
        if (i8_requested && !i8_notified &&
            cache.storage == KvCacheStorage::RotatedInt4KeyInt4ValueGroup64) {
            i8_notified = true;
            std::fprintf(stderr,
                         "[qsa-rk4v4-i8] NINFER_QSA_RK4V4_I8 is set but the native INT8 IMMA "
                         "prompt kernel is not implemented in this pass; keeping the FP16 R0 "
                         "path (design: docs/maintainer/"
                         "qsa-rk4v4-int8-prompt-attention-plan-2026-12-31.md)\n");
            std::fflush(stderr);
        }
    }
    const auto dispatch = [&]<KvCacheStorage Storage>() {
        if (vector_cache)
            launch<Storage, true, true>(a, plan, queries, execution,
                                        time_this ? &variant : nullptr);
        else
            launch<Storage, false, true>(a, plan, queries, execution,
                                         time_this ? &variant : nullptr);
    };
    switch (cache.storage) {
    case KvCacheStorage::BFloat16:
        dispatch.template operator()<KvCacheStorage::BFloat16>();
        break;
    case KvCacheStorage::RotatedInt4KeyInt4ValueGroup64:
        dispatch.template operator()<KvCacheStorage::RotatedInt4KeyInt4ValueGroup64>();
        break;
    default:
        throw std::invalid_argument(
            "qsa_sparse_gqa_streamed: streamed kernel fork does not implement this KV storage");
    }
    CUDA_CHECK(cudaGetLastError());
    if (time_this) {
        (void)cudaEventRecord(time_end, execution.stream);
        (void)cudaEventSynchronize(time_end);
        float elapsed_ms = 0.0f;
        (void)cudaEventElapsedTime(&elapsed_ms, time_begin, time_end);
        static int streamed_time_calls = 0;
        static double streamed_time_total_ms = 0.0;
        const int call                 = streamed_time_calls++;
        streamed_time_total_ms += static_cast<double>(elapsed_ms);
        // Bound the log: 4096 prompt-shaped launches cover a 262K prefill at chunk 4096
        // (64 chunks x up to 40 layers) with margin; later per-call lines stay silent. The
        // cumulative summary below keeps printing, so a run whose slot-budget chunking (task-22
        // A3) multiplies the launch count still yields a total kernel time.
        if (call < 4096) {
            std::fprintf(
                stderr,
                "[qsa-time] streamed=1 call=%d tokens=%d batch=%d queries=%d qh=%d kvh=%d "
                "selected=%d plan={rows=%d splits=%d inst=%d partial=%d} vector=%d storage=%s "
                "variant={kind=%s keys=%d warps=%d slices=%d single_kv=%d load=%s cache=%d z=%d} "
                "ms=%.3f\n",
                call, query.ne[2], query.ne[3], queries, query.ne[1], cache.num_kv_heads,
                static_cast<int>(selected.block_ids.ne[0]), plan.key_rows, plan.splits,
                int(plan.instance), plan.partial ? 1 : 0, vector_cache ? 1 : 0, variant.storage,
                variant.kind, variant.keys, variant.warps, variant.slices, variant.single_kv,
                variant.load, variant.cache, variant.z, static_cast<double>(elapsed_ms));
            std::fflush(stderr);
        }
        if (((call + 1) & 255) == 0) {
            std::fprintf(stderr,
                         "[qsa-time-sum] streamed=1 calls=%d total_ms=%.3f avg_ms=%.3f\n",
                         call + 1, streamed_time_total_ms,
                         streamed_time_total_ms / static_cast<double>(call + 1));
            std::fflush(stderr);
        }
        (void)cudaEventDestroy(time_begin);
        (void)cudaEventDestroy(time_end);
    }
    if (fallback_probe != nullptr) {
        unsigned long long fallback_reads = 0;
        if (cudaStreamSynchronize(execution.stream) == cudaSuccess &&
            cudaMemcpy(&fallback_reads, fallback_probe, sizeof(fallback_reads),
                       cudaMemcpyDeviceToHost) == cudaSuccess) {
            std::fprintf(stderr,
                         "[qsa-fallback] tokens=%d batch=%d queries=%d slot_misses=%llu\n",
                         query.ne[2], query.ne[3], query.ne[2] * query.ne[3], fallback_reads);
            std::fflush(stderr);
            // task-28: cumulative three-tier telemetry (NINFER_QSA_TIER_STATS / state.tiers).
            ops::detail::qsa::qsa_tier_stats_add(ops::detail::qsa::qsa_tier_counters().slot_misses,
                                                 fallback_reads);
            if (fallback_reads > 0)
                ops::detail::qsa::qsa_tier_stats_add(
                    ops::detail::qsa::qsa_tier_counters().fallback_passes);
        }
    }
}
} // namespace ninfer::ops::detail::qsa
