// task-55: Tree-16 QSA tree-aware verify device subset (BF16 non-streamed paged dense-equivalent).
// See qsa_tree16_ops.h for the scope, layouts and the accept commit contract.

#include "ops/softmax_attention/qsa/qsa_tree16_ops.h"

#include "ops/softmax_attention/qsa/norm_rope.cuh"

#include <cuda_bf16.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>

namespace ninfer::ops::detail::qsa {
namespace {

constexpr int kTreeColumns = 16;
constexpr int kTreeLanes = 8;
constexpr int kTreeLayers = 256;

struct TreeLayerMeta {
    const void* index_key_norm = nullptr;
    float rms_epsilon = 0.0f;
    float rope_theta = 0.0f;
    bool norm_unit_offset = true;
};

struct TreeScratchHolder {
    std::mutex mutex;
    void* allocation = nullptr;
    std::size_t allocation_bytes = 0;
    QsaTree16ScratchView view{};
    TreeLayerMeta meta[kTreeLayers];
};

TreeScratchHolder& tree_scratch_holder() {
    static TreeScratchHolder holder;
    return holder;
}

std::size_t align256(std::size_t value) { return (value + 255u) & ~std::size_t(255u); }

void check_cuda(cudaError_t status, const char* what) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("qsa_tree16: ") + what + ": " +
                                 cudaGetErrorString(status));
}

// ---------------------------------------------------------------------------------------------
// Gather staged K/V columns from the scratch paged cache into the dense tree column layout.
// Scratch physical page mapping: row b owns physical pages 2*b and 2*b+1; logical page lp is
// mapped to 2*b + (lp - (base_b >> 6)). The caller builds the same mapping in the scratch
// block table for ops::qsa_prepare.
// ---------------------------------------------------------------------------------------------
struct GatherKernelArgs {
    const std::uint16_t* k_pages;
    const std::uint16_t* v_pages;
    std::uint16_t* k_out[kTreeLanes];
    std::uint16_t* v_out[kTreeLanes];
    int base[kTreeLanes];
    int columns;
    int head_dim;
    int kv_heads;
};

__global__ void gather_kv_columns_kernel(const __grid_constant__ GatherKernelArgs a) {
    const int col = blockIdx.x;
    const int b = blockIdx.y;
    const int h = blockIdx.z;
    const int pos = a.base[b] + col;
    const int rel = (pos >> 6) - (a.base[b] >> 6);
    const int page = 2 * b + rel;
    const int off = pos & 63;
    const std::int64_t src =
        (static_cast<std::int64_t>(page) * a.kv_heads + h) * 64 * a.head_dim +
        static_cast<std::int64_t>(off) * a.head_dim;
    const std::int64_t dst =
        (static_cast<std::int64_t>(h) +
         static_cast<std::int64_t>(a.kv_heads) * (col + static_cast<std::int64_t>(a.columns) * b)) *
        a.head_dim;
    if (a.k_out[b] == nullptr || a.v_out[b] == nullptr) return;
    for (int d = threadIdx.x; d < a.head_dim; d += blockDim.x) {
        a.k_out[b][dst + d] = a.k_pages[src + d];
        a.v_out[b][dst + d] = a.v_pages[src + d];
    }
}

// ---------------------------------------------------------------------------------------------
// Accept commit: index-leaf blocks completed by the accepted path. Mirrors prepare_raw's block
// pooling (0.25 * sum of the four raw BF16 records -> BF16 round) + norm_rotate<128> with the
// block's first-token RoPE coordinate and the index-key norm. Blocks straddling base take their
// committed raw records from the persistent tail state (before), in-tree records from the staged
// per-column records through the accepted path.
// ---------------------------------------------------------------------------------------------
struct IndexCommitKernelArgs {
    const __nv_bfloat16* raw_records; // scratch [128][columns][batch] for this layer
    const std::int32_t* rope_records; // scratch [3][columns][batch]
    const std::int32_t* path;         // [batch][columns]
    const std::int32_t* counts;       // [batch] licensed counts (a + 1)
    const std::int32_t* base_positions; // [batch]
    const std::int32_t* block_tables; // [table_rows][logical_pages]
    int logical_pages;
    const std::int32_t* table_rows;   // [batch]
    __nv_bfloat16* index_keys;        // [pages][16][128] persistent layer index leaves
    std::int64_t key_slot_stride;     // elements between adjacent 4-token block slots
    std::int64_t key_page_stride;     // elements between adjacent pages
    const __nv_bfloat16* tail_raw;    // persistent tail raw_keys [128][3][S]
    std::int64_t tail_raw_column;     // elements per tail column (token offset)
    std::int64_t tail_raw_outer;      // elements per tail slot
    const std::int32_t* tail_rope;    // persistent tail first_rope [3][S]
    std::int64_t tail_rope_column;    // elements per tail slot
    const std::int32_t* source_slots; // [batch]
    const __nv_bfloat16* wik;         // index-key norm [128]
    float epsilon;
    double frequency[32];
    bool unit_offset;
    int columns;
};

template <bool BoundedPhase>
__global__ void index_commit_kernel(const __grid_constant__ IndexCommitKernelArgs a) {
    const int b = blockIdx.x;
    const int lane = threadIdx.x; // 32 lanes
    if (lane >= 32) return;
    const int count = a.counts[b];
    if (count < 1) return;
    const int base = a.base_positions[b];
    const int frontier = base + count;
    const int slot = a.source_slots[b];
    const int table_row = a.table_rows[b];
    const std::int64_t raw_batch = static_cast<std::int64_t>(a.columns) * 128;
    for (int g = base / 4;; ++g) {
        const int p = 4 * g + 3;
        if (p >= frontier) break;
        const int first = 4 * g;
        if (first < 0) break;
        float pooled[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        bool ok = true;
        for (int j = 0; j < 4; ++j) {
            const int token = first + j;
            const __nv_bfloat16* raw = nullptr;
            if (token < base) {
                const int idx = token - (base - base % 4);
                if (idx < 0 || idx >= 3) { ok = false; break; }
                raw = a.tail_raw + idx * a.tail_raw_column + slot * a.tail_raw_outer;
            } else {
                const int k = token - base;
                if (k < 0 || k >= a.columns) { ok = false; break; }
                const int col = a.path[static_cast<std::int64_t>(b) * a.columns + k];
                if (col < 0 || col >= a.columns) { ok = false; break; }
                raw = a.raw_records + static_cast<std::int64_t>(col) * 128 +
                      static_cast<std::int64_t>(b) * raw_batch;
            }
            for (int c = 0; c < 4; ++c)
                pooled[c] += 0.25F * __bfloat162float(raw[lane + 32 * c]);
        }
        if (!ok) continue;
        for (int c = 0; c < 4; ++c)
            pooled[c] = __bfloat162float(__float2bfloat16_rn(pooled[c]));
        const int axis = lane % 3;
        std::int32_t rho = 0;
        if (first < base) {
            rho = a.tail_rope[axis + slot * a.tail_rope_column];
        } else {
            const int k = first - base;
            const int col = a.path[static_cast<std::int64_t>(b) * a.columns + k];
            if (col < 0 || col >= a.columns) continue;
            rho = a.rope_records[axis + static_cast<std::int64_t>(col) * 3 +
                                 static_cast<std::int64_t>(b) * a.columns * 3];
        }
        const float2 sc = prepare_sincos<BoundedPhase>(a.frequency[lane], rho);
        norm_rotate<128>(pooled, a.wik, a.epsilon, sc, lane, a.unit_offset);
        const int page =
            a.block_tables[static_cast<std::int64_t>(table_row) * a.logical_pages +
                           (first >> 6)];
        if (page < 0) continue;
        const int block_slot = (p >> 2) % 16;
        __nv_bfloat16* out = a.index_keys +
                             static_cast<std::int64_t>(page) * a.key_page_stride +
                             static_cast<std::int64_t>(block_slot) * a.key_slot_stride;
        for (int c = 0; c < 4; ++c)
            out[lane + 32 * c] = __float2bfloat16_rn(pooled[c]);
    }
}

// Raw tail state commit along the accepted path (equivalent to qsa_tail_extract with the
// accepted-path records gathered in chain order).
struct TailCommitKernelArgs {
    const __nv_bfloat16* raw_records;
    const std::int32_t* rope_records;
    const std::int32_t* path;
    const std::int32_t* counts;
    const std::int32_t* base_positions;
    const __nv_bfloat16* before_raw;
    std::int64_t before_raw_column;
    std::int64_t before_raw_outer;
    __nv_bfloat16* after_raw;
    std::int64_t after_raw_column;
    std::int64_t after_raw_outer;
    const std::int32_t* before_rope;
    std::int64_t before_rope_column;
    std::int32_t* after_rope;
    std::int64_t after_rope_column;
    const std::int32_t* source_slots;
    const std::int32_t* destination_slots;
    int columns;
};

__global__ void tail_commit_kernel(const __grid_constant__ TailCommitKernelArgs a) {
    const int b = blockIdx.x;
    const int f = threadIdx.x; // 0..127 features
    const int count = a.counts[b];
    const int base = a.base_positions[b];
    const int frontier = base + count;
    const int length = frontier % 4;
    const int begin = frontier - length;
    const int source_slot = a.source_slots[b];
    const int destination_slot = a.destination_slots[b];
    const __nv_bfloat16 zero = __float2bfloat16_rn(0.0f);
    if (f < 128) {
        __nv_bfloat16 values[3] = {zero, zero, zero};
        for (int j = 0; j < 3; ++j) {
            if (j >= length) continue;
            const int token = begin + j;
            if (token < base) {
                values[j] = a.before_raw[f + static_cast<std::int64_t>(j) * a.before_raw_column +
                                         static_cast<std::int64_t>(source_slot) *
                                             a.before_raw_outer];
            } else {
                const int k = token - base;
                const int col = a.path[static_cast<std::int64_t>(b) * a.columns + k];
                if (col < 0 || col >= a.columns) {
                    values[j] = zero;
                } else {
                    values[j] = a.raw_records[static_cast<std::int64_t>(f) +
                                              static_cast<std::int64_t>(col) * 128 +
                                              static_cast<std::int64_t>(b) * a.columns * 128];
                }
            }
        }
        for (int j = 0; j < 3; ++j)
            a.after_raw[f + static_cast<std::int64_t>(j) * a.after_raw_column +
                        static_cast<std::int64_t>(destination_slot) * a.after_raw_outer] =
                values[j];
    }
    if (f < 3) {
        std::int32_t coordinate = 0;
        if (length != 0) {
            if (begin < base) {
                coordinate = a.before_rope[f + static_cast<std::int64_t>(source_slot) *
                                                   a.before_rope_column];
            } else {
                const int k = begin - base;
                const int col = a.path[static_cast<std::int64_t>(b) * a.columns + k];
                if (col >= 0 && col < a.columns) {
                    coordinate = a.rope_records[static_cast<std::int64_t>(f) +
                                                static_cast<std::int64_t>(col) * 3 +
                                                static_cast<std::int64_t>(b) * a.columns * 3];
                }
            }
        }
        a.after_rope[f + static_cast<std::int64_t>(destination_slot) * a.after_rope_column] =
            coordinate;
    }
}

struct ColumnStrides {
    std::int64_t column = 0;
    std::int64_t outer = 0;
};

template <class T>
ColumnStrides column_strides(const Tensor& t) {
    return {t.nb[1] / static_cast<std::int64_t>(sizeof(T)),
            t.nb[2] / static_cast<std::int64_t>(sizeof(T))};
}

} // namespace

QsaTree16ScratchView qsa_tree16_acquire_scratch(int layers, int columns, int batch, int head_dim,
                                                int kv_heads, int logical_pages,
                                                int table_rows_cap, std::string* error) {
    auto fail = [&](const char* why) {
        if (error != nullptr) *error = why;
        return QsaTree16ScratchView{};
    };
    if (layers < 1 || layers > kTreeLayers) return fail("layers out of range (1..256)");
    if (columns < 1 || columns > kTreeColumns) return fail("columns out of range (1..16)");
    if (batch < 1 || batch > kTreeLanes) return fail("batch out of range (1..8)");
    if (head_dim != 256) return fail("head_dim must be 256 for the QSA BF16 paged subset");
    if (kv_heads < 1 || kv_heads > 2) return fail("kv_heads out of range (1..2)");
    if (logical_pages < 1 || logical_pages > 4096)
        return fail("logical_pages out of range (1..4096)");
    if (table_rows_cap < 1 || table_rows_cap > 64)
        return fail("table_rows out of range (1..64)");

    const int pages = 2 * batch;
    const std::size_t kv_page_bytes =
        static_cast<std::size_t>(head_dim) * 64u * static_cast<std::size_t>(kv_heads) * 2u;
    const std::size_t kv_bytes = static_cast<std::size_t>(pages) * kv_page_bytes;
    const std::size_t index_bytes = static_cast<std::size_t>(pages) * 16u * 128u * 2u;
    const std::size_t table_bytes =
        static_cast<std::size_t>(table_rows_cap) * static_cast<std::size_t>(logical_pages) * 4u;
    const std::size_t positions_bytes =
        static_cast<std::size_t>(columns) * static_cast<std::size_t>(batch) * 4u;
    const std::size_t scalar_bytes = static_cast<std::size_t>(batch) * 4u;
    const std::int64_t raw_layer =
        static_cast<std::int64_t>(128) * columns * batch * 2;
    const std::int64_t rope_layer = static_cast<std::int64_t>(3) * columns * batch * 4;
    const std::size_t raw_bytes = static_cast<std::size_t>(layers) * raw_layer;
    const std::size_t rope_bytes = static_cast<std::size_t>(layers) * rope_layer;

    std::size_t cursor = 0;
    const auto take = [&](std::size_t bytes) {
        const std::size_t offset = cursor;
        cursor = align256(cursor + bytes);
        return offset;
    };
    const std::size_t off_k = take(kv_bytes);
    const std::size_t off_v = take(kv_bytes);
    const std::size_t off_index = take(index_bytes);
    const std::size_t off_table = take(table_bytes);
    const std::size_t off_pos = take(positions_bytes);
    const std::size_t off_offsets = take(scalar_bytes);
    const std::size_t off_base = take(scalar_bytes);
    const std::size_t off_raw = take(raw_bytes);
    const std::size_t off_rope = take(rope_bytes);
    const std::size_t total = std::max<std::size_t>(cursor, 256u);

    auto& holder = tree_scratch_holder();
    std::lock_guard<std::mutex> lock(holder.mutex);
    const bool same_geometry =
        holder.view.k_pages != nullptr && holder.view.layers == layers &&
        holder.view.columns == columns && holder.view.batch == batch &&
        holder.view.head_dim == head_dim && holder.view.kv_heads == kv_heads &&
        holder.view.logical_pages == logical_pages && holder.view.table_rows_cap == table_rows_cap;
    if (!same_geometry) {
        if (holder.allocation != nullptr) {
            (void)cudaFree(holder.allocation);
            holder.allocation = nullptr;
            holder.allocation_bytes = 0;
        }
        void* allocation = nullptr;
        const cudaError_t status = cudaMalloc(&allocation, total);
        if (status != cudaSuccess) {
            (void)cudaGetLastError();
            return fail("cudaMalloc for the QSA tree scratch failed");
        }
        holder.allocation = allocation;
        holder.allocation_bytes = total;
        for (auto& meta : holder.meta) meta = TreeLayerMeta{};
    } else if (holder.allocation_bytes < total) {
        // Same geometry implies the same size; defensive only.
        return fail("QSA tree scratch geometry/size mismatch");
    }
    auto* base = static_cast<std::uint8_t*>(holder.allocation);
    QsaTree16ScratchView view{};
    view.k_pages = base + off_k;
    view.v_pages = base + off_v;
    view.index_keys = base + off_index;
    view.block_tables = reinterpret_cast<std::int32_t*>(base + off_table);
    view.stage_positions = reinterpret_cast<std::int32_t*>(base + off_pos);
    view.offsets_zero = reinterpret_cast<std::int32_t*>(base + off_offsets);
    view.base_positions = reinterpret_cast<std::int32_t*>(base + off_base);
    view.raw_records = base + off_raw;
    view.rope_records = base + off_rope;
    view.raw_layer_bytes = raw_layer;
    view.rope_layer_bytes = rope_layer;
    view.pages = pages;
    view.logical_pages = logical_pages;
    view.table_rows_cap = table_rows_cap;
    view.layers = layers;
    view.columns = columns;
    view.batch = batch;
    view.head_dim = head_dim;
    view.kv_heads = kv_heads;
    holder.view = view;
    return view;
}

bool qsa_tree16_record_layer_meta(int layer, const void* index_key_norm, float rms_epsilon,
                                  float rope_theta, bool norm_unit_offset) noexcept {
    if (layer < 0 || layer >= kTreeLayers || index_key_norm == nullptr) return false;
    auto& holder = tree_scratch_holder();
    std::lock_guard<std::mutex> lock(holder.mutex);
    holder.meta[layer].index_key_norm = index_key_norm;
    holder.meta[layer].rms_epsilon = rms_epsilon;
    holder.meta[layer].rope_theta = rope_theta;
    holder.meta[layer].norm_unit_offset = norm_unit_offset;
    return true;
}

void qsa_tree16_gather_kv_columns(const QsaTree16GatherArgs& args, cudaStream_t stream) {
    if (args.k_pages == nullptr || args.v_pages == nullptr || args.columns < 1 ||
        args.columns > kTreeColumns || args.batch < 1 || args.batch > kTreeLanes ||
        args.head_dim != 256 || args.kv_heads < 1 || args.kv_heads > 2) {
        throw std::invalid_argument("qsa_tree16_gather_kv_columns: invalid geometry");
    }
    GatherKernelArgs kernel{};
    kernel.k_pages = static_cast<const std::uint16_t*>(args.k_pages);
    kernel.v_pages = static_cast<const std::uint16_t*>(args.v_pages);
    for (int b = 0; b < args.batch; ++b) {
        if (args.k_out[b] == nullptr || args.v_out[b] == nullptr)
            throw std::invalid_argument("qsa_tree16_gather_kv_columns: null column scratch");
        if (args.base[b] < 0)
            throw std::invalid_argument("qsa_tree16_gather_kv_columns: negative base position");
        kernel.k_out[b] = static_cast<std::uint16_t*>(args.k_out[b]);
        kernel.v_out[b] = static_cast<std::uint16_t*>(args.v_out[b]);
        kernel.base[b] = args.base[b];
    }
    kernel.columns = args.columns;
    kernel.head_dim = args.head_dim;
    kernel.kv_heads = args.kv_heads;
    gather_kv_columns_kernel<<<dim3(args.columns, args.batch, args.kv_heads), 256, 0, stream>>>(
        kernel);
    check_cuda(cudaGetLastError(), "gather_kv_columns launch failed");
}

bool qsa_tree16_commit_index_tail(const QsaTree16CommitIndexTailArgs& args, cudaStream_t stream) {
    // Snapshot the scratch state and per-layer metadata under the holder lock.
    QsaTree16ScratchView scratch{};
    TreeLayerMeta meta{};
    {
        auto& holder = tree_scratch_holder();
        std::lock_guard<std::mutex> lock(holder.mutex);
        scratch = holder.view;
        if (scratch.raw_records == nullptr || args.layer < 0 || args.layer >= scratch.layers)
            return false;
        meta = holder.meta[args.layer];
        if (meta.index_key_norm == nullptr) return false;
    }
    const int columns = scratch.columns;
    const int batch = scratch.batch;
    if (args.path == nullptr || args.licensed_counts == nullptr || args.table_rows == nullptr ||
        args.index.keys.data == nullptr || args.index.block_tables.data == nullptr ||
        args.before.raw_keys.data == nullptr || args.after.raw_keys.data == nullptr ||
        args.before.first_rope.data == nullptr || args.after.first_rope.data == nullptr ||
        args.before.slots.data == nullptr || args.after.slots.data == nullptr || columns < 1 ||
        batch < 1) {
        return false;
    }
    const auto* raw_layer = reinterpret_cast<const __nv_bfloat16*>(
        scratch.raw_records + static_cast<std::int64_t>(args.layer) * scratch.raw_layer_bytes);
    const auto* rope_layer = reinterpret_cast<const std::int32_t*>(
        scratch.rope_records + static_cast<std::int64_t>(args.layer) * scratch.rope_layer_bytes);
    const auto before_raw = column_strides<__nv_bfloat16>(args.before.raw_keys);
    const auto after_raw = column_strides<__nv_bfloat16>(args.after.raw_keys);
    const auto before_rope = column_strides<std::int32_t>(args.before.first_rope);
    const auto after_rope = column_strides<std::int32_t>(args.after.first_rope);
    const std::int64_t key_slot_stride = args.index.keys.nb[1] / 2;
    const std::int64_t key_page_stride = args.index.keys.nb[3] / 2;
    const int logical_pages = args.index.block_tables.ne[0];
    if (logical_pages < 1 || key_slot_stride <= 0 || key_page_stride <= 0) return false;

    double frequency[32]{};
    for (int i = 0; i < 32; ++i)
        frequency[i] = std::pow(static_cast<double>(meta.rope_theta), -double(i) / 32.0);

    IndexCommitKernelArgs index{};
    index.raw_records = raw_layer;
    index.rope_records = rope_layer;
    index.path = args.path;
    index.counts = args.licensed_counts;
    index.base_positions = scratch.base_positions;
    index.block_tables = static_cast<const std::int32_t*>(args.index.block_tables.data);
    index.logical_pages = logical_pages;
    index.table_rows = args.table_rows;
    index.index_keys = static_cast<__nv_bfloat16*>(args.index.keys.data);
    index.key_slot_stride = key_slot_stride;
    index.key_page_stride = key_page_stride;
    index.tail_raw = static_cast<const __nv_bfloat16*>(args.before.raw_keys.data);
    index.tail_raw_column = before_raw.column;
    index.tail_raw_outer = before_raw.outer;
    index.tail_rope = static_cast<const std::int32_t*>(args.before.first_rope.data);
    index.tail_rope_column = before_rope.column;
    index.source_slots = static_cast<const std::int32_t*>(args.before.slots.data);
    index.wik = static_cast<const __nv_bfloat16*>(meta.index_key_norm);
    index.epsilon = meta.rms_epsilon;
    for (int i = 0; i < 32; ++i) index.frequency[i] = frequency[i];
    index.unit_offset = meta.norm_unit_offset;
    index.columns = columns;

    TailCommitKernelArgs tail{};
    tail.raw_records = raw_layer;
    tail.rope_records = rope_layer;
    tail.path = args.path;
    tail.counts = args.licensed_counts;
    tail.base_positions = scratch.base_positions;
    tail.before_raw = static_cast<const __nv_bfloat16*>(args.before.raw_keys.data);
    tail.before_raw_column = before_raw.column;
    tail.before_raw_outer = before_raw.outer;
    tail.after_raw = static_cast<__nv_bfloat16*>(args.after.raw_keys.data);
    tail.after_raw_column = after_raw.column;
    tail.after_raw_outer = after_raw.outer;
    tail.before_rope = static_cast<const std::int32_t*>(args.before.first_rope.data);
    tail.before_rope_column = before_rope.column;
    tail.after_rope = static_cast<std::int32_t*>(args.after.first_rope.data);
    tail.after_rope_column = after_rope.column;
    tail.source_slots = static_cast<const std::int32_t*>(args.before.slots.data);
    tail.destination_slots = static_cast<const std::int32_t*>(args.after.slots.data);
    tail.columns = columns;

    if (meta.rope_theta >= 1.0f) {
        index_commit_kernel<true><<<batch, 32, 0, stream>>>(index);
    } else {
        index_commit_kernel<false><<<batch, 32, 0, stream>>>(index);
    }
    check_cuda(cudaGetLastError(), "index commit launch failed");
    tail_commit_kernel<<<batch, 128, 0, stream>>>(tail);
    check_cuda(cudaGetLastError(), "tail commit launch failed");
    static int commit_log_count = 0;
    if (commit_log_count < 256) {
        ++commit_log_count;
        std::fprintf(stderr, "[qsa-tree16] commit layer=%d columns=%d batch=%d index_tail=1\n",
                     args.layer, columns, batch);
        std::fflush(stderr);
    }
    return true;
}

} // namespace ninfer::ops::detail::qsa
