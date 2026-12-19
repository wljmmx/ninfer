#pragma once

#include "ops/softmax_attention/qsa/sparse_gqa_cache.cuh"

#include <algorithm>

namespace ninfer::ops::detail::qsa {

enum class SparseGqaLoad { Direct, Staged, InPlace };

template <KvCacheStorage Storage, int N, bool Separate>
struct SparseGqaRaw {};

template <KvCacheStorage Storage, int N>
struct SparseGqaRaw<Storage, N, true> {
    static_assert(kSparseQuantized<Storage>);
    using K = SparseGqaCodec<Storage, true>;
    using V = SparseGqaCodec<Storage, false>;
    alignas(16) std::uint8_t codes[N * std::max(K::code_bytes, V::code_bytes)];
    alignas(16) std::uint8_t scales[N * std::max(K::scale_bytes, V::scale_bytes)];
};

template <KvCacheStorage Storage, int N, int Warps, SparseGqaLoad Load = SparseGqaLoad::Direct,
          bool SingleKV = false>
struct SparseGqaStorage : SparseGqaRaw<Storage, N, Load == SparseGqaLoad::Staged> {
    static constexpr int kKvWords = (SingleKV ? 1 : 2) * N * 256;
    // For a one-warp non-rotated direct kernel partial is never touched (it only feeds the
    // Warps>1 merge and the rotated-value inverse epilogue). Keeping its old 16 KB in the union
    // would alone prevent SingleKV from shrinking the allocation.
    static constexpr int kPartialWords =
        (Warps > 1 || kSparseRotatedValue<Storage>) ? Warps * 16 * 256 : 1;
    union {
        std::uint16_t kv[kKvWords];
        float partial[kPartialWords];
    };

    // Address staging ends before warp reduction. The four address planes fit the same
    // space as reduction statistics, preserving the three-CTA allocation for 32-key tiles.
    union {
        struct {
            const std::uint8_t *key[N / 4], *value[N / 4], *key_scale[N / 4],
                *value_scale[N / 4];
        } addresses;

        struct {
            float maximum[Warps * 16], sum[Warps * 16];
        } statistics;
    };
};

template <KvCacheStorage Storage, int N, int Warps, SparseGqaLoad Load, bool Streamed = false,
          bool SingleKV = false>
__device__ void
sparse_gqa_addresses(const SparseGqaArguments& a,
                     SparseGqaStorage<Storage, N, Warps, Load, SingleKV>& s, SparseGqaWork work,
                     std::int64_t q, int head, int start, int end) {
    const int i = threadIdx.x;
    if (i < N / 4 && start + i * 4 < end) {
        const int ordinal = start / 4 + i;
        // Distinct ids covering every complete block denote the full prefix in any order.
        const int g          = ordinal < work.count
                                   ? (work.count == work.complete ? ordinal : a.ids[q * a.selected + ordinal])
                                   : work.complete;
        const int table_row = a.table_rows[q / a.tokens];
        if constexpr (Streamed) {
            // The streamed branch addresses a 4-token block directly. Its residency map is keyed by
            // the table row as well as the logical block so independent lanes with the same g do
            // not alias one another. The slot block itself holds [head][4 tokens][plane].
            const std::int64_t global =
                std::int64_t(table_row) * a.stream_block_stride + g;
            const int slot = a.stream_slots[global];
            if (slot >= 0) {
                const std::int64_t offset = std::int64_t(slot) * a.key.page +
                                            std::int64_t(head) * a.key.head;
                s.addresses.key[i] =
                    a.key.data + offset;
                s.addresses.value[i] =
                    a.value.data + std::int64_t(slot) * a.value.page +
                    std::int64_t(head) * a.value.head;
                if constexpr (kSparseQuantized<Storage>) {
                    s.addresses.key_scale[i] =
                        a.key_scale.data + std::int64_t(slot) * a.key_scale.page +
                        std::int64_t(head) * a.key_scale.head;
                    s.addresses.value_scale[i] =
                        a.value_scale.data + std::int64_t(slot) * a.value_scale.page +
                        std::int64_t(head) * a.value_scale.head;
                }
            } else {
                // Overflow/eviction residue: read the authoritative host block directly through
                // UVA rather than dereferencing slot -1. This path is slow by design but exact.
                if (a.debug_fallback_reads != nullptr) {
                    atomicAdd(a.debug_fallback_reads, 1ULL);
                }
                // NINFER_QSA_SAFE_HOST_FALLBACK: with a pinned-window slot table the host block is
                // window[host_slot_table[global]], not window[global]. The latter is only valid
                // when the window is the whole backing and slots were allocated in block order.
                // An unpinned block (-1) is clamped to window slot 0 so this can never read past
                // the window.
                std::int64_t host_block = global;
                if (a.stream_host_slots != nullptr) {
                    const int host_slot = a.stream_host_slots[global];
                    host_block = host_slot >= 0 ? static_cast<std::int64_t>(host_slot) : 0;
                }
                s.addresses.key[i] =
                    a.host_key.data + host_block * a.host_key.page +
                    std::int64_t(head) * a.host_key.head;
                s.addresses.value[i] =
                    a.host_value.data + host_block * a.host_value.page +
                    std::int64_t(head) * a.host_value.head;
                if constexpr (kSparseQuantized<Storage>) {
                    s.addresses.key_scale[i] =
                        a.host_key_scale.data + host_block * a.host_key_scale.page +
                        std::int64_t(head) * a.host_key_scale.head;
                    s.addresses.value_scale[i] =
                        a.host_value_scale.data + host_block * a.host_value_scale.page +
                        std::int64_t(head) * a.host_value_scale.head;
                }
            }
        } else {
            const int page = a.tables[std::int64_t(table_row) * a.table_stride + g / 16];
            const int row = 4 * (g % 16);
            s.addresses.key[i] = a.key.data + page * a.key.page + head * a.key.head +
                                 row * a.key.row;
            s.addresses.value[i] = a.value.data + page * a.value.page + head * a.value.head +
                                   row * a.value.row;
            if constexpr (kSparseQuantized<Storage>) {
                s.addresses.key_scale[i] = a.key_scale.data + page * a.key_scale.page +
                                           head * a.key_scale.head + row * a.key_scale.row;
                s.addresses.value_scale[i] = a.value_scale.data + page * a.value_scale.page +
                                              head * a.value_scale.head + row * a.value_scale.row;
            }
        }
    }
    __syncthreads();
}

template <KvCacheStorage Storage, int N, int Warps, bool Vector, bool Key, SparseGqaLoad Load,
          bool SingleKV = false>
__device__ void sparse_gqa_stage(const SparseGqaArguments& a,
                                 SparseGqaStorage<Storage, N, Warps, Load, SingleKV>& s, int start,
                                 int end, int column_base = 0, int columns = 256) {
    using Codec      = SparseGqaCodec<Storage, Key>;
    const auto plane = Key ? a.key : a.value, scale_plane = Key ? a.key_scale : a.value_scale;
    const auto* addresses       = Key ? s.addresses.key : s.addresses.value;
    const auto* scale_addresses = Key ? s.addresses.key_scale : s.addresses.value_scale;
    auto* decoded               = s.kv + ((Key || SingleKV) ? 0 : N * 256);
    if constexpr (Load != SparseGqaLoad::Direct) {
        static_assert(kSparseQuantized<Storage> && Vector);
        constexpr int Row = Load == SparseGqaLoad::InPlace ? Codec::packed_row : Codec::code_bytes;
        std::uint8_t *codes, *scales;
        if constexpr (Load == SparseGqaLoad::InPlace) {
            codes  = reinterpret_cast<std::uint8_t*>(decoded) + N * (512 - Row);
            scales = codes + Codec::code_bytes;
        } else {
            codes  = s.codes;
            scales = s.scales;
        }
        constexpr int ScaleRow = Load == SparseGqaLoad::InPlace ? Row : Codec::scale_bytes;
        for (int i = threadIdx.x; i < N * (Codec::code_bytes / 16); i += Warps * 32) {
            const int row = i / (Codec::code_bytes / 16), d = i % (Codec::code_bytes / 16) * 16;
            auto* dst = codes + row * Row + d;
            if (start + row < end)
                cp_async<16>(dst, addresses[row / 4] + row % 4 * plane.row + d);
            else
                store_vec(dst, make_int4(0, 0, 0, 0));
        }
        if constexpr (Codec::scale_bytes == 2) {
            // Async copies require at least four bytes. Pair rows within the same logical
            // four-token block; a partial final pair reads only its live half.
            const int row = threadIdx.x * 2;
            if (row < N) {
                auto* dst = scales + row * ScaleRow;
                if (start + row < end) {
                    const auto* src = scale_addresses[row / 4] + row % 4 * scale_plane.row;
                    if (scale_plane.row == 2 && reinterpret_cast<std::uintptr_t>(src) % 4 == 0 &&
                        start + row + 1 < end)
                        cp_async<4>(dst, src);
                    else {
                        const __half x = *reinterpret_cast<const __half*>(src);
                        const __half y =
                            start + row + 1 < end
                                ? *reinterpret_cast<const __half*>(src + scale_plane.row)
                                : __float2half_rn(0);
                        *reinterpret_cast<__half2*>(dst) = __halves2half2(x, y);
                    }
                } else
                    *reinterpret_cast<unsigned*>(dst) = 0;
            }
        } else {
            constexpr int Bytes = Codec::scale_bytes;
            const int row       = threadIdx.x;
            if (row < N) {
                auto* dst = scales + row * ScaleRow;
                if (start + row < end) {
                    const auto* src = scale_addresses[row / 4] + row % 4 * scale_plane.row;
                    if (reinterpret_cast<std::uintptr_t>(src) % Bytes == 0)
                        cp_async<Bytes>(dst, src);
                    else {
#pragma unroll
                        for (int i = 0; i < Bytes; ++i) dst[i] = src[i];
                    }
                } else {
#pragma unroll
                    for (int i = 0; i < Bytes; ++i) dst[i] = 0;
                }
            }
        }
    } else {
        // Keep `unroll 1`: the kernel already sits at 255 registers, and unrolling this loop by two
        // measured 694,848 -> 718,896 instructions with local sectors 25,712 -> 138,576 - the
        // strength reduction it enables costs more spill than it saves.
        //
        // `column_base`/`columns` narrow the value plane to the columns this block owns. The row
        // stride stays 256 so the swizzle, and with it the bank pattern of the PV ldmatrix, is
        // exactly the one the wide copy used.
        const int groups = columns / 8;
#pragma unroll 1
        for (int i = threadIdx.x; i < N * groups; i += Warps * 32) {
            const int row = i / groups, d = column_base + i % groups * 8;
            auto* dst = decoded + row * 256 + causal_swizzle(row, d);
            if (start + row >= end)
                store_vec(dst, make_int4(0, 0, 0, 0));
            else {
                const auto* src = addresses[row / 4] + row % 4 * plane.row;
                if constexpr (!kSparseQuantized<Storage> && Vector)
                    cp_async<16>(dst, src + 2 * d);
                else {
                    const std::uint8_t* scales = nullptr;
                    if constexpr (kSparseQuantized<Storage>)
                        scales =
                            scale_addresses[row / 4] + row % 4 * scale_plane.row;
                    store_vec(dst, sparse_gqa_expand<Storage, Key, Vector>(src, scales, d));
                }
            }
        }
    }
}

// Expand a prefix only while its destination ends below unread packed bytes. The final
// overlapping rows first load all operands, synchronize, and then publish expanded words.
template <KvCacheStorage Storage, bool Key, int N, int Warps, int Begin = 0>
__device__ __forceinline__ void sparse_gqa_expand_in_place(std::uint16_t* dst,
                                                           const std::uint8_t* raw) {
    using Codec       = SparseGqaCodec<Storage, Key>;
    constexpr int Row = Codec::packed_row, Safe = (N - Begin) * (512 - Row) / 512,
                  Rows = Safe > 0 ? Safe : 1;
    if constexpr (Safe == 0) {
        int4 values{};
        if (threadIdx.x < 32)
            values = sparse_gqa_expand<Storage, Key, true>(
                raw + Begin * Row, raw + Begin * Row + Codec::code_bytes, threadIdx.x * 8);
        __syncthreads();
        if (threadIdx.x < 32)
            store_vec(dst + Begin * 256 + causal_swizzle(Begin, threadIdx.x * 8), values);
    } else {
        for (int i = threadIdx.x; i < Rows * 32; i += Warps * 32) {
            const int row = Begin + i / 32, d = i % 32 * 8;
            store_vec(dst + row * 256 + causal_swizzle(row, d),
                      sparse_gqa_expand<Storage, Key, true>(
                          raw + row * Row, raw + row * Row + Codec::code_bytes, d));
        }
    }
    __syncthreads();
    if constexpr (Begin + Rows < N)
        sparse_gqa_expand_in_place<Storage, Key, N, Warps, Begin + Rows>(dst, raw);
}

template <KvCacheStorage Storage, bool Key, int N, int Warps, SparseGqaLoad Load,
          bool SingleKV = false>
__device__ void
sparse_gqa_expand_stage(SparseGqaStorage<Storage, N, Warps, Load, SingleKV>& s) {
    using Codec = SparseGqaCodec<Storage, Key>;
    auto* dst   = s.kv + ((Key || SingleKV) ? 0 : N * 256);
    if constexpr (Load == SparseGqaLoad::InPlace) {
        constexpr int Row = Codec::packed_row;
        auto* raw         = reinterpret_cast<std::uint8_t*>(dst) + N * (512 - Row);
        if constexpr (Codec::scale_bytes == 2) {
            const int row = threadIdx.x * 2;
            if (row < N)
                *reinterpret_cast<__half*>(raw + (row + 1) * Row + Codec::code_bytes) =
                    reinterpret_cast<const __half*>(raw + row * Row + Codec::code_bytes)[1];
            __syncthreads();
        }
        sparse_gqa_expand_in_place<Storage, Key, N, Warps>(dst, raw);
    } else if constexpr (Load == SparseGqaLoad::Staged) {
        for (int i = threadIdx.x; i < N * 32; i += Warps * 32) {
            const int row = i / 32, d = i % 32 * 8;
            store_vec(dst + row * 256 + causal_swizzle(row, d),
                      sparse_gqa_expand<Storage, Key, true>(s.codes + row * Codec::code_bytes,
                                                            s.scales + row * Codec::scale_bytes,
                                                            d));
        }
        __syncthreads();
    }
}
} // namespace ninfer::ops::detail::qsa
