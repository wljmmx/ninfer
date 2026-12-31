#include "ops/linear_attention/gated_delta_net/chunked/launch.h"
#include "ops/common/numeric/math.cuh"
#include "ops/common/numeric/convert.cuh"
#include "ops/common/cuda/mma.cuh"
#include "ops/common/cuda/reduce.cuh"

#include <cstdio>

namespace ninfer::ops::detail::gated_delta_net::chunked {
namespace {

template <int CH>
struct PrepareShared {
    QkChunk<CH> qk;
    ControlChunk<CH> control;
    float prefix[CH];
    float beta[CH];
    float lower[CH * CH];
    float carry; // Ledger 220: first warp's inclusive scan total, carried into the second at CH=64.
    float total; // G over the whole chunk, i.e. prefix[CH-1].
};

template <int CH, bool Normalize>
__global__
__launch_bounds__(256, CH >= 64 ? 1 : 2) void prepare_kernel(
    Arguments args, QkChunk<CH>* __restrict__ qk_workspace,
    ControlChunk<CH>* __restrict__ control_workspace) {
    // Ledger 220: a 64-token packet is 77 KB of scratch, past the 48 KB static limit, so the block
    // takes it from the dynamic pool like the recurrence does.
    extern __shared__ __align__(256) unsigned char backing[];
    auto& sm = *reinterpret_cast<PrepareShared<CH>*>(backing);
    const int tid = threadIdx.x, lane = tid & 31;
    // One block per (value head, chunk, row). The row's resolved view carries its live token
    // count, so a chunk entirely past the row's live prefix writes nothing and returns; the
    // workspace keeps a fixed chunk stride per row (chunk_count of the physical width), which is
    // the single-lane stride whenever batch == 1.
    const int chunks_ws = chunk_count<CH>(args.width);
    const int batch_row = static_cast<int>(blockIdx.z);
    const Arguments local = resolve_row_arguments(args, batch_row);
    const int head = blockIdx.x % local.value_heads, chunk = blockIdx.x / local.value_heads;
    if (chunk * CH >= local.tokens) { return; }
    const int start = chunk * CH, length = min(CH, local.tokens - start);
    const int group = local.value_heads / local.qk_heads, qh = head / group;
    // 16 lanes cover one row's 128-dim stripe (16 x 8 values). A warp therefore holds two rows, and
    // `warp_sum<16>` keeps the two halves separate. Rows advance by 16 so CH=32 does two passes and
    // CH=16 keeps exactly the original one.
    const int col = (tid & 15) * 8;
    for (int row = tid / 16; row < CH; row += 16) {
        const auto qo = (static_cast<std::int64_t>(start + row) * local.qk_heads + qh) * kStateDim;
        float q[8]{}, k[8]{};
        if (row < length) {
            const uint4 qp = load_vec<uint4>(local.q + qo + col);
            const uint4 kp = load_vec<uint4>(local.k + qo + col);
            const auto* qb = reinterpret_cast<const __nv_bfloat16*>(&qp);
            const auto* kb = reinterpret_cast<const __nv_bfloat16*>(&kp);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                q[i] = __bfloat162float(qb[i]);
                k[i] = __bfloat162float(kb[i]);
            }
        }
        if constexpr (Normalize) {
            float qs = 0, ks = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                qs = fmaf(q[i], q[i], qs);
                ks = fmaf(k[i], k[i], ks);
            }
            qs             = warp_sum<16>(qs);
            ks             = warp_sum<16>(ks);
            const float qi = rsqrtf(qs + kNormEps), ki = rsqrtf(ks + kNormEps);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                q[i] *= qi;
                k[i] *= ki;
            }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            sm.qk.q[vector_index(row, col + i)] = __float2bfloat16_rn(q[i]);
            sm.qk.k[vector_index(row, col + i)] = __float2bfloat16_rn(k[i]);
        }
    }
    if (tid < 32) sm.control.padding[tid] = 0;
    // Ledger 220: the chunk scan. CH=16 uses the low half of a warp, CH=32 a whole warp, and CH=64
    // two warps - which needs the first warp's inclusive total carried into the second. Handing a
    // 16-lane mask to threads 32..63 (what the CH<=32 form did) is undefined and faulted at CH=64.
    {
        float g = 0.0F;
        if (tid < CH) {
            const auto off = static_cast<std::int64_t>(start + tid) * local.value_heads + head;
            g              = tid < length ? local.g[off] : 0.0F;
            sm.beta[tid]   = tid < length ? local.beta[off] : 0.0F;
        }
        constexpr unsigned scan_mask = CH == 16 ? 0x0000ffffU : 0xffffffffU;
        constexpr int scan_width     = CH == 16 ? 16 : 32;
        if (tid < CH) {
#pragma unroll
            for (int offset = 1; offset < scan_width; offset <<= 1) {
                const float previous = __shfl_up_sync(scan_mask, g, offset, scan_width);
                if (lane >= offset) g += previous;
            }
            sm.prefix[tid] = g;
        }
        if constexpr (CH > 32) {
            if (tid == 31) { sm.carry = g; }
            __syncthreads();
            if (tid >= 32 && tid < CH) {
                g += sm.carry;
                sm.prefix[tid] = g;
            }
        }
        if (tid == CH - 1) { sm.total = g; }
        __syncthreads();
        if (tid < CH) {
            sm.control.prefix[tid] = exp2_approx(g * kLog2E);
            sm.control.suffix[tid] = exp2_approx((sm.total - g) * kLog2E);
        }
    }
    __syncthreads();

    // Both products consume the same represented Q/K that recurrence will load. The Gram matrix is
    // CH x CH: NT n-tiles of 8 columns and MT m-tiles of 16 rows, which is (2,1) at CH=16 (the
    // original shape) and (4,2) at CH=32.
    constexpr int NT = CH / 8;
    constexpr int MT = CH / 16;
    // Parallel over (matrix, n-tile): warps 0..3 accumulate the K rows (lower), warps 4..7 the Q
    // rows (mqk). The old form ran both matrices on a single warp each (tid < 64), leaving six
    // warps idle and paying the whole Gram latency twice. Every output tile keeps the exact k
    // accumulation order of the single-warp form (fixed n-tile, same offset/mt loop nest, same
    // mma_bf16 sequence per fragment), so the values are bit-identical - only independent output
    // tiles now run on different warps. Per-warp acc also shrinks from NT*MT to MT fragments.
    {
        const int warp        = tid >> 5;
        const bool query      = warp >= 4;
        const int n_first     = warp & 3;
        const auto* a         = query ? sm.qk.q : sm.qk.k;
        constexpr int kNTiles = NT > 4 ? NT / 4 : 1;
#pragma unroll
        for (int ni = 0; ni < kNTiles; ++ni) {
            const int n = n_first + ni * 4;
            if (n >= NT) continue;   // CH=16: warps 2/3 (and 6/7) hold no 8-column tile
            float acc[MT][4]{};
#pragma unroll
            for (int offset = 0; offset < kStateDim; offset += 16) {
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    unsigned af[4];
                    ldmatrix_x4(af[0], af[1], af[2], af[3],
                                smem_addr(a + vector_index(mt * 16 + (lane & 7) + ((lane >> 3) & 1) * 8,
                                                           offset + (lane >> 4) * 8)));
                    unsigned bf[2];
                    ldmatrix_x2(bf[0], bf[1],
                                smem_addr(sm.qk.k + vector_index(n * 8 + (lane & 7),
                                                                 offset + ((lane >> 3) & 1) * 8)));
                    mma_bf16(acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3], af[0], af[1], af[2],
                             af[3], bf[0], bf[1]);
                }
            }
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int r = mt * 16 + lane / 4 + (i / 2) * 8;
                    const int c = n * 8 + (lane & 3) * 2 + (i & 1);
                    // Do not evaluate upper-triangle exponentials: g can be strongly negative.
                    const float value =
                        r >= c ? acc[mt][i] * exp2_approx((sm.prefix[r] - sm.prefix[c]) * kLog2E)
                               : 0.0F;
                    if (query)
                        sm.control.mqk[square_index<CH>(r, c)] = value;
                    else
                        sm.lower[r * CH + c] = r > c ? sm.beta[r] * value : 0.0F;
                }
            }
        }
    }
    __syncthreads();
    // Ledger 220: block lower-triangular solve representation, one code path for every width. Each
    // 16-row diagonal block is inverted in place (the same warp-serial routine CH=16 always used),
    // then every below-diagonal block is folded through its row block's inverse.
    {
        constexpr int MB = CH / 16;
        auto& solve      = sm.control.solve;
        if (tid < 32) {
            // Lanes 16..31 mirror 0..15; they write the same values, which keeps every __syncwarp in
            // the loop converged.
            const int c = lane & 15;
            for (int b = 0; b < MB; ++b) {
#pragma unroll 4
                for (int r = 0; r < 16; ++r) {
                    float a = r == c ? 1.0F : 0.0F;
#pragma unroll 4
                    for (int j = 0; j < r; ++j)
                        a = fmaf(-sm.lower[(16 * b + r) * CH + 16 * b + j],
                                 solve.diag[b][square_index<16>(j, c)], a);
                    solve.diag[b][square_index<16>(r, c)] = a;
                    __syncwarp();
                }
                // Fold diag(beta) into each column of the block.
#pragma unroll 4
                for (int r = 0; r < 16; ++r)
                    solve.diag[b][square_index<16>(r, c)] *= sm.beta[16 * b + c];
                __syncwarp();
            }
            // C_ij = -S_i L_ij for every below-diagonal block, so the recurrence needs one MMA each.
            for (int i = 1; i < MB; ++i) {
                for (int j = 0; j < i; ++j) {
                    float* dst = solve.cross[SolvePlanes<CH>::kPairIndex(i, j)];
#pragma unroll 4
                    for (int r = 0; r < 16; ++r) {
                        float sum = 0.0F;
#pragma unroll 4
                        for (int q = 0; q < 16; ++q)
                            sum = fmaf(solve.diag[i][square_index<16>(r, q)],
                                       sm.lower[(16 * i + q) * CH + 16 * j + c], sum);
                        dst[square_index<16>(r, c)] = -sum;
                    }
                }
            }
        }
        __syncthreads();
    }
    __syncthreads();

    // Packets are laid out [chunk, head, row] with a fixed per-row stride of the physical width's
    // chunk count, so a ragged row's shorter packet run leaves the rest of its region untouched.
    auto* ctrl = reinterpret_cast<uint4*>(
        control_workspace +
        (static_cast<std::int64_t>(head) +
         static_cast<std::int64_t>(batch_row) * local.value_heads) *
            chunks_ws +
        chunk);
    const auto* src  = reinterpret_cast<const uint4*>(&sm.control);
    for (int i = tid; i < int(sizeof(ControlChunk<CH>) / 16); i += 256) ctrl[i] = src[i];
    // Only the first value head in a group publishes Q/K. Other producers never read this
    // workspace; the following kernel supplies the only producer/consumer synchronization.
    if (head % group == 0) {
        auto* dst = reinterpret_cast<uint4*>(
            qk_workspace +
            (static_cast<std::int64_t>(qh) +
             static_cast<std::int64_t>(batch_row) * local.qk_heads) *
                chunks_ws +
            chunk);
        const auto* data = reinterpret_cast<const uint4*>(&sm.qk);
#pragma unroll
        for (int i = tid; i < int(sizeof(QkChunk<CH>) / 16); i += 256) dst[i] = data[i];
    }
}

template <int CH>
void launch_prepare_impl(const Arguments& args, char* qk, char* control, bool normalize_qk,
                         cudaStream_t stream) {
    // The grid covers the physical width's chunks; per-row blocks past a row's live prefix exit
    // inside the kernel, so one launch serves ragged rows.
    const dim3 grid(static_cast<unsigned>(static_cast<std::int64_t>(args.value_heads) *
                                          chunk_count<CH>(args.width)),
                    1, static_cast<unsigned>(args.batch));
    auto* qk_chunk      = reinterpret_cast<QkChunk<CH>*>(qk);
    auto* control_chunk = reinterpret_cast<ControlChunk<CH>*>(control);
    constexpr int shared_bytes = sizeof(PrepareShared<CH>);
    static_assert(shared_bytes <= 101376, "guided-delta prepare stage exceeds sm_89 shared memory");
    CUDA_CHECK(cudaFuncSetAttribute(prepare_kernel<CH, true>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes));
    CUDA_CHECK(cudaFuncSetAttribute(prepare_kernel<CH, false>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes));
    if (normalize_qk)
        prepare_kernel<CH, true><<<grid, 256, shared_bytes, stream>>>(args, qk_chunk, control_chunk);
    else
        prepare_kernel<CH, false><<<grid, 256, shared_bytes, stream>>>(args, qk_chunk, control_chunk);
    CUDA_CHECK(cudaGetLastError());
    // Ledger 185: one-shot probe. Reads the first head's first chunk back so the CH=16 and CH=32
    // arms can be compared at the boundary between prepare and the recurrence: if these match, the
    // zero is produced downstream, otherwise it is the Gram/solve stage.
    if (std::getenv("NINFER_GDN_DUMP") != nullptr) {
        ControlChunk<CH> cp{};
        QkChunk<CH> qp{};
        CUDA_CHECK(cudaMemcpyAsync(&cp, control_chunk, sizeof(cp), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(&qp, qk_chunk, sizeof(qp), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const double s0 = cp.solve.diag[0][0];
        const double s1 = cp.solve.diag[0][1];
        std::fprintf(stderr,
                     "[gdn-dump] ch=%d solve0=%.6f solve1=%.6f mqk0=%.6f mqk1=%.6f prefix0=%.6f "
                     "suffix0=%.6f q0=%.6f q1=%.6f k0=%.6f k1=%.6f\n",
                     CH, s0, s1, double(cp.mqk[0]), double(cp.mqk[1]), double(cp.prefix[0]),
                     double(cp.suffix[0]), __bfloat162float(qp.q[0]), __bfloat162float(qp.q[1]),
                     __bfloat162float(qp.k[0]), __bfloat162float(qp.k[1]));
        std::fflush(stderr);
    }
}
} // namespace

void launch_prepare(int ch, const Arguments& args, char* qk, char* control, bool normalize_qk,
                    cudaStream_t stream) {
    if (ch == 64) { return launch_prepare_impl<64>(args, qk, control, normalize_qk, stream); }
    if (ch == 32) { return launch_prepare_impl<32>(args, qk, control, normalize_qk, stream); }
    return launch_prepare_impl<16>(args, qk, control, normalize_qk, stream);
}
} // namespace ninfer::ops::detail::gated_delta_net::chunked
