// port (sm_89): the split layer's host hand-off. Two jobs, both about doing one transfer where the
// engine used to do four, and one rounding where the merge used to run on the CPU.
//
// The read-back of a split layer is x, residual, ids and coefficients. They are four independent
// device buffers, so the engine issued four copies and paid the submission each time: measured
// 0.10 ms per layer against 0.02 ms for the single 8 KiB copy the merge needs. Packing them into
// one contiguous block turns that into one pack kernel plus one copy of the whole block.
//
// The merge writes `residual = RNE_bf16(residual + host_term + gpu_term)` with the accumulation
// order and the rounding rule the host loop used, so moving it to the device yields the same value
// bit for bit - which is what lets it replace the D2H join, the host merge and the write-back.
#include "ninfer/ops/moe.h"

#include <cuda.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

inline constexpr std::size_t align16(std::size_t value) { return (value + 15U) & ~std::size_t{15}; }

// One layout function, used by the size helper and by the kernel, so the two cannot disagree.
struct PackLayout {
    std::size_t residual;
    std::size_t ids;
    std::size_t coefficients;
    std::size_t total;
};

PackLayout pack_layout(std::size_t x_bytes, std::size_t residual_bytes, std::size_t ids_bytes,
                       std::size_t coefficient_bytes) {
    PackLayout layout{};
    layout.residual     = align16(x_bytes);
    layout.ids          = align16(layout.residual + residual_bytes);
    layout.coefficients = align16(layout.ids + ids_bytes);
    layout.total        = align16(layout.coefficients + coefficient_bytes);
    return layout;
}

__global__ void pack_kernel(const std::uint16_t* x, const std::uint16_t* residual,
                            const std::int32_t* ids, const float* coefficients, int x_count,
                            int ids_count, std::uint16_t* out_x, std::uint16_t* out_residual,
                            std::int32_t* out_ids, float* out_coefficients) {
    const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + threadIdx.x;
    if (i < x_count) {
        out_x[i]        = x[i];
        out_residual[i] = residual[i];
    }
    if (i < ids_count) {
        out_ids[i]          = ids[i];
        out_coefficients[i] = coefficients[i];
    }
}

__global__ void merge_kernel(const float* host_term, const float* gpu_term,
                             std::uint16_t* residual, int count) {
    const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + threadIdx.x;
    if (i >= count) { return; }
    const float base = __uint_as_float(static_cast<std::uint32_t>(residual[i]) << 16);
    const float sum  = (base + host_term[i]) + gpu_term[i];
    // Round to nearest even, the rule __float2bfloat16_rn applies: truncating biases every layer
    // downward and compounds over the stack.
    std::uint32_t bits      = __float_as_uint(sum);
    const std::uint32_t lsb = (bits >> 16) & 1U;
    bits += 0x7fffu + lsb;
    residual[i] = static_cast<std::uint16_t>(bits >> 16);
}

// The doorbell's input gate. The publish kernel runs before this one on the same stream, so its
// writes to the mapped-pinned planes are complete when this single thread stores the generation.
// The system-scope fence closes the gap a stream memory write (cuStreamWriteValue32) leaves
// between the publish kernel's writes and the flag a host thread polls: without it the host can
// observe the generation while some x/residual/ids bytes are still in flight to system memory.
__global__ void doorbell_signal_kernel(std::uint32_t* flag, std::uint32_t generation) {
    __threadfence_system();
    *reinterpret_cast<volatile std::uint32_t*>(flag) = generation;
}

// Captured CPU doorbell: single-thread signal and wait nodes. The signal first advances the
// slot's mapped generation, then appends {layer, slot, gen, 0} to the mapped ring and finally
// publishes the ring tail after a system-scope fence. One GPU stream writes these words in order
// (the host never writes them), so plain volatile stores are enough. The wait spins on the mapped
// host result flag; a system-scope fence after the observation orders the merge kernel's reads of
// the host-written term behind the flag.
__global__ void doorbell_graph_signal_kernel(std::uint32_t* in_gen, std::uint32_t* ring_tail,
                                             std::uint32_t* ring_entries, std::uint32_t layer,
                                             std::uint32_t slot) {
    __threadfence_system();
    std::uint32_t gen = *reinterpret_cast<volatile std::uint32_t*>(in_gen) + 1U;
    if (gen == 0U) { gen = 1U; }
    *reinterpret_cast<volatile std::uint32_t*>(in_gen) = gen;
    const std::uint32_t position = *reinterpret_cast<volatile std::uint32_t*>(ring_tail);
    std::uint32_t* entry =
        ring_entries + (position & (kMoeDoorbellGraphRingEntries - 1U)) * 4U;
    entry[0] = layer;
    entry[1] = slot;
    entry[2] = gen;
    entry[3] = 0U;
    __threadfence_system();
    *reinterpret_cast<volatile std::uint32_t*>(ring_tail) = position + 1U;
}

__global__ void doorbell_graph_wait_kernel(const std::uint32_t* in_gen,
                                           const std::uint32_t* out_flag) {
    const std::uint32_t gen = *reinterpret_cast<const volatile std::uint32_t*>(in_gen);
    while (*reinterpret_cast<const volatile std::uint32_t*>(out_flag) < gen) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        __nanosleep(64);
#endif
    }
    __threadfence_system();
}

// O1 skip on the split form: one 0/1 word per expert that is true only when all three runs have an
// address (the same rule the host-side addressable vector uses). 0/1 exactly: the grouped kernels
// test `mask[expert] == member` with member == 1, not a truthiness test.
__global__ void split_mask_and3_kernel(const std::int32_t* gate, const std::int32_t* up,
                                       const std::int32_t* down, int count, std::int32_t* out) {
    const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + threadIdx.x;
    if (i >= count) { return; }
    out[i] = (gate[i] != 0 && up[i] != 0 && down[i] != 0) ? 1 : 0;
}

} // namespace

std::size_t moe_pack_host_fetch_bytes(std::size_t x_bytes, std::size_t residual_bytes,
                                      std::size_t ids_bytes, std::size_t coefficient_bytes) {
    return pack_layout(x_bytes, residual_bytes, ids_bytes, coefficient_bytes).total;
}

void moe_pack_host_fetch(const void* x, const void* residual, const void* ids,
                         const void* coefficients, int x_count, int ids_count, void* packed,
                         cudaStream_t stream) {
    auto* bytes       = static_cast<std::byte*>(packed);
    const auto layout = pack_layout(static_cast<std::size_t>(x_count) * 2U,
                                    static_cast<std::size_t>(x_count) * 2U,
                                    static_cast<std::size_t>(ids_count) * 4U,
                                    static_cast<std::size_t>(ids_count) * 4U);
    auto* out_x   = reinterpret_cast<std::uint16_t*>(bytes);
    auto* out_res = reinterpret_cast<std::uint16_t*>(bytes + layout.residual);
    auto* out_ids = reinterpret_cast<std::int32_t*>(bytes + layout.ids);
    auto* out_coe = reinterpret_cast<float*>(bytes + layout.coefficients);
    const int count = x_count > ids_count ? x_count : ids_count;
    const int block = 256;
    const int grid  = (count + block - 1) / block;
    pack_kernel<<<grid, block, 0, stream>>>(static_cast<const std::uint16_t*>(x),
                                            static_cast<const std::uint16_t*>(residual),
                                            static_cast<const std::int32_t*>(ids),
                                            static_cast<const float*>(coefficients), x_count,
                                            ids_count, out_x, out_res, out_ids, out_coe);
}

void moe_merge_host_term(const void* host_term, const void* gpu_term, void* residual, int count,
                         cudaStream_t stream) {
    const int block = 256;
    const int grid  = (count + block - 1) / block;
    merge_kernel<<<grid, block, 0, stream>>>(static_cast<const float*>(host_term),
                                             static_cast<const float*>(gpu_term),
                                             static_cast<std::uint16_t*>(residual), count);
}

void moe_doorbell_signal(void* flag_device, std::uint32_t generation, cudaStream_t stream) {
    doorbell_signal_kernel<<<1, 1, 0, stream>>>(static_cast<std::uint32_t*>(flag_device),
                                                generation);
}

void moe_doorbell_stream_write(void* flag_device, std::uint32_t generation, cudaStream_t stream) {
    const CUresult rc = cuStreamWriteValue32(
        reinterpret_cast<CUstream>(stream), reinterpret_cast<CUdeviceptr>(flag_device), generation,
        CU_STREAM_WRITE_VALUE_DEFAULT);
    if (rc != CUDA_SUCCESS) {
        throw std::runtime_error(std::string("moe_doorbell_stream_write failed: ") +
                                 std::to_string(static_cast<int>(rc)));
    }
}

void moe_doorbell_graph_signal(void* in_gen_device, void* ring_tail_device,
                               void* ring_entries_device, std::uint32_t layer,
                               std::uint32_t slot, cudaStream_t stream) {
    doorbell_graph_signal_kernel<<<1, 1, 0, stream>>>(
        static_cast<std::uint32_t*>(in_gen_device), static_cast<std::uint32_t*>(ring_tail_device),
        static_cast<std::uint32_t*>(ring_entries_device), layer, slot);
}

void moe_doorbell_graph_wait(const void* in_gen_device, const void* out_flag_device,
                             cudaStream_t stream) {
    doorbell_graph_wait_kernel<<<1, 1, 0, stream>>>(
        static_cast<const std::uint32_t*>(in_gen_device),
        static_cast<const std::uint32_t*>(out_flag_device));
}

void moe_doorbell_wait_ready(const void* done_device, cudaStream_t stream) {
    // A stream memory wait does not occupy an SM while the host uploads the layer. The old spinning
    // wait kernel could keep the WDDM command stream from retiring the upload thread's event/copy
    // submissions, deadlocking GPU and host against each other. Capture and replay of
    // cuStreamWaitValue32 on mapped-pinned memory are supported by the target CUDA 13.5 driver.
    const CUresult rc = cuStreamWaitValue32(reinterpret_cast<CUstream>(stream),
                                            reinterpret_cast<CUdeviceptr>(done_device), 1U,
                                            CU_STREAM_WAIT_VALUE_GEQ);
    if (rc != CUDA_SUCCESS) {
        throw std::runtime_error(std::string("moe_doorbell_wait_ready failed: ") +
                                 std::to_string(static_cast<int>(rc)));
    }
}

void moe_split_mask_and3(const void* mask_gate, const void* mask_up, const void* mask_down,
                         int count, void* combined, cudaStream_t stream) {
    if (count <= 0) { return; }
    const int block = 256;
    const int grid  = (count + block - 1) / block;
    split_mask_and3_kernel<<<grid, block, 0, stream>>>(
        static_cast<const std::int32_t*>(mask_gate), static_cast<const std::int32_t*>(mask_up),
        static_cast<const std::int32_t*>(mask_down), count, static_cast<std::int32_t*>(combined));
}

} // namespace ninfer::ops
