// src/kernels/cuda/loop_adapter.cu - Looped Qwen3.8-Flash-Next (qwen4_exp) safetensors loader & CUDA kernels.
#include "ops/loop/loop_adapter.hpp"
#include "ops/loop/bf16_bits.hpp"
#include "ops/loop/f16_bits.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::loop {
namespace {

constexpr int kChunkTok = 256;
constexpr int kMaxRank = 128;
constexpr int kMaxDevices = 16;
constexpr int kCublasMinTok = 8;
constexpr float kRmsEps = 1e-6f;

struct HostTensor {
    std::vector<int64_t> shape;
    std::vector<float> data;
};

// Minimal, zero-dependency JSON parser for safetensors header & sidecar ckpt_*.json.
struct JsonVal {
    enum Type { kNull, kBool, kNum, kStr, kArr, kObj } type = kNull;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<JsonVal> arr;
    std::map<std::string, JsonVal> obj;
};

struct JsonParser {
    const char* p = nullptr;
    const char* end = nullptr;

    void skip_ws() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
    }

    bool parse_str(std::string& out) {
        skip_ws();
        if (p >= end || *p != '"') return false;
        ++p;
        out.clear();
        while (p < end && *p != '"') {
            if (*p == '\\') {
                ++p;
                if (p >= end) return false;
                switch (*p) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    default: out.push_back(*p); break;
                }
                ++p;
            } else {
                out.push_back(*p++);
            }
        }
        if (p >= end || *p != '"') return false;
        ++p;
        return true;
    }

    bool parse_val(JsonVal& out) {
        skip_ws();
        if (p >= end) return false;
        if (*p == '"') {
            out.type = JsonVal::kStr;
            return parse_str(out.str);
        }
        if (*p == '{') {
            out.type = JsonVal::kObj;
            ++p;
            skip_ws();
            if (p < end && *p == '}') { ++p; return true; }
            for (;;) {
                std::string k;
                if (!parse_str(k)) return false;
                skip_ws();
                if (p >= end || *p != ':') return false;
                ++p;
                JsonVal v;
                if (!parse_val(v)) return false;
                out.obj.emplace(std::move(k), std::move(v));
                skip_ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == '}') { ++p; return true; }
                return false;
            }
        }
        if (*p == '[') {
            out.type = JsonVal::kArr;
            ++p;
            skip_ws();
            if (p < end && *p == ']') { ++p; return true; }
            for (;;) {
                JsonVal v;
                if (!parse_val(v)) return false;
                out.arr.push_back(std::move(v));
                skip_ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == ']') { ++p; return true; }
                return false;
            }
        }
        if (end - p >= 4 && std::memcmp(p, "true", 4) == 0) {
            out.type = JsonVal::kBool; out.b = true; p += 4; return true;
        }
        if (end - p >= 5 && std::memcmp(p, "false", 5) == 0) {
            out.type = JsonVal::kBool; out.b = false; p += 5; return true;
        }
        if (end - p >= 4 && std::memcmp(p, "null", 4) == 0) {
            out.type = JsonVal::kNull; p += 4; return true;
        }
        char* ep = nullptr;
        out.type = JsonVal::kNum;
        out.num = std::strtod(p, &ep);
        if (ep == p) return false;
        p = ep;
        return true;
    }
};

bool parse_json(const std::string& text, JsonVal& root) {
    JsonParser jp{text.data(), text.data() + text.size()};
    return jp.parse_val(root);
}

bool load_safetensors_cpu(const std::string& path, std::map<std::string, HostTensor>& out, std::string& err,
                          std::map<std::string, std::string>* meta = nullptr) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { err = "loop_adapter: cannot open " + path; return false; }
    uint64_t hdr_len = 0;
    f.read(reinterpret_cast<char*>(&hdr_len), 8);
    if (!f || hdr_len == 0 || hdr_len > (128ull << 20)) {
        err = "loop_adapter: invalid safetensors header length in " + path;
        return false;
    }
    std::string hdr((size_t) hdr_len, '\0');
    f.read(hdr.data(), (std::streamsize) hdr_len);
    if (!f) { err = "loop_adapter: truncated safetensors header in " + path; return false; }
    JsonVal root;
    if (!parse_json(hdr, root) || root.type != JsonVal::kObj) {
        err = "loop_adapter: failed to parse safetensors JSON header in " + path;
        return false;
    }
    const uint64_t data_base = 8ull + hdr_len;
    std::vector<uint8_t> raw;
    for (const auto& [name, val] : root.obj) {
        if (name == "__metadata__") {
            if (meta != nullptr && val.type == JsonVal::kObj)
                for (const auto& [mk, mv] : val.obj)
                    if (mv.type == JsonVal::kStr) (*meta)[mk] = mv.str;
            continue;
        }
        if (val.type != JsonVal::kObj) continue;
        auto it_dt = val.obj.find("dtype");
        auto it_sh = val.obj.find("shape");
        auto it_of = val.obj.find("data_offsets");
        if (it_dt == val.obj.end() || it_sh == val.obj.end() || it_of == val.obj.end() ||
            it_of->second.arr.size() != 2) {
            err = "loop_adapter: malformed tensor entry '" + name + "'";
            return false;
        }
        const std::string& dtype = it_dt->second.str;
        const uint64_t off0 = (uint64_t) it_of->second.arr[0].num;
        const uint64_t off1 = (uint64_t) it_of->second.arr[1].num;
        if (off1 < off0) { err = "loop_adapter: invalid offsets for " + name; return false; }
        const uint64_t nbytes = off1 - off0;
        HostTensor ht;
        uint64_t nelem = 1;
        for (const auto& d : it_sh->second.arr) {
            const int64_t dim = (int64_t) d.num;
            ht.shape.push_back(dim);
            nelem *= (uint64_t) dim;
        }
        raw.resize((size_t) nbytes);
        f.seekg((std::streamoff) (data_base + off0), std::ios::beg);
        f.read(reinterpret_cast<char*>(raw.data()), (std::streamsize) nbytes);
        if (!f) { err = "loop_adapter: truncated tensor data for " + name; return false; }

        ht.data.resize((size_t) nelem);
        if (dtype == "F32") {
            if (nbytes != nelem * 4) { err = "loop_adapter: F32 byte size mismatch for " + name; return false; }
            std::memcpy(ht.data.data(), raw.data(), (size_t) nbytes);
        } else if (dtype == "BF16") {
            if (nbytes != nelem * 2) { err = "loop_adapter: BF16 byte size mismatch for " + name; return false; }
            const auto* src = reinterpret_cast<const uint16_t*>(raw.data());
            for (uint64_t i = 0; i < nelem; ++i) ht.data[i] = f32_from_bf16(src[i]);
        } else if (dtype == "F16") {
            if (nbytes != nelem * 2) { err = "loop_adapter: F16 byte size mismatch for " + name; return false; }
            const auto* src = reinterpret_cast<const uint16_t*>(raw.data());
            for (uint64_t i = 0; i < nelem; ++i) ht.data[i] = __half2float(*reinterpret_cast<const __half*>(&src[i]));
        } else {
            err = "loop_adapter: unsupported dtype '" + dtype + "' for " + name;
            return false;
        }
        out.emplace(name, std::move(ht));
    }
    return true;
}

int clamp_slot(int idx, int n_slots, int max_slot) {
    int cap = n_slots - 1;
    if (max_slot >= 0) cap = std::min(cap, max_slot);
    return std::max(0, std::min(idx, cap));
}

struct WorkspaceEntryDev {
    float* norm_s_w = nullptr;   // [hc_dim]
    float* norm_a_w = nullptr;   // [hc_dim]
    float* entry_a = nullptr;    // [entry_rank, 2 * hc_dim]
    float* entry_b = nullptr;    // [hc_dim, entry_rank]
    std::vector<float*> gs_eff;  // per extra pass [hc_dim] (already tanh-folded)
    std::vector<float*> gm_eff;  // per extra pass [hc_dim]
};

struct CrossPassMixerStepDev {
    float* norm_w = nullptr;     // [hc_dim]
    float* mix_a = nullptr;      // [mixer_rank, hc_dim]
    float* mix_b = nullptr;      // [hc_dim, mixer_rank]
    std::vector<float*> g_eff;   // per extra pass [hc_dim]
    std::vector<float*> dk_eff;  // per extra pass [hc_dim]
};

struct LoopAdapterStore {
    bool ready = false;
    int device = -1;
    cublasHandle_t blas = nullptr;
    std::vector<void*> dev_allocs;
    WorkspaceEntryDev we;
    std::vector<CrossPassMixerStepDev> mixers;  // [core_len]

    // Core LoRAs: [extra_passes][core_len][kCount]
    std::vector<LoopLoraPair> core_loras;
    // Coda LoRAs: [coda_lora_layers][kCount]
    std::vector<LoopLoraPair> coda_loras;

    // Fixed scratch buffers (zero token-path allocs, CUDA-Graph safe)
    float* d_lora_tmp = nullptr;     // [kChunkTok, kMaxRank]
    float* d_sh_lora_tmp = nullptr;  // [kChunkTok, kMaxRank] (dedicated for shared-expert stream!)
    float* d_f16_tmp = nullptr;      // [kChunkTok, max_f16_in_dim] (cuBLAS FP16->FP32 staging for prefill)
    int max_f16_in_dim = 0;
    float* d_ws_ns = nullptr;        // [kChunkTok, hc_dim]
    float* d_ws_na = nullptr;        // [kChunkTok, hc_dim]
    float* d_ws_rms = nullptr;       // [kChunkTok, hc]
    float* d_zero = nullptr;         // [hc_dim] zeros (the dual-coda mixer has no delta_kappa term)

    void* alloc_dev(size_t bytes, std::string& err) {
        void* p = nullptr;
        const cudaError_t e = cudaMalloc(&p, bytes);
        if (e != cudaSuccess) {
            err = std::string("loop_adapter: cudaMalloc failed (") + std::to_string(bytes >> 20) + " MiB): " +
                  cudaGetErrorString(e);
            return nullptr;
        }
        dev_allocs.push_back(p);
        return p;
    }

    float* upload_f32(const std::vector<float>& v, std::string& err) {
        float* p = static_cast<float*>(alloc_dev(v.size() * sizeof(float), err));
        if (!p) return nullptr;
        const cudaError_t e = cudaMemcpy(p, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice);
        if (e != cudaSuccess) {
            err = std::string("loop_adapter: cudaMemcpy failed: ") + cudaGetErrorString(e);
            return nullptr;
        }
        return p;
    }

    void reset() {
        if (device >= 0) {
            int prev = -1;
            cudaGetDevice(&prev);
            cudaSetDevice(device);
            if (blas != nullptr) { cublasDestroy(blas); blas = nullptr; }
            for (void* p : dev_allocs) cudaFree(p);
            if (prev >= 0 && prev != device) cudaSetDevice(prev);
        } else {
            if (blas != nullptr) { cublasDestroy(blas); blas = nullptr; }
            for (void* p : dev_allocs) cudaFree(p);
        }
        dev_allocs.clear();
        we = WorkspaceEntryDev{};
        mixers.clear();
        core_loras.clear();
        coda_loras.clear();
        d_lora_tmp = nullptr;
        d_sh_lora_tmp = nullptr;
        d_f16_tmp = nullptr;
        max_f16_in_dim = 0;
        d_ws_ns = nullptr;
        d_ws_na = nullptr;
        d_ws_rms = nullptr;
        d_zero = nullptr;
        ready = false;
        device = -1;
    }
};

LoopAdapter g_pub;
bool g_per_pass_cond = true;
LoopAdapterStore g_stores[kMaxDevices];

int current_dev() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevices) dev = 0;
    return dev;
}

LoopAdapterStore& current_store() { return g_stores[current_dev()]; }

// ================================ CUDA KERNELS ================================

__device__ __forceinline__ float warp_sum_f(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return __shfl_sync(0xFFFFFFFFu, v, 0);
}

// Grouped RMSNorm: x [n_tok, hc * n_embd] -> out [n_tok, hc * n_embd]
// Optional rms_out [n_tok, hc] stores sqrt(mean(x^2) + eps) per (tok, stream).
// Launch: grid(hc, n_tok), block(256)
__global__ void grouped_rmsnorm_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                       float* __restrict__ out, float* __restrict__ rms_out, int n_embd, int hc,
                                       float eps) {
    const int c = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const size_t base = ((size_t) t * (size_t) hc + (size_t) c) * (size_t) n_embd;
    const float* xr = x + base;
    const float* wr = w + (size_t) c * (size_t) n_embd;
    float* yr = out + base;

    float sum = 0.0f;
    for (int i = tid; i < n_embd; i += blockDim.x) {
        const float v = xr[i];
        sum += v * v;
    }
    __shared__ float smem[8];
    const int lane = tid & 31, warp = tid >> 5;
    sum = warp_sum_f(sum);
    if (lane == 0) smem[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float tot = (tid < (int) (blockDim.x >> 5)) ? smem[tid] : 0.0f;
        tot = warp_sum_f(tot);
        if (tid == 0) {
            const float ms = tot / (float) n_embd + eps;
            smem[0] = rsqrtf(ms);
            if (rms_out != nullptr) rms_out[(size_t) t * (size_t) hc + (size_t) c] = sqrtf(ms);
        }
    }
    __syncthreads();
    const float inv = smem[0];
    for (int i = tid; i < n_embd; i += blockDim.x) {
        yr[i] = xr[i] * inv * wr[i];
    }
}

// Project A: tmp[t, r] = sum_k x[t, k] * A[r, k]
// Launch: grid(rank, n_tok), block(256)
__global__ void lora_proj_a_f32_kernel(const float* __restrict__ x, int x_ld, const float* __restrict__ a,
                                       float* __restrict__ tmp, int in_dim, int rank) {
    const int r = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const float* xr = x + (size_t) t * (size_t) x_ld;
    const float* ar = a + (size_t) r * (size_t) in_dim;
    float sum = 0.0f;
    for (int k = tid; k < in_dim; k += blockDim.x) sum += xr[k] * ar[k];
    __shared__ float smem[8];
    const int lane = tid & 31, warp = tid >> 5;
    sum = warp_sum_f(sum);
    if (lane == 0) smem[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float tot = (tid < (int) (blockDim.x >> 5)) ? smem[tid] : 0.0f;
        tot = warp_sum_f(tot);
        if (tid == 0) tmp[(size_t) t * (size_t) rank + (size_t) r] = tot;
    }
}

__global__ void lora_proj_a_f16_kernel(const uint16_t* __restrict__ x_f16, int x_ld, const float* __restrict__ a,
                                       float* __restrict__ tmp, int in_dim, int rank) {
    const int r = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const uint16_t* xr = x_f16 + (size_t) t * (size_t) x_ld;
    const float* ar = a + (size_t) r * (size_t) in_dim;
    float sum = 0.0f;
    for (int k = tid; k < in_dim; k += blockDim.x) {
        const float xv = __half2float(*reinterpret_cast<const __half*>(&xr[k]));
        sum += xv * ar[k];
    }
    __shared__ float smem[8];
    const int lane = tid & 31, warp = tid >> 5;
    sum = warp_sum_f(sum);
    if (lane == 0) smem[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float tot = (tid < (int) (blockDim.x >> 5)) ? smem[tid] : 0.0f;
        tot = warp_sum_f(tot);
        if (tid == 0) tmp[(size_t) t * (size_t) rank + (size_t) r] = tot;
    }
}

// Project A over concatenated [ns, na] of width 2 * hc_dim
// Launch: grid(rank, n_tok), block(256)
__global__ void workspace_proj_a_kernel(const float* __restrict__ ns, const float* __restrict__ na,
                                        const float* __restrict__ entry_a, float* __restrict__ tmp, int hc_dim,
                                        int rank) {
    const int r = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const float* nsr = ns + (size_t) t * (size_t) hc_dim;
    const float* nar = na + (size_t) t * (size_t) hc_dim;
    const float* ar = entry_a + (size_t) r * (size_t) (2 * hc_dim);
    float sum = 0.0f;
    for (int k = tid; k < hc_dim; k += blockDim.x) {
        sum += nsr[k] * ar[k] + nar[k] * ar[hc_dim + k];
    }
    __shared__ float smem[8];
    const int lane = tid & 31, warp = tid >> 5;
    sum = warp_sum_f(sum);
    if (lane == 0) smem[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float tot = (tid < (int) (blockDim.x >> 5)) ? smem[tid] : 0.0f;
        tot = warp_sum_f(tot);
        if (tid == 0) tmp[(size_t) t * (size_t) rank + (size_t) r] = tot;
    }
}

// Project B and accumulate into y: y[t, o] += sum_r tmp[t, r] * b_eff[o, r]
// Launch: grid((out_dim + 255) / 256, n_tok), block(256)
__global__ void lora_proj_b_add_kernel(const float* __restrict__ tmp, const float* __restrict__ b_eff,
                                       float* __restrict__ y, int y_ld, int out_dim, int rank) {
    const int o = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (o >= out_dim) return;
    const float* tr = tmp + (size_t) t * (size_t) rank;
    const float* br = b_eff + (size_t) o * (size_t) rank;
    float acc = 0.0f;
    for (int r = 0; r < rank; ++r) acc += tr[r] * br[r];
    y[(size_t) t * (size_t) y_ld + (size_t) o] += acc;
}

// WorkspaceEntry combine:
//   s_hat[t, j] = ns[t, j] * rms_a[t, j / n_embd]
//   delta[t, j] = sum_r tmp[t, r] * entry_b[j, r]
//   R_out[t, j] = anchor[t, j] + gs_eff[j] * (s_hat - anchor[t, j]) + gm_eff[j] * delta
// Launch: grid((hc_dim + 255) / 256, n_tok), block(256)
__global__ void workspace_combine_kernel(const float* __restrict__ anchor, const float* __restrict__ ns,
                                         const float* __restrict__ rms_a, const float* __restrict__ tmp,
                                         const float* __restrict__ entry_b, const float* __restrict__ gs_eff,
                                         const float* __restrict__ gm_eff, float* __restrict__ R_out, int n_embd,
                                         int hc, int hc_dim, int rank) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (j >= hc_dim) return;
    const int c = j / n_embd;
    const size_t idx = (size_t) t * (size_t) hc_dim + (size_t) j;
    const float a = anchor[idx];
    const float s_hat = ns[idx] * rms_a[(size_t) t * (size_t) hc + (size_t) c];
    const float* tr = tmp + (size_t) t * (size_t) rank;
    const float* br = entry_b + (size_t) j * (size_t) rank;
    float delta = 0.0f;
    for (int r = 0; r < rank; ++r) delta += tr[r] * br[r];
    R_out[idx] = a + gs_eff[j] * (s_hat - a) + gm_eff[j] * delta;
}

// CrossPassMixer combine:
//   delta[t, j] = sum_r tmp[t, r] * mix_b[j, r]
//   R_out[t, j] = x[t, j] + dk_eff[j] * x[t, j] + g_eff[j] * delta
// Launch: grid((hc_dim + 255) / 256, n_tok), block(256)
__global__ void mixer_combine_kernel(const float* __restrict__ x, const float* __restrict__ tmp,
                                     const float* __restrict__ mix_b, const float* __restrict__ g_eff,
                                     const float* __restrict__ dk_eff, float* __restrict__ R_out, int hc_dim,
                                     int rank) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (j >= hc_dim) return;
    const size_t idx = (size_t) t * (size_t) hc_dim + (size_t) j;
    const float xv = x[idx];
    const float* tr = tmp + (size_t) t * (size_t) rank;
    const float* br = mix_b + (size_t) j * (size_t) rank;
    float delta = 0.0f;
    for (int r = 0; r < rank; ++r) delta += tr[r] * br[r];
    R_out[idx] = xv + dk_eff[j] * xv + g_eff[j] * delta;
}

// Elementwise FP16 -> FP32 row pack for cuBLAS prefill LoRA path
__global__ void f16_to_f32_rows_kernel(const uint16_t* __restrict__ src, int src_ld, float* __restrict__ dst,
                                       int cols, int rows) {
    const size_t idx = (size_t) blockIdx.x * (size_t) blockDim.x + (size_t) threadIdx.x;
    const size_t total = (size_t) rows * (size_t) cols;
    if (idx >= total) return;
    const int r = (int) (idx / (size_t) cols);
    const int c = (int) (idx % (size_t) cols);
    dst[idx] = __half2float(*reinterpret_cast<const __half*>(&src[(size_t) r * (size_t) src_ld + (size_t) c]));
}

// WorkspaceEntry elementwise combine after cuBLAS computed delta [nt, hc_dim]
__global__ void workspace_combine_delta_kernel(const float* __restrict__ anchor, const float* __restrict__ ns,
                                               const float* __restrict__ rms_a, const float* __restrict__ delta,
                                               const float* __restrict__ gs_eff, const float* __restrict__ gm_eff,
                                               float* __restrict__ R_out, int n_embd, int hc, int hc_dim) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (j >= hc_dim) return;
    const int c = j / n_embd;
    const size_t idx = (size_t) t * (size_t) hc_dim + (size_t) j;
    const float a = anchor[idx];
    const float s_hat = ns[idx] * rms_a[(size_t) t * (size_t) hc + (size_t) c];
    R_out[idx] = a + gs_eff[j] * (s_hat - a) + gm_eff[j] * delta[idx];
}

// CrossPassMixer elementwise combine after cuBLAS computed delta [nt, hc_dim]
__global__ void mixer_combine_delta_kernel(const float* __restrict__ x, const float* __restrict__ delta,
                                           const float* __restrict__ g_eff, const float* __restrict__ dk_eff,
                                           float* __restrict__ R_out, int hc_dim) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (j >= hc_dim) return;
    const size_t idx = (size_t) t * (size_t) hc_dim + (size_t) j;
    const float xv = x[idx];
    R_out[idx] = xv + dk_eff[j] * xv + g_eff[j] * delta[idx];
}

// GDN alpha/beta epilogue: gate = softplus(alpha + dt) * ssm_a; beta = sigmoid(beta)
__global__ void gdn_ab_epilogue_kernel(const float* __restrict__ alpha, const float* __restrict__ beta,
                                       const float* __restrict__ dt, const float* __restrict__ ssm_a,
                                       float* __restrict__ gate_out, float* __restrict__ beta_out, int hv,
                                       int n_tok) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_tok * hv) return;
    const int h = idx % hv;
    const float a = alpha[idx] + dt[h];
    const float sp = (a > 20.0f) ? a : log1pf(expf(a));
    gate_out[idx] = sp * ssm_a[h];
    const float b = beta[idx];
    beta_out[idx] = 1.0f / (1.0f + expf(-b));
}

// Ratio-preserving LoopCD-Hidden with per-stream RMS match
// Launch: grid(hc, n_tok), block(256)
__global__ void loop_cd_hidden_kernel(const float* __restrict__ m_cur, const float* __restrict__ m_ref,
                                      float* __restrict__ R_out, float omega, int n_embd, int hc) {
    const int c = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const size_t base = ((size_t) t * (size_t) hc + (size_t) c) * (size_t) n_embd;
    const float* cr = m_cur + base;
    const float* rr = m_ref + base;
    float* yr = R_out + base;

    float sc = 0.0f, sb = 0.0f;
    for (int i = tid; i < n_embd; i += blockDim.x) {
        const float cv = cr[i];
        const float bv = cv + omega * (cv - rr[i]);
        sc += cv * cv;
        sb += bv * bv;
    }
    __shared__ float s1[8], s2[8];
    const int lane = tid & 31, warp = tid >> 5;
    sc = warp_sum_f(sc);
    sb = warp_sum_f(sb);
    if (lane == 0) { s1[warp] = sc; s2[warp] = sb; }
    __syncthreads();
    if (warp == 0) {
        float t1 = (tid < (int) (blockDim.x >> 5)) ? s1[tid] : 0.0f;
        float t2 = (tid < (int) (blockDim.x >> 5)) ? s2[tid] : 0.0f;
        t1 = warp_sum_f(t1);
        t2 = warp_sum_f(t2);
        if (tid == 0) {
            const float rms_c = sqrtf(t1 / (float) n_embd + 1e-6f);
            const float rms_b = sqrtf(t2 / (float) n_embd + 1e-6f);
            s1[0] = rms_c / rms_b;
        }
    }
    __syncthreads();
    const float scale = s1[0];
    for (int i = tid; i < n_embd; i += blockDim.x) {
        const float cv = cr[i];
        const float bv = cv + omega * (cv - rr[i]);
        yr[i] = bv * scale;
    }
}

// Per-token ratio-preserving LoopCD-Hidden (CUDA-graph safe: reads live omega_per_tok[t] from device memory).
// Tokens with omega == 0.0f exit immediately with R_out bit-identical to m_cur.
// Launch: grid(hc, n_tok), block(256)
__global__ void loop_cd_hidden_per_tok_kernel(const float* __restrict__ m_cur, const float* __restrict__ m_ref,
                                              float* __restrict__ R_out, const float* __restrict__ omega_per_tok,
                                              int n_embd, int hc) {
    const int c = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const float omega = omega_per_tok[t];
    const size_t base = ((size_t) t * (size_t) hc + (size_t) c) * (size_t) n_embd;
    const float* cr = m_cur + base;
    float* yr = R_out + base;
    if (omega == 0.0f) {
        if (yr != cr) {
            for (int i = tid; i < n_embd; i += blockDim.x) yr[i] = cr[i];
        }
        return;
    }
    const float* rr = m_ref + base;

    float sc = 0.0f, sb = 0.0f;
    for (int i = tid; i < n_embd; i += blockDim.x) {
        const float cv = cr[i];
        const float bv = cv + omega * (cv - rr[i]);
        sc += cv * cv;
        sb += bv * bv;
    }
    __shared__ float s1[8], s2[8];
    const int lane = tid & 31, warp = tid >> 5;
    sc = warp_sum_f(sc);
    sb = warp_sum_f(sb);
    if (lane == 0) { s1[warp] = sc; s2[warp] = sb; }
    __syncthreads();
    if (warp == 0) {
        float t1 = (tid < (int) (blockDim.x >> 5)) ? s1[tid] : 0.0f;
        float t2 = (tid < (int) (blockDim.x >> 5)) ? s2[tid] : 0.0f;
        t1 = warp_sum_f(t1);
        t2 = warp_sum_f(t2);
        if (tid == 0) {
            const float rms_c = sqrtf(t1 / (float) n_embd + 1e-6f);
            const float rms_b = sqrtf(t2 / (float) n_embd + 1e-6f);
            s1[0] = rms_c / rms_b;
        }
    }
    __syncthreads();
    const float scale = s1[0];
    for (int i = tid; i < n_embd; i += blockDim.x) {
        const float cv = cr[i];
        const float bv = cv + omega * (cv - rr[i]);
        yr[i] = bv * scale;
    }
}

// strata_dual_coda_loop_v1 mixer, step 1: dn[t, j] = (m[t, j] - x[t, j]) * rsqrt(mean_j (m - x)^2 + eps) * w1[j]
// (one RMS over the whole hc_dim vector, w1 = 1 + mix_norm).  Launch: grid(n_tok), block(256)
__global__ void dual_mix_norm_kernel(const float* __restrict__ x, const float* __restrict__ m,
                                     const float* __restrict__ w1, float* __restrict__ dn, int hc_dim, float eps) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const size_t base = (size_t) t * (size_t) hc_dim;
    float sum = 0.0f;
    for (int k = tid; k < hc_dim; k += blockDim.x) {
        const float d = m[base + k] - x[base + k];
        sum += d * d;
    }
    __shared__ float smem[8];
    const int lane = tid & 31, warp = tid >> 5;
    sum = warp_sum_f(sum);
    if (lane == 0) smem[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float tot = (tid < (int) (blockDim.x >> 5)) ? smem[tid] : 0.0f;
        tot = warp_sum_f(tot);
        if (tid == 0) smem[0] = rsqrtf(tot / (float) hc_dim + eps);
    }
    __syncthreads();
    const float inv = smem[0];
    for (int k = tid; k < hc_dim; k += blockDim.x) dn[base + k] = (m[base + k] - x[base + k]) * inv * w1[k];
}

__global__ void silu_inplace_kernel(float* __restrict__ v, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float a = v[i];
    v[i] = a / (1.0f + expf(-a));
}

// tmp[t, :] *= cd where flag[t] > 0.5 (the coda LoRA's after-</think> attenuation; the LoRA is linear in tmp)
__global__ void scale_rows_flag_kernel(float* __restrict__ tmp, int rank, int rows, const float* __restrict__ flag,
                                       float cd) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * rank) return;
    if (flag[idx / rank] > 0.5f) tmp[idx] *= cd;
}

std::string g_coda_sel = "universal";

const char* target_suffix(LoopTarget t) {
    switch (t) {
        case LoopTarget::kGdnQkv: return "linear_attn.in_proj_qkv";
        case LoopTarget::kGdnZ: return "linear_attn.in_proj_z";
        case LoopTarget::kGdnA: return "linear_attn.in_proj_a";
        case LoopTarget::kGdnB: return "linear_attn.in_proj_b";
        case LoopTarget::kGdnOut: return "linear_attn.out_proj";
        case LoopTarget::kQsaQ: return "self_attn.q_proj";
        case LoopTarget::kQsaK: return "self_attn.k_proj";
        case LoopTarget::kQsaV: return "self_attn.v_proj";
        case LoopTarget::kQsaO: return "self_attn.o_proj";
        case LoopTarget::kMoeGate: return "mlp.gate";
        case LoopTarget::kShGate: return "mlp.shared_expert.gate_proj";
        case LoopTarget::kShUp: return "mlp.shared_expert.up_proj";
        case LoopTarget::kShDown: return "mlp.shared_expert.down_proj";
        case LoopTarget::kMlpUp: return "mlp.up_proj";
        case LoopTarget::kMlpDown: return "mlp.down_proj";
        default: return "";
    }
}

bool upload_folded_lora(LoopAdapterStore& st, const std::map<std::string, HostTensor>& tensors,
                        const std::string& pfx, float lora_alpha, int p_idx, int rem_idx, bool per_pass, int max_slot,
                        LoopLoraPair& dst, std::string& err) {
    auto ita = tensors.find(pfx + ".lora_a");
    auto itb = tensors.find(pfx + ".lora_b");
    if (ita == tensors.end() || itb == tensors.end()) return true;  // absent is normal (e.g. GDN vs QSA)
    const HostTensor& ta = ita->second;
    const HostTensor& tb = itb->second;
    if (ta.shape.size() != 2 || tb.shape.size() != 2 || ta.shape[0] != tb.shape[1]) {
        err = "loop_adapter: invalid LoRA shapes for " + pfx;
        return false;
    }
    const int rank = (int) ta.shape[0];
    const int in_dim = (int) ta.shape[1];
    const int out_dim = (int) tb.shape[0];
    if (rank <= 0 || rank > kMaxRank) {
        err = "loop_adapter: unsupported LoRA rank " + std::to_string(rank) + " for " + pfx;
        return false;
    }
    const float scale = (lora_alpha > 0.0f) ? (lora_alpha / (float) rank) : 1.0f;
    std::vector<float> gate((size_t) rank, 1.0f);
    if (per_pass && p_idx >= 0 && rem_idx >= 0) {
        auto itp = tensors.find(pfx + ".pass_delta");
        auto itr = tensors.find(pfx + ".rem_delta");
        if (itp != tensors.end() && itr != tensors.end() && itp->second.shape.size() == 2 &&
            itp->second.shape[1] == rank) {
            const int ns = (int) itp->second.shape[0];
            const int pi = clamp_slot(p_idx, ns, max_slot);
            const int ri = clamp_slot(rem_idx, ns, max_slot);
            for (int r = 0; r < rank; ++r) {
                gate[(size_t) r] += itp->second.data[(size_t) pi * (size_t) rank + (size_t) r] +
                                    itr->second.data[(size_t) ri * (size_t) rank + (size_t) r];
            }
        }
    }
    std::vector<float> b_eff((size_t) out_dim * (size_t) rank);
    for (int o = 0; o < out_dim; ++o) {
        for (int r = 0; r < rank; ++r) {
            b_eff[(size_t) o * (size_t) rank + (size_t) r] =
                tb.data[(size_t) o * (size_t) rank + (size_t) r] * (gate[(size_t) r] * scale);
        }
    }
    dst.a = st.upload_f32(ta.data, err);
    if (!dst.a) return false;
    dst.b_eff = st.upload_f32(b_eff, err);
    if (!dst.b_eff) return false;
    dst.in_dim = in_dim;
    dst.out_dim = out_dim;
    dst.rank = rank;
    return true;
}

// Fixed scratch buffers + cuBLAS handle (shared by both adapter formats).
bool finish_store(LoopAdapterStore& st, LoopAdapter& cfg, int total_hooks, int max_in_dim, std::string& err) {
    st.max_f16_in_dim = max_in_dim;
    st.d_lora_tmp = static_cast<float*>(st.alloc_dev((size_t) kChunkTok * kMaxRank * sizeof(float), err));
    st.d_sh_lora_tmp = static_cast<float*>(st.alloc_dev((size_t) kChunkTok * kMaxRank * sizeof(float), err));
    st.d_f16_tmp = static_cast<float*>(st.alloc_dev((size_t) kChunkTok * (size_t) max_in_dim * sizeof(float), err));
    st.d_ws_ns = static_cast<float*>(st.alloc_dev((size_t) kChunkTok * (size_t) cfg.hc_dim * sizeof(float), err));
    st.d_ws_na = static_cast<float*>(st.alloc_dev((size_t) kChunkTok * (size_t) cfg.hc_dim * sizeof(float), err));
    st.d_ws_rms = static_cast<float*>(st.alloc_dev((size_t) kChunkTok * (size_t) cfg.hc * sizeof(float), err));
    if (!st.d_lora_tmp || !st.d_sh_lora_tmp || !st.d_f16_tmp || !st.d_ws_ns || !st.d_ws_na || !st.d_ws_rms) {
        st.reset();
        return false;
    }
    // Determinism knob: the cuBLAS and custom paths are selected by token count
    // (`kCublasMinTok`), and the two do different floating-point reductions. A cache hit's short
    // suffix therefore took the custom kernels while the cold prefill had already computed those
    // same tokens inside a cuBLAS tile. Forcing the custom per-token kernels for every call removes
    // that path split (slower prefill, but the same arithmetic for cold, hit and decode).
    if (std::getenv("NINFER_LOOP_NO_CUBLAS") == nullptr &&
        cublasCreate(&st.blas) != CUBLAS_STATUS_SUCCESS) {
        st.blas = nullptr;  // graceful fallback to custom kernels
    }
    cfg.total_lora_hooks = total_hooks;
    st.ready = true;
    return true;
}

// strata_dual_coda_loop_v1 (03_train_dual_coda_loop.py): mixers.{il}.{norm,mix_a,mix_b,gate}, core_lora.pass_{1,2}.{il}.
// {attn,mlp}_{a,b}, coda_lora.{sel}.{il}.{attn,mlp}_{a,b}, meta.cd_omega. Every LoRA delta is scaled by 0.25.
bool upload_dual_parts(LoopAdapterStore& st, const std::map<std::string, HostTensor>& T, LoopAdapter& cfg,
                       int& total_hooks, int& max_in_dim, std::string& err) {
    constexpr float kLoraScale = 0.25f;
    const int hc_dim = (int) cfg.hc_dim;
    const int core_len = cfg.core_end - cfg.core_start;
    const int extra_p = cfg.active_passes - 1;
    if (extra_p > 2) { err = "loop_adapter: the dual-coda file holds core_lora.pass_1 and pass_2 only (--loop-passes <= 3)"; return false; }
    auto get = [&](const std::string& n) -> const HostTensor* {
        auto it = T.find(n);
        if (it == T.end()) { err = "loop_adapter: missing tensor '" + n + "'"; return nullptr; }
        return &it->second;
    };
    {
        std::vector<float> zeros((size_t) hc_dim, 0.0f);
        st.d_zero = st.upload_f32(zeros, err);
        if (!st.d_zero) return false;
    }
    st.mixers.resize((size_t) core_len);
    for (int i = 0; i < core_len; ++i) {
        const std::string p = "mixers." + std::to_string(cfg.core_start + i) + ".";
        const HostTensor *nw = get(p + "norm.weight"), *ma = get(p + "mix_a.weight"), *mb = get(p + "mix_b.weight"),
                         *gt = get(p + "gate.weight");
        if (!nw || !ma || !mb || !gt) return false;
        if ((int) nw->data.size() != hc_dim || ma->shape.size() != 2 || ma->shape[1] != hc_dim || mb->shape.size() != 2 ||
            mb->shape[0] != hc_dim || mb->shape[1] != ma->shape[0] || (int) gt->data.size() != hc_dim) {
            err = "loop_adapter: dual-coda mixer shape mismatch at layer " + std::to_string(cfg.core_start + i);
            return false;
        }
        cfg.mixer_rank = (int) ma->shape[0];
        std::vector<float> w1(nw->data), gs(gt->data);
        for (float& v : w1) v += 1.0f;                       // rms_norm_f32(delta, 1 + mix_norm)
        for (float& v : gs) v = 1.0f / (1.0f + std::exp(-v));  // g = sigmoid(mix_gate)
        auto& mx = st.mixers[(size_t) i];
        mx.norm_w = st.upload_f32(w1, err);
        mx.mix_a = st.upload_f32(ma->data, err);
        mx.mix_b = st.upload_f32(mb->data, err);
        float* g = st.upload_f32(gs, err);
        if (!mx.norm_w || !mx.mix_a || !mx.mix_b || !g) return false;
        mx.g_eff.assign((size_t) extra_p, g);
        mx.dk_eff.assign((size_t) extra_p, st.d_zero);
    }
    auto pair = [&](const std::string& an, const std::string& bn, LoopLoraPair& dst) -> bool {
        const HostTensor *ta = get(an), *tb = get(bn);
        if (!ta || !tb) return false;
        if (ta->shape.size() != 2 || tb->shape.size() != 2 || ta->shape[0] != tb->shape[1] || ta->shape[0] > kMaxRank) {
            err = "loop_adapter: invalid LoRA shapes for " + an;
            return false;
        }
        std::vector<float> b_eff(tb->data);
        for (float& v : b_eff) v *= kLoraScale;
        dst.a = st.upload_f32(ta->data, err);
        dst.b_eff = st.upload_f32(b_eff, err);
        if (!dst.a || !dst.b_eff) return false;
        dst.rank = (int) ta->shape[0];
        dst.in_dim = (int) ta->shape[1];
        dst.out_dim = (int) tb->shape[0];
        ++total_hooks;
        max_in_dim = std::max(max_in_dim, dst.in_dim);
        return true;
    };
    const size_t n_tgt = (size_t) LoopTarget::kCount;
    const char* kinds[2] = {"attn", "mlp"};
    const LoopTarget tg[2] = {LoopTarget::kAttn, LoopTarget::kMlp};
    st.core_loras.resize((size_t) extra_p * (size_t) core_len * n_tgt);
    for (int p = 0; p < extra_p; ++p)
        for (int i = 0; i < core_len; ++i)
            for (int k = 0; k < 2; ++k) {
                const std::string b = "core_lora.pass_" + std::to_string(p + 1) + "." + std::to_string(cfg.core_start + i) + "." + kinds[k];
                if (!pair(b + "_a.weight", b + "_b.weight",
                          st.core_loras[((size_t) p * (size_t) core_len + (size_t) i) * n_tgt + (size_t) tg[k]]))
                    return false;
            }
    st.coda_loras.resize((size_t) cfg.coda_lora_layers * n_tgt);
    for (int j = 0; j < cfg.coda_lora_layers; ++j)
        for (int k = 0; k < 2; ++k) {
            const std::string b = "coda_lora." + cfg.coda_sel + "." + std::to_string(cfg.core_end + j) + "." + kinds[k];
            if (!pair(b + "_a.weight", b + "_b.weight", st.coda_loras[(size_t) j * n_tgt + (size_t) tg[k]])) return false;
        }
    const HostTensor* cd = get("meta.cd_omega");
    if (!cd) return false;
    cfg.coda_cd = cd->data;
    for (float& v : cfg.coda_cd) v = std::min(1.0f, std::max(0.0f, v));   // .clamp(0, 1)
    if ((int) cfg.coda_cd.size() < cfg.coda_lora_layers) { err = "loop_adapter: meta.cd_omega is shorter than the coda"; return false; }
    return true;
}

bool upload_to_store(LoopAdapterStore& st, int dev, const std::map<std::string, HostTensor>& tensors, LoopAdapter& cfg,
                     bool per_pass_cond, std::string& err) {
    st.reset();
    st.device = dev;
    if (cfg.dual_coda) {
        int total_hooks = 0, max_in_dim = (int) cfg.n_embd;
        if (!upload_dual_parts(st, tensors, cfg, total_hooks, max_in_dim, err)) { st.reset(); return false; }
        return finish_store(st, cfg, total_hooks, max_in_dim, err);
    }

    auto req = [&](const std::string& name) -> const HostTensor* {
        auto it = tensors.find(name);
        if (it == tensors.end()) { err = "loop_adapter: missing tensor '" + name + "'"; return nullptr; }
        return &it->second;
    };

    // Fold weights for the active T only. `cfg.num_passes` stays the startup capacity so state
    // slots, KV table rows and sidecar geometry never shrink when T is switched at runtime.
    const int num_passes = cfg.active_passes;
    const int extra_p = num_passes - 1;
    const int core_len = cfg.core_end - cfg.core_start;
    const int max_slot = (cfg.t_max >= 2) ? std::max(0, cfg.t_max - 2) : -1;

    // 1. WorkspaceEntry (shared norm_s, norm_a, entry_a, entry_b + per-pass gs_eff, gm_eff)
    {
        const HostTensor* ns_w = req("workspace_entry.norm_s.weight");
        const HostTensor* na_w = req("workspace_entry.norm_a.weight");
        const HostTensor* ea = req("workspace_entry.entry_a");
        const HostTensor* eb = req("workspace_entry.entry_b");
        const HostTensor* gsb = req("workspace_entry.g_state_base");
        const HostTensor* gmb = req("workspace_entry.g_mix_base");
        if (!ns_w || !na_w || !ea || !eb || !gsb || !gmb) { st.reset(); return false; }
        if ((int64_t) ns_w->data.size() != cfg.hc_dim || (int64_t) na_w->data.size() != cfg.hc_dim ||
            ea->shape.size() != 2 || ea->shape[1] != 2 * cfg.hc_dim || eb->shape.size() != 2 ||
            eb->shape[0] != cfg.hc_dim || eb->shape[1] != ea->shape[0]) {
            err = "loop_adapter: workspace_entry tensor shape mismatch";
            st.reset();
            return false;
        }
        cfg.entry_rank = (int) ea->shape[0];
        if (cfg.entry_rank > kMaxRank) {
            err = "loop_adapter: workspace_entry rank exceeds " + std::to_string(kMaxRank);
            st.reset();
            return false;
        }
        st.we.norm_s_w = st.upload_f32(ns_w->data, err);
        st.we.norm_a_w = st.upload_f32(na_w->data, err);
        st.we.entry_a = st.upload_f32(ea->data, err);
        st.we.entry_b = st.upload_f32(eb->data, err);
        if (!st.we.norm_s_w || !st.we.norm_a_w || !st.we.entry_a || !st.we.entry_b) {
            st.reset();
            return false;
        }
        st.we.gs_eff.resize((size_t) extra_p, nullptr);
        st.we.gm_eff.resize((size_t) extra_p, nullptr);
        auto it_gsp = tensors.find("workspace_entry.g_state_pass");
        auto it_gsr = tensors.find("workspace_entry.g_state_rem");
        auto it_gmp = tensors.find("workspace_entry.g_mix_pass");
        auto it_gmr = tensors.find("workspace_entry.g_mix_rem");
        for (int p = 1; p < num_passes; ++p) {
            const int p_idx = p - 1;
            const int rem_idx = num_passes - 1 - p;
            std::vector<float> gs = gsb->data;
            std::vector<float> gm = gmb->data;
            if (per_pass_cond && it_gsp != tensors.end() && it_gsr != tensors.end() && it_gmp != tensors.end() &&
                it_gmr != tensors.end()) {
                const int nsl = (int) it_gsp->second.shape[0];
                const int pi = clamp_slot(p_idx, nsl, max_slot);
                const int ri = clamp_slot(rem_idx, nsl, max_slot);
                for (int64_t j = 0; j < cfg.hc_dim; ++j) {
                    gs[(size_t) j] += it_gsp->second.data[(size_t) pi * (size_t) cfg.hc_dim + (size_t) j] +
                                      it_gsr->second.data[(size_t) ri * (size_t) cfg.hc_dim + (size_t) j];
                    gm[(size_t) j] += it_gmp->second.data[(size_t) pi * (size_t) cfg.hc_dim + (size_t) j] +
                                      it_gmr->second.data[(size_t) ri * (size_t) cfg.hc_dim + (size_t) j];
                }
            }
            for (float& v : gs) v = std::tanh(v);
            st.we.gs_eff[(size_t) p_idx] = st.upload_f32(gs, err);
            st.we.gm_eff[(size_t) p_idx] = st.upload_f32(gm, err);
            if (!st.we.gs_eff[(size_t) p_idx] || !st.we.gm_eff[(size_t) p_idx]) {
                st.reset();
                return false;
            }
        }
    }

    // 2. CrossPassMixers [core_len]
    st.mixers.resize((size_t) core_len);
    for (int i = 0; i < core_len; ++i) {
        const std::string pfx = "core_steps." + std::to_string(i) + ".mixer.";
        const HostTensor* nw = req(pfx + "norm.weight");
        const HostTensor* ma = req(pfx + "mix_a");
        const HostTensor* mb = req(pfx + "mix_b");
        const HostTensor* gm = req(pfx + "gamma");
        const HostTensor* dk = req(pfx + "delta_kappa");
        if (!nw || !ma || !mb || !gm || !dk) { st.reset(); return false; }
        if ((int64_t) nw->data.size() != cfg.hc_dim || ma->shape.size() != 2 || ma->shape[1] != cfg.hc_dim ||
            mb->shape.size() != 2 || mb->shape[0] != cfg.hc_dim || mb->shape[1] != ma->shape[0]) {
            err = "loop_adapter: mixer shape mismatch at core step " + std::to_string(i);
            st.reset();
            return false;
        }
        cfg.mixer_rank = (int) ma->shape[0];
        auto& mx = st.mixers[(size_t) i];
        mx.norm_w = st.upload_f32(nw->data, err);
        mx.mix_a = st.upload_f32(ma->data, err);
        mx.mix_b = st.upload_f32(mb->data, err);
        if (!mx.norm_w || !mx.mix_a || !mx.mix_b) { st.reset(); return false; }
        mx.g_eff.resize((size_t) extra_p, nullptr);
        mx.dk_eff.resize((size_t) extra_p, nullptr);
        auto it_gp = tensors.find(pfx + "gamma_pass");
        auto it_gr = tensors.find(pfx + "gamma_rem");
        auto it_dp = tensors.find(pfx + "dkappa_pass");
        auto it_dr = tensors.find(pfx + "dkappa_rem");
        for (int p = 1; p < num_passes; ++p) {
            const int p_idx = p - 1;
            const int rem_idx = num_passes - 1 - p;
            std::vector<float> gv = gm->data;
            std::vector<float> dv = dk->data;
            if (per_pass_cond && it_gp != tensors.end() && it_gr != tensors.end() && it_dp != tensors.end() &&
                it_dr != tensors.end()) {
                const int nsl = (int) it_gp->second.shape[0];
                const int pi = clamp_slot(p_idx, nsl, max_slot);
                const int ri = clamp_slot(rem_idx, nsl, max_slot);
                for (int64_t j = 0; j < cfg.hc_dim; ++j) {
                    gv[(size_t) j] += it_gp->second.data[(size_t) pi * (size_t) cfg.hc_dim + (size_t) j] +
                                      it_gr->second.data[(size_t) ri * (size_t) cfg.hc_dim + (size_t) j];
                    dv[(size_t) j] += it_dp->second.data[(size_t) pi * (size_t) cfg.hc_dim + (size_t) j] +
                                      it_dr->second.data[(size_t) ri * (size_t) cfg.hc_dim + (size_t) j];
                }
            }
            mx.g_eff[(size_t) p_idx] = st.upload_f32(gv, err);
            mx.dk_eff[(size_t) p_idx] = st.upload_f32(dv, err);
            if (!mx.g_eff[(size_t) p_idx] || !mx.dk_eff[(size_t) p_idx]) { st.reset(); return false; }
        }
    }

    // 3. Core per-pass LoRAs
    const size_t n_tgt = (size_t) LoopTarget::kCount;
    st.core_loras.resize((size_t) extra_p * (size_t) core_len * n_tgt);
    int total_hooks = 0;
    int max_in_dim = (int) cfg.n_embd;
    for (int p = 1; p < num_passes; ++p) {
        const int p_idx = p - 1;
        const int rem_idx = num_passes - 1 - p;
        for (int i = 0; i < core_len; ++i) {
            const std::string lpfx = "core_steps." + std::to_string(i) + ".layer.";
            for (int t = 0; t < (int) LoopTarget::kCount; ++t) {
                LoopLoraPair& dst =
                    st.core_loras[((size_t) p_idx * (size_t) core_len + (size_t) i) * n_tgt + (size_t) t];
                if (!upload_folded_lora(st, tensors, lpfx + target_suffix((LoopTarget) t), cfg.lora_alpha, p_idx,
                                        rem_idx, per_pass_cond, max_slot, dst, err)) {
                    st.reset();
                    return false;
                }
                if (dst.valid()) {
                    ++total_hooks;
                    if (dst.in_dim > max_in_dim) max_in_dim = dst.in_dim;
                }
            }
        }
    }

    // 4. Coda LoRAs
    const int n_coda = std::min(cfg.coda_lora_layers, (int) (cfg.n_layers - cfg.core_end));
    cfg.coda_lora_layers = std::max(0, n_coda);
    st.coda_loras.resize((size_t) cfg.coda_lora_layers * n_tgt);
    for (int j = 0; j < cfg.coda_lora_layers; ++j) {
        const std::string cpfx = "coda." + std::to_string(j) + ".";
        for (int t = 0; t < (int) LoopTarget::kCount; ++t) {
            LoopLoraPair& dst = st.coda_loras[(size_t) j * n_tgt + (size_t) t];
            if (!upload_folded_lora(st, tensors, cpfx + target_suffix((LoopTarget) t), cfg.lora_alpha, -1, -1, false,
                                    max_slot, dst, err)) {
                st.reset();
                return false;
            }
            if (dst.valid()) {
                ++total_hooks;
                if (dst.in_dim > max_in_dim) max_in_dim = dst.in_dim;
            }
        }
    }

    // 5. Fixed scratch buffers + cuBLAS handle for fast batched prefill
    return finish_store(st, cfg, total_hooks, max_in_dim, err);
}

}  // namespace

namespace {
// Runtime bypass: the serve control plane flips this without touching the loaded weights, and every
// schedule builder reads it at the moment it is asked for one. atomic so a request thread and the
// control thread cannot tear it.
std::atomic<bool>& bypass_cell() {
    static std::atomic<bool> cell{false};
    return cell;
}
}  // namespace

void loop_set_bypass(bool bypass) { bypass_cell().store(bypass, std::memory_order_release); }
bool loop_adapter_bypass() { return bypass_cell().load(std::memory_order_acquire); }

const LoopAdapter& loop_adapter() { return g_pub; }

const LoopLoraPair* LoopAdapter::lora(int pass, int64_t layer, LoopTarget target) const {
    if (!loaded()) return nullptr;
    const LoopAdapterStore& st = current_store();
    if (!st.ready) return nullptr;
    const int ti = (int) target;
    if (ti < 0 || ti >= (int) LoopTarget::kCount) return nullptr;
    if (pass >= 1 && pass < active_passes && layer >= core_start && layer < core_end) {
        const size_t idx =
            ((size_t) (pass - 1) * (size_t) core_len() + (size_t) (layer - core_start)) * (size_t) LoopTarget::kCount +
            (size_t) ti;
        if (idx < st.core_loras.size() && st.core_loras[idx].valid()) return &st.core_loras[idx];
        return nullptr;
    }
    if (pass == 0 && layer >= core_end && layer < core_end + coda_lora_layers) {
        const size_t idx = (size_t) (layer - core_end) * (size_t) LoopTarget::kCount + (size_t) ti;
        if (idx < st.coda_loras.size() && st.coda_loras[idx].valid()) return &st.coda_loras[idx];
        return nullptr;
    }
    return nullptr;
}

void loop_adapter_free() {
    for (int d = 0; d < kMaxDevices; ++d) g_stores[d].reset();
    g_pub = LoopAdapter{};
}

bool loop_adapter_load(const std::string& safetensors_path, int num_passes, float cd_omega, int64_t n_layers,
                       int64_t n_embd, int64_t hc, std::string& summary, std::string& err, bool cd_thinking,
                       int32_t think_start_id, int32_t think_end_id) {
    loop_adapter_free();
    if (num_passes < 2) {
        err = "loop_adapter: --loop-passes must be >= 2 (got " + std::to_string(num_passes) + ")";
        return false;
    }
    if (num_passes > 8) {
        err = "loop_adapter: --loop-passes > 8 is not supported";
        return false;
    }
    if (!std::isfinite(cd_omega)) {
        err = "loop_adapter: --loop-cd-omega must be finite";
        return false;
    }
    if (cd_thinking && (think_start_id < 0 || think_end_id < 0 || think_start_id == think_end_id)) {
        err = "loop_adapter: --loop-cd-think-ids requires two distinct non-negative token IDs";
        return false;
    }

    LoopAdapter cfg;
    cfg.num_passes = num_passes;
    cfg.active_passes = num_passes;
    cfg.default_passes = num_passes;
    // Auto-discovered adapters keep the full capacity for runtime t2..tN but resolve `auto` to
    // T=1. An explicit operator value still wins (and must be within the planned capacity).
    if (const char* def_env = std::getenv("NINFER_LOOP_DEFAULT_PASSES");
        def_env != nullptr && *def_env != '\0') {
        char* end = nullptr;
        const long def = std::strtol(def_env, &end, 10);
        if (end == def_env || *end != '\0' || def < 1 || def > num_passes) {
            err = "loop_adapter: NINFER_LOOP_DEFAULT_PASSES must be 1..NINFER_LOOP_PASSES";
            return false;
        }
        cfg.default_passes = static_cast<int>(def);
    }
    cfg.cd_omega = cd_omega;
    cfg.cd_thinking = cd_thinking;
    cfg.think_start_id = think_start_id;
    cfg.think_end_id = think_end_id;
    cfg.n_layers = n_layers;
    cfg.n_embd = n_embd;
    cfg.hc = hc;
    cfg.hc_dim = n_embd * hc;
    cfg.ckpt_path = safetensors_path;
    bool per_pass_cond = true;

    // Try sidecar JSON (<stem>.json) for core_start, core_end, coda_lora_layers, lora_alpha, t_max, mode.
    // v3 (Qwen3.8-Flash-Next) checkpoints nest those under "loop_config" next to
    // {"version":3,"arch":"qwen4_exp"}; older (v2) sidecars are flat. Read the nested object when
    // present and the root otherwise. version/arch are kept so a v3 file can be refused on a
    // foreign family and so T>t_max is rejected instead of silently clamping the pass tables.
    {
        std::string jpath = safetensors_path;
        const size_t dot = jpath.rfind(".safetensors");
        if (dot != std::string::npos && dot + 12 == jpath.size()) jpath.replace(dot, 12, ".json");
        std::ifstream jf(jpath);
        if (jf) {
            std::string jtxt((std::istreambuf_iterator<char>(jf)), std::istreambuf_iterator<char>());
            JsonVal jroot;
            if (parse_json(jtxt, jroot) && jroot.type == JsonVal::kObj) {
                const JsonVal* cfgv = &jroot;
                if (auto lc = jroot.obj.find("loop_config");
                    lc != jroot.obj.end() && lc->second.type == JsonVal::kObj) {
                    cfgv = &lc->second;
                }
                auto get_int = [&](const char* k, int& dst) {
                    auto it = cfgv->obj.find(k);
                    if (it != cfgv->obj.end() && it->second.type == JsonVal::kNum) dst = (int) it->second.num;
                };
                auto get_flt = [&](const char* k, float& dst) {
                    auto it = cfgv->obj.find(k);
                    if (it != cfgv->obj.end() && it->second.type == JsonVal::kNum) dst = (float) it->second.num;
                };
                auto get_bool = [&](const char* k, bool& dst) {
                    auto it = cfgv->obj.find(k);
                    if (it != cfgv->obj.end() && it->second.type == JsonVal::kBool) dst = it->second.b;
                };
                auto get_str = [&](const char* k, std::string& dst) {
                    auto it = cfgv->obj.find(k);
                    if (it != cfgv->obj.end() && it->second.type == JsonVal::kStr) dst = it->second.str;
                };
                // version/arch live at the root of the v3 document, next to loop_config.
                if (auto it = jroot.obj.find("version");
                    it != jroot.obj.end() && it->second.type == JsonVal::kNum) {
                    cfg.version = (int) it->second.num;
                }
                if (auto it = jroot.obj.find("arch");
                    it != jroot.obj.end() && it->second.type == JsonVal::kStr) {
                    cfg.arch = it->second.str;
                }
                get_int("core_start", cfg.core_start);
                get_int("core_end", cfg.core_end);
                get_int("coda_lora_layers", cfg.coda_lora_layers);
                get_flt("lora_alpha", cfg.lora_alpha);
                get_bool("per_pass_conditioning", per_pass_cond);
                get_str("mode", cfg.mode);
                // v3 (gated_workspace) checkpoints carry pass_delta/rem_delta tables sized by
                // max_passes (e.g. ckpt_final.json: max_passes=8, t_max=null, shape [7, rank]).
                // The old default t_max=3 clamped every pass >= 4 onto slot 1. When t_max is
                // absent/null use max_passes; an explicit numeric t_max still wins.
                int max_passes_cfg = 0;
                get_int("max_passes", max_passes_cfg);
                cfg.max_passes = max_passes_cfg >= 2 ? max_passes_cfg : 0;
                const auto tmax_it = cfgv->obj.find("t_max");
                const bool has_tmax =
                    tmax_it != cfgv->obj.end() && tmax_it->second.type == JsonVal::kNum;
                if (has_tmax) {
                    cfg.t_max = static_cast<int>(tmax_it->second.num);
                } else if (max_passes_cfg >= 2) {
                    cfg.t_max = max_passes_cfg;
                }
            }
        }
    }

    std::map<std::string, HostTensor> tensors;
    std::map<std::string, std::string> meta;
    if (!load_safetensors_cpu(safetensors_path, tensors, err, &meta)) return false;

    // The owner's Qwen4-35B-A3B-Loop.safetensors: metadata format = strata_dual_coda_loop_v1.
    if (meta.count("format") != 0 && meta["format"] == "strata_dual_coda_loop_v1") {
        auto range = [&](const char* key, int& lo, int& hi_excl) {
            const auto it = meta.find(key);   // "12..27" (inclusive)
            int a = 0, b = 0;
            if (it == meta.end() || std::sscanf(it->second.c_str(), "%d..%d", &a, &b) != 2) return false;
            lo = a;
            hi_excl = b + 1;
            return true;
        };
        int cs = 0, ce = 0, ds = 0, de = 0;
        if (!range("core_layers", cs, ce) || !range("coda_layers", ds, de) || ds != ce) {
            err = "loop_adapter: dual-coda metadata core_layers / coda_layers missing or not adjacent";
            return false;
        }
        if (g_coda_sel != "universal" && g_coda_sel != "compact") {
            err = "loop_adapter: coda selection must be 'universal' or 'compact' (got '" + g_coda_sel + "')";
            return false;
        }
        if (num_passes > 3) {
            err = "loop_adapter: the dual-coda file supports --loop-passes 2 or 3";
            return false;
        }
        // The dual-coda checkpoint carries pass_1 and pass_2; capacity is always 3 so T=2/T=3
        // are both available without restart (active T starts at --loop-passes).
        cfg.num_passes = 3;
        cfg.max_passes = 3;
        cfg.dual_coda = true;
        cfg.core_start = cs;
        cfg.core_end = ce;
        cfg.coda_lora_layers = de - ds;
        cfg.coda_sel = g_coda_sel;
        cfg.mode = "dual_coda";
        cfg.t_max = 3;
        // LoopCD-Hidden is not part of this format; the per-token flag is "seen </think>" (sticky), see loop_adapter.hpp.
        // (cd_omega stays non-zero so the callers' "LoopCD on" test uploads the per-token flag vector; the cd-hidden kernels are no-ops here)
        cfg.cd_omega = 1.0f;
        cfg.cd_thinking = true;
        cfg.think_start_id = kLoopStickyClose;
        cfg.think_end_id = 248069;
    }

    if (cfg.core_start < 0 || cfg.core_end <= cfg.core_start || cfg.core_end > n_layers) {
        err = "loop_adapter: invalid core range [" + std::to_string(cfg.core_start) + ", " +
              std::to_string(cfg.core_end) + ") for n_layers=" + std::to_string(n_layers);
        return false;
    }
    if (!cfg.dual_coda) {
        // v3 sidecars name the family they were trained on. The gated_workspace tensors are laid
        // out for the four-stream qwen4_exp geometry (Flash-Next here); refuse a foreign family
        // or a version this loader does not know instead of loading silently mismatched hooks.
        if (cfg.version > 3) {
            err = "loop_adapter: unsupported v3 loop adapter version " + std::to_string(cfg.version);
            return false;
        }
        if (cfg.version >= 3 && cfg.arch != "qwen4_exp") {
            err = "loop_adapter: v3 loop adapter arch '" + cfg.arch +
                  "' is not supported (only 'qwen4_exp')";
            return false;
        }
        if (cfg.arch == "qwen4_exp" && hc != 4) {
            err = "loop_adapter: arch 'qwen4_exp' needs the four-stream residual (hc=4), model has hc=" +
                  std::to_string((long long) hc);
            return false;
        }
        if (cfg.max_passes >= 2 && num_passes > cfg.max_passes) {
            err = "loop_adapter: --loop-passes " + std::to_string(num_passes) +
                  " exceeds the adapter max_passes=" + std::to_string(cfg.max_passes);
            return false;
        }
        // v3 checkpoints state max_passes (e.g. 8 for Flash-Next/27B). Plan the full capacity so
        // the runtime may choose any T in 2..capacity; active_passes remains the startup choice.
        if (cfg.max_passes >= 2) { cfg.num_passes = std::max(cfg.max_passes, num_passes); }
    }
    if (cfg.mode != "gated_workspace" && !cfg.dual_coda) {
        err = "loop_adapter: only mode='gated_workspace' is currently implemented (got '" + cfg.mode + "')";
        return false;
    }
    // Optional operator cap on the planned/runtime-selectable capacity (default: metadata max).
    // This only lowers memory for the startup slot layout; it can never go below --loop-passes.
    if (const char* cap_env = std::getenv("NINFER_LOOP_MAX_PASSES");
        cap_env != nullptr && *cap_env != '\0') {
        char* end = nullptr;
        const long cap = std::strtol(cap_env, &end, 10);
        if (end == cap_env || *end != '\0' || cap < 2 || cap > 8) {
            err = "loop_adapter: NINFER_LOOP_MAX_PASSES must be 2..8";
            return false;
        }
        if (cap < num_passes) {
            err = "loop_adapter: NINFER_LOOP_MAX_PASSES is below --loop-passes";
            return false;
        }
        cfg.num_passes = std::min(cfg.num_passes, static_cast<int>(cap));
    }

    const int dev = current_dev();
    if (!upload_to_store(g_stores[dev], dev, tensors, cfg, per_pass_cond, err)) return false;

    cfg.is_loaded = true;
    g_pub = cfg;
    g_per_pass_cond = per_pass_cond;

    char buf[384];
    if (cfg.cd_thinking) {
        std::snprintf(buf, sizeof buf, "T=%d core=[%d,%d) coda=%d hooks=%d mode=%s t_max=%d cd_omega=%.3f cd_thinking=1(%d,%d) capacity=%d default=%d",
                      cfg.active_passes, cfg.core_start, cfg.core_end, cfg.coda_lora_layers, cfg.total_lora_hooks,
                      cfg.mode.c_str(), cfg.t_max, cfg.cd_omega, (int) cfg.think_start_id, (int) cfg.think_end_id,
                      cfg.num_passes, cfg.default_passes);
    } else {
        std::snprintf(buf, sizeof buf, "T=%d core=[%d,%d) coda=%d hooks=%d mode=%s t_max=%d cd_omega=%.3f capacity=%d default=%d",
                      cfg.active_passes, cfg.core_start, cfg.core_end, cfg.coda_lora_layers, cfg.total_lora_hooks, cfg.mode.c_str(),
                      cfg.t_max, cfg.cd_omega, cfg.num_passes, cfg.default_passes);
    }
    summary = buf;
    return true;
}

bool loop_adapter_replicate(std::string& err) {
    if (!g_pub.loaded()) return true;
    const int dev = current_dev();
    if (g_stores[dev].ready) return true;
    std::map<std::string, HostTensor> tensors;
    if (!load_safetensors_cpu(g_pub.ckpt_path, tensors, err)) return false;
    LoopAdapter cfg_copy = g_pub;   // (dual_coda, coda_sel, core range and cd table travel in the copy)
    return upload_to_store(g_stores[dev], dev, tensors, cfg_copy, g_per_pass_cond, err);
}

bool loop_adapter_set_active_passes(int active_passes, std::string& summary, std::string& err) {
    if (!g_pub.loaded()) {
        err = "loop_adapter: no loaded adapter to re-fold";
        return false;
    }
    if (active_passes < 2 || active_passes > g_pub.num_passes) {
        err = "loop_adapter: active T=" + std::to_string(active_passes) +
              " is outside 2.." + std::to_string(g_pub.num_passes);
        return false;
    }
    const int dev = current_dev();
    if (g_pub.active_passes == active_passes && g_stores[dev].ready) {
        char buf[160];
        std::snprintf(buf, sizeof buf, "T=%d capacity=%d (unchanged)", active_passes, g_pub.num_passes);
        summary = buf;
        return true;
    }
    const LoopAdapter old = g_pub;
    std::map<std::string, HostTensor> tensors;
    if (!load_safetensors_cpu(old.ckpt_path, tensors, err)) return false;

    // Re-fold only the device stores that were already replicated. The capacity (num_passes), state
    // slot layout, KV table width and sidecars stay untouched; only the per-pass gate folds and
    // pass table for the new active T change.
    bool any = false;
    bool was_ready[kMaxDevices] = {};
    for (int d = 0; d < kMaxDevices; ++d) was_ready[d] = g_stores[d].ready;
    for (int d = 0; d < kMaxDevices; ++d) {
        if (!g_stores[d].ready) continue;
        LoopAdapter cfg = old;
        cfg.active_passes = active_passes;
        std::string upload_err;
        if (!upload_to_store(g_stores[d], d, tensors, cfg, g_per_pass_cond, upload_err)) {
            err = upload_err;
            // Best effort: restore the previous active fold on devices changed so far.
            for (int r = 0; r < kMaxDevices; ++r) {
                if (!was_ready[r]) continue;
                LoopAdapter restore = old;
                std::string ignored;
                (void) upload_to_store(g_stores[r], r, tensors, restore, g_per_pass_cond, ignored);
            }
            return false;
        }
        any = true;
    }
    if (!any) {
        err = "loop_adapter: adapter has no ready device store";
        return false;
    }
    g_pub = old;
    g_pub.active_passes = active_passes;
    char buf[192];
    std::snprintf(buf, sizeof buf,
                  "T=%d core=[%d,%d) coda=%d hooks=%d mode=%s t_max=%d cd_omega=%.3f capacity=%d default=%d",
                  g_pub.active_passes, g_pub.core_start, g_pub.core_end, g_pub.coda_lora_layers,
                  g_pub.total_lora_hooks, g_pub.mode.c_str(), g_pub.t_max, g_pub.cd_omega,
                  g_pub.num_passes, g_pub.default_passes);
    summary = buf;
    return true;
}

int64_t loop_extra_gdn_slots(int64_t layer_lo, int64_t layer_hi, int64_t qsa_interval) {
    const LoopAdapter& la = g_pub;
    if (!la.loaded()) return 0;
    const int64_t I = std::max<int64_t>(qsa_interval, 1);
    int64_t n_core_gdn = 0;
    for (int64_t l = std::max<int64_t>(layer_lo, la.core_start); l < std::min<int64_t>(layer_hi, la.core_end); ++l) {
        if ((l % I) != (I - 1)) ++n_core_gdn;
    }
    return n_core_gdn * (int64_t) la.extra_passes();
}

int64_t loop_extra_qsa_slots(int64_t layer_lo, int64_t layer_hi, int64_t qsa_interval) {
    const LoopAdapter& la = g_pub;
    if (!la.loaded()) return 0;
    const int64_t I = std::max<int64_t>(qsa_interval, 1);
    int64_t n_core_qsa = 0;
    for (int64_t l = std::max<int64_t>(layer_lo, la.core_start); l < std::min<int64_t>(layer_hi, la.core_end); ++l) {
        if ((l % I) == (I - 1)) ++n_core_qsa;
    }
    return n_core_qsa * (int64_t) la.extra_passes();
}

std::vector<LoopStep> build_loop_schedule(int64_t n_layers, int64_t qsa_interval, int64_t layer_lo, int64_t layer_hi,
                                          bool bypass) {
    const int64_t I = std::max<int64_t>(qsa_interval, 1);
    if (layer_hi < 0 || layer_hi > n_layers) layer_hi = n_layers;
    if (layer_lo < 0) layer_lo = 0;

    std::vector<int64_t> base_gdn((size_t) n_layers, -1);
    std::vector<int64_t> base_qsa((size_t) n_layers, -1);
    int64_t gi = 0, qi = 0;
    for (int64_t l = 0; l < n_layers; ++l) {
        if ((l % I) == (I - 1)) base_qsa[(size_t) l] = qi++;
        else base_gdn[(size_t) l] = gi++;
    }

    const LoopAdapter& la = g_pub;
    std::vector<LoopStep> out;
    if (!la.loaded() || bypass) {
        out.reserve((size_t) (layer_hi - layer_lo));
        for (int64_t l = layer_lo; l < layer_hi; ++l) {
            LoopStep s;
            s.layer = l;
            s.pass = 0;
            s.gdn_slot = base_gdn[(size_t) l];
            s.qsa_slot = base_qsa[(size_t) l];
            s.materialize_after = (l == n_layers - 1) || (l == layer_hi - 1 && layer_hi < n_layers);
            s.pending_before = (l > layer_lo);
            out.push_back(s);
        }
        return out;
    }

    // Extra slots in SessionState immediately follow this stage's base range [ord0, ord0 + base_range).
    int64_t next_extra_gdn = layer_hi - layer_hi / I;
    int64_t next_extra_qsa = layer_hi / I;
    // Prelude + Core pass 0
    for (int64_t l = layer_lo; l < std::min<int64_t>(layer_hi, (int64_t) la.core_end); ++l) {
        LoopStep s;
        s.layer = l;
        s.pass = 0;
        s.gdn_slot = base_gdn[(size_t) l];
        s.qsa_slot = base_qsa[(size_t) l];
        s.save_anchor_before = (layer_lo == la.core_start && l == la.core_start);
        s.save_anchor_after = (l == la.core_start - 1 && layer_hi >= la.core_end);
        s.save_mprev_after = (l == la.core_end - 1 && layer_lo <= la.core_start);
        out.push_back(s);
    }
    // Extra passes p = 1..T-1 over [core_start, core_end)
    if (layer_lo <= la.core_start && layer_hi >= la.core_end) {
        for (int p = 1; p < la.active_passes; ++p) {
            for (int i = 0; i < la.core_len(); ++i) {
                const int64_t l = la.core_start + i;
                LoopStep s;
                s.layer = l;
                s.pass = p;
                s.core_step = i;
                if ((l % I) == (I - 1)) s.qsa_slot = next_extra_qsa++;
                else s.gdn_slot = next_extra_gdn++;
                s.run_workspace_entry = (i == 0);
                s.run_cross_pass_mixer = true;
                s.save_mprev_after = (i == la.core_len() - 1);
                out.push_back(s);
            }
        }
    }
    // Coda [core_end, layer_hi)
    for (int64_t l = std::max<int64_t>(layer_lo, (int64_t) la.core_end); l < layer_hi; ++l) {
        LoopStep s;
        s.layer = l;
        s.pass = 0;
        s.gdn_slot = base_gdn[(size_t) l];
        s.qsa_slot = base_qsa[(size_t) l];
        out.push_back(s);
    }

    // Mark materialization and pending FFN write flags consistently across all step boundaries
    for (size_t idx = 0; idx < out.size(); ++idx) {
        LoopStep& cur = out[idx];
        const bool next_needs_r =
            (idx + 1 < out.size()) &&
            (out[idx + 1].run_workspace_entry || out[idx + 1].run_cross_pass_mixer || out[idx + 1].save_anchor_before);
        const bool stage_exit = (idx + 1 == out.size() && layer_hi < n_layers);
        cur.materialize_after = (cur.layer == n_layers - 1 && cur.pass == 0) || stage_exit || cur.save_anchor_after ||
                                cur.save_mprev_after || next_needs_r;
        cur.pending_before = (idx > 0) && !out[idx - 1].materialize_after;
    }
    return out;
}

bool loop_split_cyclic(const std::vector<int64_t>& stage_begin) {
    const LoopAdapter& la = g_pub;
    if (!la.loaded()) return false;
    for (size_t i = 1; i < stage_begin.size(); ++i)
        if (stage_begin[i] > la.core_start && stage_begin[i] < la.core_end) return true;
    return false;
}

std::vector<LoopVisit> build_loop_itinerary(int64_t n_layers, int64_t qsa_interval, const std::vector<int64_t>& stage_begin) {
    std::vector<LoopVisit> visits;
    const LoopAdapter& la = g_pub;
    if (!la.loaded() || stage_begin.empty() || stage_begin[0] != 0) return visits;
    const int64_t I = std::max<int64_t>(qsa_interval, 1);
    const int64_t A = la.core_start, B = la.core_end;
    const int P = la.active_passes;
    const int S = (int) stage_begin.size();
    auto is_q = [&](int64_t l) { return (l % I) == (I - 1); };
    auto owner_of = [&](int64_t l) {
        int o = 0;
        while (o + 1 < S && l >= stage_begin[(size_t) o + 1]) ++o;
        return o;
    };
    auto stage_end = [&](int o) { return o + 1 < S ? stage_begin[(size_t) o + 1] : n_layers; };
    auto F = [&](bool q, int64_t x) { return q ? x / I : x - x / I; };   // layers of the type in [0, x)
    // per owner and type: the core layers it holds (h) and each one's rank (r)
    std::vector<int64_t> rank((size_t) n_layers, 0), h_g((size_t) S, 0), h_q((size_t) S, 0);
    for (int64_t l = A; l < B; ++l) {
        const int o = owner_of(l);
        rank[(size_t) l] = is_q(l) ? h_q[(size_t) o]++ : h_g[(size_t) o]++;
    }
    auto base_step = [&](int64_t l) {
        LoopStep s;
        s.layer = l;
        s.pass = 0;
        if (is_q(l)) s.qsa_slot = F(true, l);
        else s.gdn_slot = F(false, l);
        return s;
    };
    std::vector<LoopStep> order;
    for (int64_t l = 0; l < B; ++l) order.push_back(base_step(l));
    for (int p = 1; p < P; ++p)
        for (int64_t l = A; l < B; ++l) {
            const int o = owner_of(l);
            const bool q = is_q(l);
            LoopStep s;
            s.layer = l;
            s.pass = p;
            s.core_step = (int) (l - A);
            const int64_t slot = F(q, stage_end(o)) + (int64_t) (p - 1) * (q ? h_q[(size_t) o] : h_g[(size_t) o]) + rank[(size_t) l];
            if (q) s.qsa_slot = slot;
            else s.gdn_slot = slot;
            s.run_workspace_entry = l == A;
            s.run_cross_pass_mixer = true;
            order.push_back(s);
        }
    for (int64_t l = B; l < n_layers; ++l) order.push_back(base_step(l));
    // the anchor is the core's materialized input on pass 0, kept by the core's first owner
    if (A > 0 && owner_of(A - 1) == owner_of(A)) order[(size_t) A - 1].save_anchor_after = true;
    else order[(size_t) A].save_anchor_before = true;
    for (LoopStep& s : order)
        if (s.layer == B - 1) s.save_mprev_after = true;   // every pass: the next pass's m_prev, and LoopCD on the last
    // coalesce consecutive steps of one owner
    for (const LoopStep& s : order) {
        const int o = owner_of(s.layer);
        if (visits.empty() || visits.back().owner != o) {
            visits.emplace_back();
            visits.back().owner = o;
        }
        visits.back().steps.push_back(s);
    }
    const int last_core_owner = owner_of(B - 1);
    std::vector<bool> seen((size_t) S, false);
    for (size_t j = 0; j < visits.size(); ++j) {
        LoopVisit& v = visits[j];
        v.embed = j == 0;
        v.head = j + 1 == visits.size();
        v.owner_first = !seen[(size_t) v.owner];
        seen[(size_t) v.owner] = true;
        const LoopStep& first = v.steps.front();
        if (first.pass >= 1) {
            if (first.run_workspace_entry) v.mprev_in = 1;
            else if (v.owner != last_core_owner) {
                v.mprev_in = 2;
                visits[j - 1].mprev_out = true;
            }
        }
        for (const LoopStep& s : v.steps) v.ple = v.ple || (s.layer == 1 && s.pass == 0);
        for (size_t i = 0; i < v.steps.size(); ++i) {
            LoopStep& cur = v.steps[i];
            const bool next_needs_r = i + 1 < v.steps.size() &&
                                      (v.steps[i + 1].run_workspace_entry || v.steps[i + 1].run_cross_pass_mixer ||
                                       v.steps[i + 1].save_anchor_before);
            const bool exit = i + 1 == v.steps.size() && !v.head;
            cur.materialize_after = (cur.layer == n_layers - 1 && cur.pass == 0) || exit || cur.save_anchor_after ||
                                    cur.save_mprev_after || next_needs_r;
            cur.pending_before = i > 0 && !v.steps[i - 1].materialize_after;
        }
    }
    std::fill(seen.begin(), seen.end(), false);
    for (size_t j = visits.size(); j-- > 0;) {
        visits[j].owner_last = !seen[(size_t) visits[j].owner];
        seen[(size_t) visits[j].owner] = true;
    }
    return visits;
}

void loop_workspace_entry(const float* anchor, const float* m_prev, float* R_out, int pass_idx, int n_tok,
                          void* stream) {
    const LoopAdapter& la = g_pub;
    if (!la.loaded() || n_tok <= 0) return;
    LoopAdapterStore& st = current_store();
    if (!st.ready) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (la.dual_coda) {   // the trainer restarts every extra pass from the core's entry state (R_entries[12])
        if (R_out != anchor)
            cudaMemcpyAsync(R_out, anchor, (size_t) n_tok * (size_t) la.hc_dim * sizeof(float), cudaMemcpyDeviceToDevice, cs);
        return;
    }
    const int hc_dim = (int) la.hc_dim;
    const int n_embd = (int) la.n_embd;
    const int hc = (int) la.hc;
    const int rank = la.entry_rank;
    const bool use_blas = (n_tok >= kCublasMinTok && st.blas != nullptr);
    const float one = 1.0f, zero = 0.0f;
    if (use_blas) cublasSetStream(st.blas, cs);

    for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
        const int nt = std::min(kChunkTok, n_tok - t0);
        const float* a_ptr = anchor + (size_t) t0 * (size_t) hc_dim;
        const float* s_ptr = m_prev + (size_t) t0 * (size_t) hc_dim;
        float* o_ptr = R_out + (size_t) t0 * (size_t) hc_dim;

        grouped_rmsnorm_kernel<<<dim3((unsigned) hc, (unsigned) nt), 256, 0, cs>>>(
            s_ptr, st.we.norm_s_w, st.d_ws_ns, nullptr, n_embd, hc, kRmsEps);
        grouped_rmsnorm_kernel<<<dim3((unsigned) hc, (unsigned) nt), 256, 0, cs>>>(
            a_ptr, st.we.norm_a_w, st.d_ws_na, st.d_ws_rms, n_embd, hc, kRmsEps);
        if (use_blas) {
            // entry_a is [rank, 2*hc_dim] row-major; split into A_left and A_right with lda = 2*hc_dim
            cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, rank, nt, hc_dim, &one, st.we.entry_a, 2 * hc_dim,
                        st.d_ws_ns, hc_dim, &zero, st.d_lora_tmp, rank);
            cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, rank, nt, hc_dim, &one, st.we.entry_a + hc_dim, 2 * hc_dim,
                        st.d_ws_na, hc_dim, &one, st.d_lora_tmp, rank);
            // Reuse st.d_ws_na as delta [nt, hc_dim] = tmp @ entry_b^T
            cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, hc_dim, nt, rank, &one, st.we.entry_b, rank, st.d_lora_tmp,
                        rank, &zero, st.d_ws_na, hc_dim);
            workspace_combine_delta_kernel<<<dim3((unsigned) ((hc_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                a_ptr, st.d_ws_ns, st.d_ws_rms, st.d_ws_na, st.we.gs_eff[(size_t) pass_idx],
                st.we.gm_eff[(size_t) pass_idx], o_ptr, n_embd, hc, hc_dim);
        } else {
            workspace_proj_a_kernel<<<dim3((unsigned) rank, (unsigned) nt), 256, 0, cs>>>(
                st.d_ws_ns, st.d_ws_na, st.we.entry_a, st.d_lora_tmp, hc_dim, rank);
            workspace_combine_kernel<<<dim3((unsigned) ((hc_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                a_ptr, st.d_ws_ns, st.d_ws_rms, st.d_lora_tmp, st.we.entry_b, st.we.gs_eff[(size_t) pass_idx],
                st.we.gm_eff[(size_t) pass_idx], o_ptr, n_embd, hc, hc_dim, rank);
        }
    }
}

void loop_cross_pass_mixer(const float* x, const float* m_prev, float* R_out, int pass_idx, int core_step, int n_tok,
                           void* stream) {
    const LoopAdapter& la = g_pub;
    if (!la.loaded() || n_tok <= 0) return;
    LoopAdapterStore& st = current_store();
    if (!st.ready) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const auto& mx = st.mixers[(size_t) core_step];
    const int hc_dim = (int) la.hc_dim;
    const int n_embd = (int) la.n_embd;
    const int hc = (int) la.hc;
    const int rank = la.mixer_rank;
    const bool use_blas = (n_tok >= kCublasMinTok && st.blas != nullptr);
    const float one = 1.0f, zero = 0.0f;
    if (use_blas) cublasSetStream(st.blas, cs);

    if (la.dual_coda) {
        // R_out = x + sigmoid(gate) * mix_b(silu(mix_a(rms(m_prev - x) * (1 + norm))))   (trainer: apply_mixer)
        for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
            const int nt = std::min(kChunkTok, n_tok - t0);
            const float* x_ptr = x + (size_t) t0 * (size_t) hc_dim;
            const float* mp_ptr = m_prev + (size_t) t0 * (size_t) hc_dim;
            float* o_ptr = R_out + (size_t) t0 * (size_t) hc_dim;
            dual_mix_norm_kernel<<<(unsigned) nt, 256, 0, cs>>>(x_ptr, mp_ptr, mx.norm_w, st.d_ws_ns, hc_dim, kRmsEps);
            if (use_blas) {
                cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, rank, nt, hc_dim, &one, mx.mix_a, hc_dim, st.d_ws_ns,
                            hc_dim, &zero, st.d_lora_tmp, rank);
                silu_inplace_kernel<<<(unsigned) ((nt * rank + 255) / 256), 256, 0, cs>>>(st.d_lora_tmp, nt * rank);
                cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, hc_dim, nt, rank, &one, mx.mix_b, rank, st.d_lora_tmp,
                            rank, &zero, st.d_ws_na, hc_dim);
                mixer_combine_delta_kernel<<<dim3((unsigned) ((hc_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                    x_ptr, st.d_ws_na, mx.g_eff[(size_t) pass_idx], mx.dk_eff[(size_t) pass_idx], o_ptr, hc_dim);
            } else {
                lora_proj_a_f32_kernel<<<dim3((unsigned) rank, (unsigned) nt), 256, 0, cs>>>(
                    st.d_ws_ns, hc_dim, mx.mix_a, st.d_lora_tmp, hc_dim, rank);
                silu_inplace_kernel<<<(unsigned) ((nt * rank + 255) / 256), 256, 0, cs>>>(st.d_lora_tmp, nt * rank);
                mixer_combine_kernel<<<dim3((unsigned) ((hc_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                    x_ptr, st.d_lora_tmp, mx.mix_b, mx.g_eff[(size_t) pass_idx], mx.dk_eff[(size_t) pass_idx], o_ptr,
                    hc_dim, rank);
            }
        }
        return;
    }

    for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
        const int nt = std::min(kChunkTok, n_tok - t0);
        const float* x_ptr = x + (size_t) t0 * (size_t) hc_dim;
        const float* mp_ptr = m_prev + (size_t) t0 * (size_t) hc_dim;
        float* o_ptr = R_out + (size_t) t0 * (size_t) hc_dim;

        grouped_rmsnorm_kernel<<<dim3((unsigned) hc, (unsigned) nt), 256, 0, cs>>>(
            mp_ptr, mx.norm_w, st.d_ws_ns, nullptr, n_embd, hc, kRmsEps);
        if (use_blas) {
            cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, rank, nt, hc_dim, &one, mx.mix_a, hc_dim, st.d_ws_ns,
                        hc_dim, &zero, st.d_lora_tmp, rank);
            cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, hc_dim, nt, rank, &one, mx.mix_b, rank, st.d_lora_tmp, rank,
                        &zero, st.d_ws_na, hc_dim);
            mixer_combine_delta_kernel<<<dim3((unsigned) ((hc_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                x_ptr, st.d_ws_na, mx.g_eff[(size_t) pass_idx], mx.dk_eff[(size_t) pass_idx], o_ptr, hc_dim);
        } else {
            lora_proj_a_f32_kernel<<<dim3((unsigned) rank, (unsigned) nt), 256, 0, cs>>>(
                st.d_ws_ns, hc_dim, mx.mix_a, st.d_lora_tmp, hc_dim, rank);
            mixer_combine_kernel<<<dim3((unsigned) ((hc_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                x_ptr, st.d_lora_tmp, mx.mix_b, mx.g_eff[(size_t) pass_idx], mx.dk_eff[(size_t) pass_idx], o_ptr,
                hc_dim, rank);
        }
    }
}

void loop_lora_add(const float* x, int x_ld, float* y, int y_ld, int pass, int64_t layer, LoopTarget target,
                   int n_tok, void* stream) {
    const LoopLoraPair* lp = g_pub.lora(pass, layer, target);
    if (!lp || n_tok <= 0) return;
    LoopAdapterStore& st = current_store();
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const bool is_sh =
        (target == LoopTarget::kShGate || target == LoopTarget::kShUp || target == LoopTarget::kShDown);
    float* tmp = is_sh ? st.d_sh_lora_tmp : st.d_lora_tmp;
    // Note: shared_expert in verify decode runs on a side stream (n_tok <= 8); prefill is single-stream.
    const bool use_blas = (n_tok >= kCublasMinTok && st.blas != nullptr);
    const float one = 1.0f, zero = 0.0f;
    if (use_blas) cublasSetStream(st.blas, cs);

    for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
        const int nt = std::min(kChunkTok, n_tok - t0);
        const float* xp = x + (size_t) t0 * (size_t) x_ld;
        float* yp = y + (size_t) t0 * (size_t) y_ld;
        if (use_blas) {
            cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, lp->rank, nt, lp->in_dim, &one, lp->a, lp->in_dim, xp, x_ld,
                        &zero, tmp, lp->rank);
            cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, lp->out_dim, nt, lp->rank, &one, lp->b_eff, lp->rank, tmp,
                        lp->rank, &one, yp, y_ld);
        } else {
            lora_proj_a_f32_kernel<<<dim3((unsigned) lp->rank, (unsigned) nt), 256, 0, cs>>>(xp, x_ld, lp->a, tmp,
                                                                                             lp->in_dim, lp->rank);
            lora_proj_b_add_kernel<<<dim3((unsigned) ((lp->out_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                tmp, lp->b_eff, yp, y_ld, lp->out_dim, lp->rank);
        }
    }
}

void loop_lora_add_f16(const uint16_t* x_f16, int x_ld, float* y, int y_ld, int pass, int64_t layer,
                       LoopTarget target, int n_tok, void* stream) {
    const LoopLoraPair* lp = g_pub.lora(pass, layer, target);
    if (!lp || n_tok <= 0) return;
    LoopAdapterStore& st = current_store();
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const bool is_sh =
        (target == LoopTarget::kShGate || target == LoopTarget::kShUp || target == LoopTarget::kShDown);
    float* tmp = is_sh ? st.d_sh_lora_tmp : st.d_lora_tmp;
    const bool use_blas = (n_tok >= kCublasMinTok && st.blas != nullptr && st.d_f16_tmp != nullptr &&
                           lp->in_dim <= st.max_f16_in_dim);
    const float one = 1.0f, zero = 0.0f;
    if (use_blas) cublasSetStream(st.blas, cs);

    for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
        const int nt = std::min(kChunkTok, n_tok - t0);
        const uint16_t* xp = x_f16 + (size_t) t0 * (size_t) x_ld;
        float* yp = y + (size_t) t0 * (size_t) y_ld;
        if (use_blas) {
            const size_t total = (size_t) nt * (size_t) lp->in_dim;
            f16_to_f32_rows_kernel<<<(unsigned) ((total + 255) / 256), 256, 0, cs>>>(xp, x_ld, st.d_f16_tmp,
                                                                                     lp->in_dim, nt);
            cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, lp->rank, nt, lp->in_dim, &one, lp->a, lp->in_dim,
                        st.d_f16_tmp, lp->in_dim, &zero, tmp, lp->rank);
            cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, lp->out_dim, nt, lp->rank, &one, lp->b_eff, lp->rank, tmp,
                        lp->rank, &one, yp, y_ld);
        } else {
            lora_proj_a_f16_kernel<<<dim3((unsigned) lp->rank, (unsigned) nt), 256, 0, cs>>>(xp, x_ld, lp->a, tmp,
                                                                                             lp->in_dim, lp->rank);
            lora_proj_b_add_kernel<<<dim3((unsigned) ((lp->out_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                tmp, lp->b_eff, yp, y_ld, lp->out_dim, lp->rank);
        }
    }
}

void loop_adapter_set_coda(const std::string& sel) { g_coda_sel = sel; }

void loop_lora_add_gated(const float* x, int x_ld, float* y, int y_ld, int pass, int64_t layer, LoopTarget target,
                         int n_tok, void* stream, const float* flag) {
    const LoopLoraPair* lp = g_pub.lora(pass, layer, target);
    if (!lp || n_tok <= 0) return;
    const bool coda = layer >= g_pub.core_end;
    float cd = 1.0f;
    if (coda && flag != nullptr) {
        const size_t j = (size_t) (layer - g_pub.core_end);
        if (j < g_pub.coda_cd.size()) cd = g_pub.coda_cd[j];
    }
    const bool gate = coda && flag != nullptr && cd != 1.0f;
    LoopAdapterStore& st = current_store();
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    float* tmp = st.d_lora_tmp;
    const bool use_blas = (n_tok >= kCublasMinTok && st.blas != nullptr);
    const float one = 1.0f, zero = 0.0f;
    if (use_blas) cublasSetStream(st.blas, cs);
    for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
        const int nt = std::min(kChunkTok, n_tok - t0);
        const float* xp = x + (size_t) t0 * (size_t) x_ld;
        float* yp = y + (size_t) t0 * (size_t) y_ld;
        if (use_blas)
            cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, lp->rank, nt, lp->in_dim, &one, lp->a, lp->in_dim, xp, x_ld,
                        &zero, tmp, lp->rank);
        else
            lora_proj_a_f32_kernel<<<dim3((unsigned) lp->rank, (unsigned) nt), 256, 0, cs>>>(xp, x_ld, lp->a, tmp,
                                                                                             lp->in_dim, lp->rank);
        if (gate)
            scale_rows_flag_kernel<<<(unsigned) ((nt * lp->rank + 255) / 256), 256, 0, cs>>>(tmp, lp->rank, nt,
                                                                                             flag + t0, cd);
        if (use_blas)
            cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, lp->out_dim, nt, lp->rank, &one, lp->b_eff, lp->rank, tmp,
                        lp->rank, &one, yp, y_ld);
        else
            lora_proj_b_add_kernel<<<dim3((unsigned) ((lp->out_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                tmp, lp->b_eff, yp, y_ld, lp->out_dim, lp->rank);
    }
}

void loop_gdn_ab_epilogue(const float* alpha, const float* beta, const float* dt, const float* ssm_a,
                          float* gate_out, float* beta_out, int hv, int n_tok, void* stream) {
    if (n_tok <= 0 || hv <= 0) return;
    const int n = n_tok * hv;
    gdn_ab_epilogue_kernel<<<(unsigned) ((n + 127) / 128), 128, 0, static_cast<cudaStream_t>(stream)>>>(
        alpha, beta, dt, ssm_a, gate_out, beta_out, hv, n_tok);
}

void loop_cd_hidden(const float* m_cur, const float* m_ref, float* R_out, float omega, int n_tok, void* stream) {
    const LoopAdapter& la = g_pub;
    if (!la.loaded() || la.dual_coda || omega == 0.0f || n_tok <= 0) return;
    loop_cd_hidden_kernel<<<dim3((unsigned) la.hc, (unsigned) n_tok), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        m_cur, m_ref, R_out, omega, (int) la.n_embd, (int) la.hc);
}

void loop_cd_hidden_per_tok(const float* m_cur, const float* m_ref, float* R_out, const float* omega_per_tok,
                            int n_tok, void* stream) {
    const LoopAdapter& la = g_pub;
    if (!la.loaded() || la.dual_coda || omega_per_tok == nullptr || n_tok <= 0) return;   // (dual-coda: the flag gates the coda LoRA instead)
    loop_cd_hidden_per_tok_kernel<<<dim3((unsigned) la.hc, (unsigned) n_tok), 256, 0,
                                    static_cast<cudaStream_t>(stream)>>>(m_cur, m_ref, R_out, omega_per_tok,
                                                                         (int) la.n_embd, (int) la.hc);
}

}  // namespace ninfer::loop

namespace ninfer::loop {
bool loop_runtime_from_env(int64_t n_layers, int64_t n_embd, int64_t hc, std::string& summary,
                           std::string& err) {
    const char* path = std::getenv("NINFER_LOOP_ADAPTER");
    if (path == nullptr || *path == '\0') { err.clear(); return false; }
    int passes = 2;
    if (const char* v = std::getenv("NINFER_LOOP_PASSES"); v != nullptr && *v != '\0') { passes = std::atoi(v); }
    if (passes < 2) { err = "loop: NINFER_LOOP_PASSES must be 2..8"; return false; }
    float cd = 0.0f;
    if (const char* v = std::getenv("NINFER_LOOP_CD_OMEGA"); v != nullptr && *v != '\0') { cd = static_cast<float>(std::atof(v)); }
    const bool thinking = std::getenv("NINFER_LOOP_CD_THINKING") != nullptr;
    // NINFER_LOOP_BYPASS=1 (or any non-"0" value) keeps the adapter loaded but starts every
    // request on the stock single pass; the serve control plane can switch it later. Auto-loaded
    // adapters default this to 1 in normalize_engine_options; an explicit "0" starts looped.
    if (const char* bypass = std::getenv("NINFER_LOOP_BYPASS");
        bypass != nullptr && *bypass != '\0' && *bypass != '0') {
        loop_set_bypass(true);
    }
    return loop_adapter_load(path, passes, cd, n_layers, n_embd, hc, summary, err, thinking);
}
}  // namespace ninfer::loop
namespace ninfer::loop {

// ------------------------------------------------------------------------------------------------
// 4-stream residual interop. The loop kernels take R as fp32 [N, hc*D] (row-major, element j is one
// width value of one stream), while this port's HC residual is bf16 with the same element order
// (d + width*s). The conversion is exact in the bf16 -> f32 direction; the reverse rounds, so the
// startup self-test only accepts a bit-exact round trip on bf16-representable values.
// ------------------------------------------------------------------------------------------------
namespace {

__global__ void k_residual_to_f32(const __nv_bfloat16* src, float* dst, int hd, int n) {
    const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const long long total = static_cast<long long>(hd) * n;
    if (idx >= total) { return; }
    dst[idx] = __bfloat162float(src[idx]);
}

__global__ void k_residual_from_f32(const float* src, __nv_bfloat16* dst, int hd, int n) {
    const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const long long total = static_cast<long long>(hd) * n;
    if (idx >= total) { return; }
    dst[idx] = __float2bfloat16(src[idx]);
}

__global__ void k_residual_roundtrip_check(const __nv_bfloat16* src, const float* back, int* bad,
                                           int hd, int n) {
    const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const long long total = static_cast<long long>(hd) * n;
    if (idx >= total) { return; }
    if (__bfloat162float(src[idx]) != back[idx]) { atomicAdd(bad, 1); }
}

}  // namespace

void loop_residual_to_f32(const void* bf16, float* out, int64_t hd, int64_t n, cudaStream_t stream) {
    if (bf16 == nullptr || out == nullptr || hd <= 0 || n <= 0) { return; }
    const long long total = hd * n;
    const int threads = 256;
    const int blocks = static_cast<int>((total + threads - 1) / threads);
    k_residual_to_f32<<<blocks, threads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(bf16), out, static_cast<int>(hd), static_cast<int>(n));
}

void loop_residual_from_f32(const float* in, void* bf16, int64_t hd, int64_t n, cudaStream_t stream) {
    if (in == nullptr || bf16 == nullptr || hd <= 0 || n <= 0) { return; }
    const long long total = hd * n;
    const int threads = 256;
    const int blocks = static_cast<int>((total + threads - 1) / threads);
    k_residual_from_f32<<<blocks, threads, 0, stream>>>(
        in, static_cast<__nv_bfloat16*>(bf16), static_cast<int>(hd), static_cast<int>(n));
}

bool loop_residual_roundtrip_ok(cudaStream_t stream) {
    if (!loop_adapter().loaded()) { return true; }
    constexpr int kHd = 4 * 8;  // a small hd is the layout question; the width is not
    constexpr int kN  = 3;
    __nv_bfloat16* host = nullptr;
    if (cudaMallocHost(&host, sizeof(__nv_bfloat16) * kHd * kN) != cudaSuccess) { return false; }
    for (int i = 0; i < kHd * kN; ++i) {
        host[i] = __float2bfloat16(static_cast<float>(i) * 0.25f - 3.0f);
    }
    void* dev_bf16 = nullptr;
    float* dev_f32 = nullptr;
    void* dev_back = nullptr;
    int* dev_bad = nullptr;
    bool ok = cudaMalloc(&dev_bf16, sizeof(__nv_bfloat16) * kHd * kN) == cudaSuccess &&
              cudaMalloc(&dev_f32, sizeof(float) * kHd * kN) == cudaSuccess &&
              cudaMalloc(&dev_back, sizeof(__nv_bfloat16) * kHd * kN) == cudaSuccess &&
              cudaMalloc(&dev_bad, sizeof(int)) == cudaSuccess;
    if (ok) {
        ok = cudaMemcpyAsync(dev_bf16, host, sizeof(__nv_bfloat16) * kHd * kN,
                             cudaMemcpyHostToDevice, stream) == cudaSuccess;
    }
    if (ok) {
        loop_residual_to_f32(dev_bf16, dev_f32, kHd, kN, stream);
        loop_residual_from_f32(dev_f32, dev_back, kHd, kN, stream);
        ok = cudaMemsetAsync(dev_bad, 0, sizeof(int), stream) == cudaSuccess;
        if (ok) {
            const long long total = static_cast<long long>(kHd) * kN;
            k_residual_roundtrip_check<<<1, 256, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(dev_back), dev_f32, dev_bad, kHd, kN);
            (void)total;
            int bad = -1;
            ok = cudaMemcpyAsync(&bad, dev_bad, sizeof(int), cudaMemcpyDeviceToHost, stream) ==
                     cudaSuccess &&
                 cudaStreamSynchronize(stream) == cudaSuccess && bad == 0;
        }
    }
    if (dev_bf16 != nullptr) { (void)cudaFree(dev_bf16); }
    if (dev_f32 != nullptr) { (void)cudaFree(dev_f32); }
    if (dev_back != nullptr) { (void)cudaFree(dev_back); }
    if (dev_bad != nullptr) { (void)cudaFree(dev_bad); }
    (void)cudaFreeHost(host);
    return ok;
}
}  // namespace ninfer::loop

namespace ninfer::loop {

// ------------------------------------------------------------------------------------------------
// bf16 activation I/O for the LoRA hooks. This port's layer tensors are bf16; the loop kernels are
// fp32. The delta itself is computed in fp32 (same kernels, same order as the f32 path), so the only
// difference is the conversion of the incoming activation and the rounding of the added result.
// ------------------------------------------------------------------------------------------------
namespace {

__global__ void k_bf16_to_f32_strided(const __nv_bfloat16* src, int src_ld, float* dst, int rows,
                                      int cols) {
    const long long total = static_cast<long long>(rows) * cols;
    const long long idx   = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) { return; }
    const int r = static_cast<int>(idx / cols);
    const int c = static_cast<int>(idx % cols);
    dst[idx]    = __bfloat162float(src[static_cast<long long>(r) * src_ld + c]);
}

__global__ void k_add_f32_to_bf16_strided(const float* src, __nv_bfloat16* dst, int dst_ld,
                                          int rows, int cols) {
    const long long total = static_cast<long long>(rows) * cols;
    const long long idx   = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) { return; }
    const int r = static_cast<int>(idx / cols);
    const int c = static_cast<int>(idx % cols);
    __nv_bfloat16& at = dst[static_cast<long long>(r) * dst_ld + c];
    at = __float2bfloat16(__bfloat162float(at) + src[idx]);
}

__global__ void k_add_f32_range_to_bf16_strided(const float* src, int src_ld, __nv_bfloat16* dst,
                                                int dst_ld, int row_begin, int dst_row_begin,
                                                int rows_out, int n_tok) {
    const long long total = static_cast<long long>(rows_out) * n_tok;
    const long long idx   = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) { return; }
    const int r = static_cast<int>(idx / n_tok);
    const int t = static_cast<int>(idx % n_tok);
    // row_begin selects the source rows of the [out_dim, rank] B matrix (the query half is rows
    // [0,QW), the gate half rows [QW,2QW)); the destination is the half's own [rows_out, T] buffer.
    __nv_bfloat16& at = dst[static_cast<long long>(t) * dst_ld + dst_row_begin + r];
    at = __float2bfloat16(__bfloat162float(at) +
                          src[static_cast<long long>(t) * src_ld + row_begin + r]);
}

// Scratch for the conversion: one f32 activation buffer and one f32 delta buffer, grown on demand.
struct Bf16Scratch {
    float* x  = nullptr;
    float* dy = nullptr;
    long long x_cap = 0, dy_cap = 0;
    // Previous blocks, kept alive: a CUDA graph family captures every batch size, and growing the
    // scratch for batch N must not cudaFree pointers a batch<N graph already recorded (that is what
    // made the T=2 multi-batch capture fail at cudaGraphInstantiate / replay stale memory).
    std::vector<float*> retired;
};
Bf16Scratch& bf16_scratch() {
    static Bf16Scratch scratch;
    return scratch;
}

bool ensure_float(float** ptr, long long* cap, long long want) {
    if (*cap >= want) { return true; }
    float* fresh = nullptr;
    if (cudaMalloc(reinterpret_cast<void**>(&fresh),
                   static_cast<std::size_t>(want) * sizeof(float)) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    if (*ptr != nullptr) { bf16_scratch().retired.push_back(*ptr); }
    *ptr = fresh;
    *cap = want;
    return true;
}

bool lora_bf16_pair(const char* tag, int pass, int64_t layer, LoopTarget target,
                    const LoopLoraPair*& pair_out) {
    (void)tag;
    pair_out = loop_adapter().lora(pass, static_cast<int>(layer), target);
    return pair_out != nullptr && pair_out->valid();
}

// diagnostic: NINFER_LOOP_TRACE counts hook invocations per target (first N lines; default 64)
void loop_trace_hook(int pass, int64_t layer, LoopTarget target, const LoopLoraPair* pair,
                     int n_tok) {
    static int traced = 0;
    static const int trace_limit = [] {
        const char* v = std::getenv("NINFER_LOOP_TRACE");
        const int n = (v != nullptr && *v != '\0') ? std::atoi(v) : 64;
        return n > 0 ? n : 64;
    }();
    if (std::getenv("NINFER_LOOP_TRACE") != nullptr && traced < trace_limit) {
        ++traced;
        std::fprintf(stderr, "[loop-lora] pass=%d layer=%lld target=%d rank=%d in=%d out=%d n=%d\n",
                     pass, static_cast<long long>(layer), static_cast<int>(target), pair->rank,
                     pair->in_dim, pair->out_dim, n_tok);
        std::fflush(stderr);
    }
}

}  // namespace

bool prepare_lora_scratch(int n_tok) {
    const LoopAdapter& adapter = loop_adapter();
    if (!adapter.loaded() || n_tok <= 0) { return true; }
    long long need_x  = 0;
    long long need_dy = 0;
    const auto include = [&](const LoopLoraPair* pair) {
        if (pair == nullptr || !pair->valid()) { return; }
        need_x  = std::max(need_x, static_cast<long long>(n_tok) * pair->in_dim);
        need_dy = std::max(need_dy, static_cast<long long>(n_tok) * pair->out_dim);
    };
    const int passes = std::max(1, adapter.active_passes);
    for (int pass = 1; pass < passes; ++pass) {
        for (int64_t layer = adapter.core_start; layer < adapter.core_end; ++layer) {
            for (int target = 0; target < static_cast<int>(LoopTarget::kCount); ++target) {
                include(adapter.lora(pass, layer, static_cast<LoopTarget>(target)));
            }
        }
    }
    for (int64_t layer = adapter.core_end; layer < adapter.core_end + adapter.coda_lora_layers;
         ++layer) {
        for (int target = 0; target < static_cast<int>(LoopTarget::kCount); ++target) {
            include(adapter.lora(0, layer, static_cast<LoopTarget>(target)));
        }
    }
    auto& scratch = bf16_scratch();
    return ensure_float(&scratch.x, &scratch.x_cap, need_x) &&
           ensure_float(&scratch.dy, &scratch.dy_cap, need_dy);
}

void loop_lora_add_bf16(const void* x_bf16, int x_ld, void* y_bf16, int y_ld, int pass,
                        int64_t layer, LoopTarget target, int n_tok, void* stream) {
    const LoopLoraPair* pair = nullptr;
    if (!lora_bf16_pair("", pass, layer, target, pair) || x_bf16 == nullptr || y_bf16 == nullptr ||
        n_tok <= 0) {
        return;
    }
    loop_trace_hook(pass, layer, target, pair, n_tok);
    auto* cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    auto& scratch     = bf16_scratch();
    if (!ensure_float(&scratch.x, &scratch.x_cap,
                      static_cast<long long>(n_tok) * pair->in_dim) ||
        !ensure_float(&scratch.dy, &scratch.dy_cap,
                      static_cast<long long>(n_tok) * pair->out_dim)) {
        return;
    }
    const int threads = 256;
    const long long in_total  = static_cast<long long>(n_tok) * pair->in_dim;
    const long long out_total = static_cast<long long>(n_tok) * pair->out_dim;
    k_bf16_to_f32_strided<<<static_cast<int>((in_total + threads - 1) / threads), threads, 0,
                            cuda_stream>>>(
        static_cast<const __nv_bfloat16*>(x_bf16), x_ld, scratch.x, n_tok, pair->in_dim);
    (void)cudaMemsetAsync(scratch.dy, 0, static_cast<std::size_t>(out_total) * sizeof(float),
                          cuda_stream);
    loop_lora_add(scratch.x, pair->in_dim, scratch.dy, pair->out_dim, pass, layer, target, n_tok,
                  stream);
    k_add_f32_to_bf16_strided<<<static_cast<int>((out_total + threads - 1) / threads), threads, 0,
                                cuda_stream>>>(scratch.dy, static_cast<__nv_bfloat16*>(y_bf16), y_ld,
                                               n_tok, pair->out_dim);
}

void loop_lora_add_bf16_rows(const void* x_bf16, int x_ld, void* y_bf16, int y_ld, int pass,
                             int64_t layer, LoopTarget target, int n_tok, int row_begin, int rows,
                             void* stream) {
    loop_lora_add_bf16_rows_into(x_bf16, x_ld, y_bf16, y_ld, pass, layer, target, n_tok,
                                 row_begin, 0, rows, stream);
}

void loop_lora_add_bf16_rows_into(const void* x_bf16, int x_ld, void* y_bf16, int y_ld, int pass,
                                  int64_t layer, LoopTarget target, int n_tok, int src_row_begin,
                                  int dst_row_begin, int rows, void* stream) {
    const LoopLoraPair* pair = nullptr;
    if (!lora_bf16_pair("", pass, layer, target, pair) || x_bf16 == nullptr || y_bf16 == nullptr ||
        n_tok <= 0 || rows <= 0 || src_row_begin < 0 || src_row_begin + rows > pair->out_dim ||
        dst_row_begin < 0 || dst_row_begin + rows > y_ld) {
        return;
    }
    loop_trace_hook(pass, layer, target, pair, n_tok);
    auto* cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    auto& scratch     = bf16_scratch();
    if (!ensure_float(&scratch.x, &scratch.x_cap,
                      static_cast<long long>(n_tok) * pair->in_dim) ||
        !ensure_float(&scratch.dy, &scratch.dy_cap,
                      static_cast<long long>(n_tok) * pair->out_dim)) {
        return;
    }
    const int threads = 256;
    const long long in_total  = static_cast<long long>(n_tok) * pair->in_dim;
    const long long out_total = static_cast<long long>(n_tok) * pair->out_dim;
    k_bf16_to_f32_strided<<<static_cast<int>((in_total + threads - 1) / threads), threads, 0,
                            cuda_stream>>>(
        static_cast<const __nv_bfloat16*>(x_bf16), x_ld, scratch.x, n_tok, pair->in_dim);
    (void)cudaMemsetAsync(scratch.dy, 0, static_cast<std::size_t>(out_total) * sizeof(float),
                          cuda_stream);
    loop_lora_add(scratch.x, pair->in_dim, scratch.dy, pair->out_dim, pass, layer, target, n_tok,
                  stream);
    const long long range_total = static_cast<long long>(rows) * n_tok;
    k_add_f32_range_to_bf16_strided<<<static_cast<int>((range_total + threads - 1) / threads),
                                     threads, 0, cuda_stream>>>(
        scratch.dy, pair->out_dim, static_cast<__nv_bfloat16*>(y_bf16), y_ld, src_row_begin,
        dst_row_begin, rows, n_tok);
}

void loop_lora_add_bf16_f32(const void* x_bf16, int x_ld, float* y, int y_ld, int pass,
                            int64_t layer, LoopTarget target, int n_tok, void* stream) {
    const LoopLoraPair* pair = nullptr;
    if (!lora_bf16_pair("", pass, layer, target, pair) || x_bf16 == nullptr || y == nullptr ||
        n_tok <= 0) {
        return;
    }
    loop_trace_hook(pass, layer, target, pair, n_tok);
    auto* cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    auto& scratch     = bf16_scratch();
    if (!ensure_float(&scratch.x, &scratch.x_cap,
                      static_cast<long long>(n_tok) * pair->in_dim)) {
        return;
    }
    const int threads = 256;
    const long long in_total = static_cast<long long>(n_tok) * pair->in_dim;
    k_bf16_to_f32_strided<<<static_cast<int>((in_total + threads - 1) / threads), threads, 0,
                            cuda_stream>>>(
        static_cast<const __nv_bfloat16*>(x_bf16), x_ld, scratch.x, n_tok, pair->in_dim);
    loop_lora_add(scratch.x, pair->in_dim, y, y_ld, pass, layer, target, n_tok, stream);
}

// Gated-workspace kGdnA/kGdnB: the control projection ran in raw mode (g/beta hold the raw
// pre-activation accumulators), the LoRA deltas were added to them, and this restores the exact
// control epilogue of ops::gdn_control on the result (in place).
__global__ void k_gdn_control_epilogue(float* alpha, float* beta, const float* a_log,
                                       const float* dt_bias, int hv) {
    const int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int h = i % hv;
    const float v = alpha[i] + dt_bias[h];
    const float sp = (v > 20.0f) ? v : log1pf(expf(v));
    alpha[i] = -expf(a_log[h]) * sp;
    beta[i] = 1.0f / (1.0f + expf(-beta[i]));
}

void loop_gdn_control_epilogue(float* alpha_raw, float* beta_raw, const float* a_log,
                               const float* dt_bias, int hv, int n_tok, void* stream) {
    if (alpha_raw == nullptr || beta_raw == nullptr || hv <= 0 || n_tok <= 0) return;
    const int n = n_tok * hv;
    k_gdn_control_epilogue<<<(n + 127) / 128, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        alpha_raw, beta_raw, a_log, dt_bias, hv);
}

// The bf16 twin of loop_lora_add_gated: the same conversion path as loop_lora_add_bf16, with the coda
// layers scaling their delta rows by cd_omega for the tokens whose flag entry is > 0.5. A non-coda
// layer, a null flag, or an adapter whose coda gate is the identity falls back to the plain add.
void loop_lora_add_gated_bf16(const void* x_bf16, int x_ld, void* y_bf16, int y_ld, int pass,
                              int64_t layer, LoopTarget target, int n_tok, void* stream,
                              const float* flag) {
    const LoopLoraPair* pair = nullptr;
    if (!lora_bf16_pair("", pass, layer, target, pair) || x_bf16 == nullptr || y_bf16 == nullptr ||
        n_tok <= 0) {
        return;
    }
    const bool coda = layer >= g_pub.core_end;
    if (!coda || flag == nullptr || !loop_coda_gating_active() ||
        (size_t) (layer - g_pub.core_end) >= g_pub.coda_cd.size()) {
        loop_lora_add_bf16(x_bf16, x_ld, y_bf16, y_ld, pass, layer, target, n_tok, stream);
        return;
    }
    auto* cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    auto& scratch     = bf16_scratch();
    if (!ensure_float(&scratch.x, &scratch.x_cap,
                      static_cast<long long>(n_tok) * pair->in_dim) ||
        !ensure_float(&scratch.dy, &scratch.dy_cap,
                      static_cast<long long>(n_tok) * pair->out_dim)) {
        return;
    }
    const int threads = 256;
    const long long in_total  = static_cast<long long>(n_tok) * pair->in_dim;
    const long long out_total = static_cast<long long>(n_tok) * pair->out_dim;
    k_bf16_to_f32_strided<<<static_cast<int>((in_total + threads - 1) / threads), threads, 0,
                            cuda_stream>>>(
        static_cast<const __nv_bfloat16*>(x_bf16), x_ld, scratch.x, n_tok, pair->in_dim);
    (void)cudaMemsetAsync(scratch.dy, 0, static_cast<std::size_t>(out_total) * sizeof(float),
                          cuda_stream);
    loop_lora_add_gated(scratch.x, pair->in_dim, scratch.dy, pair->out_dim, pass, layer, target, n_tok,
                        stream, flag);
    k_add_f32_to_bf16_strided<<<static_cast<int>((out_total + threads - 1) / threads), threads, 0,
                                cuda_stream>>>(scratch.dy, static_cast<__nv_bfloat16*>(y_bf16), y_ld,
                                               n_tok, pair->out_dim);
}

bool loop_coda_gating_active() {
    for (float v : g_pub.coda_cd) {
        if (v != 1.0f) { return true; }
    }
    return false;
}

}  // namespace ninfer::loop
