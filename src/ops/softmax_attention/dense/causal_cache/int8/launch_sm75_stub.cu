// sm_75 (Turing) stub for the int8 / rank-compressed KV attention launchers.
//
// The real int8/launch.cu drives the int8 tensor-core mma (m16n8k32.s8), which requires sm_80
// or higher. Turing (sm_75, the rtx2080ti target) has no INT8 tensor core, so that kernel
// cannot be compiled or run there. These stubs keep the library linkable and fail loudly when
// a model actually asks for a quantised-KV attention layout on sm_75, instead of silently
// returning zeros from the stubbed mma_s8.

#include "ops/softmax_attention/dense/causal_cache/int8/launch.h"

#include <stdexcept>

namespace ninfer::ops::detail {

namespace {
[[noreturn]] void unavailable(const char* name) {
    throw std::runtime_error(std::string(name) +
                             ": quantised-KV (int8 / rank-compressed) attention needs sm_80 or "
                             "higher and is unavailable on sm_75");
}
}  // namespace

void int8_kv_append_attention(const Tensor&, const Tensor&, const Tensor&, const Tensor&,
                              const Tensor&, const Tensor&, float, PagedKVBatchLayerView,
                              CausalAttentionExecutionEnvelope, WorkspaceArena&, Tensor&,
                              DeviceExecutionView, Tensor*) {
    unavailable("int8_kv_append_attention");
}

void int8_kv_cached_attention(const Tensor&, const Tensor&, float, const PagedKVLayerView&,
                              CausalAttentionExecutionEnvelope, WorkspaceArena&, Tensor&,
                              DeviceExecutionView, Tensor*) {
    unavailable("int8_kv_cached_attention");
}

void rk4v4_kv_append_attention(const Tensor&, const Tensor&, const Tensor&, const Tensor&,
                               const Tensor&, const Tensor&, float, PagedKVBatchLayerView,
                               CausalAttentionExecutionEnvelope, WorkspaceArena&, Tensor&,
                               DeviceExecutionView, Tensor*) {
    unavailable("rk4v4_kv_append_attention");
}

void rk4v4_kv_cached_attention(const Tensor&, const Tensor&, float, const PagedKVLayerView&,
                               CausalAttentionExecutionEnvelope, WorkspaceArena&, Tensor&,
                               DeviceExecutionView, Tensor*) {
    unavailable("rk4v4_kv_cached_attention");
}

void rk8v4_kv_append_attention(const Tensor&, const Tensor&, const Tensor&, const Tensor&,
                               const Tensor&, const Tensor&, float, PagedKVBatchLayerView,
                               CausalAttentionExecutionEnvelope, WorkspaceArena&, Tensor&,
                               DeviceExecutionView, Tensor*) {
    unavailable("rk8v4_kv_append_attention");
}

void rk8v4_kv_cached_attention(const Tensor&, const Tensor&, float, const PagedKVLayerView&,
                               CausalAttentionExecutionEnvelope, WorkspaceArena&, Tensor&,
                               DeviceExecutionView, Tensor*) {
    unavailable("rk8v4_kv_cached_attention");
}

void rk4v4e8_kv_append_attention(const Tensor&, const Tensor&, const Tensor&, const Tensor&,
                                 const Tensor&, const Tensor&, float, PagedKVBatchLayerView,
                                 CausalAttentionExecutionEnvelope, WorkspaceArena&, Tensor&,
                                 DeviceExecutionView, Tensor*) {
    unavailable("rk4v4e8_kv_append_attention");
}

void rk4v4e8_kv_cached_attention(const Tensor&, const Tensor&, float, const PagedKVLayerView&,
                                 CausalAttentionExecutionEnvelope, WorkspaceArena&, Tensor&,
                                 DeviceExecutionView, Tensor*) {
    unavailable("rk4v4e8_kv_cached_attention");
}

void rk2v4e8_kv_append_attention(const Tensor&, const Tensor&, const Tensor&, const Tensor&,
                                 const Tensor&, const Tensor&, float, PagedKVBatchLayerView,
                                 CausalAttentionExecutionEnvelope, WorkspaceArena&, Tensor&,
                                 DeviceExecutionView, Tensor*) {
    unavailable("rk2v4e8_kv_append_attention");
}

void rk2v4e8_kv_cached_attention(const Tensor&, const Tensor&, float, const PagedKVLayerView&,
                                 CausalAttentionExecutionEnvelope, WorkspaceArena&, Tensor&,
                                 DeviceExecutionView, Tensor*) {
    unavailable("rk2v4e8_kv_cached_attention");
}

void rk4v2e8_kv_append_attention(const Tensor&, const Tensor&, const Tensor&, const Tensor&,
                                 const Tensor&, const Tensor&, float, PagedKVBatchLayerView,
                                 CausalAttentionExecutionEnvelope, WorkspaceArena&, Tensor&,
                                 DeviceExecutionView, Tensor*) {
    unavailable("rk4v2e8_kv_append_attention");
}

void rk4v2e8_kv_cached_attention(const Tensor&, const Tensor&, float, const PagedKVLayerView&,
                                 CausalAttentionExecutionEnvelope, WorkspaceArena&, Tensor&,
                                 DeviceExecutionView, Tensor*) {
    unavailable("rk4v2e8_kv_cached_attention");
}

}  // namespace ninfer::ops::detail
