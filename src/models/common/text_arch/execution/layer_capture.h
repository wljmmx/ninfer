#pragma once

#include <atomic>

namespace ninfer::models::text_arch::execution {

// Whether the layer stack may be recorded into a CUDA graph.
//
// A capture records the work; it cannot execute a host fetch, and the expert split path's fetch
// waits on cudaStreamSynchronize (ffn.cpp), which a capture forbids. So the stack is capturable
// only when every expert of every bank is resident: then no layer can take the split path.
//
// The owner of this fact is the engine, which knows the pool (ExpertCache::all_experts_resident());
// the reader is text.cpp, which has no handle on the pool. Same shape as the policy controller:
// one process-wide answer, set once after the pool exists, read on the prefill path.
inline std::atomic<bool>& layer_stack_capturable_flag() noexcept {
    static std::atomic<bool> flag{false};
    return flag;
}

inline void set_layer_stack_capturable(bool on) noexcept { layer_stack_capturable_flag().store(on); }
inline bool layer_stack_capturable() noexcept { return layer_stack_capturable_flag().load(); }

} // namespace ninfer::models::text_arch::execution
// P4.3'': PLE staging for a captured token body (the boundary Strata's `ple_stage_token` owns).
// The engine stages the window (begin + await_ready) before it captures or launches a body and
// releases it after; the body then records/reads the window instead of running the Host
// preparation. `window_capture` marks a capture of the whole token body, during which the
// per-bank layer graphs must not start a nested capture (CUDA refuses stream capture there).
inline std::atomic<bool>& ple_window_preset_flag() noexcept {
    static std::atomic<bool> flag{false};
    return flag;
}
inline bool ple_window_preset() noexcept { return ple_window_preset_flag().load(); }
inline void set_ple_window_preset(bool on) noexcept { ple_window_preset_flag().store(on); }

inline std::atomic<bool>& window_capture_flag() noexcept {
    static std::atomic<bool> flag{false};
    return flag;
}
inline bool window_capture() noexcept { return window_capture_flag().load(); }
inline void set_window_capture(bool on) noexcept { window_capture_flag().store(on); }

// P4.2d: true while a speculative verify rectangle runs. A verify rectangle is wider than one
// column (draft_window + 1), so host_leg_decode() would normally keep it on the streaming split
// path; inside a captured verify (or its eager fallback) the permanent host-leg partition is the
// only fixed-address form, so the flag lets the decoder admit that width when a seat partition and
// the mapped host alias are installed. Scoped to the verify pass (target_verify_batch_impl).
inline std::atomic<bool>& verification_pass_flag() noexcept {
    static std::atomic<bool> flag{false};
    return flag;
}
inline bool verification_pass() noexcept { return verification_pass_flag().load(); }
inline void set_verification_pass(bool on) noexcept { verification_pass_flag().store(on); }
