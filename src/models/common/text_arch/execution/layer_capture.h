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

// The verification rectangle (target verify, and the MTP draft block that consumes its
// alignment columns) is a wide multi-column form. The permanent host-leg partition is only a
// fast fixed-address path for the one-token decode step: for a wide verify its sparse routes
// fall through to the PCIe host alias per expert, and skipping ensure() also leaves the
// dynamic seat window unmanaged (measured ~3x slower on near tier). Mark the phase so
// host_leg_decode() refuses it and verify stays on the split path until the device-only
// placement path exists. Scoped so ordinary C=4 decode (same column count as a k=3 verify)
// keeps its host-leg fast path.
inline std::atomic<bool>& verification_pass_flag() noexcept {
    static std::atomic<bool> flag{false};
    return flag;
}
inline bool verification_pass() noexcept { return verification_pass_flag().load(); }
inline void set_verification_pass(bool on) noexcept { verification_pass_flag().store(on); }

struct VerificationPassScope {
    bool previous;
    explicit VerificationPassScope(bool on = true) noexcept
        : previous(verification_pass_flag().load()) {
        verification_pass_flag().store(on);
    }
    ~VerificationPassScope() { verification_pass_flag().store(previous); }
    VerificationPassScope(const VerificationPassScope&) = delete;
    VerificationPassScope& operator=(const VerificationPassScope&) = delete;
};

// The MTP draft block is the extra layer fused into the artifact (q4native: banks 120-122 after
// the 40 text layers). Its routed FFN does not belong to the permanent host-leg partition: with
// the 123-bank seat plan installed, taking the one-token host-leg branch there fails at the first
// MTP decode round (cudaErrorLaunchFailure). Keep that block on the split path inside ffn() while
// its layer index / bank mapping is not yet part of the device-placement design (task-57 P2).
inline std::atomic<bool>& mtp_draft_block_flag() noexcept {
    static std::atomic<bool> flag{false};
    return flag;
}
inline bool mtp_draft_block() noexcept { return mtp_draft_block_flag().load(); }
inline void set_mtp_draft_block(bool on) noexcept { mtp_draft_block_flag().store(on); }

struct MtpDraftBlockScope {
    bool previous;
    explicit MtpDraftBlockScope(bool on = true) noexcept
        : previous(mtp_draft_block_flag().load()) {
        mtp_draft_block_flag().store(on);
    }
    ~MtpDraftBlockScope() { mtp_draft_block_flag().store(previous); }
    MtpDraftBlockScope(const MtpDraftBlockScope&) = delete;
    MtpDraftBlockScope& operator=(const MtpDraftBlockScope&) = delete;
};
