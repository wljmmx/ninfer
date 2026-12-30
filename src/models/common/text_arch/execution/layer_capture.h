#pragma once

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>

// Engine/controller-owned graph capabilities are the default for every model that supports the
// backend. Environment variables that used to opt in are now only explicit experiment opt-outs:
// exactly "0" turns one off; absence (or any other value) reads as enabled. Callers still decide
// capability from the backend, graph availability and batch/shape; this helper is not an
// architecture or backend gate by itself.
inline bool graph_feature_enabled(const char* name) noexcept {
    const char* const value = std::getenv(name);
    return value == nullptr || std::strcmp(value, "0") != 0;
}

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

// P1 two-tier MTP proposal vocabulary. The opt-in caches a prefix of the draft/proposal head and
// uses it while the accepted tokens stay inside tier 0, promoting back to the full head for a hold
// window when an accepted token falls outside the tier. The head is switched at run time, so the
// merged MTP Round graph (which bakes the proposal weights) cannot be used with this mode; the
// VerifyAccept capture plus eager Draft split stays available.
inline bool mtp_tier0_vocab_enabled() noexcept {
    static const bool enabled = [] {
        const char* const value = std::getenv("NINFER_MTP_TIER0_VOCAB");
        return value != nullptr && value[0] != '\0' && std::strcmp(value, "0") != 0;
    }();
    return enabled;
}

inline std::uint32_t mtp_tier0_vocab_rows() noexcept {
    static const std::uint32_t rows = [] {
        const char* const value = std::getenv("NINFER_MTP_TIER0_ROWS");
        // Qwen4Exp's Q5 proposal head [248320, 2560] now routes any whole 64-row prefix through the
        // shape-generic tiles. The default 12800 keeps the cache small; larger values trade memory
        // for fewer full-head holds (for example 65536 covers more of the vocabulary).
        if (value == nullptr || value[0] == '\0') { return std::uint32_t{12800}; }
        char* end = nullptr;
        const unsigned long parsed = std::strtoul(value, &end, 10);
        if (end == value || *end != '\0' || parsed == 0 || parsed > 1000000UL) {
            return std::uint32_t{12800};
        }
        return static_cast<std::uint32_t>(parsed);
    }();
    return rows;
}

inline std::uint32_t mtp_tier0_hold_rounds() noexcept {
    static const std::uint32_t rounds = [] {
        const char* const value = std::getenv("NINFER_MTP_TIER0_HOLD");
        if (value == nullptr || value[0] == '\0') { return std::uint32_t{32}; }
        char* end = nullptr;
        const unsigned long parsed = std::strtoul(value, &end, 10);
        if (end == value || *end != '\0' || parsed > 100000UL) { return std::uint32_t{32}; }
        return static_cast<std::uint32_t>(parsed);
    }();
    return rounds;
}

// task131/task30: merged MTP Round graph (verify + accept + alignment/AR draft) is the default
// capability for every MTP backend. NINFER_MTP_GRAPH_ROUND=0 is only the explicit experiment
// fallback to the VerifyAccept capture + eager Draft split. graphs.cpp captures
// SpeculativePhase::Round and decode.cpp launches it once, so the mid-round device synchronize
// and the second eager body disappear.
//
// The captured Draft body must not contain a host synchronize or a host allocation. The
// experimental MTP own-QSA tail snapshot (a D2H copy followed by cudaStreamSynchronize) and the
// draft probes (cudaMalloc/cudaStreamSynchronize) still do; refuse those combinations here. Both
// graphs.cpp and decode.cpp call this one function, so a refused switch falls back to the split
// capture AND the split launch, never to a mismatched pair.
inline bool mtp_round_graph_enabled() noexcept {
    static const bool enabled = [] {
        if (!graph_feature_enabled("NINFER_MTP_GRAPH_ROUND")) { return false; }
        // Tier-0 draft-vocabulary switching replaces the proposal head between rounds. A captured
        // Round graph bakes one head pointer and runs the proposal inside the graph, so the
        // switch requires the split VerifyAccept capture + eager Draft body in BOTH graphs.cpp
        // and decode.cpp. This shared predicate keeps capture and launch paired.
        if (mtp_tier0_vocab_enabled()) {
            std::fprintf(stderr,
                         "[spec-graph] NINFER_MTP_TIER0_VOCAB is set; keeping the VerifyAccept "
                         "capture + eager Draft path\n");
            std::fflush(stderr);
            return false;
        }
        // The MTP own-QSA switch is numeric; its tail snapshot is the host synchronize Round skips.
        const char* const qsa = std::getenv("NINFER_MTP_QSA");
        const char* blocked = (qsa != nullptr && qsa[0] != '\0' && qsa[0] != '0')
                                  ? "NINFER_MTP_QSA"
                                  : nullptr;
        // The probes and NINFER_MTP_SKIP_DRAFT test presence, so any value (even "0") takes the
        // host-synchronizing / skipping branch; refuse the switch for all of them.
        if (blocked == nullptr) {
            const char* const presence_blocked[] = {"NINFER_MTP_ALIGN_PROBE",
                                                    "NINFER_MTP_COLUMN_PROBE",
                                                    "NINFER_MTP_DRAFT_PROBE",
                                                    "NINFER_MTP_SKIP_DRAFT"};
            for (const char* const name : presence_blocked) {
                if (std::getenv(name) != nullptr) { blocked = name; break; }
            }
        }
        if (blocked == nullptr) { return true; }
        std::fprintf(stderr,
                     "[spec-graph] NINFER_MTP_GRAPH_ROUND refused: %s is set (the MTP QSA tail "
                     "snapshot / draft probes take a host synchronize or allocation that capture "
                     "forbids); keeping the VerifyAccept + Draft path\n",
                     blocked);
        std::fflush(stderr);
        return false;
    }();
    return enabled;
}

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

// task-57 P2: true while a captured speculative verify body (DFlash2 Finish / MTP Round) is being
// recorded or replayed. split_moe_ffn then places the wide verify routes through the device-only
// admission/seat/upload kernels (CpuDoorbellRuntime) instead of the host read-back ensure(), which
// is illegal inside a capture and, for the wide verify rectangle, is the slow path.
inline std::atomic<bool>& spec_verify_graph_flag() noexcept {
    static std::atomic<bool> flag{false};
    return flag;
}
inline bool spec_verify_graph() noexcept { return spec_verify_graph_flag().load(); }
struct SpecVerifyGraphScope {
    bool previous;
    explicit SpecVerifyGraphScope(bool on = true) noexcept
        : previous(spec_verify_graph_flag().load()) {
        spec_verify_graph_flag().store(on);
    }
    ~SpecVerifyGraphScope() { spec_verify_graph_flag().store(previous); }
    SpecVerifyGraphScope(const SpecVerifyGraphScope&) = delete;
    SpecVerifyGraphScope& operator=(const SpecVerifyGraphScope&) = delete;
};

// The device-only verify placement needs the whole service set: the captured doorbell handshake
// (CPU doorbell + captured doorbell) and the three pool kernels (admit/seat/upload). All are
// engine defaults now for every speculative backend; explicit "0" on any of the six is an
// experiment opt-out that keeps the eager path (nothing is captured).
inline bool spec_verify_device_env_ready() noexcept {
    static const bool ready = [] {
        const char* const names[] = {"NINFER_SPEC_GRAPH", "NINFER_CPU_DOORBELL",
                                     "NINFER_CPU_DOORBELL_GRAPH", "NINFER_POOL_ADMIT",
                                     "NINFER_POOL_SEAT", "NINFER_POOL_UPLOAD"};
        for (const char* name : names) {
            if (!graph_feature_enabled(name)) { return false; }
        }
        return true;
    }();
    return ready;
}
