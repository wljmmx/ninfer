#include "models/common/text_arch/program/program_impl.h"
#include "models/common/text_arch/program/storage/checkpoint_tier_adapter.h"
#include "models/common/text_arch/state/qsa_stream_runtime.h"
#include "runtime/engine/ssd_tier_runtime.h"
#include "models/common/text_arch/program/context_work.h"
#include "models/common/text_arch/program/storage/ple_state.h"
#include "ops/loop/loop_adapter.hpp"
// The factory hands back an owning stage, so this translation unit has to see the complete type to
// destroy the argument the move leaves behind.
#include "models/common/ple.h"
#include "models/common/text_arch/program/kv_tier_stats.h"
#include "models/common/text_arch/program/execution_context.h"
#include "models/common/text_arch/execution/expert_stream.h"
#include "models/common/text_arch/execution/expert_path_control.h"
#include "models/common/text_arch/execution/linear.h"
#include "core/startup.h"
#include "core/device.h"
#include "core/dynamic_state_lanes.h"
#include "core/transfer.h"
#include "ninfer/ops/target_logprobs.h"
#include "ninfer/ops/logits_topk.h"
#include <cuda_runtime_api.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <system_error>
#include <type_traits>
#include <utility>
#include <vector>

namespace ninfer::models::text_arch::detail {

static_assert(std::is_nothrow_move_assignable_v<SpeculativeStats>);

namespace {

bool host_leg_graph_env_enabled() noexcept {
    for (const char* const name : {"NINFER_HOST_LEG_GRAPH", "NINFER_STATIC_PLACEMENT",
                                   "NINFER_HOST_STATIC_SEATS", "NINFER_HOST_FULL_PIN"}) {
        const char* const value = std::getenv(name);
        if (value == nullptr || value[0] == '\0' || value[0] == '0') { return false; }
    }
    return true;
}

// Keep the KV-cache payload resident in L2 across prefill chunks and decode
// rounds. SM89 (RTX 4090, 72 MiB L2) supports per-stream access-policy
// windows: the KV pages are re-read by every subsequent chunk's attention
// while the 16 GiB weight stream would otherwise evict them between chunks.
// A partial hitRatio protects only a fraction of the window so the weight
// stream keeps the remainder of the L2 set-aside for normal traffic; the
// window is a performance hint, never a correctness dependency.
void configure_kv_l2_residency(DeviceContext& device, const DecoderState& decoder) {
    // Experimental L2-policy controls, default: historic behavior. The stock code sets aside
    // min(pool, max_persisting)=51.9 MiB of the 4090's 72 MiB L2 for the KV window; normal
    // (expert-weight) traffic can only use the remainder. All three knobs are read once.
    //   NINFER_KV_L2_POLICY_MODE=off  -> no access-policy window, persisting limit 0
    //   NINFER_L2_SET_ASIDE_MB=N      -> override cudaLimitPersistingL2CacheSize (0 allowed)
    //   NINFER_KV_L2_HIT_RATIO=x      -> override the window hitRatio (default 0.5)
    static const bool policy_off = [] {
        const char* mode = std::getenv("NINFER_KV_L2_POLICY_MODE");
        return mode != nullptr && std::strcmp(mode, "off") == 0;
    }();
    static const int set_aside_mb = [] {
        const char* text = std::getenv("NINFER_L2_SET_ASIDE_MB");
        return text != nullptr ? std::atoi(text) : -1;
    }();
    static const float hit_ratio = [] {
        const char* text = std::getenv("NINFER_KV_L2_HIT_RATIO");
        if (text == nullptr) { return 0.5f; }
        const float value = static_cast<float>(std::atof(text));
        return value < 0.0f ? 0.0f : (value > 1.0f ? 1.0f : value);
    }();
    if (policy_off) {
        (void)cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0);
        std::fprintf(stderr, "[kv-l2] policy=off (persisting limit 0, no access window)\n");
        std::fflush(stderr);
        return;
    }
    if (set_aside_mb >= 0 || std::getenv("NINFER_KV_L2_HIT_RATIO") != nullptr) {
        std::fprintf(stderr, "[kv-l2] set_aside_mb=%d hit_ratio=%.2f (env override)\n",
                     set_aside_mb, static_cast<double>(hit_ratio));
        std::fflush(stderr);
    }
    const auto apply_pool = [&](const PagedKVCache& cache) {
        const auto& pool = cache.page_pool();
        const std::size_t planes = pool.plane_count();
        if (planes == 0) { return; }
        const void* base = pool.plane(0).data;
        if (base == nullptr) { return; }
        // The page pool is one contiguous layout region; sum the plane spans
        // and stop early if any plane turns out non-contiguous.
        std::size_t bytes = 0;
        for (std::size_t i = 0; i < planes; ++i) {
            const Tensor& plane = pool.plane(i);
            if (plane.data == nullptr ||
                (i > 0 && static_cast<const std::byte*>(plane.data) !=
                              static_cast<const std::byte*>(pool.plane(i - 1).data) +
                                  pool.plane(i - 1).bytes())) {
                return;  // Unexpected layout; keep the default L2 policy.
            }
            bytes += plane.bytes();
        }
        if (bytes == 0) { return; }

        int max_window    = 0;
        int max_persisting = 0;
        if (cudaDeviceGetAttribute(&max_window, cudaDevAttrMaxAccessPolicyWindowSize,
                                  device.device) != cudaSuccess ||
            cudaDeviceGetAttribute(&max_persisting, cudaDevAttrMaxPersistingL2CacheSize,
                                  device.device) != cudaSuccess) {
            return;  // Access-policy windows unsupported; keep the default.
        }
        if (max_window <= 0) { return; }

        bytes = std::min(bytes, static_cast<std::size_t>(max_window));

        // Reserve an L2 set-aside sized to the window (bounded by the
        // device's persisting maximum) so the policy has space to hold.
        if (max_persisting > 0) {
            std::size_t set_aside =
                std::min(bytes, static_cast<std::size_t>(max_persisting));
            if (set_aside_mb >= 0) {
                set_aside = std::min<std::size_t>(
                    static_cast<std::size_t>(set_aside_mb) * 1024ULL * 1024ULL,
                    static_cast<std::size_t>(max_persisting));
            }
            (void)cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, set_aside);
        }

        // hitRatio 0.5: the KV pool is written and read in page order, so
        // protecting half of it statistically keeps the live pages hot
        // without thrashing the streaming weight traffic out of L2.
        cudaStreamAttrValue window{};
        window.accessPolicyWindow.base_ptr  = const_cast<void*>(base);
        window.accessPolicyWindow.num_bytes = bytes;
        window.accessPolicyWindow.hitRatio = hit_ratio;
        window.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
        window.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
        (void)cudaStreamSetAttribute(device.stream, cudaStreamAttributeAccessPolicyWindow,
                                    &window);
        if (device.transfer_stream != nullptr && device.transfer_stream != device.stream) {
            (void)cudaStreamSetAttribute(device.transfer_stream,
                                         cudaStreamAttributeAccessPolicyWindow, &window);
        }
    };
    apply_pool(decoder.text_kv);
    if (const auto* backend = decoder.mtp_cache()) { apply_pool(*backend); }
}

// task-35: observability for the StateImage replica lifecycle. Off by default (the existing
// cleanup lines already report their per-call drops; this probe adds the current replica counts
// and cumulative drop totals on the same worker-thread points). NINFER_STATE_REPLICA_PROBE=0
// disables; any other non-empty value enables.
bool state_replica_probe_enabled() noexcept {
    static const bool enabled = [] {
        const char* value = std::getenv("NINFER_STATE_REPLICA_PROBE");
        return value != nullptr && *value != '\0' && std::strcmp(value, "0") != 0;
    }();
    return enabled;
}

void log_state_replicas(const char* tag, std::uint32_t dropped,
                        const StateReplicaCounts& counts) noexcept {
    std::fprintf(stderr,
                 "[state-replica] %s dropped=%u device=%u/%u logical=%u active_device=%u "
                 "active_host=%u host_backed=%u droppable_host_backed=%u device_only=%u "
                 "unreferenced_device_only=%u host_only=%u other=%u | dropped_total "
                 "host_backed_device=%llu device_only_records=%llu\n",
                 tag, dropped, counts.device_occupied, counts.device_capacity,
                 counts.logical_capacity, counts.active_device_states,
                 counts.active_host_replicas, counts.host_backed_checkpoints,
                 counts.droppable_host_backed_checkpoints, counts.device_only_checkpoints,
                 counts.unreferenced_device_only_checkpoints, counts.host_only_checkpoints,
                 counts.reserved_or_other,
                 static_cast<unsigned long long>(counts.host_backed_device_replicas_dropped),
                 static_cast<unsigned long long>(counts.device_only_checkpoint_records_dropped));
    std::fflush(stderr);
}

} // namespace

ProgramImpl::ProgramImpl(const execution::Parameters& parameters_in, const SequencePlanImpl& plan,
                         DeviceContext& device_in, const StartupObserver& startup_observer)
    : parameters(parameters_in), device(device_in), capacity(plan.capacity),
      kv_capacity(plan.kv_capacity), max_concurrency(plan.max_concurrency),
      context_cache(plan.context_cache), prefill_chunk(plan.prefill_chunk),
      draft_window(plan.draft_window), adaptive_draft_window(plan.adaptive_draft_window),
      speculative_backend(plan.speculative_backend),
      kv_storage(plan.kv_storage), proposal_head(plan.proposal_head),
      draft_conf(plan.draft_conf),  // NINFER_DRAFT_CONF travels plan -> Program -> ExecutionCore
      vision_enabled(plan.features.vision),
      // Qwen4Exp's n-gram embedding is Host-driven: a window hashes on the Host, reads the table
      // from disk and uploads the result, so a captured graph would replay the first window's
      // embedding for every step. A model that declares PLE therefore runs eager, and says so once.
      // P4.3'': with NINFER_WINDOW_GRAPH the engine stages that window on the near side of the
      // graph (Strata `ple_stage_token`, a capture-stable `emb_dev`), which is what lets the
      // round's body be captured at all; the experiment opts in explicitly.
      // The warm/freeze resident-complement mode falls back to the dynamic split path when its
      // seat plan does not match the pool; a captured graph replays that path's first host-term
      // state, and the decode then degenerates to zero ids after a few tokens (round 13: ids match
      // bit for bit with --no-cuda-graph). Keep the graph off in that mode until capture of the
      // split form is fixed.
      use_cuda_graph(plan.use_cuda_graph &&
                     ((std::getenv("NINFER_O1_GRAPH") != nullptr &&
                       std::getenv("NINFER_O1_SKIP") != nullptr) ||
                      // P4.2c: the seat-preserve host-leg recipe. A permanent seat partition gives
                      // every expert a Device-known address (VRAM seat or mapped arena seat), so a
                      // captured decode needs no host fetch; the whole-step graph is still gated by
                      // the planner and by model_instance's structural allowance. Default off.
                      host_leg_graph_env_enabled() ||
                      ((std::getenv("NINFER_HOST_FREEZE") == nullptr ||
                        std::getenv("NINFER_FREEZE_GRAPH") != nullptr) &&
                       std::getenv("NINFER_HOST_STATIC_SEATS") == nullptr &&
                       (!parameters_in.model.config().text.ple ||
                        std::getenv("NINFER_WINDOW_GRAPH") != nullptr)))),
      causal_scoring(plan.causal_scoring), kv_payload_bytes(plan.persistent.kv_payload_bytes),
      kv_logical_page_groups(plan.logical_page_groups != 0 ? plan.logical_page_groups
                                                          : plan.main_page_groups),
      kv_resident_page_groups(plan.resident_page_groups != 0 ? plan.resident_page_groups
                                                            : plan.main_page_groups),
      host_kv_payload_bytes(plan.host_kv_payload_bytes),
      graph_allowance_bytes(plan.graph_allowance_bytes), workspace_plan(plan.workspace),
      persistent(plan.persistent.bytes), workspace_storage(plan.workspace.capacity),
      work(DeviceSpan{workspace_storage.base(), plan.workspace.general_capacity}),
      round_host(plan.causal_scoring
                     ? std::nullopt
                     : std::make_optional<PinnedHostBuffer>(sizeof(text_arch::PrefillRoundHost))),
      score_logprobs_host(plan.causal_scoring ? std::make_optional<PinnedHostBuffer>(
                                                    kCausalScoreTile * sizeof(float))
                                              : std::nullopt),
      score_topk_ids_host(plan.causal_scoring
                              ? std::make_optional<PinnedHostBuffer>(
                                    kCausalScoreTile * kScoreTopkCapacity * sizeof(std::int32_t))
                              : std::nullopt),
      score_topk_logprobs_host(plan.causal_scoring
                                   ? std::make_optional<PinnedHostBuffer>(
                                         kCausalScoreTile * kScoreTopkCapacity * sizeof(float))
                                   : std::nullopt),
      score_topk_log_normalizer_host(plan.causal_scoring ? std::make_optional<PinnedHostBuffer>(
                                                               kCausalScoreTile * sizeof(float))
                                                         : std::nullopt),
      ordinary_host(!plan.causal_scoring && (plan.speculative_backend == SpeculativeBackend::None ||
                                             plan.persistent.round.spec.ordinary_fallback)
                        ? std::make_optional<PinnedHostBuffer>(
                              sizeof(text_arch::OrdinaryDecodeIngress) +
                              sizeof(text_arch::OrdinaryDecodeEgress))
                        : std::nullopt),
      mtp_host(plan.speculative_backend == SpeculativeBackend::Mtp
                   ? std::make_optional<PinnedHostBuffer>(sizeof(text_arch::MtpDecodeIngress) +
                                                          sizeof(text_arch::MtpDecodeEgress))
                   : std::nullopt),
      dflash_host(is_masked_draft_backend(plan.speculative_backend)
                      ? std::make_optional<PinnedHostBuffer>(sizeof(text_arch::DFlashDecodeIngress) +
                                                             sizeof(text_arch::DFlashDecodeEgress) +
                                                             sizeof(text_arch::DFlashPrefillIngress))
                      : std::nullopt),
      context_source_ready_(device_in), context_completion_(device_in),
      context_transfer_timers_{CudaEventTimer(device_in, device_in.transfer_stream),
                               CudaEventTimer(device_in, device_in.transfer_stream),
                               CudaEventTimer(device_in, device_in.transfer_stream)},
      prefill_gpu_timer_(device_in) {
    if (&parameters != plan.parameters || parameters.model.options() != plan.features) {
        throw std::invalid_argument("Program parameters do not match the frozen sequence plan");
    }
    if (workspace_plan.general_capacity == 0 ||
        workspace_plan.vision.has_value() != vision_enabled ||
        causal_scoring != plan.persistent.score_hidden.has_value() ||
        causal_scoring != (workspace_plan.causal_score != 0) ||
        (workspace_plan.vision &&
         workspace_plan.vision->general_capacity_bytes != workspace_plan.general_capacity)) {
        throw std::invalid_argument("Qwen3.5 workspace plan does not match startup features");
    }
    // port (sm_89): Q54's third tier. Off unless a directory is named; when it is, the backend runs
    // one self-check here so "the tier works" is a printed line rather than an assumption carried
    // forward until the first request fails in a way nobody traces back to storage.
    if (const char* tier_dir = std::getenv("NINFER_KV_TIER_DIR"); tier_dir != nullptr && *tier_dir) {
        kv_tier = std::make_unique<core::DiskKvTier>(std::filesystem::path(tier_dir));
        std::fprintf(stderr, "[kvt] tier dir=%s\n", tier_dir);
        std::fflush(stderr);
        // The function reports its own OK/FAIL line; the bool only serves callers that act on it.
        (void)tier_selftest();
    }
    const DeviceSpan backing = persistent.alloc_bytes(plan.persistent.bytes, 256);
    decoder      = std::make_unique<text_arch::DecoderState>(backing, plan.persistent.decoder);
    configure_kv_l2_residency(device_in, *decoder);
    if (decoder->mtp_cache() != nullptr && decoder->mtp_cache()->has_qsa()) {
        const std::uint32_t slots = decoder->mtp_cache()->qsa_state_slots();
        mtp_qsa_lanes.reserve(slots);
        for (std::uint32_t slot = 0; slot < slots; ++slot) {
            mtp_qsa_lanes.emplace_back();
        }
        std::fprintf(stderr, "[mtp-qsa] allocated %u per-lane visibility cursor(s)\n", slots);
        std::fflush(stderr);
    }
    // Qwen4Exp's n-gram stage: one owner for the Program's lifetime, so a sequence's nine-column
    // history and hash tail are continuous across rounds instead of restarting with each pass.
    ple = std::make_unique<detail::PleProgramState>(
        detail::make_ple_stage(parameters, device, prefill_chunk));
    if (ple->present() && plan.use_cuda_graph &&
        std::getenv("NINFER_WINDOW_GRAPH") == nullptr) {
        std::fprintf(stderr,
                     "[ple] CUDA Graph capture stays off: PLE hashes, reads and uploads on the Host "
                     "between launches\n");
        std::fflush(stderr);
    }
    auto host_bytes = plan.context_cache.host_capacity_bytes.value();
    // Measurement knob for the spill tier: a smaller Host arena is what makes the file tier
    // actually take traffic. The third tier itself is automatic (see the policy below);
    // NINFER_KV_SPILL_MB only overrides its capacity, and 0 disables it.
    if (const char* host_mb = std::getenv("NINFER_KV_HOST_MB"); host_mb != nullptr && *host_mb) {
        const auto mib = std::strtoull(host_mb, nullptr, 10);
        if (mib != 0) { host_bytes = static_cast<std::size_t>(mib) << 20; }
    }
    std::vector<HostKVPageLayout> layouts{
        plan_host_kv_page_layout(decoder->text_kv.page_pool().geometry())};
    text_host_kv_page_stride = layouts.front().page_stride;
    if (const auto* backend = backend_kv_cache()) {
        auto layout                 = plan_host_kv_page_layout(backend->page_pool().geometry());
        backend_host_kv_page_stride = layout.page_stride;
        if (layout != layouts.front()) { layouts.push_back(std::move(layout)); }
    }
    std::size_t minimum_stride    = plan.persistent.state_images.host.image_bytes;
    std::size_t minimum_kv_stride = layouts.front().page_stride;
    for (const auto& layout : layouts) {
        minimum_stride    = std::min(minimum_stride, layout.page_stride);
        minimum_kv_stride = std::min(minimum_kv_stride, layout.page_stride);
    }
    const auto checked_count = [](std::uint64_t value) {
        if (value > std::numeric_limits<std::uint32_t>::max()) {
            throw std::overflow_error("context resource descriptor capacity exceeds uint32");
        }
        return static_cast<std::uint32_t>(value);
    };
    // P1a: the Device pool holds only the physical images the layout allocates
    // (`physical_state_images * loop_passes` active slots), while the store has to be able to name
    // every logical identity: each lane that may exist, plus whatever the Host tier can hold. The
    // two numbers are passed separately on purpose - the layout's slot count is the Device side,
    // this is the logical side - and a logical identity beyond the Device images lives as a Host
    // replica until the engine pages it back (StateImageStore::begin_host_to_device).
    // Loop adapter (T>=2): the state pool carries (T-1) complete extra pass-slot sets after the
    // base range (startup planner: slot_count = base * T). Only the base range is owned and
    // allocatable by the state store; a recurrent pass p addresses slot base + p * base_slots.
    // The store must not hand out an extra pass slot as a lane/checkpoint image.
    const auto& loop_adapter_now = ninfer::loop::loop_adapter();
    const std::uint64_t loop_passes =
        loop_adapter_now.loaded() && loop_adapter_now.num_passes >= 2
            ? static_cast<std::uint64_t>(loop_adapter_now.num_passes)
            : 1ULL;
    if (loop_passes == 0 || loop_passes > std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("StateImage loop pass count exceeds uint32");
    }
    // Third KV tier (SSD spill) policy. NINFER_KV_SPILL_MB keeps its explicit meaning: a positive
    // MiB capacity, 0 disables the tier. When it is unset the legacy Host KV tier gets an
    // automatic spill file sized from the logical KV capacity. The file is created lazily by
    // HostKVExtentStore on the first spill, so a run whose KV fits in GPU + Host RAM never opens
    // it and keeps the existing no-spill behaviour; a run whose RAM cannot hold the KV (or whose
    // Host pin is refused) spills the overflow to SSD instead of refusing the page group.
    std::size_t spill_extent_bytes = 0;
    for (const auto& layout : layouts) {
        spill_extent_bytes = std::max(spill_extent_bytes, layout.page_stride);
    }
    const char* spill_mb_env = std::getenv("NINFER_KV_SPILL_MB");
    const bool spill_env_set = spill_mb_env != nullptr && *spill_mb_env != '\0';
    long long spill_mib      = 0;
    if (spill_env_set) { spill_mib = std::strtoll(spill_mb_env, nullptr, 10); }
    std::size_t logical_kv_bytes  = 0;
    std::size_t spill_capacity_bytes = 0;
    bool auto_spill               = false;
    if (host_bytes != 0) {
        if (spill_extent_bytes != 0) {
            const auto add_kv_bytes = [&](const DeviceKVPagePool& pool,
                                          std::uint32_t execution_pages,
                                          std::uint64_t passes) {
                const std::size_t stride =
                    plan_host_kv_page_layout(pool.geometry()).page_stride;
                if (stride == 0 || passes == 0) { return; }
                const std::uint64_t logical = std::max<std::uint64_t>(
                    pool.capacity_pages(),
                    static_cast<std::uint64_t>(execution_pages) * plan.max_concurrency);
                if (logical > std::numeric_limits<std::uint64_t>::max() / passes) {
                    throw std::overflow_error("logical KV page capacity overflow");
                }
                const std::uint64_t pages = logical * passes;
                if (pages > std::numeric_limits<std::uint64_t>::max() / stride) {
                    throw std::overflow_error("logical KV byte capacity overflow");
                }
                const std::uint64_t bytes = pages * stride;
                if (bytes > std::numeric_limits<std::size_t>::max() - logical_kv_bytes) {
                    throw std::overflow_error("logical KV byte total overflow");
                }
                logical_kv_bytes += static_cast<std::size_t>(bytes);
            };
            add_kv_bytes(decoder->text_kv.page_pool(),
                         decoder->text_kv.execution_tables().logical_page_capacity(), loop_passes);
            if (auto* backend = backend_kv_cache()) {
                add_kv_bytes(backend->page_pool(),
                             backend->execution_tables().logical_page_capacity(), 1);
            }
        }
        if (spill_env_set) {
            if (spill_mib > 0) {
                if (static_cast<std::uint64_t>(spill_mib) >
                    (std::numeric_limits<std::size_t>::max() >> 20)) {
                    throw std::overflow_error("NINFER_KV_SPILL_MB overflows the spill capacity");
                }
                spill_capacity_bytes = static_cast<std::size_t>(spill_mib) << 20;
                // A file smaller than one page extent cannot hold any page; one slot is the
                // smallest functional tier.
                spill_capacity_bytes =
                    std::max(spill_capacity_bytes, spill_extent_bytes);
            }
        } else if (logical_kv_bytes != 0 && spill_extent_bytes != 0) {
            // Size the file for every logical page plus the payload the planner expected the Host
            // arena to absorb. That headroom keeps a restore from facing a full file while Host
            // extents (and state images) still occupy the arena. The file is created lazily; its
            // full length is reserved at the first spill (NTFS SetEndOfFile charges the whole
            // length immediately), so KVSpillFile checks free space (capacity + 2 GiB headroom)
            // before creating it.
            if (static_cast<std::uint64_t>(host_kv_payload_bytes) >
                std::numeric_limits<std::size_t>::max() - logical_kv_bytes) {
                throw std::overflow_error("automatic KV spill capacity overflow");
            }
            spill_capacity_bytes = std::max(logical_kv_bytes + host_kv_payload_bytes,
                                            spill_extent_bytes);
            auto_spill            = true;
        }
    }
    const auto& state_image_host = plan.persistent.state_images.host;
    const std::int32_t planned_state_image_slots = state_image_host.spec.linear.slot_count;
    if (planned_state_image_slots <= 0 ||
        static_cast<std::uint64_t>(planned_state_image_slots) % loop_passes != 0) {
        throw std::logic_error("state image pool slot count is not a multiple of the loop passes");
    }
    const std::uint64_t physical_state_images =
        static_cast<std::uint64_t>(planned_state_image_slots) / loop_passes;
    if (physical_state_images == 0) {
        throw std::logic_error("state image pool has no physical device slots");
    }
    const std::uint64_t host_state_image_slots =
        static_cast<std::uint64_t>(host_bytes / state_image_host.image_bytes);
    if (static_cast<std::uint64_t>(plan.max_concurrency) >
        physical_state_images + host_state_image_slots) {
        throw std::invalid_argument(
            "StateImages are tiered (" + std::to_string(physical_state_images) +
            " Device image(s) + " + std::to_string(host_state_image_slots) +
            " Host image(s)) but " + std::to_string(plan.max_concurrency) +
            " lanes may exist: raise the Host context budget (--host-context-mib / "
            "context_cache.host_context_mib) or NINFER_STATE_IMAGE_DEVICE_SLOTS");
    }
    const auto logical_states = checked_count(physical_state_images + host_state_image_slots);
    // Default task-39 slot-major VMM StateImage. The persistent DeviceArena no longer contains a
    // layer-major StateImage block: reserve the descriptor's full address space, map the physical
    // base slots for every loop pass, and back the one StateImageDevicePool with that mapping.
    {
        if (plan.state_image_vmm_granularity == 0) {
            throw std::logic_error("StateImage VMM allocation granularity is not planned");
        }
        const auto max_base = std::max<std::uint64_t>(
            static_cast<std::uint64_t>(plan.max_concurrency), physical_state_images);
        if (max_base > std::numeric_limits<std::uint32_t>::max()) {
            throw std::overflow_error("StateImage slot-major descriptor slot count exceeds uint32");
        }
        text_arch::StateImageSlotLayoutSpec slot_spec{
            .state = state_image_host.spec,
            .max_base_slots = static_cast<std::uint32_t>(max_base),
            .loop_passes = static_cast<std::uint32_t>(loop_passes),
            .slot_alignment = 256,
            .vmm_granularity = plan.state_image_vmm_granularity,
        };
        auto slot_layout = text_arch::plan_state_image_slot_layout(slot_spec);
        auto slot_blocks = text_arch::plan_state_image_vmm_blocks(
            std::move(slot_layout), static_cast<std::uint32_t>(physical_state_images * loop_passes));
        const std::size_t initial_bytes = slot_blocks.mapped_bytes();
        state_slot_major_arena = std::make_unique<text_arch::StateImageVmmBlockArena>(
            Device::cuda(device_in.device), std::move(slot_blocks));
        if (cudaMemset(state_slot_major_arena->data(), 0, initial_bytes) != cudaSuccess) {
            throw std::runtime_error("StateImage slot-major pool zeroing failed");
        }
        std::fprintf(stderr,
                     "[state-slot-major] pool max_slots=%u active_slots=%u slot_bytes=%zu "
                     "reserved=%.1f MiB mapped=%.1f MiB\n",
                     state_slot_major_arena->max_slots(),
                     state_slot_major_arena->active_slots(),
                     state_slot_major_arena->layout().slot_bytes,
                     static_cast<double>(state_slot_major_arena->layout().reserved_bytes()) /
                         (1024.0 * 1024.0),
                     static_cast<double>(initial_bytes) / (1024.0 * 1024.0));
        std::fflush(stderr);
        state_images = std::make_unique<StateImageDevicePool>(
            DeviceSpan{state_slot_major_arena->data(),
                       state_slot_major_arena->layout().reserved_bytes()},
            state_slot_major_arena->layout(), state_image_host,
            static_cast<std::uint32_t>(physical_state_images * loop_passes));
    }
    // Bind replay_fold and DFlashPersistentState once, to the final slot-major pool.
    if (plan.persistent.replay_records) {
        replay_records.emplace(backing, *plan.persistent.replay_records);
        replay_fold.emplace(*replay_records, state_images->linear().all_layers_view());
    }
    if (plan.persistent.replay_records_low) {
        replay_records_low.emplace(backing, *plan.persistent.replay_records_low);
        replay_fold_low.emplace(*replay_records_low, state_images->linear().all_layers_view());
    }
    if (plan.persistent.dflash) {
        auto* local = state_images->dflash_local();
        if (!local) { throw std::logic_error("StateImage has no DFlash local state"); }
        dflash.emplace(backing, *plan.persistent.dflash, *local);
    }
    // One immutable image can serve private replay, an explicit anchor, a public view and an
    // exact-hit endpoint. Alias descriptors are bounded separately from physical state slots.
    checkpoints.resize(checked_count(4ULL * logical_states + 2ULL * max_concurrency));
    const auto address_capacity = checked_count(checkpoints.size() + max_concurrency + 2U);
    if (host_bytes) {
        // The arena no longer pins its budget here: extents are created as page groups arrive, so
        // there is no byte range to report as startup progress. The [host-kv] line below reports
        // what is actually pinned (nothing yet) and grows with the tier.
        StartupPhaseScope phase(startup_observer, StartupPhase::HostContextPin);
        host_context_arena = std::make_unique<HostContextArena>(host_bytes, minimum_stride);
        host_state_images =
            std::make_unique<HostStatePool>(*host_context_arena, state_images->host_layout());
        // appendix FF (M3 3.2c): the policy numbers, aligned with the Host default ("8 GiB of KV bytes
        // plus eight complete StateImages"). The retention count cannot be derived as
        // host_bytes / image_bytes - host_bytes already contains those images on top of the 8 GiB - so
        // it is declared, with the same default. The floor keeps the checkpoint side from starving the
        // live side; 0 (the default) leaves every existing decision identical.
        // The retention count extends the StateImage derivation rather than inventing a number: the
        // context cache's device_state_slots is normalized to the concurrency by planning time, and the
        // Host default is written for exactly that many StateImages ("8 GiB of KV bytes plus eight
        // complete StateImages" at the default concurrency of 8). Same source, so it tracks the
        // concurrency and --device-state-slots instead of drifting from them.
        host_keep_snapshots_ = plan.context_cache.device_state_slots.value_or(plan.max_concurrency);
        if (const char* keep = std::getenv("NINFER_KV_HOST_KEEP_SNAPSHOTS");
            keep != nullptr && *keep != '\0') {
            const long wanted = std::strtol(keep, nullptr, 10);
            if (wanted > 0) { host_keep_snapshots_ = static_cast<std::uint32_t>(wanted); }
        }
        if (const char* pct = std::getenv("NINFER_KV_HOST_LIVE_FLOOR_PCT");
            pct != nullptr && *pct != '\0') {
            const long share = std::strtol(pct, nullptr, 10);
            if (share > 0 && share < 100) {
                host_context_arena->set_live_floor_bytes(
                    host_bytes / 100ULL * static_cast<unsigned long>(share));
            }
        }
        host_kv_arena      = std::make_unique<HostKVArena>(*host_context_arena, layouts);
        {
            // The pin count starts at zero and grows with the tier; the budget is the cap, not a
            // pre-pin. Printed next to [kv-host] for the same reason: a plan that silently pinned
            // (or failed to pin) what it promised must be visible before the first request.
            constexpr double kMib = 1024.0 * 1024.0;
            std::fprintf(stderr, "[host-kv] extents=%zu pinned=%.0f MiB budget=%.0f MiB lazy=on\n",
                         host_context_arena->extent_count(),
                         static_cast<double>(host_context_arena->pinned_bytes()) / kMib,
                         static_cast<double>(host_context_arena->capacity_bytes()) / kMib);
            std::fflush(stderr);
        }
        const auto extents = checked_count(host_bytes / minimum_kv_stride);
        if (extents) {
            host_kv_extents = std::make_unique<HostKVExtentStore>(*host_kv_arena, extents);
            // Optional third tier: with a spill file attached, a Host extent that does not fit
            // first gives back redundant copies (Device still holds the bytes) and retries.
            if (spill_capacity_bytes >= spill_extent_bytes && spill_extent_bytes != 0) {
                try {
                    using namespace ninfer::runtime;
                    // task-37: unified SSD-tier startup GC before planning/creating any spill file.
                    (void)run_ssd_tier_startup_gc();
                    static std::atomic<std::uint64_t> spill_path_sequence{0};
                    const auto stamp = static_cast<unsigned long long>(
                        std::chrono::steady_clock::now().time_since_epoch().count());
                    // task-37: unified directory policy: legacy NINFER_KV_SPILL_DIR (flat, fixed
                    // name for explicit capacity) > NINFER_TIER_SSD_DIR > temp, with the per-engine
                    // ninfer-run-<pid>/legacy-spill run subdirectory for the unified/temp roots.
                    SsdDirRequest dir_request;
                    dir_request.store = SsdStoreKind::legacy_kv_spill;
                    dir_request.pid = ssd_current_pid();
                    dir_request.temp_dir = ssd_temp_dir_utf8();
                    dir_request.legacy_explicit_capacity = !auto_spill;
                    dir_request.spill_stamp = stamp;
                    dir_request.spill_sequence = spill_path_sequence.fetch_add(1);
                    const SsdStoreDir resolved =
                        resolve_ssd_store_dir(dir_request, &ssd_process_env, nullptr);
                    if (!resolved.ok) {
                        throw std::runtime_error(
                            resolved.detail.empty()
                                ? std::string("SSD tier: legacy KV spill directory is unavailable")
                                : resolved.detail);
                    }
                    if (resolved.use_run_subdir) {
                        std::error_code dir_error;
                        std::filesystem::create_directories(
                            ssd_path_from_utf8(resolved.directory), dir_error);
                        if (dir_error) {
                            throw std::runtime_error(
                                "SSD tier: legacy KV spill directory create failed at " +
                                resolved.directory + ": " + dir_error.message());
                        }
                    }
                    // Same-volume coordination with the QSA backing tier. QSA logical capacity was
                    // admitted first (with an explicit NINFER_KV_SPILL_MB reservation when set).
                    // Its already physically allocated bytes are already subtracted from the
                    // current free space; the unallocated part of its logical reservation (sparse
                    // backing) is subtracted here so the shared 2 GiB headroom invariant holds for
                    // both stores on this volume.
                    const SsdSpaceSample space = ssd_volume_free_bytes(resolved.root);
                    std::uint64_t prior_unallocated = 0;
                    bool qsa_same_volume = false;
                    if (decoder != nullptr) {
                        if (auto* qsa = decoder->text_kv.qsa_stream_runtime();
                            qsa != nullptr && qsa->enabled()) {
                            const SsdStoreStats qsa_stats = qsa->ssd_stats();
                            if (qsa_stats.logical_capacity_bytes != 0 && !qsa_stats.dir.empty() &&
                                ssd_volume_key_from_dir(qsa_stats.dir) ==
                                    ssd_volume_key_from_dir(resolved.root)) {
                                qsa_same_volume = true;
                                prior_unallocated = ssd_unallocated_reservation_bytes(
                                    qsa_stats.logical_capacity_bytes, qsa_stats.allocated_bytes);
                            }
                        }
                    }
                    SsdVolumeFacts facts;
                    facts.free_known = space.known;
                    facts.free_bytes =
                        space.known ? (space.free_bytes > prior_unallocated
                                            ? space.free_bytes - prior_unallocated
                                            : 0)
                                    : 0;
                    facts.headroom_bytes = kSsdTierHeadroomBytes;
                    SsdTierStoreRequest store_request;
                    store_request.store = SsdStoreKind::legacy_kv_spill;
                    store_request.policy = auto_spill ? SsdStorePolicy::automatic
                                                      : SsdStorePolicy::explicit_capacity;
                    store_request.requested_bytes = spill_capacity_bytes;
                    store_request.minimum_grant_bytes = auto_spill ? spill_extent_bytes : 0;
                    const SsdTierQuotaPlan quota =
                        plan_ssd_volume_quota(facts, {store_request});
                    const SsdStoreGrant grant = quota.stores.at(0);
                    ssd_spill_plan_info_ = SsdStoreStats{};
                    ssd_spill_plan_info_.store = SsdStoreKind::legacy_kv_spill;
                    ssd_spill_plan_info_.dir_source = resolved.source;
                    ssd_spill_plan_info_.dir = resolved.directory;
                    ssd_spill_plan_info_.path = resolved.file_path;
                    ssd_spill_plan_info_.requested_capacity_bytes = spill_capacity_bytes;
                    ssd_spill_plan_info_.logical_capacity_bytes = grant.granted_bytes;
                    ssd_spill_plan_info_.free_known = space.known;
                    ssd_spill_plan_info_.free_bytes = space.free_bytes;
                    ssd_spill_plan_info_.refusal = grant.reason;
                    ssd_spill_plan_info_.enabled = grant.enabled;
                    ssd_spill_plan_info_.growth_mode =
                        auto_spill ? SsdGrowthMode::lazy_fixed : SsdGrowthMode::fixed_on_create;
                    constexpr double kMib = 1024.0 * 1024.0;
                    if (!grant.enabled) {
                        // Auto: caught below and reported as "auto spill unavailable" (the tier is
                        // a fallback). Explicit: rethrown (existing startup-throw contract).
                        throw std::runtime_error(
                            "legacy KV spill capacity refused at " + resolved.directory +
                            " (reason=" + ssd_reason_name(grant.reason) +
                            (grant.reason == SsdReason::explicit_capacity_refused
                                 ? "; explicit NINFER_KV_SPILL_MB is not truncated"
                                 : "") +
                            (qsa_same_volume ? "; QSA backing reservation on the same volume" : "") +
                            ")");
                    }
                    const std::size_t granted_capacity =
                        static_cast<std::size_t>(grant.granted_bytes);
                    // Explicit capacity keeps the historic fixed file name (existing harnesses
                    // point NINFER_KV_SPILL_DIR at a private directory and look for it). The
                    // automatic tier uses the pid-attributed unique name and stays lazy.
                    const std::filesystem::path path = ssd_path_from_utf8(resolved.file_path);
                    if (auto_spill) {
                        host_kv_extents->enable_auto_spill(path, granted_capacity,
                                                           spill_extent_bytes);
                        if (space.known) {
                            std::fprintf(stderr,
                                         "[spill] auto capacity=%.0f MiB extent=%zu file=%s "
                                         "free=%.0f MiB dir_source=%s headroom_mib=2048 "
                                         "req=%.0f MiB reason=%s (lazy: created on first spill)\n",
                                         static_cast<double>(granted_capacity) / kMib,
                                         spill_extent_bytes, path.string().c_str(),
                                         static_cast<double>(space.free_bytes) / kMib,
                                         ssd_dir_source_name(resolved.source),
                                         static_cast<double>(spill_capacity_bytes) / kMib,
                                         ssd_reason_name(grant.reason));
                        } else {
                            std::fprintf(stderr,
                                         "[spill] auto capacity=%.0f MiB extent=%zu file=%s "
                                         "free=unknown dir_source=%s headroom_mib=2048 "
                                         "req=%.0f MiB reason=%s (lazy: created on first spill)\n",
                                         static_cast<double>(granted_capacity) / kMib,
                                         spill_extent_bytes, path.string().c_str(),
                                         ssd_dir_source_name(resolved.source),
                                         static_cast<double>(spill_capacity_bytes) / kMib,
                                         ssd_reason_name(grant.reason));
                        }
                        std::fflush(stderr);
                    } else {
                        host_kv_extents->attach_spill_file(std::make_unique<KVSpillFile>(
                            path, granted_capacity, spill_extent_bytes));
                        const SsdStoreStats spill_now = ssd_spill_stats();
                        std::fprintf(stderr,
                                     "[spill] explicit capacity=%.0f MiB extent=%zu file=%s "
                                     "dir_source=%s headroom_mib=2048 sparse=%d\n",
                                     static_cast<double>(granted_capacity) / kMib,
                                     spill_extent_bytes, path.string().c_str(),
                                     ssd_dir_source_name(resolved.source),
                                     spill_now.sparse ? 1 : 0);
                        if (std::getenv("NINFER_KV_SPILL_DEBUG") != nullptr) {
                            std::fprintf(stderr, "[spill] file=%s slots=%u extent=%zu\n",
                                         path.string().c_str(),
                                         host_kv_extents->spill_file()->capacity_extents(),
                                         host_kv_extents->spill_file()->extent_bytes());
                            std::fflush(stderr);
                        }
                    }
                } catch (const std::exception& error) {
                    // An automatic tier is a fallback, not a startup requirement: a bad temp dir
                    // must not turn a run that fits in RAM into a failed launch.
                    if (auto_spill) {
                        ssd_spill_plan_info_.enabled = false;
                        std::fprintf(stderr, "[spill] auto spill unavailable: %s\n", error.what());
                        std::fflush(stderr);
                    } else { throw; }
                }
            }
        }
        phase.complete();
        // port (sm_89): the Host tier the residency plan pays for, priced before any page moves into
        // it. Printed for the same reason the expert tier prints its arena: a 256K plan that silently
        // fell back to a smaller arena would only show up as a mid-flight "Host tier is full".
        if (host_kv_payload_bytes != 0 || kv_resident_page_groups != kv_logical_page_groups) {
            constexpr double kMib = 1024.0 * 1024.0;
            std::fprintf(stderr,
                         "[kv-host] arena=%.1f MiB %s occupied=%.1f MiB reserved=%.1f MiB "
                         "payload=%.1f MiB resident=%u/%u page(s)\n",
                         static_cast<double>(host_context_arena->capacity_bytes()) / kMib,
                         host_context_arena->pinned() ? "pinned" : "pageable",
                         static_cast<double>(host_context_arena->occupied_bytes()) / kMib,
                         static_cast<double>(host_context_arena->reserved_bytes()) / kMib,
                         static_cast<double>(host_kv_payload_bytes) / kMib,
                         kv_resident_page_groups, kv_logical_page_groups);
            std::fflush(stderr);
        }
    }
    // port (sm_89, V10-79): the page-in leg needs somewhere to put the page. Refuse the
    // construction rather than the first step when the arena is tiered and no Host KV tier was
    // priced - the step error would name the same thing, but only after a request had already been
    // admitted.
    //
    // P8: the leg is now on by default, so the refusal above stays only for the run that ASKED for
    // it explicitly (NINFER_KV_PAGE_IN set, NINFER_KV_NO_PAGE_IN unset). A default run with a
    // declared arena and no Host budget keeps the pre-V10-79 step path instead - ProgramImpl::
    // page_in_active() reports false from here on - and says so once, because silently promising a
    // reader the pool does not have is how a demoted page would be read from a recycled slot.
    const bool tiered_arena =
        plan.persistent.decoder.text_kv.pages.spec.page_group_count <
        plan.persistent.decoder.text_kv.execution_tables.spec.logical_page_capacity;
    if (host_kv_extents == nullptr && tiered_arena) {
        const char* leg = std::getenv("NINFER_KV_PAGE_IN");
        const char* opt_out = std::getenv("NINFER_KV_NO_PAGE_IN");
        const bool explicit_leg =
            leg != nullptr && *leg != '\0' && std::strtol(leg, nullptr, 10) != 0 &&
            !(opt_out != nullptr && *opt_out != '\0' && std::strtol(opt_out, nullptr, 10) != 0);
        if (explicit_leg) {
            throw std::invalid_argument(
                "NINFER_KV_PAGE_IN with a KV arena smaller than the logical capacity needs a Host KV "
                "tier to copy a page back from: set the Host context budget (serve: "
                "--host-context-mib / context_cache.host_context_mib), or size the arena for the "
                "whole context");
        }
        std::fprintf(stderr,
                     "[kv-page-in] off: the arena is tiered (%u of %u page groups) but no Host KV "
                     "tier was priced, so a page the Device gives back has nowhere to land. A "
                     "request longer than the arena is refused at admission; set --host-context-mib "
                     "to make the tiered plan servable.\n",
                     plan.persistent.decoder.text_kv.pages.spec.page_group_count,
                     plan.persistent.decoder.text_kv.execution_tables.spec.logical_page_capacity);
        std::fflush(stderr);
    }
    state_store =
        std::make_unique<StateImageStore>(*state_images, host_state_images.get(), logical_states,
                                          static_cast<std::uint32_t>(physical_state_images),
                                          static_cast<std::uint32_t>(
                                              static_cast<std::uint64_t>(
                                                  state_images->max_slot_count()) /
                                              loop_passes));
    // appendix FD (P3c): the descriptor table must hold one entry per LOGICAL page - the number the
    // execution tables and the block table are sized by - not the (possibly much smaller) Device pool
    // capacity. Tying it to the pool is what made a capped arena die with
    // "logical KV batch materialization exceeds descriptor capacity". Without the cap the two numbers
    // are already equal, so nothing moves by default.
    // appendix GI: one lane's worth of descriptors is not enough. Up to max_concurrency addresses
    // are materialized at once and each may hold execution_pages descriptors, so the table has to
    // cover their sum. Sizing it by a single lane is what made long contexts die at high concurrency
    // with "logical KV batch materialization exceeds descriptor capacity": measured on this machine,
    // C=4 x 123K passes (7,700 of 11,863 descriptors) while C=8 x 123K needs 15,400 and fails, and
    // the eight lanes fail in the same millisecond because they exhaust the table at the same point
    // in the prefill. The host term is unchanged: it is the Host tier's own room.
    const auto logical_pages = [&](const DeviceKVPagePool& pool, std::uint32_t execution_pages) {
        const auto stride = plan_host_kv_page_layout(pool.geometry()).page_stride;
        const std::uint64_t concurrent = static_cast<std::uint64_t>(execution_pages) *
                                         static_cast<std::uint64_t>(plan.max_concurrency);
        // A spilled page still owns a logical descriptor until it is restored or reclaimed, so
        // the table has to cover the spill capacity as well as the Host arena. Without this the
        // automatic tier would fill the file and then die with "descriptors exhausted".
        const std::uint64_t host_and_spill =
            static_cast<std::uint64_t>(host_bytes) + spill_capacity_bytes;
        return checked_count(
            std::max<std::uint64_t>(pool.capacity_pages(), concurrent) + host_and_spill / stride);
    };
    text_kv_pages = std::make_unique<LogicalKVPageStore>(
        decoder->text_kv.page_pool(),
        logical_pages(decoder->text_kv.page_pool(),
                      decoder->text_kv.execution_tables().logical_page_capacity()));
    text_kv_addresses = std::make_unique<KVAddressSpaceStore>(
        *text_kv_pages, decoder->text_kv.execution_tables(), address_capacity,
        decoder->text_kv.execution_tables().logical_page_capacity());
    if (auto* backend = backend_kv_cache()) {
        backend_kv_pages = std::make_unique<LogicalKVPageStore>(
            backend->page_pool(),
            logical_pages(backend->page_pool(),
                          backend->execution_tables().logical_page_capacity()));
        backend_kv_addresses = std::make_unique<KVAddressSpaceStore>(
            *backend_kv_pages, backend->execution_tables(), address_capacity,
            backend->execution_tables().logical_page_capacity());
    }

    io = text_arch::RoundState(backing, plan.persistent.round);
    if (io.mtp.has_value() != (speculative_backend == SpeculativeBackend::Mtp)) {
        throw std::logic_error("round-state MTP extension does not match the sequence plan");
    }
    if (io.mtp_decode.has_value() != (speculative_backend == SpeculativeBackend::Mtp)) {
        throw std::logic_error("MTP decode frame does not match the sequence plan");
    }
    if (io.mtp_decode_low.has_value() !=
        (speculative_backend == SpeculativeBackend::Mtp && adaptive_draft_window != 0)) {
        throw std::logic_error("adaptive MTP decode frame does not match the sequence plan");
    }
    // appendix FS (S-A): the frame's own spec decides, exactly as round_buffers.cpp laid it out - a
    // masked draft that cannot cover the capacity carries the ordinary round's frame as well.
    if (io.ordinary.has_value() !=
        (!causal_scoring &&
         (speculative_backend == SpeculativeBackend::None ||
          plan.persistent.round.spec.ordinary_fallback))) {
        throw std::logic_error("ordinary decode frame does not match the sequence plan");
    }
    if (io.dflash_prefill.has_value() != is_masked_draft_backend(speculative_backend)) {
        throw std::logic_error("DFlash prefill scratch does not match the sequence plan");
    }
    if (io.dflash_decode.has_value() != is_masked_draft_backend(speculative_backend)) {
        throw std::logic_error("DFlash decode frame does not match the sequence plan");
    }
    prefill_hidden = plan.persistent.prefill_hidden.bind(backing);
    if (plan.persistent.score_hidden) {
        score_hidden = plan.persistent.score_hidden->bind(backing);
    }
    if (plan.persistent.score_sample) {
        score_sample = plan.persistent.score_sample->bind(backing);
    }
    if (plan.persistent.token_counts) {
        token_counts = plan.persistent.token_counts->bind(backing);
    }
    if (plan.persistent.sampling_config) {
        sampling_config = plan.persistent.sampling_config->bind(backing);
    }
    if (plan.persistent.grammar_masks) {
        grammar_masks_device = plan.persistent.grammar_masks->bind(backing);
        grammar_masks_host.emplace(grammar_masks_device.bytes());
    }
    if (is_masked_draft_backend(speculative_backend)) {
        dflash_draft_handoff.emplace(device, draft_window * max_concurrency);
    }
    for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) {
        lane_epochs[lane]    = 1;
        sequences[lane].lane = lane;
    }
    host_tokens = round_host
                      ? &static_cast<text_arch::PrefillRoundHost*>(round_host->data())->sampled_token
                      : nullptr;
    if (ordinary_host) {
        ordinary_host_ingress = static_cast<text_arch::OrdinaryDecodeIngress*>(ordinary_host->data());
        ordinary_host_egress  = reinterpret_cast<text_arch::OrdinaryDecodeEgress*>(
            static_cast<unsigned char*>(ordinary_host->data()) +
            sizeof(text_arch::OrdinaryDecodeIngress));
        *ordinary_host_ingress = {};
        *ordinary_host_egress  = {};
    }
    if (mtp_host) {
        mtp_host_ingress = static_cast<text_arch::MtpDecodeIngress*>(mtp_host->data());
        mtp_host_egress  = reinterpret_cast<text_arch::MtpDecodeEgress*>(
            static_cast<unsigned char*>(mtp_host->data()) + sizeof(text_arch::MtpDecodeIngress));
        *mtp_host_ingress = {};
        *mtp_host_egress  = {};
    }
    if (dflash_host) {
        dflash_host_ingress = static_cast<text_arch::DFlashDecodeIngress*>(dflash_host->data());
        dflash_host_egress  = reinterpret_cast<text_arch::DFlashDecodeEgress*>(
            static_cast<unsigned char*>(dflash_host->data()) +
            sizeof(text_arch::DFlashDecodeIngress));
        *dflash_host_ingress        = {};
        *dflash_host_egress         = {};
        dflash_prefill_host_ingress = reinterpret_cast<text_arch::DFlashPrefillIngress*>(
            static_cast<unsigned char*>(dflash_host->data()) +
            sizeof(text_arch::DFlashDecodeIngress) + sizeof(text_arch::DFlashDecodeEgress));
        *dflash_prefill_host_ingress = {};
    }
    CUDA_CHECK(cudaMemsetAsync(io.rope_delta.data, 0, io.rope_delta.bytes(), device.stream));
    if (io.mtp) {
        CUDA_CHECK(
            cudaMemsetAsync(io.mtp->position.data, 0, io.mtp->position.bytes(), device.stream));
    }
    if (!causal_scoring) {
        CUDA_CHECK(cudaMemsetAsync(token_counts.data, 0, token_counts.bytes(), device.stream));
        CUDA_CHECK(
            cudaMemsetAsync(sampling_config.data, 0, sampling_config.bytes(), device.stream));
    }
    device.synchronize();
    // P4.2b: with the static placement form planned the permanent decode partition is installed
    // once, at startup, before the first request and before the capture dry run. The reference
    // engine installs its expert tiers at load (`load_experts_tiered`), so neither prefill nor the
    // first decode window pays the materialisation.
    if (ninfer::models::text_arch::execution::pivot_experts_for_decode(device.stream)) {
        device.synchronize();
    }
    if (use_cuda_graph) {
        // Calibration input: the plan reserved graph_allowance_bytes by topology; this measures
        // what capturing the configured set actually cost, so the two can be compared instead of
        // the estimate being trusted silently.
        const auto before_graphs = device_memory_snapshot(device.device);
        StartupPhaseScope graph_phase(startup_observer, StartupPhase::CudaGraphPrepare);
        prepare_graphs();
        graph_phase.complete();
        device.synchronize();
        // The speculative capture dry run churns the device-seat list (verify admission), so the
        // permanent static partition installed before capture is no longer the seat-plan
        // complement. Rebuild it here, exactly as the runtime recapture path does, before any
        // eager request (prefill tail, DFlash draft forward, or fallback round) uses the streams.
        if (execution::repivot_experts_for_decode(device.stream)) { device.synchronize(); }
        const auto after_graphs = device_memory_snapshot(device.device);
        graph_prepare_increment_bytes = device_memory_growth(before_graphs, after_graphs);
        if (std::getenv("NINFER_GRAPH_TRACE") != nullptr) {
            std::fprintf(stderr, "[graph] capture measured %+.1f MiB (allowance %.1f MiB)\n",
                         static_cast<double>(graph_prepare_increment_bytes) / 1048576.0,
                         static_cast<double>(graph_allowance_bytes) / 1048576.0);
            std::fflush(stderr);
        }
    }
    work.reset();
    work.reset_peak();
    workspace_logical_peak_bytes = 0;
}

ProgramImpl::~ProgramImpl() noexcept {
    if (device.transfer_stream != nullptr) { (void)cudaStreamSynchronize(device.transfer_stream); }
    if (device.stream != nullptr) { (void)cudaStreamSynchronize(device.stream); }
}

std::vector<float> ProgramImpl::causal_score(PreparedPromptData&& prompt,
                                             std::uint32_t first_target) {
    std::vector<float> output;
    const std::size_t scored = run_causal_score(
        std::move(prompt), first_target,
        [&](const Tensor& logits, std::span<const TokenId> targets, std::int32_t columns) {
            Tensor target_ids = work.alloc(DType::I32, {columns});
            Tensor logprobs   = work.alloc(DType::FP32, {columns});
            core::copy_bytes(target_ids.data, targets.data(), target_ids.bytes(),
                             core::TransferDirection::HostToDevice, device.stream);
            ops::target_logprobs(logits, target_ids,
                                 dimension(parameters.model.resources().public_token_count),
                                 logprobs, device.stream);
            core::copy_bytes(score_logprobs_host->data(), logprobs.data, logprobs.bytes(),
                             core::TransferDirection::DeviceToHost, device.stream);
            device.synchronize();
            const auto* host = static_cast<const float*>(score_logprobs_host->data());
            output.insert(output.end(), host, host + columns);
        });
    if (output.size() != scored) {
        throw std::logic_error("causal score produced the wrong number of logprobs");
    }
    return output;
}

ScoreTopK ProgramImpl::causal_score_topk(PreparedPromptData&& prompt, std::uint32_t first_target,
                                         std::uint32_t k) {
    if (k == 0 || k > kScoreTopkCapacity) {
        throw std::invalid_argument("causal score top-k must be in [1,kScoreTopkCapacity]");
    }
    const std::int32_t ranks  = static_cast<std::int32_t>(k);
    const std::int32_t domain = dimension(parameters.model.resources().public_token_count);
    if (ranks > domain) {
        throw std::invalid_argument("causal score top-k exceeds the token domain");
    }
    ScoreTopK output;
    const std::size_t scored = run_causal_score(
        std::move(prompt), first_target,
        [&](const Tensor& logits, std::span<const TokenId> /*targets*/, std::int32_t columns) {
            Tensor ids            = work.alloc(DType::I32, {ranks, columns});
            Tensor logprobs       = work.alloc(DType::FP32, {ranks, columns});
            Tensor log_normalizer = work.alloc(DType::FP32, {columns});
            ops::logits_topk(logits, domain, ranks, ids, logprobs, log_normalizer, device.stream);
            core::copy_bytes(score_topk_ids_host->data(), ids.data, ids.bytes(),
                             core::TransferDirection::DeviceToHost, device.stream);
            core::copy_bytes(score_topk_logprobs_host->data(), logprobs.data, logprobs.bytes(),
                             core::TransferDirection::DeviceToHost, device.stream);
            core::copy_bytes(score_topk_log_normalizer_host->data(), log_normalizer.data,
                             log_normalizer.bytes(), core::TransferDirection::DeviceToHost,
                             device.stream);
            device.synchronize();
            const auto* host_ids = static_cast<const std::int32_t*>(score_topk_ids_host->data());
            const auto* host_logprobs = static_cast<const float*>(score_topk_logprobs_host->data());
            const auto* host_normalizer =
                static_cast<const float*>(score_topk_log_normalizer_host->data());
            const std::size_t entries = static_cast<std::size_t>(columns) * k;
            output.ids.reserve(output.ids.size() + entries);
            for (std::size_t i = 0; i < entries; ++i) {
                output.ids.push_back(static_cast<std::uint32_t>(host_ids[i]));
            }
            output.logprobs.insert(output.logprobs.end(), host_logprobs, host_logprobs + entries);
            output.log_normalizer.insert(output.log_normalizer.end(), host_normalizer,
                                         host_normalizer + columns);
        });
    if (output.ids.size() != scored * k || output.logprobs.size() != scored * k ||
        output.log_normalizer.size() != scored) {
        throw std::logic_error("causal score produced an invalid top-k shape");
    }
    return output;
}

std::size_t ProgramImpl::run_causal_score(PreparedPromptData&& prompt, std::uint32_t first_target,
                                          const CausalScoreTileSink& flush_tile) {
    if (!causal_scoring || !score_hidden || !score_logprobs_host ||
        workspace_plan.causal_score == 0) {
        throw std::logic_error("Program was not constructed for causal scoring");
    }
    if (speculative_backend != SpeculativeBackend::None || vision_enabled || use_cuda_graph ||
        context_cache.enabled) {
        throw std::logic_error("causal scoring Program has generation-only startup features");
    }
    const std::size_t token_count_size = prompt.token_ids.size();
    if (token_count_size < 2 || token_count_size > capacity) {
        throw std::invalid_argument("causal score token count must be in [2,capacity]");
    }
    if (first_target == 0 || first_target >= token_count_size) {
        throw std::invalid_argument("causal score first_target is outside the token window");
    }
    if (prompt.has_media()) {
        throw std::invalid_argument("causal scoring accepts text tokens only");
    }

    const auto token_count                     = static_cast<std::uint32_t>(token_count_size);
    const std::uint32_t predictor_count        = token_count - 1U;
    const std::uint32_t scored_predictor_begin = first_target - 1U;
    const std::uint32_t required_pages         = kv_pages_for_frontier(predictor_count);
    if (required_pages == 0) { throw std::logic_error("causal score requires KV pages"); }

    std::optional<StateImageHandle> state;
    std::optional<KVAddressSpaceHandle> address;
    // The backend (draft) half of this pass. See the allocation below: the MTP plan's frame carries
    // MTP IO, and every MTP step requires this view to exist.
    std::optional<KVAddressSpaceHandle> backend_address;
    const auto cleanup = [&] {
        bool released = true;
        if (address) {
            const std::int32_t row = text_kv_addresses->bound_row(*address);
            if (text_kv_addresses->active(*address)) { text_kv_addresses->deactivate(*address); }
            released = text_kv_addresses->release(*address) && released;
            // appendix FF (M3 3.2c): give back every Host extent this address's demotion created, or the
            // Host bytes stay occupied for the life of the process (the page descriptors are kept alive
            // by their Host replicas until the extent goes).
            release_live_host_extents(row);
            address.reset();
        }
        if (backend_address && backend_kv_addresses) {
            const std::int32_t backend_row = backend_kv_addresses->bound_row(*backend_address);
            if (backend_kv_addresses->active(*backend_address)) {
                backend_kv_addresses->deactivate(*backend_address);
            }
            released = backend_kv_addresses->release(*backend_address) && released;
            release_live_host_extents(backend_row);
            backend_address.reset();
        }
        if (state) {
            released = state_store->release(*state) && released;
            state.reset();
        }
        if (!released) { throw std::logic_error("causal score resources could not be released"); }
    };

    std::size_t emitted = 0;
    std::vector<TokenId> staged_targets;
    staged_targets.reserve(kCausalScoreTile);
    std::uint32_t staged_columns = 0;

    try {
        state = state_store->reserve_reset(device.stream);
        if (!state) { throw std::bad_alloc(); }
        address = text_kv_addresses->create_active(required_pages, 0, device.stream);
        if (!address) { throw std::bad_alloc(); }
        if (text_kv_addresses->bound_row(*address) != 0) {
            throw std::logic_error("causal score did not bind the unique Main KV row");
        }
        text_kv_addresses->ensure_mapped_to_tokens(*address, predictor_count, device.stream);
        if (backend_kv_addresses) {
            backend_address = backend_kv_addresses->create_active(required_pages, 0, device.stream);
            if (!backend_address) { throw std::bad_alloc(); }
            if (backend_kv_addresses->bound_row(*backend_address) != 0) {
                throw std::logic_error("causal score did not bind the unique backend KV row");
            }
            backend_kv_addresses->ensure_mapped_to_tokens(*backend_address, predictor_count,
                                                          device.stream);
        }

        const std::int32_t state_slot = state_store->physical_slot(*state);
        const auto flush              = [&] {
            if (staged_columns == 0) { return; }
            if (staged_columns != staged_targets.size() || staged_columns > kCausalScoreTile) {
                throw std::logic_error("causal score staging has an invalid shape");
            }
            work.reset();
            mark_workspace_usage(workspace_plan.causal_score);
            const auto columns = static_cast<std::int32_t>(staged_columns);
            Tensor logits      = work.alloc(
                DType::BF16, {dimension(parameters.model.config().text.vocab_size), columns});
            Tensor hidden = score_hidden->slice(1, 0, columns);
            execution::project(hidden, parameters.text.output_head, logits, work, device.stream);
            flush_tile(logits, std::span<const TokenId>(staged_targets), columns);
            emitted += staged_columns;
            staged_targets.clear();
            staged_columns = 0;
            work.reset();
        };

        std::uint32_t cursor = 0;
        while (cursor < predictor_count) {
            const std::uint32_t nominal = std::min(prefill_chunk, predictor_count - cursor);
            // The frame carries MTP IO whenever the Program runs an MTP plan, and every MTP step
            // insists on a backend KV view - text.cpp:921 refuses the whole pass without one
            // ("MTP prefill is not enabled", measured 2026-11-24). This scoring address used to be
            // text-only, so the empty view walked into those paths and killed the serving worker.
            // Allocating the backend half here is the allocation-side guarantee: the pass now has
            // both, exactly like a bound lane.
            execution::PrefillContext schedule_state{
                {device, parameters, work, state_images->linear(), nullptr, io, prefill_hidden,
                 prefill_chunk, proposal_head, ple.get(), draft_conf},
                decoder->text_kv.execution_view(text_kv_addresses->execution_row(*address)),
                (backend_address && backend_kv_addresses && backend_kv_cache() != nullptr)
                    ? backend_kv_cache()->execution_view(
                          backend_kv_addresses->execution_row(*backend_address))
                    : text_arch::PagedKVCacheView{},
                decoder->text_kv,
                (backend_address && backend_kv_addresses) ? backend_kv_cache() : nullptr,
                nullptr,
                cursor,
                nullptr,
                nullptr,
                state_slot,
                state_slot,
                0,
                0,
                nullptr};
            // The chunk publishes its head-wide sample here when the frame is wider than `hidden`;
            // the frame itself stays the four-stream residual it is for every other pass.
            if (score_sample) { schedule_state.head_sample = &*score_sample; }
            mark_workspace_usage(workspace_plan.text_prefill);
            const execution::PrefillChunkResult result = execution::prefill_text_chunk(
                schedule_state, std::span<const TokenId>(prompt.token_ids), nominal, std::nullopt,
                false);
            if (result.finalized || result.processed_tokens == 0 ||
                result.processed_tokens > nominal) {
                throw std::logic_error("causal score Prefill made invalid progress");
            }
            const std::uint32_t chunk_begin = cursor;
            cursor += result.processed_tokens;
            text_kv_addresses->commit_frontier(*address, cursor);
            apply_kv_eviction_window(*text_kv_addresses, decoder->text_kv, *address);

            std::uint32_t selected = std::max(chunk_begin, scored_predictor_begin);
            while (selected < cursor) {
                const std::uint32_t available = cursor - selected;
                const std::uint32_t room      = kCausalScoreTile - staged_columns;
                const std::uint32_t count     = std::min(available, room);
                // From the head-wide outlet when the plan has one: a four-stream frame is count*hidden
                // wide, and reading a `hidden`-wide staging tile out of it copies neighbouring streams
                // into the projection. The sample is contiguous, so this is a plain block copy.
                Tensor source =
                    score_sample
                        ? score_sample->slice(1, static_cast<std::int32_t>(selected - chunk_begin),
                                              static_cast<std::int32_t>(count))
                        : prefill_hidden.slice(1, static_cast<std::int32_t>(selected - chunk_begin),
                                               static_cast<std::int32_t>(count));
                Tensor destination = score_hidden->slice(
                    1, static_cast<std::int32_t>(staged_columns), static_cast<std::int32_t>(count));
                core::copy_bytes(destination.data, source.data, source.bytes(),
                                 core::TransferDirection::DeviceToDevice, device.stream);
                for (std::uint32_t column = 0; column < count; ++column) {
                    staged_targets.push_back(prompt.token_ids[selected + column + 1U]);
                }
                selected += count;
                staged_columns += count;
                if (staged_columns == kCausalScoreTile) { flush(); }
            }
        }
        flush();
        if (emitted != token_count_size - first_target) {
            throw std::logic_error("causal score produced the wrong number of columns");
        }
        cleanup();
        return emitted;
    } catch (...) {
        try {
            device.synchronize();
        } catch (...) {}
        work.reset();
        try {
            cleanup();
        } catch (...) {}
        throw;
    }
}

void ProgramImpl::start_context_transfer_timer(runtime::ContextResourceClass resource) {
    context_transfer_timers_[context_resource_index(resource)].start();
}

void ProgramImpl::stop_context_transfer_timer(runtime::ContextResourceClass resource) {
    context_transfer_timers_[context_resource_index(resource)].record_stop();
}

runtime::ContextTransferObservation ProgramImpl::context_transfer_observation(
    runtime::ContextResourceClass resource, runtime::ContextTransferDirection direction,
    TransferWork work, std::uint32_t page_count, std::uint64_t state_images) const {
    const double elapsed_ns =
        static_cast<double>(
            context_transfer_timers_[context_resource_index(resource)].elapsed_ms()) *
        1'000'000.0;
    const std::uint64_t measured_ns =
        elapsed_ns >= static_cast<double>(std::numeric_limits<std::uint64_t>::max())
            ? std::numeric_limits<std::uint64_t>::max()
            : std::max<std::uint64_t>(1, static_cast<std::uint64_t>(elapsed_ns + 0.5));
    return runtime::ContextTransferObservation{
        .resource  = resource,
        .direction = direction,
        .units =
            resource == runtime::ContextResourceClass::State ? state_images : work.payload_bytes,
        .page_count = page_count,
        .work       = work,
        .elapsed_ns = measured_ns,
    };
}

MemorySummary ProgramImpl::memory_summary() const noexcept {
    MemorySummary out;
    out.device          = device.device;
    out.max_context     = capacity;
    out.kv_capacity     = kv_capacity;
    out.kv_cache        = kv_storage;
    const auto& weights = parameters.model.storage_stats();
    out.weights = ArenaMemorySummary{weights.device_capacity_bytes, weights.device_capacity_bytes,
                                     weights.device_capacity_bytes};
    out.sequence =
        ArenaMemorySummary{persistent.capacity(), persistent.used(), persistent.peak_used()};
    std::size_t active_handoff_bytes = 0;
    for (const RequestControl& request : requests) {
        if (request.prefill && request.prefill->vision) {
            active_handoff_bytes =
                std::max(active_handoff_bytes, request.prefill->vision->active_handoff_bytes());
        }
        if (request.replay && request.replay->vision) {
            active_handoff_bytes =
                std::max(active_handoff_bytes, request.replay->vision->active_handoff_bytes());
        }
    }
    std::size_t active_workspace_bytes = work.used();
    if (workspace_plan.vision && active_handoff_bytes != 0) {
        active_workspace_bytes =
            std::max(active_workspace_bytes,
                     workspace_plan.vision->handoff_offset_bytes + active_handoff_bytes);
    }
    out.workspace = ArenaMemorySummary{workspace_storage.capacity(), active_workspace_bytes,
                                       std::max(work.peak_used(), workspace_logical_peak_bytes)};
    if (workspace_plan.vision) {
        out.vision_workspace = VisionWorkspaceMemorySummary{
            .aggregate_prompt_tokens = static_cast<std::uint32_t>(
                std::min<std::uint64_t>(capacity, kMaximumPromptVisionTokens)),
            .max_item_tokens        = workspace_plan.vision->max_merged_tokens,
            .general_capacity_bytes = workspace_plan.vision->general_capacity_bytes,
            .encode_peak_bytes      = workspace_plan.vision->encode_peak_bytes,
            .handoff_offset_bytes   = workspace_plan.vision->handoff_offset_bytes,
            .handoff_capacity_bytes = workspace_plan.vision->handoff_capacity_bytes,
            .handoff_active_bytes   = active_handoff_bytes,
            .handoff_peak_bytes     = vision_handoff_peak_bytes,
        };
    }
    out.workspace_logical_peak_bytes = workspace_logical_peak_bytes;
    out.cuda_graph_allowance_bytes   = graph_allowance_bytes;
    if (use_cuda_graph) {
        out.cuda_graph = GraphMemorySummary{
            .rebuild_estimate_bytes      = graph_prepare_increment_bytes > 0
                                               ? static_cast<std::size_t>(graph_prepare_increment_bytes)
                                               : 0,
            .preparation_increment_bytes = graph_prepare_increment_bytes,
        };
    }
    out.kv_payload_bytes             = kv_payload_bytes;
    // port (sm_89): the residency split, read back from the running Program. The swap counters are
    // the same ones the tier dump prints, so a test can assert "a fetch happened" without parsing
    // a log.
    out.kv_logical_page_groups       = kv_logical_page_groups;
    out.kv_resident_page_groups      = kv_resident_page_groups;
    out.kv_host_payload_bytes        = host_kv_payload_bytes;
    out.kv_fetched_pages             = kv_tier_stats().fetched_pages;
    out.kv_spilled_pages             = kv_tier_stats().spilled_pages;
    out.kv_fetched_bytes             = kv_tier_stats().fetched_bytes;
    out.kv_spilled_bytes             = kv_tier_stats().spilled_bytes;
    out.host_context_pinned          = host_context_arena != nullptr && host_context_arena->pinned();
    // 13.4: the LIVE capacity edge, not the construction-time resolution. A runtime shrink moves
    // the pool's edge (and a grow moves it back), so reporting the resolution here made the
    // console, the monitor and the controller's own read-back all name an upper bound the pool no
    // longer has - which is exactly the state a slow dial must never judge a step by.
    if (text_kv_pages) { out.kv_capacity_page_groups = text_kv_pages->physical_pool().capacity_pages(); }
    if (host_state_images) { out.host_state_occupied_slots = host_state_images->occupied(); }
    if (host_kv_arena) { out.host_kv_occupied_bytes = host_kv_arena->occupied_bytes(); }
    if (host_context_arena) {
        out.host_context_capacity_bytes = host_context_arena->capacity_bytes();
        out.host_context_occupied_bytes = host_context_arena->occupied_bytes();
        out.host_context_reserved_bytes = host_context_arena->reserved_bytes();
    }
    return out;
}

void ProgramImpl::reset_memory_peaks() noexcept {
    persistent.reset_peak();
    work.reset_peak();
    std::size_t active_handoff_bytes = 0;
    for (const RequestControl& request : requests) {
        if (request.prefill && request.prefill->vision) {
            active_handoff_bytes =
                std::max(active_handoff_bytes, request.prefill->vision->active_handoff_bytes());
        }
        if (request.replay && request.replay->vision) {
            active_handoff_bytes =
                std::max(active_handoff_bytes, request.replay->vision->active_handoff_bytes());
        }
    }
    vision_handoff_peak_bytes    = active_handoff_bytes;
    workspace_logical_peak_bytes = work.used();
    if (workspace_plan.vision && active_handoff_bytes != 0) {
        workspace_logical_peak_bytes =
            std::max(workspace_logical_peak_bytes,
                     workspace_plan.vision->handoff_offset_bytes + active_handoff_bytes);
    }
}


bool ProgramImpl::tier_selftest() {
    if (!kv_tier) { return false; }
    // A synthetic pair, so the check exercises the adapter and the backend without a model, a
    // device or a request. It answers exactly one question: can this directory hold a checkpoint
    // and give it back unchanged. A backend that fails here would fail every real store too, and
    // the failure would otherwise be attributed to the checkpoint path.
    CheckpointExport kv;
    kv.frontier   = 1;
    kv.page_count = 1;
    kv.page_bytes = 64;
    kv.kv_bytes.assign(64, std::byte{0x5a});
    CheckpointStateExport state;
    state.image_bytes  = 32;
    // L6-b: the state header carries this, and a zero length is refused on the way back, so the
    // synthetic pair has to state the length it claims (the one page above covers it).
    state.valid_tokens = 1;
    state.layers       = 1;
    state.hidden       = 8;
    state.bytes.assign(32, std::byte{0x3c});
    const core::KvBlockKey key{0x5e1f7e5712345678ULL, 1};
    const bool ok = tier_round_trip_ok(*kv_tier, key, kv, state);
    std::fprintf(stderr, "[kvt] tier selftest %s\n", ok ? "OK" : "FAIL");
    std::fflush(stderr);
    return ok;
}

bool ProgramImpl::has_checkpoint_sidecars() const noexcept {
    if (ple != nullptr && ple->present()) { return true; }
    return decoder != nullptr && decoder->text_kv.qsa_tail_slot_bytes() != 0;
}

std::optional<TierSource> ProgramImpl::tier_open(const RequestBasePlan& base, std::string* error) {
    if (kv_tier == nullptr || !base.impl_) { return std::nullopt; }
    // Qwen4Exp keeps its PLE n-gram history outside the StateImage. The tier payload now carries it
    // as an optional third span (NINFER_TIER_PLE=1), but the default stays off: with it off the
    // behaviour is the measured one - decline the tier and prefill cold rather than restore a
    // context that binding would refuse. With it on, a payload that has no PLE sidecar (an entry
    // written before this option) is a miss, never a half-restored prefix.
    const bool ple_model    = ple != nullptr && ple->present();
    const bool ple_payloads = tier_ple_payload_enabled();
    const bool qsa_sidecars = tier_ple_payload_enabled();
    const std::size_t qsa_tail_slot_bytes = decoder->text_kv.qsa_tail_slot_bytes();
    const bool qsa_model = qsa_sidecars && qsa_tail_slot_bytes != 0;
    const std::size_t qsa_index_page_bytes = decoder->text_kv.qsa_index_page_bytes();
    const bool qsa_index_model = qsa_sidecars && qsa_index_page_bytes != 0;
    // Streamed QSA (max_context >= 128k in auto) keeps no page-major index planes: the real
    // prefix KV is the stream runtime's 4-token-block host authority plus its QSA index planes,
    // both keyed by the table row. The tier payload carries that row's blocks in the QsaStream
    // span; binding writes them into the imported address's row and the resolver rebuilds the
    // device residency map from them.
    auto* qsa_stream = decoder->text_kv.qsa_stream_runtime();
    const bool qsa_stream_runtime_active = qsa_stream != nullptr && qsa_stream->enabled();
    const bool qsa_stream_model = qsa_sidecars && qsa_stream_runtime_active;
    if (ple_model && !ple_payloads) {
        if (error != nullptr) {
            *error = "PLE history is not part of the third-tier payload (NINFER_TIER_PLE=1 enables it)";
        }
        return std::nullopt;
    }
    const auto& plan = *base.impl_;
    // Prefix reuse disabled means the operator asked for cold prefill. A disk hit must not override
    // that: the flag exists to make exactly this kind of reuse switchable off.
    if (!plan.allow_prefix_reuse || !plan.prompt || plan.prompt->token_ids.empty()) {
        return std::nullopt;
    }
    // A: the third-tier payload now carries the loop pass>=1 KV/state sidecars (LoopState span)
    // when NINFER_TIER_PLE=1 is on. With the env off the measured behaviour is unchanged: a T>=2
    // request prefill cold instead of restoring a payload we would not verify.
    const auto& loop = ninfer::loop::loop_adapter();
    if (plan.loop_key >= 2) {
        if (!tier_ple_payload_enabled()) {
            if (error != nullptr) {
                *error = "the third tier carries no loop pass>=1 KV/state without "
                         "NINFER_TIER_PLE=1; T>=2 stays cold";
            }
            return std::nullopt;
        }
        if (!loop.loaded() || loop.num_passes < 2) {
            if (error != nullptr) { *error = "looped request without a loaded loop adapter"; }
            return std::nullopt;
        }
    }
    // The payload is one main KV run and its state image. A request that also runs a draft/backend
    // cache (MTP, DFlash) would restore the half that validates and then claim coverage for the half
    // that does not exist -- the payload carries no backend KV and the export never produced one, so
    // this is refused rather than half-applied.
    if (speculative_backend != SpeculativeBackend::None) {
        if (error != nullptr) { *error = "the third tier holds no draft/backend KV"; }
        return std::nullopt;
    }
    const auto& prompt_ids = plan.prompt->token_ids;
    // The state half of the fingerprint is needed by both the index prefilter and the import; the
    // KV page size by the payload check below. One read of the live layout serves all three.
    ninfer::core::fingerprint::CheckpointFingerprint want;
    host_state_fingerprint(want);
    // Loads, validates and imports one block. `expected_frontier` is the frontier the caller has
    // digest evidence for (the prefix path); zero means the caller named the block by its own
    // whole-prompt key, so the payload frontier needs no cross-check against an index entry.
    const auto open_block = [&](const core::KvBlockKey& key, std::uint32_t expected_frontier)
                               -> std::optional<TierSource> {
        CheckpointExport kv;
        CheckpointStateExport state;
        if (!tier_load_export(*kv_tier, key, kv, state)) { return std::nullopt; }
        if (ple_model && (!state.ple || !state.ple->valid)) {
            // A block stored before NINFER_TIER_PLE (2 spans) or with an unusable sidecar. It is a
            // miss for this request, not a refusal: another block or prefix candidate may still
            // carry the history, and a cold prefill reproduces the right answer.
            std::fprintf(stderr,
                         "[kvt] declined: payload has no PLE n-gram history "
                         "(frontier=%u; NINFER_TIER_PLE entry missing) - prefill cold\n",
                         kv.frontier);
            std::fflush(stderr);
            return std::nullopt;
        }
        if (!ple_model && state.ple) {
            std::fprintf(stderr,
                         "[kvt] declined: payload carries PLE history for a model without PLE "
                         "(frontier=%u)\n",
                         kv.frontier);
            std::fflush(stderr);
            return std::nullopt;
        }
        if (qsa_model && state.qsa_tail.size() != qsa_tail_slot_bytes) {
            // QSA tail is outside StateImage and is keyed by the physical state slot; a payload
            // without it (pre-QsaTail entry) would restore KV/state/PLE with a stale indexer tail.
            std::fprintf(stderr,
                         "[kvt] declined: payload carries no QSA per-slot tail (frontier=%u, "
                         "need %zu B, have %zu B) - prefill cold\n",
                         kv.frontier, qsa_tail_slot_bytes, state.qsa_tail.size());
            std::fflush(stderr);
            return std::nullopt;
        }
        if (qsa_sidecars && !qsa_model && !state.qsa_tail.empty()) {
            std::fprintf(stderr,
                         "[kvt] declined: payload carries a QSA tail for a model without QSA "
                         "(frontier=%u)\n",
                         kv.frontier);
            std::fflush(stderr);
            return std::nullopt;
        }
        if (qsa_index_model &&
            (kv.qsa_index_pages != kv.page_count || kv.qsa_index.size() !=
                 qsa_index_page_bytes * static_cast<std::size_t>(kv.page_count))) {
            // Non-streamed QSA's page-major index planes are their own tensors, not part of the
            // page payload. A pre-QsaIndex payload has the KV pages but none of those planes;
            // restoring it would skip prefill with an empty indexer.
            std::fprintf(stderr,
                         "[kvt] declined: payload carries no QSA index planes (frontier=%u, "
                         "%u page(s), have %zu B, need %zu B) - prefill cold\n",
                         kv.frontier, kv.page_count, kv.qsa_index.size(),
                         qsa_index_page_bytes * static_cast<std::size_t>(kv.page_count));
            std::fflush(stderr);
            return std::nullopt;
        }
        if (qsa_sidecars && !qsa_index_model &&
            (!kv.qsa_index.empty() || kv.qsa_index_pages != 0)) {
            std::fprintf(stderr,
                         "[kvt] declined: payload carries QSA index planes for a model without "
                         "page-major QSA index (frontier=%u)\n",
                         kv.frontier);
            std::fflush(stderr);
            return std::nullopt;
        }
        if (qsa_stream_model) {
            const std::uint32_t want_blocks = (kv.frontier + 3U) / 4U;
            const std::size_t want_kv = qsa_stream->checkpoint_row_kv_bytes(want_blocks);
            const std::size_t want_index = qsa_stream->checkpoint_row_index_bytes(want_blocks);
            if (kv.qsa_stream_blocks != want_blocks || kv.qsa_stream_kv.size() != want_kv ||
                kv.qsa_stream_index.size() != want_index ||
                kv.qsa_stream_source_row >= qsa_stream->table_rows()) {
                std::fprintf(stderr,
                             "[kvt] declined: payload has no usable streamed-QSA KV/index "
                             "(frontier=%u want blocks=%u have=%u kv %zu/%zu index %zu/%zu) - "
                             "prefill cold\n",
                             kv.frontier, want_blocks, kv.qsa_stream_blocks,
                             kv.qsa_stream_kv.size(), want_kv, kv.qsa_stream_index.size(),
                             want_index);
                std::fflush(stderr);
                return std::nullopt;
            }
        }
        if (qsa_sidecars && !qsa_stream_runtime_active &&
            (kv.qsa_stream_blocks != 0 || !kv.qsa_stream_kv.empty() ||
             !kv.qsa_stream_index.empty())) {
            std::fprintf(stderr,
                         "[kvt] declined: payload carries streamed-QSA blocks for a non-streamed "
                         "cache (frontier=%u)\n",
                         kv.frontier);
            std::fflush(stderr);
            return std::nullopt;
        }
        const bool has_loop_payload =
            !kv.loop_kv_bytes.empty() || kv.loop_state != nullptr || kv.qsa_stream_rows != nullptr;
        if (plan.loop_key >= 2) {
            const std::size_t loop_extra =
                loop.loaded() && loop.active_passes >= 2
                    ? static_cast<std::size_t>(loop.active_passes - 1)
                    : 0U;
            bool loop_ok = has_loop_payload && loop_extra != 0 &&
                           kv.loop_kv_bytes.size() == loop_extra && kv.loop_state != nullptr &&
                           kv.loop_state->passes.size() == loop_extra &&
                           kv.loop_state->qsa_tails.size() == loop_extra;
            for (std::size_t pass = 0; loop_ok && pass < loop_extra; ++pass) {
                if (kv.loop_state->passes[pass].size() != state.image_bytes ||
                    kv.loop_state->qsa_tails[pass].size() != qsa_tail_slot_bytes) {
                    loop_ok = false;
                }
            }
            if (loop_ok && qsa_stream_model) {
                const std::uint32_t want_blocks = (kv.frontier + 3U) / 4U;
                loop_ok = kv.qsa_stream_rows != nullptr &&
                          kv.qsa_stream_rows->blocks == want_blocks &&
                          kv.qsa_stream_rows->kv.size() == loop_extra + 1U &&
                          kv.qsa_stream_rows->index.size() == loop_extra + 1U;
                for (std::size_t pass = 0; loop_ok && pass < loop_extra + 1U; ++pass) {
                    if (kv.qsa_stream_rows->kv[pass].size() !=
                            qsa_stream->checkpoint_row_kv_bytes(want_blocks) ||
                        kv.qsa_stream_rows->index[pass].size() !=
                            qsa_stream->checkpoint_row_index_bytes(want_blocks)) {
                        loop_ok = false;
                    }
                }
            } else if (loop_ok && kv.qsa_stream_rows != nullptr) {
                loop_ok = false;
            }
            if (!loop_ok) {
                std::fprintf(stderr,
                             "[kvt] declined: payload has no complete loop pass>=1 sidecar "
                             "(frontier=%u loop_key=%llu loop_passes=%zu payload_passes=%zu "
                             "state=%d rows=%d)\n",
                             kv.frontier, static_cast<unsigned long long>(plan.loop_key),
                             loop_extra, kv.loop_kv_bytes.size(), kv.loop_state ? 1 : 0,
                             kv.qsa_stream_rows ? 1 : 0);
                std::fflush(stderr);
                return std::nullopt;
            }
        } else if (has_loop_payload) {
            std::fprintf(stderr,
                         "[kvt] declined: loop payload offered to a T=1 request "
                         "(frontier=%u loop_key=%llu)\n",
                         kv.frontier, static_cast<unsigned long long>(plan.loop_key));
            std::fflush(stderr);
            return std::nullopt;
        }
        if (std::getenv("NINFER_TIER_HASH_PROBE") != nullptr) {
            const auto hash_of = [](const std::vector<std::byte>& bytes) {
                return core::tier_hash_bytes(
                    std::span<const std::byte>(bytes.data(), bytes.size()));
            };
            const std::uint64_t ple_hash =
                state.ple ? hash_of(state.ple->history) : 0ULL;
            std::fprintf(stderr,
                         "[tier-hash] load frontier=%u kv=%016llx state=%016llx "
                         "qsa=%016llx/%zu qsa_index=%016llx/%zu ple=%016llx/%zu "
                         "stream_kv=%016llx/%zu stream_index=%016llx/%zu\n",
                         kv.frontier, hash_of(kv.kv_bytes), hash_of(state.bytes),
                         hash_of(state.qsa_tail), state.qsa_tail.size(),
                         hash_of(kv.qsa_index), kv.qsa_index.size(), ple_hash,
                         state.ple ? state.ple->history.size() : 0U,
                         hash_of(kv.qsa_stream_kv), kv.qsa_stream_kv.size(),
                         hash_of(kv.qsa_stream_index), kv.qsa_stream_index.size());
            std::fflush(stderr);
            if (kv.loop_state) {
                const auto fold = [](std::uint64_t hash, const std::vector<std::byte>& bytes) {
                    for (const auto byte : bytes) {
                        hash ^= static_cast<unsigned char>(byte);
                        hash *= 1099511628211ULL;
                    }
                    return hash;
                };
                std::uint64_t kv_hash = 1469598103934665603ULL;
                for (const auto& run : kv.loop_kv_bytes) { kv_hash = fold(kv_hash, run); }
                std::uint64_t state_hash = 1469598103934665603ULL;
                std::uint64_t tail_hash = 1469598103934665603ULL;
                for (const auto& image : kv.loop_state->passes) {
                    state_hash = fold(state_hash, image);
                }
                for (const auto& tail : kv.loop_state->qsa_tails) {
                    tail_hash = fold(tail_hash, tail);
                }
                std::uint64_t skv_hash = 1469598103934665603ULL;
                std::uint64_t sidx_hash = 1469598103934665603ULL;
                if (kv.qsa_stream_rows) {
                    for (const auto& row : kv.qsa_stream_rows->kv) {
                        skv_hash = fold(skv_hash, row);
                    }
                    for (const auto& row : kv.qsa_stream_rows->index) {
                        sidx_hash = fold(sidx_hash, row);
                    }
                }
                std::fprintf(stderr,
                             "[tier-loop-hash] load frontier=%u passes=%zu kv=%016llx "
                             "state=%016llx tails=%016llx skv=%016llx sidx=%016llx\n",
                             kv.frontier, kv.loop_kv_bytes.size(),
                             static_cast<unsigned long long>(kv_hash),
                             static_cast<unsigned long long>(state_hash),
                             static_cast<unsigned long long>(tail_hash),
                             static_cast<unsigned long long>(skv_hash),
                             static_cast<unsigned long long>(sidx_hash));
                std::fflush(stderr);
            }
        }
        if (expected_frontier != 0 && kv.frontier != expected_frontier) {
            // The index entry and the block it names disagree: the note is stale (the block was
            // rewritten by a later capture of the same prompt). The digest evidence names a
            // frontier the payload does not cover, so this probe is skipped rather than trusted;
            // with no expected_frontier there is nothing to disagree with.
            std::fprintf(stderr,
                          "[kvt] prefix stale: note frontier=%u, block %016llx/%u holds %u\n",
                          expected_frontier, static_cast<unsigned long long>(key.hash), key.tokens,
                          kv.frontier);
            std::fflush(stderr);
            return std::nullopt;
        }
        // The run has to cover text this prompt actually has. A payload from a longer prompt would
        // make the request resume from tokens it never had.
        if (kv.frontier == 0 || kv.frontier > prompt_ids.size()) {
            if (error != nullptr) {
                *error = "payload covers " + std::to_string(kv.frontier) + " of " +
                         std::to_string(prompt_ids.size()) + " token(s)";
            }
            return std::nullopt;
        }
        // A payload that covers the whole prompt would put the request on the zero-suffix path,
        // which samples its first token from the checkpoint's tail hidden. The tier payload has
        // no tail hidden (the state image is the recurrent state, not the last activation), so
        // such an import would bind and then die at "zero-suffix reuse has no target tail
        // hidden". Refusing here turns that failure into an ordinary cold prefill, which by
        // construction reproduces the cold run.
        if (kv.frontier == prompt_ids.size()) {
            if (error != nullptr) {
                *error = "payload covers the whole prompt; a tier image carries no tail hidden";
            }
            return std::nullopt;
        }
        // And its pages have to be this process's pages. A directory left behind by another layout
        // would be copied in at the wrong stride; the import's size check only fires when the
        // extent is too small, and a narrower page would slip through.
        if (want.kv_page_bytes != 0 && kv.page_bytes != want.kv_page_bytes) {
            if (error != nullptr) {
                *error = "payload page is " + std::to_string(kv.page_bytes) + " B, this layout uses " +
                         std::to_string(want.kv_page_bytes) + " B";
            }
            return std::nullopt;
        }
        // Refuse only when the import cannot be paid for at all. A reserve on top of that was
        // tried and is the wrong lever here: at this engine's 32-page pool it rejected a 10-page
        // import with 10 free, which is the exact case this tier exists for. Pressure after the
        // import (the request needing its next page) is handled where it already was, by the
        // engine's reclaim before a unit, and a reclaim that cannot proceed shows up as a binding
        // shortage instead of a silent cold run.
        if (const auto headroom = checkpoint_pool_headroom();
            headroom.capacity_pages != 0 && headroom.available_pages < kv.page_count) {
            if (error != nullptr) {
                *error = "needs " + std::to_string(kv.page_count) + " page(s); " +
                         std::to_string(headroom.available_pages) + " of " +
                         std::to_string(headroom.capacity_pages) + " free";
            }
            return std::nullopt;
        }
        // The tier stores the state image as one blob; the import splits it and checks the
        // fingerprint against the layout this process has. A bare image is exactly what it
        // expects here.
        std::vector<std::string> shards{
            std::string(reinterpret_cast<const char*>(state.bytes.data()), state.bytes.size())};
        std::string why;
        auto source = import_checkpoint_source_current_layout(kv, shards, &why, /*pin_pages=*/false);
        if (!source) {
            if (error != nullptr) { *error = std::move(why); }
            return std::nullopt;
        }
        if (ple_model) {
            // Carried by value (shared_ptr) from the decoded payload; binding imports this into
            // the destination lane's PLE slot before the first forward pass.
            source->ple = state.ple;
        }
        if (qsa_model) {
            source->qsa_tail = std::move(state.qsa_tail);
        }
        if (qsa_index_model) {
            // The imported KV pages are brand-new physical pages: the page-major QSA index planes
            // travel in the payload in logical page order, so map each logical page to the
            // physical page the import gave it and write the plane there.
            std::vector<std::int32_t> physical;
            physical.reserve(kv.page_count);
            for (std::uint32_t index = 0; index < kv.page_count; ++index) {
                const auto logical = text_kv_addresses->logical_page(*source->text, index);
                physical.push_back(text_kv_pages->physical_pool().page_index(
                    text_kv_pages->physical(logical)));
            }
            decoder->text_kv.copy_qsa_index_pages_from(physical, kv.qsa_index.data(),
                                                      device.transfer_stream);
            if (cudaStreamSynchronize(device.transfer_stream) != cudaSuccess) {
                throw std::runtime_error("tier QSA index restore copy failed");
            }
        }
        if (qsa_stream_model) {
            source->qsa_stream_kv = std::move(kv.qsa_stream_kv);
            source->qsa_stream_index = std::move(kv.qsa_stream_index);
            source->qsa_stream_blocks = kv.qsa_stream_blocks;
            source->qsa_stream_source_row = kv.qsa_stream_source_row;
        }
        if (plan.loop_key >= 2) {
            source->qsa_stream_rows = kv.qsa_stream_rows;
            source->loop_state      = kv.loop_state;
            // source->loop_passes was filled by import_checkpoint_source (pass>=1 KV runs).
        }
        std::fprintf(stderr,
                     "[kvt] reopened key=%016llx/%u frontier=%u pages=%u bytes=%zu%s%s%s%s\n",
                     static_cast<unsigned long long>(key.hash), key.tokens, kv.frontier,
                     kv.page_count, kv.kv_bytes.size(), ple_model ? " ple=1" : "",
                     qsa_model ? " qsa_tail=1" : "", qsa_index_model ? " qsa_index=1" : "",
                     qsa_stream_model ? " qsa_stream=1" : "");
        std::fflush(stderr);
        return source;
    };
    const auto key = core::KvBlockKey{core::kv_hash_tokens_loop(prompt_ids, plan.loop_key),
                                      static_cast<std::uint32_t>(prompt_ids.size())};
    // Printed before the lookup, not after: a key that does not match the one a store named is a
    // different problem from a directory that has nothing, and only this line tells them apart.
    std::fprintf(stderr, "[kvt] lookup key=%016llx/%u\n",
                 static_cast<unsigned long long>(key.hash), key.tokens);
    std::fflush(stderr);
    // port (sm_89): Q54's prefix index, read side. The whole-prompt key stays the FIRST attempt:
    // a hit on it is byte-identical to the pre-index behaviour. Only a miss walks the notes, and
    // the walk is longest frontier first, so a longer request consumes the deepest cached point
    // it actually shares. The digests were computed once at plan time (one per frontier), so a
    // probe is a lookup, not a rehash; the number of probes is bounded by the stored notes.
    if (auto source = open_block(key, 0)) { return source; }
    if (error != nullptr && !error->empty()) { return std::nullopt; }
    struct PrefixCandidate {
        std::uint32_t frontier;
        std::uint32_t block_tokens;
        std::uint64_t block_hash;
        std::uint64_t digest_a;
        std::uint64_t digest_b;
    };
    // Probes stay proportional to the index, and the index to the distinct stored prompts: a
    // tier fed by a shared corpus accumulates entries, and the cap keeps one directory from
    // turning every cold request into a directory scan. Longest first, so the cap only ever
    // trims shorter (less valuable) candidates.
    constexpr std::size_t kMaximumTierPrefixProbes = 64;
    std::vector<PrefixCandidate> candidates;
    for (const auto& note : kv_tier->prefix_notes()) {
        ninfer::core::fingerprint::CheckpointFingerprint have;
        const std::string bytes(reinterpret_cast<const char*>(note.fingerprint.data()),
                                note.fingerprint.size());
        if (!ninfer::core::fingerprint::decode(bytes, have)) { continue; }
        std::string difference;
        if (!ninfer::core::fingerprint::matches_state(have, want, difference) ||
            have.kv_page_bytes != want.kv_page_bytes) {
            continue;
        }
        // The identity tag is what checkpoint_matches compares in-process; the tier entry gets
        // the same gate so a note from another engine configuration never costs a payload read.
        if (note.identity_tag != plan.prefix_identity_tag) { continue; }
        if (note.loop_key != plan.loop_key) { continue; }
        if (note.frontier == 0 || note.frontier > prompt_ids.size()) { continue; }
        const PrefixCandidate candidate{note.frontier, note.block_tokens, note.block_hash,
                                        note.digest_a, note.digest_b};
        if (std::none_of(candidates.begin(), candidates.end(), [&](const auto& existing) {
                return existing.frontier == candidate.frontier &&
                       existing.block_hash == candidate.block_hash &&
                       existing.block_tokens == candidate.block_tokens &&
                       existing.digest_a == candidate.digest_a &&
                       existing.digest_b == candidate.digest_b;
            })) {
            candidates.push_back(candidate);
        }
    }
    std::sort(candidates.begin(), candidates.end(),
              [](const PrefixCandidate& left, const PrefixCandidate& right) {
                  return left.frontier > right.frontier;
              });
    if (candidates.size() > kMaximumTierPrefixProbes) { candidates.resize(kMaximumTierPrefixProbes); }
    std::size_t probed = 0;
    for (const auto& candidate : candidates) {
        if (candidate.frontier > plan.prefix_digests.size()) { continue; }
        const auto digest = plan.prefix_digests.at(candidate.frontier);
        if (digest[0] != candidate.digest_a || digest[1] != candidate.digest_b) { continue; }
        ++probed;
        std::fprintf(stderr, "[kvt] prefix probe frontier=%u block=%016llx/%u\n",
                     candidate.frontier, static_cast<unsigned long long>(candidate.block_hash),
                     candidate.block_tokens);
        std::fflush(stderr);
        // Digest evidence at this frontier exists, so the import below either lands (and the
        // request prefills only the suffix) or the tier's refusal is a refusal - not a miss.
        if (auto source = open_block({candidate.block_hash, candidate.block_tokens},
                                     candidate.frontier)) {
            std::fprintf(stderr,
                          "[kvt] prefix hit frontier=%u of %zu token(s), probe %zu of %zu "
                          "candidate(s), %zu prefill token(s) saved\n",
                          candidate.frontier, prompt_ids.size(), probed, candidates.size(),
                          prompt_ids.size() - candidate.frontier);
            std::fflush(stderr);
            return source;
        }
        if (error != nullptr && !error->empty()) { return std::nullopt; }
    }
    std::fprintf(stderr, "[kvt] miss key=%016llx/%u (%zu candidate(s), %zu probed)\n",
                 static_cast<unsigned long long>(key.hash), key.tokens, candidates.size(), probed);
    std::fflush(stderr);
    return std::nullopt;
}

bool ProgramImpl::resize_state_image_slots(std::uint32_t target_base_slots) {
    if (!state_slot_major_arena || !state_images || !state_store) {
        throw std::logic_error("state image slot resize requires the default slot-major path");
    }
    const auto& layout = state_slot_major_arena->layout();
    const std::uint32_t passes = layout.loop_passes == 0 ? 1U : layout.loop_passes;
    if (target_base_slots == 0 || target_base_slots > layout.max_base_slots ||
        target_base_slots > state_store->max_device_capacity()) {
        throw std::out_of_range("state image target base slots are out of range");
    }
    const std::uint32_t current_total = static_cast<std::uint32_t>(state_images->slot_count());
    if (current_total % passes != 0) {
        throw std::logic_error("state image active slots are not divisible by loop passes");
    }
    const std::uint32_t current_base = current_total / passes;
    const std::uint32_t target_total = target_base_slots * passes;
    if (target_total == current_total) { return true; }
    if (target_total > current_total) {
        const std::size_t want =
            static_cast<std::size_t>(target_total - current_total) * layout.slot_bytes;
        const std::size_t mapped = state_slot_major_arena->grow_to(target_total);
        if (mapped != want) {
            throw std::runtime_error("state image VMM grow did not map the requested tail");
        }
        state_images->set_active_slots(target_total);
        for (std::uint32_t slot = current_total; slot < target_total; ++slot) {
            state_images->zero_slot(static_cast<std::int32_t>(slot), nullptr);
        }
        if (!state_store->grow_device_slots(target_base_slots)) {
            throw std::runtime_error("state image store could not grow its free slot budget");
        }
        cudaDeviceSynchronize();
        std::fprintf(stderr,
                     "[state-slot-major] manual grow base=%u->%u active=%u->%u mapped=%.1f MiB "
                     "active_slots=%u/%u total_mapped=%.1f MiB (task-102/R3 real VMM mapped)\n",
                     current_base, target_base_slots, current_total, target_total,
                     static_cast<double>(mapped) / (1024.0 * 1024.0), target_total,
                     layout.max_slots,
                     static_cast<double>(target_total) *
                         static_cast<double>(layout.slot_bytes) / (1024.0 * 1024.0));
        std::fflush(stderr);
        return true;
    }
    if (!state_store->can_shrink_device_slots(target_base_slots)) {
        throw std::logic_error("state image store tail slots are not all free/pin-free");
    }
    if (!state_store->shrink_device_slots(target_base_slots)) {
        throw std::runtime_error("state image store shrink failed unexpectedly");
    }
    state_images->set_active_slots(target_total);
    const std::size_t released = state_slot_major_arena->shrink_to(target_total);
    const std::size_t want =
        static_cast<std::size_t>(current_total - target_total) * layout.slot_bytes;
    if (released != want) {
        throw std::runtime_error("state image VMM shrink did not release the requested tail");
    }
    cudaDeviceSynchronize();
    std::fprintf(stderr,
                 "[state-slot-major] manual shrink base=%u->%u active=%u->%u released=%.1f MiB "
                 "active_slots=%u/%u total_mapped=%.1f MiB (task-102/R3 real VMM mapped)\n",
                 current_base, target_base_slots, current_total, target_total,
                 static_cast<double>(released) / (1024.0 * 1024.0), target_total,
                 layout.max_slots,
                 static_cast<double>(target_total) *
                     static_cast<double>(layout.slot_bytes) / (1024.0 * 1024.0));
    std::fflush(stderr);
    return true;
}

bool ProgramImpl::state_image_elastic_enabled() const noexcept {
    return state_slot_major_arena != nullptr && state_images != nullptr && state_store != nullptr;
}

std::uint32_t ProgramImpl::state_image_active_base_slots() const noexcept {
    if (!state_images || !state_slot_major_arena) {
        ninfer::note_dynamic_state_lanes(0U);
        return 0U;
    }
    const auto passes = state_slot_major_arena->layout().loop_passes;
    const auto active =
        passes == 0 ? 0U : static_cast<std::uint32_t>(state_images->slot_count()) / passes;
    ninfer::note_dynamic_state_lanes(active);
    return active;
}

std::uint32_t ProgramImpl::state_image_max_base_slots() const noexcept {
    return state_slot_major_arena ? state_slot_major_arena->layout().max_base_slots : 0U;
}

std::uint64_t ProgramImpl::state_image_bytes_per_base_slot() const noexcept {
    if (!state_slot_major_arena) { return 0U; }
    const auto& layout = state_slot_major_arena->layout();
    const auto passes = layout.loop_passes == 0 ? 1U : layout.loop_passes;
    return static_cast<std::uint64_t>(layout.slot_bytes) * passes;
}

std::uint64_t ProgramImpl::state_image_shard_staging_bytes() const noexcept {
    if (!state_slot_major_arena) { return 0U; }
    return static_cast<std::uint64_t>(state_slot_major_arena->layout().slot_bytes);
}

bool ProgramImpl::state_image_slots_shrinkable(std::uint32_t target_base_slots) const noexcept {
    return state_store && state_store->can_shrink_device_slots(target_base_slots);
}

std::uint32_t ProgramImpl::drop_checkpoint_state_image_device_replicas(
    std::uint32_t wanted) noexcept {
    if (!state_store) { return 0U; }
    const std::uint32_t dropped = state_store->drop_checkpoint_device_replicas(wanted);
    if (state_replica_probe_enabled()) {
        log_state_replicas("drop-host-backed-device-replica", dropped,
                           state_store->replica_counts());
    }
    return dropped;
}

std::uint32_t ProgramImpl::state_image_droppable_checkpoint_device_replicas() const noexcept {
    return state_store ? state_store->droppable_checkpoint_device_replicas() : 0U;
}

StateReplicaCounts ProgramImpl::state_replica_counts() const noexcept {
    return state_store ? state_store->replica_counts() : StateReplicaCounts{};
}

std::uint32_t ProgramImpl::drop_unreferenced_device_only_state_checkpoints_below(
    std::uint32_t slot_limit, std::uint32_t wanted) noexcept {
    if (!state_store || slot_limit == 0) { return 0U; }
    std::uint32_t dropped = 0U;
    for (std::uint32_t index = 0; index < checkpoints.size(); ++index) {
        if (!checkpoints[index].value) { continue; }
        const StateImageHandle state = checkpoints[index].value->state;
        if (!state_store->valid(state)) { continue; }
        // Multiple checkpoint records (e.g. the capture points of one group) can share the
        // same DeviceOnly state image. They are all unreferenced only when the store's owner
        // count equals the number of records sharing it; drop the whole group together so
        // the last owner release actually frees the Device slot. Partial groups are skipped.
        bool first = true;
        for (std::uint32_t prior = 0; prior < index; ++prior) {
            if (checkpoints[prior].value &&
                checkpoints[prior].value->state == state) {
                first = false;
                break;
            }
        }
        if (!first) { continue; }
        std::uint32_t owners = 0U;
        bool all_unpinned = true;
        std::vector<CheckpointHandle> group;
        for (std::uint32_t other = index; other < checkpoints.size(); ++other) {
            const CheckpointSlot& slot = checkpoints[other];
            if (!slot.value || !(slot.value->state == state)) { continue; }
            ++owners;
            if (slot.pins != 0) { all_unpinned = false; }
            group.push_back(CheckpointHandle{this, other, slot.generation});
        }
        if (!all_unpinned || dropped + owners > wanted) { continue; }
        if (!state_store->unreferenced_device_only_checkpoint(state, owners)) { continue; }
        try {
            const auto physical = state_store->physical_slot(state);
            if (physical < 0 ||
                static_cast<std::uint32_t>(physical) >= slot_limit) {
                continue;
            }
        } catch (...) {
            continue;
        }
        for (const CheckpointHandle handle : group) {
            if (release_checkpoint(handle)) { ++dropped; }
        }
    }
    if (state_replica_probe_enabled()) {
        log_state_replicas("drop-unreferenced-device-only-checkpoints", dropped,
                           state_store->replica_counts());
    }
    return dropped;
}

std::uint32_t ProgramImpl::drop_unreferenced_device_only_state_checkpoints(
    std::uint32_t wanted) noexcept {
    return drop_unreferenced_device_only_state_checkpoints_below(
        std::numeric_limits<std::uint32_t>::max(), wanted);
}

std::uint32_t ProgramImpl::evict_unreferenced_state_checkpoints_for_lowest_slot() noexcept {
    if (!state_store) { return 0U; }
    std::uint32_t host_dropped = 0U;
    std::uint32_t device_only_dropped = 0U;
    // Repeat because evicting a low checkpoint lowers the first free slot and can expose more
    // stale low checkpoints. Never touch an active lane, a live reader, or a pinned entry.
    for (int round = 0; round < 64; ++round) {
        const auto lowest_free = state_store->lowest_free_device_slot();
        const std::uint32_t limit =
            lowest_free ? *lowest_free : state_store->device_capacity();
        if (limit == 0) { break; }
        const std::uint32_t host = state_store->drop_checkpoint_device_replicas_below(
            limit, std::numeric_limits<std::uint32_t>::max());
        const std::uint32_t device_only =
            drop_unreferenced_device_only_state_checkpoints_below(
                limit, std::numeric_limits<std::uint32_t>::max());
        host_dropped += host;
        device_only_dropped += device_only;
        if (host == 0 && device_only == 0) { break; }
    }
    if (host_dropped != 0U || device_only_dropped != 0U) {
        const auto lowest_free = state_store->lowest_free_device_slot();
        // task-35: the per-call drop counts now travel with the current replica occupancy and
        // the cumulative drop totals, so "did the redundant host-backed copy go away?" is
        // readable from the same line. Existing fields keep their meaning and order.
        const StateReplicaCounts counts = state_store->replica_counts();
        std::fprintf(stderr,
                     "[state-slot-major] active low-slot cleanup: dropped %u host-backed "
                     "checkpoint device replica(s), %u unreferenced DeviceOnly checkpoint(s) "
                     "(prefix cache entries may be dropped); lowest_free_base_slot=%d | "
                     "replicas active_device=%u host_backed=%u droppable_host_backed=%u "
                     "device_only=%u unreferenced_device_only=%u host_only=%u | dropped_total "
                     "host_backed_device=%llu device_only_records=%llu\n",
                     host_dropped, device_only_dropped,
                     lowest_free ? static_cast<int>(*lowest_free) : -1,
                     counts.active_device_states, counts.host_backed_checkpoints,
                     counts.droppable_host_backed_checkpoints, counts.device_only_checkpoints,
                     counts.unreferenced_device_only_checkpoints, counts.host_only_checkpoints,
                     static_cast<unsigned long long>(counts.host_backed_device_replicas_dropped),
                     static_cast<unsigned long long>(
                         counts.device_only_checkpoint_records_dropped));
        std::fflush(stderr);
    } else if (state_replica_probe_enabled()) {
        log_state_replicas("active-low-slot-cleanup", 0U, state_store->replica_counts());
    }
    return host_dropped + device_only_dropped;
}

std::string ProgramImpl::state_image_tail_occupancy_text(
    std::uint32_t target_base_slots) const {
    if (!state_store) { return "active_lane=0 host_backed=0 host_droppable=0 device_only=0 "
                               "device_only_unreferenced=0 other=0"; }
    const auto occupancy =
        state_store->tail_occupancy_at_or_above(target_base_slots);
    char buffer[256];
    std::snprintf(
        buffer, sizeof(buffer),
        "active_lane=%u host_backed=%u host_droppable=%u device_only=%u "
        "device_only_unreferenced=%u other=%u",
        occupancy.active_state_slots, occupancy.host_backed_checkpoints,
        occupancy.host_backed_droppable, occupancy.device_only_checkpoints,
        occupancy.device_only_unreferenced_checkpoints, occupancy.reserved_or_other);
    return buffer;
}

bool ProgramImpl::state_image_recapture_slot_available() const noexcept {
    if (!state_store) { return true; }
    return execution::state_image_recapture_can_reserve(
        state_store->device_occupied(), state_store->device_capacity(),
        state_store->droppable_checkpoint_device_replicas());
}

std::uint32_t ProgramImpl::state_image_device_occupied_base_slots() const noexcept {
    return state_store ? state_store->device_occupied() : 0U;
}

bool ProgramImpl::state_image_active_resize_preserves_decode_graphs() const noexcept {
    if (!state_slot_major_arena) { return true; }
    if (state_slot_major_arena->layout().loop_passes <= 1U) { return true; }
    // With more than one loop pass the kernels derive pass p's state slot as
    // base + p * active_base_slots, so changing active_base_slots while pass>=1 state is live
    // would move every live state image. The stock T=1 bypass never executes pass>=1 state, so
    // active-safe resize is valid there (pass0 base slots are unchanged). Loop-active runs keep
    // the idle-only path until them.
    const auto& adapter = ninfer::loop::loop_adapter();
    return !adapter.loaded() || ninfer::loop::loop_adapter_bypass();
}

ninfer::runtime::SsdStoreStats ProgramImpl::ssd_spill_stats() const {
    ninfer::runtime::SsdStoreStats out = ssd_spill_plan_info_;
    if (!host_kv_extents) {
        out.enabled = false;
        out.file_created = false;
        out.logical_capacity_bytes = 0;
        out.allocated_bytes = 0;
        out.written_bytes = 0;
        return out;
    }
    if (KVSpillFile* file = host_kv_extents->spill_file()) {
        out.enabled = true;
        out.file_created = true;
        out.sparse = file->sparse();
        out.growth_mode = file->sparse()
                              ? ninfer::runtime::SsdGrowthMode::sparse_file
                              : (out.growth_mode == ninfer::runtime::SsdGrowthMode::lazy_fixed
                                     ? ninfer::runtime::SsdGrowthMode::lazy_fixed
                                     : ninfer::runtime::SsdGrowthMode::fixed_on_create);
        out.logical_capacity_bytes = static_cast<std::uint64_t>(file->capacity_extents()) *
                                     static_cast<std::uint64_t>(file->extent_bytes());
        out.allocated_bytes = file->allocated_bytes();
        out.written_bytes = static_cast<std::uint64_t>(file->spilled_bytes());
        out.refusal_count = file->grow_refusals();
        if (file->last_growth_reason() != ninfer::runtime::SsdReason::none) {
            out.refusal = file->last_growth_reason();
        }
        if (out.path.empty()) { out.path = file->path().string(); }
    } else {
        out.enabled = host_kv_extents->spill_configured();
        out.file_created = false;
        if (host_kv_extents->auto_spill_failed()) {
            out.refusal = ninfer::runtime::SsdReason::free_low;
        }
        out.logical_capacity_bytes =
            out.enabled ? static_cast<std::uint64_t>(host_kv_extents->auto_spill_capacity_bytes())
                        : 0;
        out.allocated_bytes = 0;
        out.written_bytes = 0;
    }
    return out;
}

ninfer::runtime::SsdTierStats ProgramImpl::ssd_tier_stats() const {
    ninfer::runtime::SsdTierStats out;
    out.headroom_bytes = ninfer::runtime::kSsdTierHeadroomBytes;
    out.spill = ssd_spill_stats();
    if (decoder != nullptr) {
        if (auto* qsa = decoder->text_kv.qsa_stream_runtime();
            qsa != nullptr && qsa->enabled()) {
            out.qsa = qsa->ssd_stats();
            out.counters = qsa->ssd_counters();
        }
    }
    if (!out.qsa.dir.empty() &&
        (out.qsa.enabled || out.qsa.logical_capacity_bytes != 0)) {
        out.dir = out.qsa.dir;
        out.dir_source = out.qsa.dir_source;
        out.free_known = out.qsa.free_known;
        out.free_bytes = out.qsa.free_bytes;
    } else if (!out.spill.dir.empty()) {
        out.dir = out.spill.dir;
        out.dir_source = out.spill.dir_source;
        out.free_known = out.spill.free_known;
        out.free_bytes = out.spill.free_bytes;
    }
    out.usable_bytes = out.free_known && out.free_bytes > out.headroom_bytes
                           ? out.free_bytes - out.headroom_bytes
                           : 0;
    if (host_kv_extents) {
        if (KVSpillFile* file = host_kv_extents->spill_file()) {
            out.counters.spill_writes = file->write_count();
            out.counters.kv_restored = static_cast<std::uint64_t>(file->restored_bytes());
            out.counters.spill_grow_refusals = file->grow_refusals();
        }
    }
    const ninfer::runtime::SsdTierGcSummary& gc = ninfer::runtime::ssd_tier_gc_last_summary();
    if (gc.executed) {
        out.stale_files = gc.stale_files;
        out.stale_bytes = gc.stale_bytes;
        out.owner_unknown_files = gc.owner_unknown_files;
        out.gc_live_files = gc.live_files;
    }
    out.counters.gc_removed_files = gc.removed_files;
    out.counters.gc_removed_bytes = gc.removed_bytes;
    out.counters.gc_quarantined_files = gc.quarantined_files;
    out.counters.gc_quarantined_bytes = gc.quarantined_bytes;
    return out;
}

} // namespace ninfer::models::text_arch::detail
