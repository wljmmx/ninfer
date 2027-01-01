#include "models/common/text_arch/execution/layer_capture.h"
#include "models/common/text_arch/execution/tier0_vocab.h"
#include "models/common/text_arch/execution/capture_row_policy.h"
#include "models/common/text_arch/execution/ffn.h"
#include "models/common/text_arch/execution/expert_stream.h"
#include "models/common/text_arch/execution/step_gate.h"
#include "models/common/ple.h"
#include "models/common/ple_scratch.h"
#include "models/common/text_arch/program/program_impl.h"
#include "models/common/text_arch/program/context_work.h"
#include "models/common/text_arch/program/execution_context.h"
#include "models/common/text_arch/program/planning/graph_profiles.h"
#include "models/common/text_arch/state/qsa_stream_runtime.h"
#include "ops/loop/loop_adapter.hpp"
#include "core/nvtx.h"
#include "core/device.h"
#include "runtime/engine/host_arena_budget.h"
#include "runtime/engine/tier_budget.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#include <intrin.h>
#endif

namespace ninfer::models::text_arch::detail {

namespace {

double warm_ms() {
    static const auto t0 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
        .count();
}

void validate_graph_profiles(const std::vector<GraphExecutionProfile>& profiles,
                             std::uint32_t max_frontier, const char* label);

void validate_graph_profiles(const std::vector<GraphExecutionProfile>& profiles,
                             std::uint32_t max_frontier, const char* label) {
    if (profiles.empty() || profiles.front().min != 0 || profiles.back().max != max_frontier) {
        throw std::logic_error(std::string(label) + " CUDA Graph coverage has invalid endpoints");
    }
    for (std::size_t i = 0; i < profiles.size(); ++i) {
        if (profiles[i].min > profiles[i].max ||
            (i != 0 && profiles[i].min != profiles[i - 1].max + 1)) {
            throw std::logic_error(std::string(label) + " CUDA Graph coverage has a gap");
        }
    }
}

// DFlash2's eager warm runs the host-fed seat doorbells as a dry run. While it runs, the seat
// uploader must acknowledge doorbells without submitting CUDA API calls; the engine is required to
// be idle for the whole graph-preparation call.
struct ScopedWarmDryRun {
    ScopedWarmDryRun() { set_warm_dry_run(true); }
    ~ScopedWarmDryRun() { set_warm_dry_run(false); }
    ScopedWarmDryRun(const ScopedWarmDryRun&)            = delete;
    ScopedWarmDryRun& operator=(const ScopedWarmDryRun&) = delete;
};

// WDDM must not block the main thread in cudaStreamSynchronize while an eager warm body is still
// waiting on the host seat-upload service. Poll the stream so the upload thread and WDDM worker
// keep running.
void wait_warm_stream(cudaStream_t stream) {
    unsigned spins = 0;
    for (;;) {
        const cudaError_t status = cudaStreamQuery(stream);
        if (status == cudaSuccess) { return; }
        if (status != cudaErrorNotReady) {
            throw std::runtime_error(std::string("warm graph cudaStreamQuery failed: ") +
                                     cudaGetErrorString(status));
        }
        // Same Windows timer-tick hazard as wait_decode_stream (Strata 0.2.41 28e603d6e).
#if defined(_WIN32)
        if (++spins < 4096) {
            _mm_pause();
        } else {
            std::this_thread::yield();
        }
#else
        (void) spins;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
#endif
    }
}

// task-36 (#8817): WDDM graph-instantiate admission for ProgramImpl. When free VRAM is below
// 192 MiB, release older graph families (a missing family is a safe eager fallback: decode checks
// covers() before selecting) before cudaGraphInstantiate. The family being instantiated is never
// evicted. The gate is installed for the duration of instantiate_graph_family() only.
struct WddmGraphAdmissionContext {
    ProgramImpl*             impl   = nullptr;
    const DecodeGraphFamily* active = nullptr;
};

bool evict_graph_family_for_wddm(DecodeGraphFamily& family, const char* name,
                                 std::uint64_t& free_bytes) {
    if (family.topologies.empty() && family.profiles.empty()) { return false; }
    family.topologies.clear();
    for (auto& profile : family.profiles) { profile.definition.reset(); }
    family.profiles.clear();
    std::size_t free_after = 0, total = 0;
    if (cudaMemGetInfo(&free_after, &total) == cudaSuccess) {
        free_bytes = static_cast<std::uint64_t>(free_after);
    } else {
        (void)cudaGetLastError();
    }
    std::fprintf(stderr,
                 "[graph] wddm admission: evicted older %s graph family; free=%llu MiB\n", name,
                 static_cast<unsigned long long>(free_bytes >> 20));
    std::fflush(stderr);
    // task-58: actual eviction event for /control/state.tiers.policy.fallbacks.
    ninfer::runtime::tier_policy_events::note_graph_family_evicted();
    return true;
}

bool wddm_graph_admission_gate(void* raw_context, std::uint64_t free_bytes) {
#if defined(_WIN32)
    auto* context = static_cast<WddmGraphAdmissionContext*>(raw_context);
    if (context == nullptr || context->impl == nullptr) { return false; }
    if (cudaDeviceSynchronize() != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    ProgramImpl* impl    = context->impl;
    bool         evicted = false;
    const auto evict_until_safe = [&](DecodeGraphFamily& family, const char* name) {
        if (&family == context->active ||
            free_bytes >= ninfer::runtime::kWddmGraphEvictFloorBytes) {
            return;
        }
        if (evict_graph_family_for_wddm(family, name, free_bytes)) { evicted = true; }
    };
    // Fallback family first, then older speculative families; the active family is protected.
    evict_until_safe(impl->ordinary_graphs, "ordinary");
    evict_until_safe(impl->speculative_round_tier0_graphs, "speculative tier0 round");
    if (impl->speculative_round_tier0_graphs.profiles.empty()) {
        impl->speculative_round_tier0_source = nullptr;
        impl->speculative_round_tier0_rows   = 0;
    }
    evict_until_safe(impl->speculative_forward_graphs, "speculative forward");
    evict_until_safe(impl->speculative_finish_graphs, "speculative finish");
    evict_until_safe(impl->speculative_round_graphs, "speculative round");
    return evicted;
#else
    (void)raw_context;
    (void)free_bytes;
    return false;
#endif
}

void instantiate_graph_family(DecodeGraphFamily& family, const char* label, DeviceContext& device) {
    if (family.profiles.empty()) {
        throw std::logic_error(std::string(label) + " CUDA Graph family has no profiles");
    }

    for (std::size_t i = 0; i < family.profiles.size(); ++i) {
        DecodeGraphProfile& profile = family.profiles[i];
        if (!profile.definition.ready()) {
            throw std::logic_error(std::string(label) + " CUDA Graph definition is empty");
        }
        const auto existing =
            std::find_if(family.topologies.begin(), family.topologies.end(),
                         [&](const DecodeGraphTopology& topology) {
                             return topology.topology_class == profile.topology_class;
                         });
        if (existing != family.topologies.end()) { continue; }

        family.topologies.emplace_back();
        DecodeGraphTopology& topology = family.topologies.back();
        topology.topology_class       = profile.topology_class;
        if (std::getenv("NINFER_GRAPH_INSTANTIATE_TRACE") != nullptr) {
            std::fprintf(stderr, "[graph-instantiate] %s profile=%zu batch=%u topology_class=%u\n",
                         label, i, profile.batch_size, profile.topology_class);
            std::fflush(stderr);
        }
        topology.executable.instantiate(profile.definition);
        topology.installed_profile = i;
    }

    const auto install_and_upload = [&](DecodeGraphTopology& topology, std::size_t profile_index) {
        DecodeGraphProfile& profile = family.profiles[profile_index];
        if (topology.installed_profile != profile_index) {
            try {
                topology.executable.update(profile.definition);
            } catch (const std::exception& error) {
                (void)cudaGetLastError();  // cudaGraphExecUpdate latches its failure
                // The CUDA graph update API can reject a parameter difference it cannot patch
                // (observed intermittently on the captured verify body's memcpy nodes). Fall back
                // to a fresh executable for this profile; keeping only one executable per topology
                // still bounds graph memory.
                if (std::getenv("NINFER_GRAPH_TRACE") != nullptr) {
                    std::fprintf(stderr,
                                 "[graph-update] %s profile=%zu fallback to instantiate: %s\n",
                                 label, profile_index, error.what());
                    std::fflush(stderr);
                }
                topology.executable.reset();
                topology.executable.instantiate(profile.definition);
            }
            topology.installed_profile = profile_index;
        }
        topology.executable.upload(device.stream);
        device.synchronize();
    };

    for (DecodeGraphTopology& topology : family.topologies) {
        std::optional<std::size_t> first_profile;
        for (std::size_t i = 0; i < family.profiles.size(); ++i) {
            if (family.profiles[i].topology_class == topology.topology_class) {
                if (!first_profile) {
                    first_profile = i;
                    install_and_upload(topology, i);

                    continue;
                }
                install_and_upload(topology, i);
            }
        }
        if (!first_profile) {
            throw std::logic_error(std::string(label) + " CUDA Graph topology has no definitions");
        }
        if (topology.installed_profile != *first_profile) {
            install_and_upload(topology, *first_profile);
        }
    }
}

} // namespace

DecodeGraphProfile& DecodeGraphFamily::select(std::uint32_t batch_size, std::uint32_t frontier) {
    const auto it =
        std::find_if(profiles.begin(), profiles.end(), [&](const DecodeGraphProfile& p) {
            return p.batch_size == batch_size && p.min_execution_frontier <= frontier &&
                   frontier <= p.max_execution_frontier;
        });
    if (it == profiles.end()) {
        throw std::logic_error("CUDA Graph profile coverage is incomplete");
    }
    return *it;
}

DecodeGraphExecutable& DecodeGraphFamily::install(DecodeGraphProfile& profile) {
    const auto it =
        std::find_if(topologies.begin(), topologies.end(), [&](const DecodeGraphTopology& t) {
            return t.topology_class == profile.topology_class;
        });
    if (it == topologies.end()) { throw std::logic_error("CUDA Graph topology is unavailable"); }
    const auto index = static_cast<std::size_t>(&profile - profiles.data());
    if (it->installed_profile != index) {
        try {
            it->executable.update(profile.definition);
        } catch (const std::exception& error) {
            (void)cudaGetLastError();  // cudaGraphExecUpdate latches its failure
            if (std::getenv("NINFER_GRAPH_TRACE") != nullptr) {
                std::fprintf(stderr,
                             "[graph-update] runtime profile=%zu fallback to instantiate: %s\n",
                             index, error.what());
                std::fflush(stderr);
            }
            it->executable.reset();
            it->executable.instantiate(profile.definition);
        }
        it->installed_profile = index;
    }
    return it->executable;
}

void ProgramImpl::prepare_graphs() {
    if (!use_cuda_graph) { return; }
    nvtx::ScopedRange prepare_range(nvtx::Name::CudaGraphPrepare, nvtx::Category::Graph);
    // Capture bakes the schedule selected by the global adapter state. A runtime depth or bypass
    // change must release these graphs before another request can select one; this log is the
    // capture-side record of the exact schedule each family below is built for.
    const auto& loop = ninfer::loop::loop_adapter();
    const bool loop_loaded = loop.loaded();
    const bool loop_bypass = loop_loaded && ninfer::loop::loop_adapter_bypass();
    const bool loop_active = loop_loaded && !loop_bypass;
    const std::uint32_t loop_schedule_passes =
        loop_active ? static_cast<std::uint32_t>(std::max(1, loop.active_passes)) : 1U;
    if (std::getenv("NINFER_GRAPH_TRACE") != nullptr) {
        std::fprintf(stderr,
                     "[graph] capture schedule: loop_loaded=%d bypass=%d active=%d loop_T=%u "
                     "capacity_T=%d dual_coda=%d cd_omega=%.6g cd_thinking=%d\n",
                     loop_loaded ? 1 : 0, loop_bypass ? 1 : 0, loop_active ? 1 : 0,
                     loop_schedule_passes, loop_loaded ? loop.num_passes : 1,
                     loop.dual_coda ? 1 : 0, static_cast<double>(loop.cd_omega),
                     loop.cd_thinking ? 1 : 0);
        std::fflush(stderr);
    }
    // The captured-path host-tier pre-pin cache in decode.cpp remembers, per layer and table row,
    // how much of the visible prefix is already mapped in the pinned window. It is keyed by the
    // runtime/host-tier pointers plus qsa_host_tier_window_epoch(). A Program torn down and rebuilt
    // in the same process can hand the next QsaStreamRuntime the same heap addresses (same owner
    // pointer, same tier pointers, same layer count) while its window is empty again - then only
    // the epoch can tell the cache apart. Bump the window epoch once per capture generation so a
    // prefix count from a previous runtime lifetime can never survive into the new one. Every
    // captured-path decode is preceded by a prepare_graphs() (Program construction or the runtime
    // recapture path), so this closes the pointer-reuse case without touching the runtime header.
    // drop_host_tier_window_mappings() only flushes mapped slots to the host backing store and
    // clears the mappings; it is idempotent (nothing is mapped at startup, and the recapture path
    // in program.cpp already dropped them before calling here).
    if (decoder != nullptr) {
        if (auto* qsa = decoder->text_kv.qsa_stream_runtime(); qsa != nullptr && qsa->enabled()) {
            // task-57: if the sparse SSD backing refuses the flush of mapped window blocks, decline
            // the capture dry run here (the mappings and their dirty data stay in place; eager
            // execution continues and the idle recapture path retries later).
            if (!qsa->drop_host_tier_window_mappings()) { return; }
        }
    }
    // The host-leg recipe is chosen from environment flags at construction time, but whether a
    // static host-leg partition can actually exist is a runtime property: a WDDM pool shrink or
    // an undersized host arena makes the complement exceed the pinned tier and disables the
    // static seat plan. Recording any whole-step graph after that silently takes the dynamic
    // split path, whose route read-back synchronises inside capture
    // (cudaErrorStreamCaptureUnsupported). Decide capture from the installed partition rather
    // than from the recipe alone; eager execution is the safe fallback until restart/replan.
    const auto host_leg_env_enabled = [](const char* name) {
        const char* const value = std::getenv(name);
        return value != nullptr && value[0] != '\0' && value[0] != '0';
    };
    const bool host_leg_graph_requested =
        host_leg_env_enabled("NINFER_HOST_LEG_GRAPH") &&
        host_leg_env_enabled("NINFER_STATIC_PLACEMENT") &&
        host_leg_env_enabled("NINFER_HOST_STATIC_SEATS") &&
        host_leg_env_enabled("NINFER_HOST_FULL_PIN");
    if (host_leg_graph_requested) {
        bool saw_routed_stream = false;
        bool host_leg_ready = true;
        for (const auto& layer : parameters.text.layers) {
            if (const auto* moe = std::get_if<execution::RoutedMoeParameters>(&layer.ffn)) {
                if (moe->stream == nullptr || moe->stream->draft_block()) { continue; }
                saw_routed_stream = true;
                if (!moe->stream->host_leg_decode(1)) { host_leg_ready = false; }
            }
        }
        if (!saw_routed_stream || !host_leg_ready) {
            std::fprintf(stderr,
                         "[graph] capture skipped: static host-leg partition unavailable "
                         "(eager fallback)\n");
            std::fflush(stderr);
            return;
        }
    }
    // A static-seat replan bumps the host-tier layout generation, invalidating every stream's
    // Device copy of the host slot-offset table. Its first use publishes with a synchronous
    // host-to-device copy (DeviceBuffer::copy_from_host); if that first use is in the capture dry
    // run, the stream synchronise is illegal (cudaErrorStreamCaptureUnsupported). Refresh every
    // split stream's table here, before any capture starts.
    {
        const auto refresh_host_offsets = [](execution::ExpertStream* stream) {
            if (stream != nullptr) { stream->prepare_host_slot_offsets(); }
        };
        for (const auto& layer : parameters.text.layers) {
            if (const auto* moe = std::get_if<execution::RoutedMoeParameters>(&layer.ffn)) {
                refresh_host_offsets(moe->stream.get());
            }
        }
        if (parameters.mtp.has_value()) {
            if (const auto* moe =
                    std::get_if<execution::RoutedMoeParameters>(&parameters.mtp->ffn)) {
                refresh_host_offsets(moe->stream.get());
            }
        }
    }
    // A failed runtime recapture is caught by the caller and turned into the eager fallback. The
    // capture-only PLE window and its preset flags must not stay armed for the next eager request;
    // abort the open window and restore the entry flag values on unwind. On a normal path the
    // PLE window is already closed and abort_window() is a no-op.
    struct CaptureAbortGuard {
        bool window = window_capture();
        bool ple_preset = ple_window_preset();
        PleProgramState* ple_state = nullptr;
        CudaExecutionView view{};
        ~CaptureAbortGuard() {
            if (ple_state != nullptr) { ple_state->abort_window(view); }
            set_window_capture(window);
            set_ple_window_preset(ple_preset);
        }
    } capture_abort_guard{
        window_capture(), ple_window_preset(), ple.get(), device.execution_view()};

    std::array<StateImageHandle, kMaximumConcurrency> capture_states{};
    // A runtime recapture records inside the live process and may fail; the caller turns that
    // exception into the eager fallback. Release the reserved capture handles on that path too:
    // a leaked handle consumes the device state budget and starves request admission.
    struct CaptureStateGuard {
        StateImageStore* store = nullptr;
        std::array<StateImageHandle, kMaximumConcurrency>* states = nullptr;
        std::uint32_t count = 0;
        bool dismissed = false;
        ~CaptureStateGuard() {
            if (dismissed || store == nullptr || states == nullptr) { return; }
            for (std::uint32_t row = 0; row < count; ++row) {
                if ((*states)[row].valid()) { (void)store->release((*states)[row]); }
            }
        }
    };
    CaptureStateGuard capture_state_guard{state_store.get(), &capture_states, 0U};
    // P1a sizes the layout for the PHYSICAL Device images (kDefaultDeviceStateImages), not one per
    // lane, so reserving a distinct image per row is what made a 3-lane / 2-image engine die with a
    // bare bad_alloc 1.55 ms into "preparing CUDA graphs". Capture only needs every slot it names to
    // be a real Device image: the row's slot is fed through the ingress tensor and the kernels index
    // the pool from that value at launch, so a batch graph is not bound to the image it was captured
    // over. Rows therefore share the physical images round-robin, and the family can still cover
    // every lane the scheduler may batch.
    // Runtime recapture can run after requests with retained checkpoints occupying device state
    // slots. Rows share the physical images round-robin (see above), so use whatever device slots
    // are free instead of demanding max_concurrency free images and failing with bad_alloc.
    const std::uint32_t device_capacity = state_store->device_capacity();
    std::uint32_t device_occupied = state_store->device_occupied();
    if (device_occupied >= device_capacity) {
        // Retained prefix checkpoints can occupy every Device StateImage slot while their Host
        // replica stays authoritative. The capture dry run needs at least one real Device slot:
        // drop just enough checkpoint Device replicas (a later restore re-uploads from Host)
        // instead of discarding the retained checkpoint or failing with bad_alloc.
        (void)state_store->drop_checkpoint_device_replicas(1U);
        device_occupied = state_store->device_occupied();
    }
    const std::uint32_t available_images =
        device_capacity > device_occupied ? device_capacity - device_occupied : 0U;
    const std::uint32_t capture_images =
        std::min(max_concurrency, std::max(1U, available_images));
    for (std::uint32_t row = 0; row < capture_images; ++row) {
        std::optional<StateImageHandle> state = state_store->reserve_reset(device.stream);
        if (!state) { throw std::bad_alloc(); }
        capture_states[row] = *state;
        capture_state_guard.count = row + 1U;
    }
    const auto capture_state_slot = [&](std::uint32_t row) {
        return state_store->physical_slot(capture_states.at(row % capture_images));
    };

    std::vector<KVAddressSpaceHandle> text_capture_allocations;
    std::vector<KVAddressSpaceHandle> mtp_capture_allocations;
    std::vector<KVAddressSpaceHandle> dflash_capture_allocations;
    // A runtime recapture may throw mid-capture; the caller catches it and turns it into the eager
    // fallback. These capture rows hold KV execution-table row leases: a leaked handle makes the
    // next request's binding fail with "Paged KV execution row is already bound" and takes the
    // worker down. Return every row and deactivate its address space on that path too.
    struct CaptureKVGuard {
        KVAddressSpaceStore* text_addresses = nullptr;
        KVAddressSpaceStore* backend_addresses = nullptr;
        std::vector<KVAddressSpaceHandle>* text = nullptr;
        std::vector<KVAddressSpaceHandle>* mtp = nullptr;
        std::vector<KVAddressSpaceHandle>* dflash = nullptr;
        bool dismissed = false;
        ~CaptureKVGuard() {
            if (dismissed) { return; }
            const auto drop = [](KVAddressSpaceStore* addresses,
                                 std::vector<KVAddressSpaceHandle>* allocations) {
                if (addresses == nullptr || allocations == nullptr) { return; }
                for (const KVAddressSpaceHandle allocation : *allocations) {
                    try { addresses->deactivate(allocation); } catch (...) {}
                    try { (void)addresses->release(allocation); } catch (...) {}
                }
                allocations->clear();
            };
            drop(text_addresses, text);
            drop(backend_addresses, mtp);
            drop(backend_addresses, dflash);
        }
    };
    CaptureKVGuard capture_kv_guard{text_kv_addresses.get(), backend_kv_addresses.get(),
                                    &text_capture_allocations, &mtp_capture_allocations,
                                    &dflash_capture_allocations};
    const auto reserve_capture_rows = [&](text_arch::PagedKVCache& cache,
                                          KVAddressSpaceStore& addresses,
                                          std::vector<KVAddressSpaceHandle>& allocations,
                                          const char* label) {
        DeviceKVPagePool& pool       = cache.page_pool();
        KVExecutionTablePool& tables = cache.execution_tables();
        if (pool.capacity_pages() < max_concurrency) {
            throw std::invalid_argument(std::string(label) +
                                        " cannot provide one Paged KV page per concurrent request");
        }
        // task-74: runtime recapture can coexist with resident lanes that hold their KV
        // execution rows. Pick unbound rows instead of assuming 0..max_concurrency-1 are free.
        // Capture rows are placeholders for the dry run; runtime ingress supplies the real
        // row for each resident sequence. If fewer rows are free than a captured profile's
        // batch, prepare_representative refuses the capture instead of touching live rows.
        std::vector<std::int32_t> free_rows = tables.free_rows();
        // R4b: a compact streamed-QSA index only owns rows for the current active-lane bucket.
        // Capture representative rows are dry-run KV execution rows; for the target text cache
        // they must also be valid QSA base rows (pass-0 lanes below the bucket). Otherwise a
        // captured/verify dry run with batch > bucket would map a representative logical row past
        // the compact index planes (illegal address). Non-QSA caches and the full-row default keep
        // the historical free-row selection.
        if (&cache == &decoder->text_kv && cache.qsa_stream_runtime() != nullptr) {
            const auto* capture_qsa = cache.qsa_stream_runtime();
            if (capture_qsa->enabled() && capture_qsa->index_compact_enabled()) {
                const std::uint32_t index_max_concurrency = capture_qsa->index_max_concurrency();
                const std::uint32_t index_bucket_lanes = capture_qsa->index_active_lanes();
                std::erase_if(free_rows, [&](std::int32_t row) {
                    return row < 0 || static_cast<std::uint32_t>(row) >= index_max_concurrency ||
                           static_cast<std::uint32_t>(row) >= index_bucket_lanes;
                });
            }
        }
        const std::uint32_t capture_rows = static_cast<std::uint32_t>(
            std::min<std::size_t>(max_concurrency, free_rows.size()));
        if (capture_rows == 0) {
            throw std::runtime_error(std::string(label) +
                                     " graph capture has no free KV execution row");
        }
        allocations.reserve(capture_rows);
        std::vector<std::int32_t> selected_rows;
        selected_rows.reserve(capture_rows);
        for (std::uint32_t row = 0; row < capture_rows; ++row) {
            const std::int32_t execution_row = free_rows[row];
            std::optional<KVAddressSpaceHandle> allocation =
                addresses.create_active(1, execution_row, device.stream);
            if (!allocation) {
                throw std::runtime_error(std::string(label) +
                                         " graph capture could not activate a free KV row");
            }
            allocations.push_back(*allocation);
            addresses.ensure_mapped_to_tokens(*allocation, 1, device.stream);

            // Capture profiles exercise arbitrary context envelopes. Repeating each row's private
            // page across its temporary table keeps every dummy read/write address valid without
            // reserving C full contexts solely for graph construction.
            tables.publish_repeated(addresses.execution_row(*allocation).handle(),
                                    addresses.physical_page(*allocation, 0),
                                    tables.logical_page_capacity(), device.stream);
            selected_rows.push_back(execution_row);
        }
        return selected_rows;
    };
    const std::vector<std::int32_t> text_capture_rows = reserve_capture_rows(
        decoder->text_kv, *text_kv_addresses, text_capture_allocations, "target KV cache");
    // R4b: never build a captured family for more rows than the compact QSA index currently owns.
    // After a StateImage lane grow crosses a bucket, the lane path releases and recaptures the
    // graphs, at which point this limit rises with the new bucket. The full-row default keeps all
    // max_concurrency rows.
    const std::uint32_t capture_batch_limit = std::min<std::uint32_t>(
        max_concurrency, static_cast<std::uint32_t>(text_capture_rows.size()));
    std::vector<std::int32_t> backend_capture_rows;
    if (speculative_backend == SpeculativeBackend::Mtp) {
        backend_capture_rows = reserve_capture_rows(
            *decoder->mtp_cache(), *backend_kv_addresses, mtp_capture_allocations, "MTP KV cache");
    } else if (dflash && dflash->full) {
        backend_capture_rows = reserve_capture_rows(
            *dflash->full, *backend_kv_addresses, dflash_capture_allocations,
            "DFlash Full KV cache");
    }
    // Pack-native DFlash2 artifacts (full_layer_count==0, e.g. NINFER_DFLASH2_PACK_GRAPH)
    // have no Full KV execution table at all: `dflash->full` is null and the old capture path
    // still wrote 0..batch-1 into the (unused) dflash_kv_table_rows ingress. Do not require
    // backend rows that were never allocated; only a real MTP/Full backend table needs free
    // rows, and its allocated vector is never empty (reserve_capture_rows throws on zero).
    const bool backend_capture_allocated = !backend_capture_rows.empty();
    const auto backend_capture_row = [&](std::uint32_t row) -> std::int32_t {
        return execution::graph_capture_backend_row(row, backend_capture_rows);
    };
    device.synchronize();

    const auto clear_stable_controls = [&] {
        std::vector<Tensor> controls{
            io.token,
            io.pos,
            io.rope_pos,
            io.rope_delta,
        };
        if (io.mtp) {
            controls.push_back(io.mtp->position);
            controls.push_back(io.mtp->draft_tokens);
            controls.push_back(io.mtp->target_input_ids);
            controls.push_back(io.mtp->target_positions);
        }
        if (io.dflash_prefill) { controls.push_back(io.dflash_prefill->local_append_count); }
        for (const Tensor& tensor : controls) {
            CUDA_CHECK(cudaMemsetAsync(tensor.data, 0, tensor.bytes(), device.stream));
        }
        // The dry-run ingress arrays below are members of the stable host-side round buffers.
        // Leave their graph-only sticky flags clear when preparation returns; every real decode
        // fills and copies the buffer again before launching a captured body.
        if (ordinary_host_ingress != nullptr) { ordinary_host_ingress->loop_cd_flags.fill(0.0F); }
        if (mtp_host_ingress != nullptr) { mtp_host_ingress->loop_cd_flags.fill(0.0F); }
        if (dflash_host_ingress != nullptr) { dflash_host_ingress->loop_cd_flags.fill(0.0F); }
    };
    const auto zero_capture_pages =
        [&](text_arch::PagedKVCache& cache, const KVAddressSpaceStore& addresses,
            const std::vector<KVAddressSpaceHandle>& allocations, std::uint32_t batch_size) {
            std::vector<DeviceKVPageHandle> pages;
            pages.reserve(batch_size);
            for (std::uint32_t row = 0; row < batch_size; ++row) {
                pages.push_back(addresses.physical_page(allocations[row], 0));
            }
            cache.page_pool().zero_pages(pages, device.stream);
        };
    const auto prepare_representative = [&](std::uint32_t frontier, std::uint32_t batch_size) {
        if (batch_size == 0 || batch_size > max_concurrency) {
            throw std::logic_error("CUDA Graph representative batch is invalid");
        }
        if (!execution::graph_capture_rows_available(
                batch_size, static_cast<std::uint32_t>(text_capture_rows.size()),
                backend_capture_allocated,
                static_cast<std::uint32_t>(backend_capture_rows.size()))) {
            throw std::runtime_error(
                "CUDA Graph representative batch needs more free KV execution rows than are "
                "currently available (resident lanes retained): batch=" +
                std::to_string(batch_size) + " text_rows=" +
                std::to_string(text_capture_rows.size()) + " backend_rows=" +
                std::to_string(backend_capture_rows.size()) + " speculative_backend=" +
                std::to_string(static_cast<int>(speculative_backend)));
        }
        work.reset();
        clear_stable_controls();
        zero_capture_pages(decoder->text_kv, *text_kv_addresses, text_capture_allocations,
                           batch_size);
        if (decoder->mtp_cache() != nullptr) {
            zero_capture_pages(*decoder->mtp_cache(), *backend_kv_addresses,
                               mtp_capture_allocations, batch_size);
        }
        if (dflash && dflash->full) {
            zero_capture_pages(*dflash->full, *backend_kv_addresses, dflash_capture_allocations,
                               batch_size);
        }
        const auto& loop_rep = ninfer::loop::loop_adapter();
        const std::size_t rep_passes =
            loop_rep.loaded() && loop_rep.num_passes >= 2
                ? static_cast<std::size_t>(loop_rep.num_passes)
                : 1U;
        const std::size_t rep_total_slots =
            static_cast<std::size_t>(state_images->slot_count());
        const std::size_t rep_base_slots =
            rep_passes > 1U && rep_total_slots != 0 && rep_total_slots % rep_passes == 0
                ? rep_total_slots / rep_passes
                : 0U;
        const std::size_t rep_qsa_bytes = decoder != nullptr
                                              ? decoder->text_kv.qsa_tail_slot_bytes()
                                              : 0U;
        std::vector<std::byte> rep_qsa_zeros(rep_qsa_bytes, std::byte{0});
        bool rep_zeroed_qsa = false;
        for (std::uint32_t row = 0; row < batch_size; ++row) {
            const std::int32_t base_slot = capture_state_slot(row);
            state_images->zero_slot(base_slot, device.stream);
            if (rep_qsa_bytes != 0) {
                decoder->text_kv.copy_qsa_tail_slot_from(base_slot, rep_qsa_zeros.data(),
                                                         device.stream);
                rep_zeroed_qsa = true;
            }
            if (rep_base_slots != 0 && base_slot >= 0 &&
                static_cast<std::size_t>(base_slot) < rep_base_slots) {
                for (std::size_t pass = 1; pass < rep_passes; ++pass) {
                    const std::int32_t extra_slot = static_cast<std::int32_t>(
                        static_cast<std::size_t>(base_slot) + pass * rep_base_slots);
                    state_images->zero_slot(extra_slot, device.stream);
                    if (rep_qsa_bytes != 0) {
                        decoder->text_kv.copy_qsa_tail_slot_from(extra_slot,
                                                                 rep_qsa_zeros.data(),
                                                                 device.stream);
                    }
                }
            }
            if (dflash) {
                const Tensor pending =
                    dflash->pending_features.slice(2, static_cast<std::int32_t>(row), 1);
                CUDA_CHECK(cudaMemsetAsync(pending.data, 0, pending.bytes(), device.stream));
            }
        }
        if (rep_zeroed_qsa && cudaStreamSynchronize(device.stream) != cudaSuccess) {
            throw std::runtime_error("graph representative QSA tail zero failed");
        }
        set_device_i32(io.pos, checked_i32(frontier, "graph representative position"));
        set_device_i32(io.rope_pos, checked_i32(frontier, "graph representative rope position"));
        if (io.mtp) {
            set_device_i32(io.mtp->position,
                           checked_i32(frontier, "graph representative MTP position"));
        }
        if (io.dflash_decode) {
            *dflash_host_ingress       = {};
            *dflash_host_egress        = {};
            // Exercise the post-</think> loop-coda branch in the captured verify/accept body.
            // Runtime replays overwrite every bound column with its sticky value.
            dflash_host_ingress->loop_cd_flags.fill(1.0F);
            const std::uint32_t extent = std::min(draft_window, capacity - frontier - 1U);
            const std::uint32_t width  = draft_window + 1U;
            for (std::uint32_t row = 0; row < batch_size; ++row) {
                dflash_host_ingress->anchors[row] = 0;
                dflash_host_ingress->execution_frontiers[row] =
                    checked_i32(frontier, "graph representative DFlash frontier");
                dflash_host_ingress->context_frontiers[row] =
                    checked_i32(frontier, "graph representative DFlash context frontier");
                dflash_host_ingress->proposal_valid_columns[row] = static_cast<std::int32_t>(width);
                dflash_host_ingress->proposal_extents[row] = static_cast<std::int32_t>(extent);
                dflash_host_ingress->target_valid_columns[row] =
                    static_cast<std::int32_t>(extent + 1U);
                for (std::uint32_t column = 0; column < width; ++column) {
                    dflash_host_ingress->target_rope_positions[row * width + column] =
                        checked_i32(frontier + std::min(column, extent),
                                    "graph representative DFlash target RoPE position");
                }
                dflash_host_ingress->text_kv_table_rows[row]      = text_capture_rows[row];
                dflash_host_ingress->dflash_kv_table_rows[row]    = backend_capture_row(row);
                dflash_host_ingress->active_lanes[row]            = static_cast<std::int32_t>(row);
                dflash_host_ingress->state_source_slots[row]      = capture_state_slot(row);
                dflash_host_ingress->state_destination_slots[row] = capture_state_slot(row);
                dflash_host_ingress->ple_slots[row]               = static_cast<std::int32_t>(row);
                dflash_host_ingress->sampling[row]                = {};
            }
        }
        if (io.mtp_decode) {
            *mtp_host_ingress          = {};
            *mtp_host_egress           = {};
            // See DFlashDecodeIngress::loop_cd_flags: one sticky gate per verify column.
            mtp_host_ingress->loop_cd_flags.fill(1.0F);
            const std::uint32_t extent = std::min(draft_window, capacity - frontier - 1U);
            const std::uint32_t width  = draft_window + 1U;
            for (std::uint32_t row = 0; row < batch_size; ++row) {
                mtp_host_ingress->anchors[row] = 0;
                mtp_host_ingress->base_frontiers[row] =
                    checked_i32(frontier, "graph representative MTP frontier");
                mtp_host_ingress->remaining_budgets[row] =
                    checked_i32(capacity, "graph representative MTP budget");
                mtp_host_ingress->current_extents[row] = static_cast<std::int32_t>(extent);
                mtp_host_ingress->target_valid_columns[row] =
                    static_cast<std::int32_t>(extent + 1U);
                for (std::uint32_t step = 0; step < draft_window; ++step) {
                    mtp_host_ingress->current_drafts[row * draft_window + step] = 0;
                }
                for (std::uint32_t column = 0; column < width; ++column) {
                    mtp_host_ingress->target_rope_positions[row * width + column] =
                        checked_i32(frontier + std::min(column, extent),
                                    "graph representative MTP RoPE position");
                }
                mtp_host_ingress->text_kv_table_rows[row]      = text_capture_rows[row];
                mtp_host_ingress->mtp_kv_table_rows[row]       = backend_capture_row(row);
                mtp_host_ingress->state_source_slots[row]      = capture_state_slot(row);
                mtp_host_ingress->state_destination_slots[row] = capture_state_slot(row);
                mtp_host_ingress->ple_slots[row]               = static_cast<std::int32_t>(row);
                mtp_host_ingress->rope_deltas[row]             = 0;
                mtp_host_ingress->sampling[row]                = {};
            }
        }
        if (io.ordinary) {
            *ordinary_host_ingress = {};
            *ordinary_host_egress  = {};
            // Exercise the post-</think> dual-coda branch in the captured body. Runtime replays
            // overwrite these flags with the per-token sticky values; the address stays fixed.
            ordinary_host_ingress->loop_cd_flags.fill(1.0F);
            for (std::uint32_t row = 0; row < batch_size; ++row) {
                ordinary_host_ingress->tokens[row] = 0;
                ordinary_host_ingress->cache_positions[row] =
                    checked_i32(frontier, "graph representative ordinary position");
                ordinary_host_ingress->rope_positions[row] =
                    checked_i32(frontier, "graph representative ordinary RoPE position");
                ordinary_host_ingress->text_kv_table_rows[row] = text_capture_rows[row];
                ordinary_host_ingress->state_source_slots[row] = capture_state_slot(row);
                ordinary_host_ingress->state_destination_slots[row] = capture_state_slot(row);
                ordinary_host_ingress->sampling[row]                = {};
            }
        }
    };
    const auto execution_core = [&] {
        return execution::ExecutionCore{device,
                                        parameters,
                                        work,
                                        state_images->linear(),
                                        replay_records ? &*replay_records : nullptr,
                                        io,
                                        prefill_hidden,
                                        prefill_chunk,
                                        proposal_head,
                                        ple.get(),
                                        draft_conf,
                                        tree16_scratch_headroom_bytes};
    };

    // appendix FS: the ordinary family is built for the ordinary backend, and ALSO when the masked
    // draft cannot cover the capacity - those batches are served by the ordinary round, and without
    // this build they would have no graphs to run. Mtp is not such a case: config().draft is empty
    // for it, so its family is built exactly as before.
    const bool ordinary_family_requested =
        graph_feature_enabled("NINFER_ORDINARY_GRAPH") &&
        (speculative_backend == SpeculativeBackend::None ||
         draft_needs_ordinary_fallback(parameters, capacity) || loop_active);
    if (ordinary_family_requested) {
        const auto ordinary_profiles = ordinary_graph_profiles(capacity);
        validate_graph_profiles(ordinary_profiles, capacity - 1, "ordinary");
        // A row of an ordinary batch borrows one column slot of the Linear Attention state image as
        // the convolution snapshot's scratch (see `gdn_projection_snapshot`), so the batch cannot
        // exceed the pool's slot count. Building a profile for a batch beyond it fails during graph
        // preparation with "gdn_input_proj_conv_snapshot: invalid convolution snapshot state" -
        // measured 2026-11-21 as a `--spec none` startup failure for batch 3 with a two-slot pool.
        // The runtime cannot form such a batch either (every lane holds a state slot), so capping
        // the family here drops only profiles that could never be selected.
        const auto conv_slots = static_cast<std::uint32_t>(state_images->linear().spec().slot_count);
        // O1 graph skip (NINFER_O1_GRAPH + NINFER_O1_SKIP): the captured body is read-back-free and
        // the step gate decides whether the token is replayed eagerly. Only the single-lane decode
        // path arms that verdict, so only batch 1 is captured under O1; wider batches run eagerly
        // through the ordinary path (decode.cpp checks the family's coverage before selecting).
        const bool o1_graph_capture = std::getenv("NINFER_O1_GRAPH") != nullptr &&
                                      std::getenv("NINFER_O1_SKIP") != nullptr;
        // NINFER_HOST_LEG_GRAPH: the resident host-leg form is single-column only (host_leg_decode
        // is false for wider column counts unless NINFER_HOST_LEG_PREFILL is set, and a captured
        // split body would contain the host fetch's stream sync). Capture the single-lane family
        // only; wider ordinary batches run eagerly (decode.cpp checks coverage before selecting).
        const bool host_leg_graph_capture = host_leg_graph_requested;
        // NINFER_HOST_LEG_GRAPH_BATCH: the host-leg whole-token capture can cover wider ordinary
        // batches as well. Every ordinary batching profile is captured for batch 1..limit (one
        // topology class per exact batch); the default stays the measured single-lane family.
        const auto host_leg_graph_batch = [] {
            const char* value = std::getenv("NINFER_HOST_LEG_GRAPH_BATCH");
            if (value == nullptr || value[0] == '\0') { return 1U; }
            const long parsed = std::strtol(value, nullptr, 10);
            if (parsed <= 1) { return 1U; }
            return static_cast<std::uint32_t>(parsed > 8 ? 8 : parsed);
        }();
        // Loop active T>=2 and T=1 bypass both capture the schedule currently installed by the
        // adapter (see the capture schedule header). The state/QSA slots for every planned pass are
        // part of the state-image layout, and the runtime must release and recapture these graphs
        // on a depth or bypass change rather than replaying a graph baked for another T.
        const std::uint32_t ordinary_batch_limit =
            o1_graph_capture
                ? 1U
                : (host_leg_graph_capture
                       ? std::min({max_concurrency, conv_slots, host_leg_graph_batch})
                       : std::min(max_concurrency, conv_slots));
        const std::uint32_t ordinary_captured_batch_limit =
            std::min(ordinary_batch_limit, capture_batch_limit);
        if (host_leg_graph_capture && ordinary_batch_limit > 1 &&
            std::getenv("NINFER_GRAPH_TRACE") != nullptr) {
            std::fprintf(stderr,
                         "[hl-graph] host-leg graph batch family: batches 1..%u x %zu frontier "
                         "profiles (%zu definitions, %u topology classes)\n",
                         ordinary_batch_limit, ordinary_profiles.size(),
                         ordinary_profiles.size() * ordinary_batch_limit, ordinary_batch_limit);
            std::fflush(stderr);
        }
        // Without an ordinary family there is nothing to warm. When a family exists, the dry run
        // uses capture-owned state images and zeroes every planned loop pass's state/QSA slot in
        // prepare_representative, so it cannot advance or alias a request's live state.
        if (ordinary_batch_limit != 0) {
        execution::OrdinaryBatchContext ordinary_state{
            execution_core(),      decoder->text_kv,
            *io.ordinary,          *ordinary_host_ingress,
            *ordinary_host_egress, state_images->continuation_hidden_store(),
            state_images->continuation_hidden_slot_stride_bytes()};
        const GraphExecutionProfile code_warm = ordinary_profiles.front();
        if (std::getenv("NINFER_GRAPH_TRACE") != nullptr) {
            std::fprintf(stderr,
                         "[graphs] ordinary warm frontier=%u batch=1 loop_T=%u bypass=%d\n",
                         code_warm.min, loop_schedule_passes, loop_bypass ? 1 : 0);
            std::fflush(stderr);
        }
        prepare_representative(code_warm.min, 1);
        device.synchronize();
        if (std::getenv("NINFER_GRAPH_TRACE") != nullptr) {
            std::fprintf(stderr, "[warm-trace] ordinary eager call begin\n");
            std::fflush(stderr);
        }
        execution::ordinary_decode_batch(ordinary_state, 1, {code_warm.min + 1, code_warm.max + 1},
                                         nullptr);
        if (std::getenv("NINFER_GRAPH_TRACE") != nullptr) {
            std::fprintf(stderr, "[warm-trace] ordinary eager returned, sync\n");
            std::fflush(stderr);
        }
        device.synchronize();
        if (std::getenv("NINFER_GRAPH_TRACE") != nullptr) {
            std::fprintf(stderr, "[warm-trace] ordinary eager synced\n");
            std::fflush(stderr);
        }
        if (std::getenv("NINFER_GRAPH_TRACE") != nullptr) {
            std::fprintf(stderr, "[graphs] ordinary warm done\n");
            std::fflush(stderr);
        }

        // P4.3'': a captured ordinary round reads a PLE window staged on the near side of the graph
        // (Strata's `ple_stage_token`). The dummy rows give the window its shape; the requirement
        // is only that begin/await_ready/copy run before the capture names the embedding pointer,
        // and that the window stays open while the body is recorded.
        const auto stage_capture_ple_window = [this](std::int32_t batch_size,
                                                     std::uint32_t tokens = 1U) {
            if (ple == nullptr || !ple->present()) { return; }
            const auto rows = static_cast<std::size_t>(batch_size);
            const auto width = static_cast<std::size_t>(tokens);
            std::vector<std::int32_t> ids(rows * width, 0);
            std::vector<std::int32_t> slots(rows, 0);
            std::vector<std::uint32_t> live(rows, tokens);
            const ple::PleStepWindow window{
                .ids           = std::span<const std::int32_t>(ids.data(), ids.size()),
                .slots         = std::span<const std::int32_t>(slots.data(), slots.size()),
                .valid_columns = std::span<const std::uint32_t>(live.data(), live.size()),
                .tokens        = static_cast<std::int32_t>(tokens)};
            ple->stage().set_capture_embedding(true);
            ple->stage().begin(window, device.execution_view(), /*defer_ready=*/true);
            ple->stage().await_ready(device.execution_view());
            // The body records the PLE block, which reads the Program's pass-level marker; the pass
            // that would set it is Host code and never replays, so the marker is staged and closed
            // here with the window. A capture is a dry run: no column enters the hash tail.
            ple->window_opened(static_cast<std::int32_t>(tokens), /*deferred=*/false);
            set_ple_window_preset(true);
            set_window_capture(true);
        };
        const auto release_capture_ple_window = [this] {
            if (ple == nullptr || !ple->present()) { return; }
            set_window_capture(false);
            set_ple_window_preset(false);
            ple->window_closed();
            ple->stage().end(device.execution_view());
            ple->stage().set_capture_embedding(false);
        };
        // Every graph the family records names the same embedding address, so the capture buffer is
        // sized to the widest window of ALL captured families first; a smaller capture copies into
        // the wide prefix instead of re-sizing (and moving) the address an earlier capture already
        // named. The speculative verify window is wider than an ordinary token (draft_window + 1
        // columns), so sizing only at the ordinary batch/tokens here would let the ordinary family
        // lock the buffer below the width the verify family stages later.
        if (ple != nullptr && ple->present() && ordinary_batch_limit != 0) {
            const bool speculative_family = speculative_backend != SpeculativeBackend::None;
            const std::uint32_t widest_tokens =
                speculative_family ? draft_window + 1U : 1U;
            const std::uint32_t widest_batch =
                speculative_family ? max_concurrency : ordinary_batch_limit;
            stage_capture_ple_window(static_cast<std::int32_t>(widest_batch), widest_tokens);
            release_capture_ple_window();
        }

        ordinary_graphs.profiles.reserve(ordinary_profiles.size() * ordinary_batch_limit);
        if (o1_graph_capture) {
            // The step gate's mapped word is allocated lazily on first use; the split O1 skip path
            // asks for it inside the captured body, and cudaHostAlloc is not a capture operation.
            // Create it here, before any stream is capturing.
            (void)execution::step_miss_device();
            execution::o1_arm_skip(true);
        }
        for (std::uint32_t batch_size = 1; batch_size <= ordinary_captured_batch_limit;
             ++batch_size) {
            if (batch_size > 1) {
                // A wider batch shape can own lazily allocated, shape-sized scratch outside the
                // workspace plan (the PLE layer's step arena is the one that does: its apply()
                // reallocates that DeviceArena on the first call at a new (tokens, batch)). Run one
                // eager representative round at this width first, outside any capture, so those
                // allocations happen on the Host side of the graph boundary instead of inside the
                // recorded body (cudaFree/cudaMalloc are not capture operations).
                prepare_representative(code_warm.min, batch_size);
                device.synchronize();
                execution::ordinary_decode_batch(
                    ordinary_state, static_cast<std::int32_t>(batch_size),
                    {code_warm.min + 1, code_warm.max + 1}, nullptr);
                device.synchronize();
            }
            for (const GraphExecutionProfile planned : ordinary_profiles) {
                ordinary_graphs.profiles.emplace_back();
                DecodeGraphProfile& profile    = ordinary_graphs.profiles.back();
                profile.batch_size             = batch_size;
                profile.min_execution_frontier = planned.min;
                profile.max_execution_frontier = planned.max;
                profile.topology_class =
                    planned.topology_class * ordinary_batch_limit + (batch_size - 1U);
                const ops::CausalAttentionExecutionEnvelope envelope{planned.min + 1,
                                                                     planned.max + 1};
                stage_capture_ple_window(static_cast<std::int32_t>(batch_size));
                execution::capture_ordinary_decode_batch(ordinary_state,
                                                         static_cast<std::int32_t>(batch_size),
                                                         envelope, profile.definition);
                release_capture_ple_window();
                if (std::getenv("NINFER_GRAPH_INSTANTIATE_TRACE") != nullptr) {
                    const cudaError_t pending = cudaGetLastError();
                    std::fprintf(stderr,
                                 "[graph-capture] ordinary batch=%u profile_min=%u class=%u "
                                 "loop_T=%u bypass=%d captured pending=%s\n",
                                 batch_size, profile.min_execution_frontier,
                                 profile.topology_class, loop_schedule_passes,
                                 loop_bypass ? 1 : 0, cudaGetErrorName(pending));
                    std::fflush(stderr);
                }
            }
        }
        if (o1_graph_capture) { execution::o1_arm_skip(false); }
        }
    }

    if (!ordinary_graphs.profiles.empty()) {
        if (std::getenv("NINFER_GRAPH_INSTANTIATE_TRACE") != nullptr) {
            const cudaError_t pending = cudaGetLastError();
            std::fprintf(stderr, "[graph-instantiate] before ordinary: pending=%s profiles=%zu\n",
                         cudaGetErrorName(pending), ordinary_graphs.profiles.size());
            std::fflush(stderr);
        }
        {
            WddmGraphAdmissionContext admission_context{this, &ordinary_graphs};
            ninfer::runtime::WddmGraphAdmissionScope admission_scope(
                &wddm_graph_admission_gate, &admission_context);
            instantiate_graph_family(ordinary_graphs, "ordinary", device);
        }
        if (std::getenv("NINFER_GRAPH_TRACE") != nullptr) {
            std::fprintf(stderr, "[warm-ts] t=%.0f ordinary instantiated\n", warm_ms());
            std::fflush(stderr);
        }
        // No dry-run replay of the installed ordinary family here. The eager ordinary warm above
        // already shaped and executed the body before capture; replaying the installed ordinary
        // graph with representative inputs is not required to install it, and on this WDDM stack
        // the dry run can stay pending on the compute stream far past any useful warm-up time
        // (measured 235 s before completing in one instrumented startup). Real decode replays the
        // same executable on the request path where its inputs and host doorbells are live.
        // The graph session above is a dry run, but it leaves two marks on the PLE state: the eager
        // warm round (the one that installs the representative TMA images) closes a real window, so
        // its dummy ids advance that lane's Host hash tail, and the warm replays of the captured
        // graphs append a dummy column to the captured PLE device history. No request exists yet,
        // so hand every lane back pristine here - otherwise the first sequence hashes from a token
        // nobody typed, which no gate can see and no single-model test can attribute.
        if (ple != nullptr && ple->present()) {
            for (std::uint32_t lane = 0; lane < ple->stage().max_batch(); ++lane) {
                ple->stage().reset_slot(static_cast<std::int32_t>(lane), device.execution_view());
            }
            device.synchronize();
        }
        std::uint32_t ordinary_captured_batches = 0;
        for (const DecodeGraphProfile& profile : ordinary_graphs.profiles) {
            ordinary_captured_batches = std::max(ordinary_captured_batches, profile.batch_size);
        }
        if (std::getenv("NINFER_GRAPH_TRACE") != nullptr) {
            std::fprintf(stderr,
                         "[graph] ordinary family captured: loop_T=%u bypass=%d batches=%u "
                         "profiles=%zu topologies=%zu\n",
                         loop_schedule_passes, loop_bypass ? 1 : 0, ordinary_captured_batches,
                         ordinary_graphs.profiles.size(), ordinary_graphs.topologies.size());
            std::fflush(stderr);
        }
    } else if (ordinary_family_requested) {
        std::fprintf(stderr,
                     "[graph] ordinary family NOT captured: loop_T=%u bypass=%d "
                     "(no representative batch fits the state/KV capture budget; ordinary decode "
                     "runs eagerly)\n",
                     loop_schedule_passes, loop_bypass ? 1 : 0);
        std::fflush(stderr);
    }
    // The speculative dry run uses the same active loop bindings as an eager verify round. The
    // state and KV capture rows cover the planned T-pass layout; accepting/replaying a graph baked
    // for another loop schedule is prevented by the release/recapture lifecycle, not by skipping
    // capture here.
    if (speculative_backend != SpeculativeBackend::None &&
        graph_feature_enabled("NINFER_SPEC_GRAPH")) {
        using execution::SpeculativePhase;
        const bool mtp = speculative_backend == SpeculativeBackend::Mtp;
        // P1 two-tier proposal vocabulary. The cached prefix is an independent graph family (the
        // merged Round body bakes the proposal head address); a mapped proposal head is never
        // eligible for the identity-row prefix copy. The controller policy enables tier-0 in auto
        // and performance; stable keeps the full head only.
        const execution::LinearParameters* const mtp_tier0_head =
            mtp ? execution::mtp_tier0_proposal_head(parameters) : nullptr;
        const std::uint32_t mtp_tier0_rows = execution::mtp_tier0_vocab_rows();
        const bool mtp_tier0_wanted =
            mtp && execution::mtp_round_graph_enabled() && execution::mtp_tier0_vocab_enabled() &&
            mtp_tier0_head != nullptr;
        // Task132: a natural single-active-request DFlash2 run uses the batch-1 Finish graph; wider
        // batches avoid the multi-exec capture and stay eager. MTP's merged Round family is not
        // affected. The eager warm loop below still covers every configured lane so a wider eager
        // fallback has its shape scratch allocated before serving.
        const std::uint32_t finish_batch_limit =
            mtp ? max_concurrency : dflash2_finish_batch_limit(max_concurrency);
        const auto forward_profiles =
            mtp ? mtp_graph_profiles(capacity, draft_window)
                : dflash_graph_profiles(speculative_backend, capacity, draft_window);
        // DFlash2's Finish phase now carries the target verify + accept (Forward is the draft-only
        // phase). The target verify attention envelope is frontier-dependent, so Finish uses the
        // same resource profiles as the verify it records (a single capacity-wide envelope made the
        // captured attention far more expensive than the eager frontier-exact pass).
        // MTP's merged Round phase carries Forward+Finish in one launch and uses the forward profiles.
        auto finish_profiles = forward_profiles;
        if (!mtp) {
            // Keep one executable per batch (topology class) and let install()/update() switch it
            // between the frontier profiles: six classes per batch measured +hundreds of MiB of
            // graph-executable memory at C=4 (WDDM governor pressure in the near tier).
            for (auto& profile : finish_profiles) { profile.topology_class = 0; }
        }
        validate_graph_profiles(forward_profiles, capacity - 1, "speculative forward");
        validate_graph_profiles(finish_profiles, capacity - 1, "speculative finish");
        // task-74: hybrid Finish capture. The full list is validated above (the forward profile
        // list still defines the frontier -> bucket mapping used by decode.cpp); capture only the
        // profiles whose envelope can be replayed under the hybrid threshold, so the capacity-wide
        // 262K bucket is never turned into an executable when its frontier range is eager-only.
        const bool dflash2_hybrid_capture = !mtp && dflash2_finish_graph_hybrid_enabled();
        const std::size_t finish_profiles_total = finish_profiles.size();
        if (dflash2_hybrid_capture) {
            const std::uint32_t max_frontier = dflash2_finish_graph_max_frontier();
            finish_profiles.erase(
                std::remove_if(finish_profiles.begin(), finish_profiles.end(),
                               [](const GraphExecutionProfile& profile) {
                                   return !dflash2_finish_graph_frontier_allowed(profile.max);
                               }),
                finish_profiles.end());
            std::fprintf(stderr,
                         "[spec-finish] hybrid capture: enabled=1 max_frontier=%u profiles=%zu/%zu "
                         "(envelopes above the threshold are not captured and run eagerly)\n",
                         max_frontier, finish_profiles.size(), finish_profiles_total);
            std::fflush(stderr);
        } else if (!mtp) {
            std::fprintf(stderr,
                         "[spec-finish] hybrid capture: disabled (every DFlash2 Finish profile is "
                         "captured)\n");
            std::fflush(stderr);
        }
        const bool dflash2_hybrid_no_capture = dflash2_hybrid_capture && finish_profiles.empty();
        const auto mtp_context = [&](bool tier0_active) {
            execution::MtpBatchContext context{execution_core(),
                                               decoder->text_kv,
                                               *decoder->mtp_cache(),
                                               *io.mtp_decode,
                                               *mtp_host_ingress,
                                               *mtp_host_egress,
                                               state_images->continuation_hidden_store(),
                                               nullptr,
                                               state_images->continuation_hidden_slot_stride_bytes()};
            context.mtp_tier0_active = tier0_active;
            return context;
        };
        const auto dflash_context = [&] {
            return execution::DFlashBatchContext{execution_core(),
                                                 decoder->text_kv,
                                                 *dflash,
                                                 *io.dflash_decode,
                                                 *dflash_host_ingress,
                                                 *dflash_host_egress,
                                                 state_images->continuation_hidden_store(),
                                                 dflash_draft_handoff->tokens(),
                                                 dflash_draft_handoff->ready,
                                                 state_images->continuation_hidden_slot_stride_bytes()};
        };
        const auto target_envelope = [&](std::uint32_t frontier) {
            return ops::CausalAttentionExecutionEnvelope{
                1, static_cast<std::uint32_t>(std::min<std::uint64_t>(
                       capacity, static_cast<std::uint64_t>(frontier) + draft_window + 1ULL))};
        };
        const auto run = [&](SpeculativePhase phase, std::int32_t batch, std::uint32_t frontier,
                             DecodeGraphExecutable* executable, bool mtp_tier0_active = false) {
            if (mtp) {
                auto state = mtp_context(mtp_tier0_active);
                execution::mtp_decode_batch(
                    state, batch, draft_window,
                    mtp_causal_attention_envelopes(frontier, draft_window, capacity), executable,
                    phase);
            } else {
                auto state = dflash_context();
                execution::dflash_decode_batch(state, batch, draft_window,
                                               dflash_envelopes(frontier, draft_window),
                                               target_envelope(frontier), executable, phase);
            }
        };
                    const auto capture = [&](SpeculativePhase phase, DecodeGraphProfile& profile,
                                 bool mtp_tier0_active = false) {
            const auto batch    = static_cast<std::int32_t>(profile.batch_size);
            const auto frontier = profile.max_execution_frontier;
            if (mtp) {
                auto state = mtp_context(mtp_tier0_active);
                execution::capture_mtp_decode_batch(
                    state, batch, draft_window,
                    mtp_causal_attention_envelopes(frontier, draft_window, capacity),
                    profile.definition, phase);
            } else {
                auto state = dflash_context();
                execution::capture_dflash_decode_batch(
                    state, batch, draft_window, dflash_envelopes(frontier, draft_window),
                    target_envelope(frontier), profile.definition, phase);
            }
        };

        const auto code_warm = forward_profiles.front();
        // The old speculative eager warm executed an entire Round (or DFlash Forward+Finish) body as
        // a dry run solely to force lazily allocated, shape-sized scratch before capture. For MTP
        // that ran a full 48-layer verify+draft pass whose outputs were discarded and whose host
        // doorbells could park WDDM for minutes. The captured MTP body's only shape-owned lazy
        // allocation is the PLE per-(tokens,batch) step scratch; allocate that directly, outside
        // any capture, for every captured verify rectangle.
        if (mtp) {
            if (::spec_verify_device_env_ready() && ple != nullptr && ple->present()) {
                const std::uint32_t verify_width = draft_window + 1U;
                for (std::uint32_t batch = 1; batch <= max_concurrency; ++batch) {
                    if (!execution::spec_verify_device_columns_covered(
                            parameters, static_cast<std::int32_t>(verify_width * batch))) {
                        continue;
                    }
                    ple::prepare_step(ple->stage(), verify_width, batch);
                }
            }
            // The loop adapter converts bf16 activations to fp32 for its LoRA hooks. Its scratch
            // grows with the number of verify columns; ordinary decode warm only covers one column,
            // so without this the first multi-column hook would cudaMalloc inside capture (and a
            // failed allocation there silently drops the LoRA delta). Reserve the widest rectangle.
            if (loop_active) {
                const std::uint32_t verify_columns =
                    (draft_window + 1U) * max_concurrency;
                if (!ninfer::loop::prepare_lora_scratch(static_cast<int>(verify_columns))) {
                    throw std::runtime_error(
                        "failed to preallocate loop LoRA scratch for speculative verify columns");
                }
            }
            // TextContext normally builds the process-lifetime tier-0 proposal head on first use.
            // That cudaMalloc is forbidden inside capture, so build the exact head here before the
            // tier-0 family is recorded. This also covers runtime recapture after stable -> auto/
            // performance when no ordinary eager warm ran in the same prepare_graphs() call.
            if (mtp_tier0_wanted && ::spec_verify_device_env_ready() &&
                mtp_tier0_head != nullptr) {
                int built_rows = 0;
                const auto* const tier = execution::tier0_vocab_prefix_head(
                    *mtp_tier0_head, static_cast<int>(mtp_tier0_rows), device.stream, &built_rows);
                if (tier != nullptr) {
                    execution::note_mtp_tier0_head_ready(
                        mtp_tier0_head->weight.qdata, static_cast<std::uint32_t>(built_rows));
                }
            }
        } else {
            // DFlash2 keeps its short eager warm: the pack-native drafter binds lazy per-sequence
            // rings at the batch width before Finish capture.
            for (std::uint32_t batch = 1; batch <= capture_batch_limit; ++batch) {
                prepare_representative(code_warm.min, batch);
                device.synchronize();
                ScopedWarmDryRun warm_dry_run;
                run(SpeculativePhase::Forward, static_cast<std::int32_t>(batch), code_warm.max,
                    nullptr);
                run(SpeculativePhase::Finish, static_cast<std::int32_t>(batch), code_warm.max,
                    nullptr);
                wait_warm_stream(device.stream);
            }
        }
        // P3': the speculative verify rectangle's PLE window is staged on the Host side of the graph
        // boundary, exactly like the ordinary decode graph's token window. The captured verify body
        // then only reads the staged embeddings (target_verify_batch_impl skips its host readback +
        // begin when ple_window_preset() is set) and queues the device commits in target_accept
        // (PleProgramState::commit_verify_capture). The Host half of the commit (tail advance, stage
        // end) is completed by decode.cpp after the graph has synchronised.
        const auto stage_spec_ple_window = [&](std::int32_t batch_size) {
            if (ple == nullptr || !ple->present()) { return; }
            const std::uint32_t width = draft_window + 1U;
            std::array<std::int32_t, kMaximumConcurrency * (kMaximumMtpDraftTokens + 1U)> ids{};
            std::array<std::int32_t, kMaximumConcurrency> slots{};
            std::array<std::uint32_t, kMaximumConcurrency> live{};
            for (std::int32_t row = 0; row < batch_size && row < static_cast<std::int32_t>(kMaximumConcurrency); ++row) {
                std::int32_t anchor = 0;
                std::int32_t extent = 0;
                if (mtp) {
                    anchor = mtp_host_ingress->anchors[static_cast<std::size_t>(row)];
                    extent = mtp_host_ingress->current_extents[static_cast<std::size_t>(row)];
                } else {
                    anchor = dflash_host_ingress->anchors[static_cast<std::size_t>(row)];
                    extent = dflash_host_ingress->proposal_extents[static_cast<std::size_t>(row)];
                }
                extent = std::max(0, std::min(extent, static_cast<std::int32_t>(draft_window)));
                // Draft tokens are device-produced; the capture dry run uses the anchor for every
                // candidate column. Runtime staging (decode.cpp) uses this round's host drafts.
                for (std::uint32_t column = 0; column < width; ++column) {
                    ids[static_cast<std::size_t>(row) * width + column] = anchor;
                }
                slots[static_cast<std::size_t>(row)] = row;
                live[static_cast<std::size_t>(row)]  = static_cast<std::uint32_t>(extent + 1);
            }
            const ple::PleStepWindow window{
                .ids           = std::span<const std::int32_t>(
                    ids.data(), static_cast<std::size_t>(batch_size) * width),
                .slots         = std::span<const std::int32_t>(slots.data(),
                                                              static_cast<std::size_t>(batch_size)),
                .valid_columns = std::span<const std::uint32_t>(
                    live.data(), static_cast<std::size_t>(batch_size)),
                .tokens        = static_cast<std::int32_t>(width)};
            ple->stage().set_capture_embedding(true);
            ple->stage().begin(window, device.execution_view(), /*defer_ready=*/true);
            ple->stage().await_ready(device.execution_view());
            ple->window_opened(static_cast<std::int32_t>(width), /*deferred=*/true);
            set_ple_window_preset(true);
            set_window_capture(true);
            if (std::getenv("NINFER_SPEC_CAPTURE_TRACE") != nullptr) {
                std::fprintf(stderr, "[spec-cap] staged ple window batch=%d tokens=%u\n", batch_size,
                             width);
                std::fflush(stderr);
            }
        };
        const auto release_spec_ple_window = [&] {
            if (ple == nullptr || !ple->present()) { return; }
            set_window_capture(false);
            set_ple_window_preset(false);
            ple->window_closed();
            ple->stage().end(device.execution_view());
            ple->stage().set_capture_embedding(false);
            if (std::getenv("NINFER_SPEC_CAPTURE_TRACE") != nullptr) {
                std::fprintf(stderr, "[spec-cap] released ple window\n");
                std::fflush(stderr);
            }
        };
        if (ple != nullptr && ple->present()) {
            // Size the stage-owned capture embedding at the widest batch first; every later window
            // copies into the same address, which is the one the captured PLE apply blocks name.
            stage_spec_ple_window(static_cast<std::int32_t>(max_concurrency));
            release_spec_ple_window();
        }

        // task-57 P2: the captured speculative verify family exists only on the device-only
        // placement path. Batches whose verify rectangle cannot be covered by the per-bank seat
        // capacity are NOT captured - the round boundary falls back to the eager body (never a
        // mid-capture fallback). The host pre-stage installs the permanent partition and seeds the
        // device admission/seat mirror before each capture and replay.
        const auto spec_capture_covered = [&](std::uint32_t batch) {
            return execution::spec_verify_device_columns_covered(
                parameters, static_cast<std::int32_t>((draft_window + 1U) * batch));
        };
        const auto tell_skip = [&](const char* family_name, std::uint32_t batch) {
            static std::uint64_t told = 0;
            if (told++ < 8) {
                std::fprintf(stderr,
                             "[spec-verify] %s batch=%u verify width=%u loop_T=%u exceeds the "
                             "device placement seat capacity; that batch runs eagerly\n",
                             family_name, batch, (draft_window + 1U) * batch,
                             loop_schedule_passes);
                std::fflush(stderr);
            }
        };
        std::uint32_t dflash_captured_batches = 0;
        bool dflash_finish_host_complement_gated = false;
        speculative_round_tier0_source = nullptr;
        speculative_round_tier0_rows = 0;
        if (mtp) {
            // The runtime MTP path launches one merged Round graph per decode round. Capture the
            // full-head family and, when the controller policy enables tier-0 and the warm-up
            // really built that prefix head, a separate family recorded against the tier-0 head.
            // Both are merged Round bodies; only the proposal head pointer differs.
            const bool mtp_round_graph = execution::mtp_round_graph_enabled();
            const bool mtp_tier0_capture =
                mtp_tier0_wanted && mtp_round_graph && mtp_tier0_head != nullptr &&
                execution::mtp_tier0_head_ready(mtp_tier0_head->weight.qdata, mtp_tier0_rows);
            if (mtp_tier0_wanted && !mtp_tier0_capture) {
                std::fprintf(stderr,
                             "[mtp-tier0] tier-0 Round graph not captured (head not ready for "
                             "rows=%u); full head served\n",
                             mtp_tier0_rows);
                std::fflush(stderr);
            }
            const auto capture_round_family = [&](DecodeGraphFamily& family, const char* name,
                                                  bool tier0_active) {
                family.profiles.reserve(forward_profiles.size() * max_concurrency);
                for (std::uint32_t batch = 1; batch <= capture_batch_limit; ++batch) {
                    if (!spec_capture_covered(batch)) {
                        tell_skip(name, batch);
                        continue;
                    }
                    // Capture reads its representative ingress and PLE window from these host
                    // values; there is no eager body warm any more to leave them installed.
                    prepare_representative(code_warm.min, batch);
                    device.synchronize();
                    for (const auto planned : forward_profiles) {
                        ::SpecVerifyGraphScope verify_scope;
                        if (!execution::spec_verify_device_prepare(parameters, device.stream)) {
                            tell_skip(name, batch);
                            break;
                        }
                        family.profiles.emplace_back();
                        auto& profile                  = family.profiles.back();
                        profile.batch_size             = batch;
                        profile.min_execution_frontier = planned.min;
                        profile.max_execution_frontier = planned.max;
                        profile.topology_class = planned.topology_class * max_concurrency + batch - 1U;
                        stage_spec_ple_window(static_cast<std::int32_t>(batch));
                        if (std::getenv("NINFER_SPEC_CAPTURE_TRACE") != nullptr) {
                            std::fprintf(stderr,
                                         "[spec-cap] capture %s batch=%u frontier=%u..%u loop_T=%u "
                                         "bypass=%d\n",
                                         name, batch, planned.min, planned.max, loop_schedule_passes,
                                         loop_bypass ? 1 : 0);
                            std::fflush(stderr);
                        }
                        // task131/task30: captures the merged Round body (verify + accept + alignment/
                        // AR draft) by default; NINFER_MTP_GRAPH_ROUND=0 (or a safety refusal for MTP
                        // QSA/probe combinations) keeps the VerifyAccept split.
                        capture(mtp_round_graph ? SpeculativePhase::Round
                                                : SpeculativePhase::VerifyAccept,
                                profile, tier0_active);
                        if (std::getenv("NINFER_GRAPH_TRACE") != nullptr) {
                            std::fprintf(stderr, "[warm-ts] t=%.0f captured %s batch=%u\n",
                                         warm_ms(), name, batch);
                            std::fflush(stderr);
                        }
                        release_spec_ple_window();
                    }
                }
                if (!family.profiles.empty()) {
                    WddmGraphAdmissionContext admission_context{this, &family};
                    ninfer::runtime::WddmGraphAdmissionScope admission_scope(
                        &wddm_graph_admission_gate, &admission_context);
                    instantiate_graph_family(family, name, device);
                    if (std::getenv("NINFER_GRAPH_TRACE") != nullptr) {
                        std::fprintf(stderr, "[warm-ts] t=%.0f instantiated %s\n", warm_ms(),
                                     name);
                        std::fflush(stderr);
                    }
                }
            };
            capture_round_family(speculative_round_graphs, "speculative round", false);
            if (mtp_tier0_capture) {
                capture_round_family(speculative_round_tier0_graphs, "speculative tier0 round",
                                     true);
            }
            // Record the proposal source/rows this capture actually saw. The family may be empty
            // when a batch lacks device-placement coverage; recording the attempt prevents the
            // idle worker from recapturing in a loop until a later pool/geometry change.
            if (mtp_tier0_wanted && mtp_tier0_head != nullptr &&
                execution::mtp_tier0_head_ready(mtp_tier0_head->weight.qdata, mtp_tier0_rows)) {
                speculative_round_tier0_source = mtp_tier0_head->weight.qdata;
                speculative_round_tier0_rows = mtp_tier0_rows;
            }
        } else {
            // DFlash2: the draft phase stays eager (its pack-native context append and drafter read
            // host state and the per-round append length); Finish (target verify + accept) is the
            // captured graph, per batch, one profile.
            auto& family = speculative_finish_graphs;
            family.profiles.reserve(finish_profiles.size() * finish_batch_limit);
            if (!finish_profiles.empty()) {
                const std::uint32_t captured_finish_batches =
                    std::min(finish_batch_limit, capture_batch_limit);
                for (std::uint32_t batch = 1; batch <= captured_finish_batches; ++batch) {
                    if (!spec_capture_covered(batch)) {
                        tell_skip("speculative finish", batch);
                        continue;
                    }
                    prepare_representative(code_warm.min, batch);
                    device.synchronize();
                    for (const auto planned : finish_profiles) {
                        ::SpecVerifyGraphScope verify_scope;
                        if (!execution::spec_verify_device_prepare(parameters, device.stream)) {
                            tell_skip("speculative finish", batch);
                            break;
                        }
                        // task-85 fallback gate: a T=1 captured Finish using the device-only
                        // verify placement re-seats and uploads the host-complement experts every
                        // layer (measured +30-40 ms/round). Unless the operator opts into the
                        // mapped host-alias form (NINFER_VERIFY_HOST_LEG=1), decline the capture
                        // while any routed stream still holds experts in the host tier. The
                        // static partition was armed by spec_verify_device_prepare above, so
                        // host_leg_host_experts() is current here. Fully resident pools (no host
                        // complement) keep the device-placement capture path unchanged.
                        if (!dflash_finish_host_complement_gated &&
                            loop_schedule_passes <= 1U &&
                            !execution::verify_host_leg_enabled()) {
                            static const bool allow_host_complement = [] {
                                const char* const value =
                                    std::getenv("NINFER_DFLASH2_FINISH_GRAPH_ALLOW_HOST_COMPLEMENT");
                                return value != nullptr && *value != '\0' && value[0] != '0';
                            }();
                            if (!allow_host_complement) {
                                std::uint64_t host_complement = 0;
                                for (const auto& layer : parameters.text.layers) {
                                    if (const auto* moe =
                                            std::get_if<execution::RoutedMoeParameters>(
                                                &layer.ffn)) {
                                        if (moe->stream != nullptr) {
                                            host_complement +=
                                                moe->stream->host_leg_host_experts();
                                        }
                                    }
                                }
                                if (host_complement != 0) {
                                    dflash_finish_host_complement_gated = true;
                                    std::fprintf(
                                        stderr,
                                        "[spec-finish] host-complement gate: T=1 captured Finish "
                                        "disabled (host complement=%llu experts; set "
                                        "NINFER_VERIFY_HOST_LEG=1 for the mapped host-alias path or "
                                        "NINFER_DFLASH2_FINISH_GRAPH_ALLOW_HOST_COMPLEMENT=1 to "
                                        "override)\n",
                                        static_cast<unsigned long long>(host_complement));
                                    std::fflush(stderr);
                                }
                            }
                        }
                        if (dflash_finish_host_complement_gated) { break; }
                        family.profiles.emplace_back();
                        auto& profile                  = family.profiles.back();
                        profile.batch_size             = batch;
                        profile.min_execution_frontier = planned.min;
                        profile.max_execution_frontier = planned.max;
                        profile.topology_class =
                            planned.topology_class * max_concurrency + batch - 1U;
                        stage_spec_ple_window(static_cast<std::int32_t>(batch));
                        if (std::getenv("NINFER_SPEC_CAPTURE_TRACE") != nullptr) {
                            std::fprintf(stderr,
                                         "[spec-cap] capture finish batch=%u loop_T=%u bypass=%d\n",
                                         batch, loop_schedule_passes, loop_bypass ? 1 : 0);
                            std::fflush(stderr);
                        }
                        capture(SpeculativePhase::Finish, profile);
                        release_spec_ple_window();
                    }
                    if (dflash_finish_host_complement_gated) { break; }
                }
            }
            if (!family.profiles.empty()) {
                WddmGraphAdmissionContext admission_context{this, &family};
                ninfer::runtime::WddmGraphAdmissionScope admission_scope(
                    &wddm_graph_admission_gate, &admission_context);
                instantiate_graph_family(family, "speculative finish", device);
            }
            for (std::uint32_t batch = 1; batch <= max_concurrency; ++batch) {
                const bool captured = std::any_of(
                    family.profiles.begin(), family.profiles.end(),
                    [batch](const DecodeGraphProfile& profile) {
                        return profile.batch_size == batch;
                    });
                if (captured) { ++dflash_captured_batches; }
            }
            std::fprintf(stderr,
                         "[spec-finish] batch_limit=%u requested_batches=%u captured_batches=%u "
                         "profiles=%zu topologies=%zu (batches above limit stay eager)\n",
                         finish_batch_limit, max_concurrency, dflash_captured_batches,
                         family.profiles.size(), family.topologies.size());
            std::fflush(stderr);
        }

        // No dry-run replay of the installed speculative graphs here. Instantiation and upload
        // already finished, every shape-owned allocation happens before capture, and runtime graph
        // launches stage their own real PLE window and seat admission state. Replaying the full
        // installed body with representative inputs only executed discarded work and doorbell
        // handshakes (measured 28.6s on the MTP tier-0 family). Failures in an installed graph are
        // covered by the real request regression gates rather than paid for on every startup.
        if (mtp) {
            // task-57 P2u: the capture-time device seat kernels left the MTP draft banks (120-122)
            // on a churned seat list (resync_split_set_from_seats copied it into static_set_). The
            // eager planned-tier ensure of the AR step would reuse that list instead of the seat
            // plan complement and leave routes unaddressable (missing=3/8 -> CPU doorbell -> merge
            // crash). Drop the cached set and rebuild/re-seat it from the installed seat plan,
            // exactly the startup path (static_set_ empty).
            if (parameters.mtp.has_value()) {
                if (const auto* moe = std::get_if<execution::RoutedMoeParameters>(
                        &parameters.mtp->ffn)) {
                    auto* stream = moe->stream.get();
                    if (stream != nullptr && stream->split_banks() && stream->draft_block()) {
                        stream->reset_split_planned_set();
                        static const std::int32_t zero_routes[32] = {};
                        if (!stream->ensure(nullptr, moe->profile.routed.top_k, 1, device.stream,
                                            zero_routes)) {
                            std::fprintf(stderr,
                                         "[spec-graph] draft-block seat restore: ensure refused\n");
                            std::fflush(stderr);
                        } else {
                            device.synchronize();
                            if (std::getenv("NINFER_GRAPH_TRACE") != nullptr) {
                                std::fprintf(stderr,
                                             "[spec-graph] draft-block seat restored from the seat "
                                             "plan (set=%zu)\n",
                                             stream->split_set_host(
                                                 execution::ExpertMatrixRole::Gate).size());
                                std::fflush(stderr);
                            }
                        }
                    }
                }
            }
        }
        if (ple != nullptr && ple->present()) {
            for (std::uint32_t lane = 0; lane < ple->stage().max_batch(); ++lane) {
                ple->stage().reset_slot(static_cast<std::int32_t>(lane), device.execution_view());
            }
            device.synchronize();
        }
        {
            const auto& family =
                mtp ? speculative_round_graphs : speculative_finish_graphs;
            if (!family.profiles.empty()) {
                const char* const mtp_mode =
                    execution::mtp_round_graph_enabled() ? "round" : "verify+accept";
                if (std::getenv("NINFER_GRAPH_TRACE") != nullptr) {
                    std::fprintf(stderr,
                                 "[graph] speculative family captured: backend=%s mode=%s "
                                 "loop_T=%u bypass=%d batch_profiles=%u profiles=%zu families=%s\n",
                                 mtp ? "mtp" : "dflash2", mtp ? mtp_mode : "finish(verify+accept)",
                                 loop_schedule_passes, loop_bypass ? 1 : 0,
                                 mtp ? max_concurrency : dflash_captured_batches,
                                 family.profiles.size(), mtp ? mtp_mode : "finish");
                    std::fflush(stderr);
                    if (mtp && !speculative_round_tier0_graphs.profiles.empty()) {
                        std::fprintf(stderr,
                                     "[graph] speculative tier0 family captured: backend=mtp "
                                     "mode=round rows=%u profiles=%zu topologies=%zu\n",
                                     mtp_tier0_rows, speculative_round_tier0_graphs.profiles.size(),
                                     speculative_round_tier0_graphs.topologies.size());
                        std::fflush(stderr);
                    }
                }
            } else if (!mtp && dflash_finish_host_complement_gated) {
                std::fprintf(stderr,
                             "[graph] speculative family NOT captured: backend=dflash2 loop_T=%u "
                             "bypass=%d (host-complement gate: set NINFER_VERIFY_HOST_LEG=1 for "
                             "mapped host-alias verify or "
                             "NINFER_DFLASH2_FINISH_GRAPH_ALLOW_HOST_COMPLEMENT=1 to override)\n",
                             loop_schedule_passes, loop_bypass ? 1 : 0);
                std::fflush(stderr);
            } else if (!mtp && dflash2_hybrid_no_capture) {
                std::fprintf(stderr,
                             "[graph] speculative family NOT captured: backend=dflash2 loop_T=%u "
                             "bypass=%d (hybrid max_frontier=%u leaves no Finish profile; all "
                             "rounds run eagerly)\n",
                             loop_schedule_passes, loop_bypass ? 1 : 0,
                             dflash2_finish_graph_max_frontier());
                std::fflush(stderr);
            } else {
                std::fprintf(stderr,
                             "[graph] speculative family NOT captured: backend=%s loop_T=%u "
                             "bypass=%d (device placement cannot cover this geometry; all batches "
                             "run eagerly)\n",
                             mtp ? "mtp" : "dflash2", loop_schedule_passes,
                             loop_bypass ? 1 : 0);
                std::fflush(stderr);
            }
        }
    }
    clear_stable_controls();
    state_images->zero_all(device.stream);
    if (dflash) {
        CUDA_CHECK(cudaMemsetAsync(dflash->prefill_features.data, 0,
                                   dflash->prefill_features.bytes(), device.stream));
        CUDA_CHECK(cudaMemsetAsync(dflash->prefill_positions.data, 0,
                                   dflash->prefill_positions.bytes(), device.stream));
        CUDA_CHECK(cudaMemsetAsync(dflash->pending_features.data, 0,
                                   dflash->pending_features.bytes(), device.stream));
    }
    CUDA_CHECK(cudaMemsetAsync(token_counts.data, 0, token_counts.bytes(), device.stream));
    device.synchronize();
    for (std::uint32_t row = 0; row < capture_images; ++row) {
        if (!state_store->release(capture_states[row])) {
            throw std::logic_error("CUDA Graph capture StateImage could not be released");
        }
    }
    capture_state_guard.dismissed = true;

    const auto release_capture_rows = [](KVAddressSpaceStore& addresses,
                                         std::vector<KVAddressSpaceHandle>& allocations) {
        for (const KVAddressSpaceHandle allocation : allocations) {
            addresses.deactivate(allocation);
            if (!addresses.release(allocation)) {
                throw std::logic_error("CUDA Graph capture KV address space could not be released");
            }
        }
        allocations.clear();
    };
    if (!dflash_capture_allocations.empty()) {
        release_capture_rows(*backend_kv_addresses, dflash_capture_allocations);
    }
    if (!mtp_capture_allocations.empty()) {
        release_capture_rows(*backend_kv_addresses, mtp_capture_allocations);
    }
    release_capture_rows(*text_kv_addresses, text_capture_allocations);
    capture_kv_guard.dismissed = true;
}


} // namespace ninfer::models::text_arch::detail
