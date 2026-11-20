#include "models/common/text_arch/execution/attention.h"
#include "models/common/text_arch/execution/shape_class.h"
#include "models/common/text_arch/execution/ffn.h"
#include "models/common/text_arch/execution/gdn.h"
#include "models/common/text_arch/execution/mtp.h"
#include "models/common/qsa.h"
#include "models/common/text_arch/program/planning/graph_profiles.h"
#include "models/common/text_arch/program/internal.h"
#include "models/common/text_arch/program/planning/startup.h"
#include "models/common/text_arch/execution/vision.h"
#include "models/common/text_arch/execution/workspace.h"
#include "models/common/text_arch/state/state_image_slot_layout.h"
#include "core/device.h"
#include "ops/gated_residual/wide_pair.h"
#include "ops/loop/loop_adapter.hpp"
#include "core/draft_window.h"
#include "models/common/text_arch/program/speculative/mtp_cost_window.h"
#include "ninfer/ops/gated_delta_net.h"
#include "ninfer/ops/candidate_selector.h"
#include "ninfer/ops/context_kv_materialize.h"
#include "ninfer/ops/dynamic_grouped_conv.h"
#include "ninfer/ops/linear_topk.h"
#include "ninfer/ops/gdn_control.h"
#include "ninfer/ops/gdn_input_proj.h"
#include "ninfer/ops/linear_add.h"
#include "ninfer/ops/linear_swiglu.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/sliding_window_attention.h"
#include "ninfer/ops/softmax_attention.h"
#include "ninfer/ops/speculative_round.h"
#include <algorithm>
#include "ninfer/ops/w4a8.h"
#include <initializer_list>
#include <limits>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::models::text_arch::detail {
namespace {

using execution::dimension;
namespace workspace = execution::workspace;

constexpr std::size_t kMiB        = 1024ULL * 1024ULL;
constexpr std::size_t kArenaAlign = 256ULL;

enum class GdnWorkspacePath : std::uint8_t {
    Prefill,
    Snapshot,
    ReplayRecord,
};

std::size_t checked_add(std::size_t a, std::size_t b, const char* label) {
    if (b > std::numeric_limits<std::size_t>::max() - a) { throw std::overflow_error(label); }
    return a + b;
}

std::size_t checked_mul(std::size_t a, std::size_t b, const char* label) {
    if (b != 0 && a > std::numeric_limits<std::size_t>::max() / b) {
        throw std::overflow_error(label);
    }
    return a * b;
}

std::int32_t checked_i32(std::uint64_t value, const char* label) {
    if (value == 0 ||
        value > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::overflow_error(label);
    }
    return static_cast<std::int32_t>(value);
}

std::uint32_t page_count(std::uint32_t capacity) {
    if (capacity == 0) { throw std::invalid_argument("Paged KV capacity must be positive"); }
    return 1U + (capacity - 1U) / static_cast<std::uint32_t>(kPagedKVPageSize);
}

template <class ProfileAllowance>
std::size_t graph_topology_allowance(const std::vector<GraphExecutionProfile>& profiles,
                                     ProfileAllowance&& profile_allowance, const char* label) {
    std::vector<std::pair<std::uint32_t, std::size_t>> classes;
    for (const GraphExecutionProfile profile : profiles) {
        const std::size_t allowance = profile_allowance(profile);
        const auto existing = std::find_if(classes.begin(), classes.end(), [&](const auto& entry) {
            return entry.first == profile.topology_class;
        });
        if (existing == classes.end()) {
            classes.emplace_back(profile.topology_class, allowance);
        } else {
            existing->second = std::max(existing->second, allowance);
        }
    }

    std::size_t total = 0;
    for (const auto& [topology_class, allowance] : classes) {
        (void)topology_class;
        total = checked_add(total, allowance, label);
    }
    return total;
}

namespace {

// appendix FN: the declared resident Device budget (the eviction contract's
// NINFER_KV_EVICT_CAPACITY), in pages - or nullopt when the arena is to follow the logical page
// count. Shared by the layout builder and the planner's capacity-stride guard so the two cannot
// disagree about whether a budget is in force.
std::optional<std::uint32_t> declared_resident_pages(std::uint32_t fitted_pages) {
    const char* value = std::getenv("NINFER_KV_EVICT_CAPACITY");
    if (value == nullptr || *value == '\0') { return std::nullopt; }
    const long requested = std::strtol(value, nullptr, 10);
    // appendix GN: this switch only ever SHRINKS the arena, and a value that cannot shrink it
    // used to be ignored in silence - which is how a run labelled "CAPACITY=6000" came to
    // describe a 750-page arena. Grow the arena through the capacity policy instead: the size
    // is contractually tied to the resolved reservation (model_instance.cpp:161 asserts the two
    // agree), so an arena override here would desync them.
    if (requested <= 0 || static_cast<unsigned long>(requested) >= fitted_pages) {
        throw std::invalid_argument(
            "NINFER_KV_EVICT_CAPACITY declares a resident budget and can only make the KV "
            "arena SMALLER than the planned " + std::to_string(fitted_pages) +
            " pages; " + std::to_string(requested) +
            " would do nothing. To make the arena larger, size it from device memory with "
            "--kv-capacity auto (optionally with --kv-sizing-headroom-mib), which keeps the "
            "arena consistent with the resolved capacity reservation.");
    }
    return static_cast<std::uint32_t>(requested);
}

// V10-79: the demand page-in leg, read the same way every other switch on this path is read. It is
// what makes an arena smaller than the logical context servable for a full-attention model: a page
// the Device does not hold is copied back from the Host tier before the step that reads it.
//
// P8: the leg is the default (see storage/sequence.cpp); this predicate is the same tri-state, so a
// run that opts out through NINFER_KV_NO_PAGE_IN or NINFER_KV_PAGE_IN=0 is planned as the leg-off
// arm it asked for.
bool page_in_leg_requested() {
    if (const char* opt_out = std::getenv("NINFER_KV_NO_PAGE_IN");
        opt_out != nullptr && *opt_out != '\0' && std::strtol(opt_out, nullptr, 10) != 0) {
        return false;
    }
    const char* value = std::getenv("NINFER_KV_PAGE_IN");
    if (value == nullptr || *value == '\0') { return true; }
    return std::strtol(value, nullptr, 10) != 0;
}

} // namespace

TensorLayout add_tensor(LayoutBuilder& builder, DType dtype,
                        std::initializer_list<std::int32_t> shape, const char* label) {
    return builder.add_tensor(dtype, shape, kArenaAlign, label);
}

PersistentLayout persistent_layout(const SequencePlanImpl& plan) {
    const auto& parameters = *plan.parameters;
    const auto& config     = parameters.model.config().text;
    // The continuation frame: hidden*count when the residual is four streams, hidden otherwise.
    const auto frame_width =
        config.hc ? dimension(config.hc->stream_width(config.hidden_size))
                  : dimension(config.hidden_size);

    if (!plan.context_cache.device_state_slots) {
        throw std::logic_error("Qwen3.5 context cache options are not normalized");
    }
    // P1a: the logical set (every lane that may exist, plus the declared extra snapshots) is no
    // longer the set the layout has to keep on the Device. Allocating one image per logical identity
    // is what made 8 lanes / 204800 tokens reserve 16 images (3.13 GB); only the physical images are
    // allocated here and StateImageStore names the logical identities, moving an idle lane's image
    // to the Host tier on demand (program_impl.cpp passes the two capacities separately).
    const std::uint64_t logical_state_image_slots =
        static_cast<std::uint64_t>(plan.max_concurrency) + *plan.context_cache.device_state_slots;
    if (logical_state_image_slots > std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("Qwen3.5 StateImage slot count exceeds uint32");
    }
    const std::int32_t state_image_slots = checked_i32(
        device_state_image_slots(static_cast<std::uint32_t>(logical_state_image_slots)),
        "Qwen3.5 StateImage slot count exceeds int32");
    // Loop adapter (opt-in): the recurrent core needs its own GDN/QSA state per extra pass, in
    // the same slot space the lanes use (strata appends them after the base range). The extra
    // slots grow every StateImage instead of adding images, so a pass never aliases a lane.
    std::int32_t loop_linear_extra_slots = 0;
    {
        const auto& loop_adapter_now = ninfer::loop::loop_adapter();
        if (loop_adapter_now.loaded() && loop_adapter_now.num_passes >= 2) {
            // Our slot space is one complete state image per lane, not one entry per layer: an extra
            // recurrent pass needs its own complete slot set, so the extras are (T-1) sets of the
            // already-planned physical slots rather than the per-layer ordinals build_loop_schedule
            // reports (that schedule is per-layer; the mapping to images happens where the pass runs).
            const std::int64_t extra_passes = loop_adapter_now.num_passes - 1;
            loop_linear_extra_slots = checked_i32(
                static_cast<std::uint64_t>(state_image_slots) *
                    static_cast<std::uint64_t>(extra_passes),
                "loop: extra GDN state slots exceed int32");
            std::fprintf(stderr,
                         "[loop] state slots: +%d image slot(s) for T=%d (%d extra pass(es) of %d base slot(s))\n",
                         loop_linear_extra_slots, loop_adapter_now.num_passes,
                         static_cast<int>(extra_passes), state_image_slots);
            std::fflush(stderr);
    }
    }
    const std::int32_t state_image_loop_passes =
        state_image_slots > 0 ? 1 + loop_linear_extra_slots / state_image_slots : 1;
    const auto effective_prefill_chunk =
        static_cast<std::int32_t>(std::min(plan.prefill_chunk, plan.capacity));
    const std::uint32_t logical_pages  = page_count(plan.capacity);
    // appendix FD (P3c): with an eviction contract the Device arena only has to hold the resident set
    // (sink + newest window + the selector's keep set) - the release path hands the masked pages back
    // for the next append. NINFER_KV_EVICT_CAPACITY declares that resident budget in pages. Nothing
    // here knows about the contract on purpose: capping below the logical capacity without one is
    // caught loudly by plan_cache()'s guard instead of degrading silently.
    const std::uint32_t fitted_pages = plan.main_page_groups;
    // port (sm_89): a residency plan names its Device pool explicitly (the resolution's resident page
    // count), so the pool is built at that size while the execution tables keep one row per LOGICAL
    // page. Zero - every plan before residency existed - keeps the old rule: the declared eviction
    // budget if there is one, otherwise the logical page count.
    const std::uint32_t physical_pages =
        plan.resident_page_groups != 0
            ? plan.resident_page_groups
            : declared_resident_pages(fitted_pages).value_or(fitted_pages);
    const std::uint64_t mtp_extra_pages =
        plan.features.mtp()
            ? static_cast<std::uint64_t>(plan.max_concurrency) *
                  ((static_cast<std::uint64_t>(plan.draft_window - 1U) + kPagedKVPageSize - 1U) /
                   static_cast<std::uint32_t>(kPagedKVPageSize))
            : 0ULL;
    const std::uint32_t mtp_physical_pages = static_cast<std::uint32_t>(
        checked_i32(static_cast<std::uint64_t>(physical_pages) + mtp_extra_pages,
                    "MTP Paged KV physical pages exceed int32"));
    LayoutBuilder builder;
    // Loop: every extra recurrent pass re-runs the core over the same positions, so it writes its
    // own KV for those positions. The pool is shared by all layers, so the supported form
    // duplicates the page groups and gives each pass its own execution-table rows (the growth
    // path mirrors row 0 into them). Cost is (T-1) x the KV payload, which the planner checks
    // below; when that does not fit, the adapter is refused rather than aliasing KV.
    std::uint32_t loop_kv_passes = 1;
    {
        const auto& loop_adapter_now = ninfer::loop::loop_adapter();
        if (loop_adapter_now.loaded() && loop_adapter_now.num_passes >= 2) {
            loop_kv_passes = static_cast<std::uint32_t>(loop_adapter_now.num_passes);
        }
    }
    const std::uint32_t loop_kv_pages = physical_pages * loop_kv_passes;
    const std::int32_t loop_kv_rows =
        static_cast<std::int32_t>(plan.max_concurrency) * static_cast<std::int32_t>(loop_kv_passes);
    const std::uint32_t loop_kv_mtp_pages =
        static_cast<std::uint32_t>(mtp_physical_pages) * loop_kv_passes;
    if (loop_kv_pages != physical_pages) {
        std::fprintf(stderr,
                     "[loop] KV: %u page group(s) (x%d passes), %d table row(s)\n",
                     loop_kv_pages, static_cast<int>(loop_kv_passes), loop_kv_rows);
        std::fflush(stderr);
    }
    PersistentLayout out;
    text_arch::DecoderStateSpec decoder_spec{
        .full_attention_layers     = config.full_attention_layers,
        .mtp_layers                = 1,
        .capacity                  = plan.capacity,
        .kv_heads                  = dimension(config.attention->num_key_value_heads),
        .attention_head_dim        = dimension(config.attention->head_dim),
        .kv_storage                = plan.kv_storage,
        .enable_mtp                = plan.features.mtp(),
        .kv_table_rows             = loop_kv_rows,
        .text_physical_page_groups = loop_kv_pages,
        .mtp_physical_page_groups  = loop_kv_mtp_pages,
        // R4b: compact index row geometry. effective base lanes = physical StateImage slots
        // (controller policy + NINFER_STATE_IMAGE_DEVICE_SLOTS), clamped to max_concurrency.
        .qsa_index_max_concurrency = plan.max_concurrency,
        .qsa_index_active_lanes    = std::min<std::uint32_t>(
            static_cast<std::uint32_t>(state_image_slots), plan.max_concurrency),
    };
    {
        // QSA: the index plane and the raw-index-key tail live in the text cache's page space, so
        // they are planned beside it and in the same slot space the Linear Attention states use.
        const qsa::QsaGeometry geometry =
            qsa::qsa_geometry(config);
        if (geometry.layers != 0) {
            // task-39: the default slot-major StateImage can grow its base slots up to
            // max_concurrency (and loop passes multiply the slot space). QSA tail lives in the same
            // slot space, so reserve that whole slot range up front; the descriptor path's maximum
            // tail slots have to cover every slot the VMM arena may map.
            const std::int32_t max_base =
                std::max<std::int32_t>(state_image_slots,
                                       static_cast<std::int32_t>(plan.max_concurrency));
            const std::int32_t qsa_state_slots = max_base * state_image_loop_passes;
            decoder_spec.qsa = text_arch::QsaCacheSpec{
                .indexed_layers        = static_cast<std::uint32_t>(geometry.layers),
                .index_head_dim        = geometry.index_head_dim,
                .index_blocks_per_page = qsa::qsa_index_blocks_per_page(geometry),
                .tail_columns          = geometry.tail_columns,
                .state_slots           = qsa_state_slots,
            };
        }
        // Experimental P1 arm: allocate a separate own-QSA cache for the MTP draft layer.
        // Default OFF; no attention wiring yet. The slot space is the MTP cache's logical lane
        // rows (not the text state-image slots), so a future per-lane tail pointer uses lane id.
        const bool mtp_qsa = [] {
            const char* value = std::getenv("NINFER_MTP_QSA");
            if (value == nullptr || *value == '\0') return false;
            return std::strtol(value, nullptr, 10) != 0;
        }();
        if (mtp_qsa && decoder_spec.enable_mtp && geometry.layers != 0) {
            decoder_spec.mtp_qsa = text_arch::QsaCacheSpec{
                .indexed_layers        = 1,
                .index_head_dim        = geometry.index_head_dim,
                .index_blocks_per_page = qsa::qsa_index_blocks_per_page(geometry),
                .tail_columns          = geometry.tail_columns,
                .state_slots           = loop_kv_rows,
            };
            std::fprintf(stderr,
                         "[mtp-qsa] experimental own-QSA state: one indexed layer, %u index pages, "
                         "%d lane tail slot(s) (device paginated)\n",
                         loop_kv_mtp_pages, loop_kv_rows);
            std::fflush(stderr);
        }
    }
    out.decoder = text_arch::plan_decoder_state(builder, decoder_spec);
    text_arch::StateImageSpec state_image_spec{
        .linear =
            {
                .layers        = config.linear_attention_layers,
                .conv_channels = (config.gdn ? dimension(config.gdn->conv_channels()) : 0),
                .conv_width  = (config.gdn ? dimension(config.gdn->linear_conv_kernel_dim - 1) : 0),
                .value_heads = (config.gdn ? dimension(config.gdn->linear_num_value_heads) : 0),
                .value_head_dim = (config.gdn ? dimension(config.gdn->linear_value_head_dim) : 0),
                .key_head_dim   = (config.gdn ? dimension(config.gdn->linear_key_head_dim) : 0),
                .slot_count     = state_image_slots + loop_linear_extra_slots,
                .conv_dtype     = DType::BF16,
            },
        .hidden = frame_width,
    };
    {
        const auto* draft =
            parameters.model.config().draft ? &*parameters.model.config().draft : nullptr;
        if (plan.features.masked_draft()) {
            state_image_spec.dflash_local = text_arch::DFlashLocalStateSpec{
                .layers   = draft->local_layer_count(),
                .capacity = draft->sliding_window.value_or(0),
                .kv_heads = dimension(draft->attention.num_key_value_heads),
                .head_dim = dimension(draft->attention.head_dim),
            };
        }
    }
    // The Device StateImage is the default slot-major VMM arena ProgramImpl constructs; the
    // persistent DeviceArena must not reserve or allocate a second layer-major copy. Keep only the
    // host metadata here (StateImageStore / HostStatePool / LMCache geometry), and price the VMM
    // bytes that the arena maps at startup through the same descriptor construction.
    out.state_images.host = text_arch::plan_state_image_host_layout(state_image_spec);
    {
        if (plan.state_image_vmm_granularity == 0) {
            throw std::logic_error("StateImage VMM allocation granularity is not planned");
        }
        const auto max_base = std::max<std::uint64_t>(
            static_cast<std::uint64_t>(state_image_slots),
            static_cast<std::uint64_t>(plan.max_concurrency));
        if (max_base > std::numeric_limits<std::uint32_t>::max() ||
            state_image_loop_passes <= 0) {
            throw std::overflow_error("StateImage slot-major descriptor slot count exceeds uint32");
        }
        const auto slot_layout = text_arch::plan_state_image_slot_layout(
            text_arch::StateImageSlotLayoutSpec{
                .state = state_image_spec,
                .max_base_slots = static_cast<std::uint32_t>(max_base),
                .loop_passes = static_cast<std::uint32_t>(state_image_loop_passes),
                .slot_alignment = 256,
                .vmm_granularity = plan.state_image_vmm_granularity,
            });
        out.state_image_vmm_bytes =
            slot_layout.slot_bytes *
            static_cast<std::size_t>(state_image_spec.linear.slot_count);
    }
    if (plan.speculative_backend != SpeculativeBackend::None) {
        // Loop T>=2 verification records pass 0 for every GDN layer but only the core
        // layers for extra passes (the schedule never revisits prelude/coda layers).
        // Select that compact subset once from the physical layer types; the compact
        // index is the same GDN layer index TextContext hands to replay_records.
        std::uint64_t loop_extra_mask = 0;
        const auto& loop_plan         = ninfer::loop::loop_adapter();
        if (loop_plan.loaded()) {
            for (std::size_t physical = 0; physical < config.layer_types.size(); ++physical) {
                if (config.layer_types[physical] != MixerKind::LinearAttention) { continue; }
                const std::int64_t layer = static_cast<std::int64_t>(physical);
                if (layer < loop_plan.core_start || layer >= loop_plan.core_end) { continue; }
                const std::uint32_t compact = config.compact_layer_indices.at(physical);
                if (compact >= 64U) {
                    throw std::invalid_argument(
                        "GDN replay records support at most 64 linear-attention layers");
                }
                loop_extra_mask |= std::uint64_t{1} << compact;
            }
        }
        const std::int32_t loop_extra_capacity =
            loop_extra_mask != 0
                ? static_cast<std::int32_t>(plan.max_concurrency *
                                            static_cast<std::uint32_t>(loop_plan.num_passes - 1))
                : 0;
        out.replay_records = plan_gdn_replay_records(
            builder,
            GdnReplayRecordSpec{
                .layers          = dimension(config.linear_attention_layers),
                .record_capacity = static_cast<std::int32_t>(plan.max_concurrency),
                .width           = static_cast<std::int32_t>(plan.draft_window + 1U),
                .conv_channels   = (config.gdn ? dimension(config.gdn->conv_channels()) : 0),
                .qk_heads        = (config.gdn ? dimension(config.gdn->linear_num_key_heads) : 0),
                .value_heads     = (config.gdn ? dimension(config.gdn->linear_num_value_heads) : 0),
                .key_dim         = (config.gdn ? dimension(config.gdn->linear_key_head_dim) : 0),
                .value_dim       = (config.gdn ? dimension(config.gdn->linear_value_head_dim) : 0),
                .extra_layer_mask = loop_extra_mask,
                .extra_capacity   = loop_extra_capacity,
            });
        if (plan.adaptive_draft_window != 0) {
            out.replay_records_low = plan_gdn_replay_records(
                builder,
                GdnReplayRecordSpec{
                    .layers          = dimension(config.linear_attention_layers),
                    .record_capacity = static_cast<std::int32_t>(plan.max_concurrency),
                    .width = static_cast<std::int32_t>(plan.adaptive_draft_window + 1U),
                    .conv_channels   = (config.gdn ? dimension(config.gdn->conv_channels()) : 0),
                    .qk_heads        = (config.gdn ? dimension(config.gdn->linear_num_key_heads) : 0),
                    .value_heads     = (config.gdn ? dimension(config.gdn->linear_num_value_heads) : 0),
                    .key_dim         = (config.gdn ? dimension(config.gdn->linear_key_head_dim) : 0),
                    .value_dim       = (config.gdn ? dimension(config.gdn->linear_value_head_dim) : 0),
                    .extra_layer_mask = loop_extra_mask,
                    .extra_capacity   = loop_extra_capacity,
                });
        }
    }
    {
        const auto* draft =
            parameters.model.config().draft ? &*parameters.model.config().draft : nullptr;
        if (plan.features.masked_draft()) {
            DFlashPersistentLayout& dflash = out.dflash.emplace();
            if (draft->full_layer_count() != 0) {
                const PagedKVStorageLayout full_storage = paged_kv_storage_layout(
                    KvCacheStorage::BFloat16, dimension(draft->attention.head_dim));
                KVPageGeometry full_geometry{
                    .page_tokens        = kPagedKVPageSize,
                    .device_plane_order = PagedKVPlaneOrder::HeadMajor,
                    .planes =
                        {
                            {full_storage.key.data_dtype, full_storage.key.data_leading_extent,
                             dimension(draft->attention.num_key_value_heads), 256},
                            {full_storage.value.data_dtype, full_storage.value.data_leading_extent,
                             dimension(draft->attention.num_key_value_heads), 256},
                        },
                };
                const auto planes = full_geometry.planes;
                for (std::uint32_t layer = 1; layer < draft->full_layer_count(); ++layer) {
                    full_geometry.planes.insert(full_geometry.planes.end(), planes.begin(),
                                                planes.end());
                }
                dflash.full = text_arch::PagedKVCacheLayout{
                    .pages = plan_device_kv_page_pool(
                        builder, DeviceKVPagePoolSpec{.page_group_count = physical_pages,
                                                      .geometry = std::move(full_geometry)}),
                    .execution_tables = plan_kv_execution_tables(
                        builder,
                        KVExecutionTableSpec{
                            .logical_page_capacity = logical_pages,
                            .table_rows = static_cast<std::int32_t>(plan.max_concurrency),
                        }),
                    .layers        = draft->full_layer_count(),
                    .max_context   = plan.capacity,
                    .kv_heads      = dimension(draft->attention.num_key_value_heads),
                    .layer_storage = full_storage,
                };
            }
            dflash.prefill_features = add_tensor(
                builder, DType::BF16,
                {dimension(config.hidden_size * std::uint64_t(draft->target_layer_ids.size())),
                 effective_prefill_chunk},
                "DFlash prefill target features");
            dflash.prefill_positions = add_tensor(builder, DType::I32, {effective_prefill_chunk},
                                                  "DFlash prefill target positions");
            dflash.pending_features  = add_tensor(
                builder, DType::BF16,
                {dimension(config.hidden_size * std::uint64_t(draft->target_layer_ids.size())),
                  static_cast<std::int32_t>(plan.draft_window + 1U),
                  static_cast<std::int32_t>(plan.max_concurrency)},
                "DFlash pending target features");
        }
    }

    out.round = text_arch::begin_round_state_layout(
        builder, text_arch::RoundStateSpec{.hidden         = frame_width,
                                         .sample_hidden  = dimension(config.hidden_size),
                                         .output_rows    = dimension(config.vocab_size),
                                         .batch_capacity = plan.max_concurrency,
                                         .draft_window   = plan.draft_window,
                                         .adaptive_draft_window = plan.adaptive_draft_window,
                                         .backend        = plan.speculative_backend,
                                         .causal_scoring = plan.causal_scoring,
                                         // task-38: LOOP T2 under a speculative backend falls
                                         // back to the ordinary round at decode_raw; allocate its
                                         // frame whenever an adapter is loaded (the adapter can
                                         // be switched to T2 after startup without restarting).
                                         .ordinary_fallback =
                                             draft_needs_ordinary_fallback(parameters,
                                                                           plan.capacity) ||
                                             ninfer::loop::loop_adapter().loaded()});
    out.prefill_hidden =
        add_tensor(builder, DType::BF16, {frame_width, effective_prefill_chunk},
                   "step prefill hidden");
    if (plan.causal_scoring) {
        out.score_hidden =
            add_tensor(builder, DType::BF16,
                       {dimension(config.hidden_size), static_cast<std::int32_t>(kCausalScoreTile)},
                       "causal score hidden staging");
        if (frame_width != dimension(config.hidden_size)) {
            out.score_sample =
                add_tensor(builder, DType::BF16,
                           {dimension(config.hidden_size), effective_prefill_chunk},
                           "causal score head sample");
        }
    }
    text_arch::complete_round_state_layout(builder, out.round);
    if (!plan.causal_scoring) {
        out.grammar_masks =
            add_tensor(builder, DType::I32,
                       {dimension((parameters.model.resources().public_token_count + 31) / 32),
                        static_cast<std::int32_t>(plan.draft_window + 1),
                        static_cast<std::int32_t>(plan.max_concurrency)},
                       "grammar token masks");
        out.token_counts        = add_tensor(builder, DType::I32,
                                             {dimension(parameters.model.resources().public_token_count),
                                              static_cast<std::int32_t>(plan.max_concurrency)},
                                             "sampling token counts");
        const auto config_words = static_cast<std::int32_t>(
            (sizeof(ops::SamplingConfig) + sizeof(std::int32_t) - 1) / sizeof(std::int32_t));
        out.sampling_config = add_tensor(
            builder, DType::I32, {config_words, static_cast<std::int32_t>(plan.max_concurrency)},
            "sampling config");
    }
    out.bytes = builder.finish(kArenaAlign, "persistent layout");
    out.kv_payload_bytes =
        out.decoder.kv_payload_bytes() + (out.dflash ? out.dflash->kv_payload_bytes() : 0);
    return out;
}

WorkspacePlan build_workspace_plan(const SequencePlanImpl& plan) {
    const DeviceExecutionView device_execution{nullptr, plan.multiprocessor_count};
    const auto& parameters = *plan.parameters;
    const auto& config     = parameters.model.config().text;

    const std::uint32_t chunk_u32 = std::min(plan.prefill_chunk, plan.capacity);
    if (chunk_u32 == 0 ||
        chunk_u32 > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max()) ||
        plan.draft_window >= static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument("sequence workspace dimensions are invalid");
    }
    const auto chunk  = static_cast<std::int32_t>(chunk_u32);
    const auto drafts = static_cast<std::int32_t>(plan.draft_window);
    const auto verify = drafts + 1;
    // The continuation frame every MTP entry point carries. A four-stream model conditions its draft
    // head on the pre-final-mixer residual (hidden*count wide); the head's 2560-wide sample cannot
    // reproduce it, so the frame, the state image's per-slot copy and the round buffers all widen
    // together. On the single-stream form the number is the hidden width and nothing moves.
    const auto mtp_frame =
        config.hc ? dimension(config.hc->stream_width(config.hidden_size))
                  : dimension(config.hidden_size);
    const bool mtp_hc = config.hc.has_value() && parameters.mtp.has_value() &&
                        parameters.mtp->final_hc.has_value();
    const ops::CausalAttentionExecutionEnvelope text_envelope{1, plan.capacity};

    const auto matrix  = [](WorkspaceLayoutBuilder& layout, DType dtype, std::int32_t rows,
                           std::int32_t tokens) { (void)layout.alloc(dtype, {rows, tokens}); };
    const auto scratch = [](WorkspaceLayoutBuilder& layout, std::size_t bytes) {
        if (bytes == 0) { return; }
        auto scope = layout.scope();
        (void)layout.alloc_bytes(bytes);
    };
    const auto finish = [](const WorkspaceLayoutBuilder& layout) { return layout.peak_bytes(1); };

    const auto text_common_root = [&](WorkspaceLayoutBuilder& layout, std::int32_t tokens) {
        (void)workspace::text_prefill_roots(layout, config, tokens, plan.features.vision ? 3 : 0,
                                            plan.features.vision ? tokens : 0);
        if (config.hc) (void)workspace::text_hc_roots(layout, config, tokens);
    };
    // The four-stream state for a round that does not allocate text_prefill_roots: the residual the
    // call expands into, which run_layers reserves right after the embedding buffer.
    const auto text_hc_root = [&](WorkspaceLayoutBuilder& layout, std::int32_t tokens) {
        if (config.hc) (void)workspace::text_hc_roots(layout, config, tokens);
    };
    // The low-rank pair's own scratch, sized by the same capacity query the Op calls. With the
    // opt-in wide BF16-TC pair on (NINFER_HC_BF16TC, default OFF) and the compact BF16 weights it
    // accepts, hc.cpp's hc_mix_into may run hc_fused_pair_wide instead of hc_combine_norm + hc_mix
    // for T=9..24 (T=25..32 with NINFER_HC_BF16TC_NG4). The wide pair has its own, larger workspace
    // layout, so price the larger of the two for every wide token count this rectangle can reach.
    // With the switch off the byte count and the plan are unchanged.
    const bool hc_wide_planned = ops::detail::hc::wide_policy::enabled();
    const auto hc_mix_scratch = [&](WorkspaceLayoutBuilder& layout,
                                    const execution::HcParameters& hc, int first, int last) {
        std::size_t bytes = execution::hc_mix_workspace_capacity_bytes(hc.block_form(), first, last,
                                                                     device_execution);
        if (hc_wide_planned && hc.compact()) {
            const int first_wide = std::max(first, ops::detail::hc::wide_policy::kMinTokens);
            const int last_wide  = std::min(last, ops::detail::hc::wide_policy::max_tokens());
            if (first_wide <= last_wide) {
                const std::size_t wide =
                    ops::detail::hc::hc_fused_pair_wide_workspace_bytes(last_wide);
                bytes = std::max(bytes, wide);
            }
        }
        scratch(layout, bytes);
    };
    const auto linear_scratch = [&](WorkspaceLayoutBuilder& layout,
                                    const execution::LinearParameters& p, int first, int last) {
        scratch(layout, ops::linear_workspace_capacity_bytes(p.weight.qtype, p.weight.n, p.weight.k,
                                                             p.policy, first, last));
    };
    // QSA: both debug arms allocate buffers the production path never touches - the dense mixer for
    // NINFER_QSA_FORCE_FULL, the normalized query alone for NINFER_QSA_DENSE_READ - so the plan
    // follows the switch instead of paying for them on every run.
    const bool qsa_dense_probe = std::getenv("NINFER_QSA_FORCE_FULL") != nullptr;
    const bool qsa_read_probe  = std::getenv("NINFER_QSA_DENSE_READ") != nullptr;
    const bool qsa_enabled     = config.indexed_attention_layers != 0;
    // The QSA Ops bound a live p+1 at the configured visible ceiling (default 262144; opt-in up to
    // 1M via NINFER_QSA_VISIBLE_TOKENS), so the envelope is the resolved capacity clamped to the
    // same number execution passes.
    const std::uint32_t qsa_visible =
        std::min(plan.capacity, ops::qsa_visible_token_ceiling());
    const auto add_scratch = [&](WorkspaceLayoutBuilder& layout,
                                 const execution::LinearParameters& p, int first, int last) {
        scratch(layout, std::max(ops::linear_add_workspace_capacity_bytes(
                                p.weight.qtype, p.weight.n, p.weight.k, p.policy, first, last),
                            ops::w4a8_linear_add_workspace_capacity_bytes(p.weight.n, p.weight.k,
                                                                          first, last)));
    };
    // MTP's own QSA arm is opt-in. Price its scratch only when the experimental cache is
    // requested, so the ordinary dense MTP / text plans do not grow. All MTP entry paths that
    // may run QSA (decode batch, AR/bridge, prefill chunk) must include these reservations.
    const bool mtp_qsa_planned = qsa_enabled && parameters.mtp && parameters.mtp->indexer &&
                                 [] {
                                     const char* value = std::getenv("NINFER_MTP_QSA");
                                     return value != nullptr && *value != '\0' &&
                                            std::strtol(value, nullptr, 10) != 0;
                                 }();
    const auto mtp_qsa_scratch = [&](WorkspaceLayoutBuilder& layout, std::int32_t tokens,
                                     std::int32_t width, std::int32_t batch) {
        if (!mtp_qsa_planned) { return; }
        (void)workspace::qsa_roots(layout, config, tokens);
        (void)workspace::mtp_index_projection(layout, config, tokens);
        linear_scratch(layout, parameters.mtp->indexer->query, tokens, tokens);
        linear_scratch(layout, parameters.mtp->indexer->key, tokens, tokens);
        const qsa::QsaPlanInputs inputs = qsa::qsa_plan_inputs(
            config, width, width, batch, plan.kv_storage, qsa_visible, device_execution);
        scratch(layout, qsa::qsa_indexer_workspace_bytes(inputs));
        scratch(layout, qsa::qsa_sparse_gqa_workspace_bytes(inputs));
    };
    const auto target_body = [&](WorkspaceLayoutBuilder& layout, std::int32_t first,
                                 std::int32_t last, TextPhase phase, GdnWorkspacePath path,
                                 std::int32_t batch_size, std::int32_t min_width,
                                 std::int32_t max_width,
                                 ops::CausalAttentionExecutionEnvelope envelope) {
        // One indexed layer's Ops size their scratch from the layer's own column interval and the
        // batch it runs at. A merged prefill pass reaches the concurrency bound through the same
        // arena as the single-lane chunk, so the prefill body has to price the rectangle too.
        const std::int32_t qsa_batch =
            phase == text_arch::TextPhase::Prefill ? static_cast<std::int32_t>(plan.max_concurrency)
                                                 : batch_size;
        const qsa::QsaPlanInputs qsa_inputs =
            qsa_enabled
                ? qsa::qsa_plan_inputs(config, first, last, qsa_batch, plan.kv_storage,
                                             qsa_visible, device_execution)
                : qsa::QsaPlanInputs{};
        if (qsa_enabled) { (void)workspace::qsa_pass_bindings(layout); }
        for (const auto& block : parameters.text.layers) {
            // The four-stream correction runs before and after every mixer and before every FFN, and
            // its Down/Up scratch is the largest single reservation in the stage.
            if (block.input_hc) {
                {
                    auto stage = layout.scope();
                    hc_mix_scratch(layout, *block.input_hc, first, last);
                }
                {
                    auto stage = layout.scope();
                    hc_mix_scratch(layout, *block.post_attention_hc, first, last);
                }
            }
            {
                auto stage = layout.scope();
                if (const auto* attention =
                        std::get_if<execution::AttentionParameters>(&block.mixer)) {
                    (void)workspace::text_attention_projection(layout, config, last);
                    scratch(layout, execution::attention_projection_workspace_bytes(*attention,
                                                                                    first, last));
                    // `indexed` is false on a plain attention layer and on the FORCE_FULL reference
                    // arm, both of which run the dense mixer.
                    const bool indexed =
                        attention->indexer.has_value() && !qsa_dense_probe;
                    if (!indexed) {
                        (void)workspace::text_attention_results(layout, config, last);
                    }
                    if (!indexed || qsa_read_probe) {
                        scratch(layout, ops::causal_softmax_attention_workspace_capacity_bytes(
                                            {dimension(config.attention->head_dim),
                                             dimension(config.attention->num_attention_heads),
                                             dimension(config.attention->num_key_value_heads)},
                                            plan.kv_storage, envelope, batch_size, min_width,
                                            max_width, device_execution));
                    }
                    if (indexed) {
                        // The projection halves the indexer keeps apart, the two stateful Ops'
                        // own scratch, and the selection/record planes they publish.
                        linear_scratch(layout, attention->indexer->query, first, last);
                        linear_scratch(layout, attention->indexer->key, first, last);
                        (void)workspace::qsa_roots(layout, config, last);
                        scratch(layout, qsa::qsa_indexer_workspace_bytes(qsa_inputs));
                        scratch(layout, qsa::qsa_sparse_gqa_workspace_bytes(qsa_inputs));
                    }
                    add_scratch(layout, attention->output, first, last);
                } else {
                    const auto& gdn = std::get<execution::GdnParameters>(block.mixer);
                    (void)workspace::gdn_control(layout, config, last);
                    scratch(layout, ops::gdn_norm_control_proj_workspace_capacity_bytes(
                                        gdn.control, first, last));
                    (void)workspace::gdn_projection(layout, config, last);
                    if (path == GdnWorkspacePath::Snapshot) {
                        scratch(layout, execution::gdn_snapshot_workspace_bytes(
                                            gdn, *config.gdn, batch_size, min_width, max_width));
                    } else if (path == GdnWorkspacePath::ReplayRecord) {
                        scratch(layout, execution::gdn_record_workspace_bytes(
                                            gdn, *config.gdn, batch_size, min_width, max_width));
                    } else {
                        (void)workspace::gdn_prefill_conv(layout, config, last);
                        scratch(layout,
                                execution::gdn_projection_workspace_bytes(gdn, first, last));
                    }
                    (void)workspace::gdn_recurrent_output(layout, config, last);
                    if (path == GdnWorkspacePath::Prefill) {
                        scratch(layout,
                                ops::gated_delta_net_workspace_capacity_bytes(
                                    dimension(config.gdn->linear_num_key_heads),
                                    dimension(config.gdn->linear_num_value_heads), first, last));
                    }
                    (void)workspace::gdn_normalized_output(layout, config, last);
                    add_scratch(layout, gdn.output, first, last);
                }
            }
            auto stage = layout.scope();
            (void)workspace::post_mixer_hidden(layout, config, last);
            scratch(layout, execution::ffn_workspace_bytes(block.ffn, first, last));
        }
        if (!plan.causal_scoring) {
            linear_scratch(layout, parameters.text.output_head, first, last);
            if (parameters.text.final_hc) {
                auto stage = layout.scope();
                scratch(layout, execution::hc_mix_workspace_capacity_bytes(
                                    parameters.text.final_hc->final_form(), first, last,
                                    device_execution));
            }
        }
        if (phase == text_arch::TextPhase::Verify) {
            // The verify rectangle argmaxes its columns under the per-(row, position) grammar
            // bitmap. It copies the projection's output once (`target_logits` has to stay the
            // acceptance kernel's own operand, untouched by any mask) and keeps one bitmap block
            // per column, sized for the vocabulary the logits cover.
            const std::int32_t vocabulary = dimension(config.vocab_size);
            matrix(layout, DType::BF16, vocabulary, last);
            const std::size_t words = (static_cast<std::size_t>(vocabulary) + 31) / 32;
            scratch(layout, static_cast<std::size_t>(last) * words * sizeof(std::uint32_t));
        }
    };
    const auto mtp_post_mixer = [&](WorkspaceLayoutBuilder& layout, int first, int last) {
        linear_scratch(layout, parameters.mtp->output, first, last);
        scratch(layout, execution::ffn_workspace_bytes(parameters.mtp->ffn, first, last, true));
    };
    const auto proposal_scratch = [&](WorkspaceLayoutBuilder& layout, std::int32_t columns) {
        if (plan.proposal_head == ProposalHead::Optimized) {
            matrix(layout, DType::BF16, dimension(parameters.proposal->rows), columns);
            linear_scratch(layout, parameters.proposal->head, columns, columns);
        } else {
            linear_scratch(layout, parameters.mtp->output_head, columns, columns);
        }
    };
    const auto mtp_stem = [&](WorkspaceLayoutBuilder& layout, std::int32_t tokens,
                              bool preembedded) {
        const auto stem_scratch = [&](int first, int last) {
            if (parameters.mtp->fc_embedding) {
                linear_scratch(layout, *parameters.mtp->fc_embedding, first, last);
                linear_scratch(layout, *parameters.mtp->fc_hidden, first, last);
            } else {
                linear_scratch(layout, parameters.mtp->input_projection, first, last);
            }
        };
        if (mtp_hc) {
            // The four-stream stem's buffers are the block's own roots (see mtp_hc_roots): the
            // per-stream projection runs at `tokens` columns once per stream.
            (void)workspace::mtp_hc_roots(layout, config, tokens);
            stem_scratch(tokens, tokens);
            return;
        }
        (void)workspace::mtp_stem(layout, config, tokens, !preembedded);
        stem_scratch(1, tokens);
    };
    const auto mtp_hc_mix_scratch = [&](WorkspaceLayoutBuilder& layout, int first, int last) {
        if (!mtp_hc) { return; }
        {
            auto stage = layout.scope();
            scratch(layout, execution::hc_mix_workspace_capacity_bytes(
                                parameters.mtp->input_hc->block_form(), first, last,
                                device_execution));
        }
        {
            auto stage = layout.scope();
            scratch(layout, execution::hc_mix_workspace_capacity_bytes(
                                parameters.mtp->post_attention_hc->block_form(), first, last,
                                device_execution));
        }
        {
            auto stage = layout.scope();
            scratch(layout, execution::hc_mix_workspace_capacity_bytes(
                                parameters.mtp->final_hc->final_form(), first, last,
                                device_execution));
        }
    };
    const auto mtp_full_core = [&](WorkspaceLayoutBuilder& layout, std::int32_t tokens,
                                   ops::CausalAttentionExecutionEnvelope envelope) {
        auto core = layout.scope();
        mtp_stem(layout, tokens, false);
        (void)workspace::mtp_attention_projection(layout, config, tokens);
        scratch(layout, execution::mtp_projection_workspace_bytes(parameters.mtp->projection,
                                                                  tokens, tokens));
        (void)workspace::mtp_attention_results(layout, config, tokens);
        scratch(layout, ops::causal_softmax_attention_workspace_capacity_bytes(
                            {dimension(config.attention->head_dim),
                             dimension(config.attention->num_attention_heads),
                             dimension(config.attention->num_key_value_heads)},
                            plan.kv_storage, envelope, 1, tokens, tokens, device_execution));
        mtp_qsa_scratch(layout, tokens, tokens, 1);
        if (!mtp_hc) { (void)workspace::mtp_post_attention(layout, config, tokens); }
        mtp_post_mixer(layout, tokens, tokens);
        mtp_hc_mix_scratch(layout, 1, tokens);
    };
    const auto mtp_full_call = [&](WorkspaceLayoutBuilder& layout, std::int32_t tokens,
                                   ops::CausalAttentionExecutionEnvelope envelope,
                                   bool build_proposal) {
        auto call = layout.scope();
        matrix(layout, DType::I32, 1, tokens);
        mtp_full_core(layout, tokens, envelope);
        if (build_proposal) {
            auto proposal = layout.scope();
            proposal_scratch(layout, 1);
        }
    };
    const auto mtp_prefill_chunk = [&](WorkspaceLayoutBuilder& layout, std::int32_t first,
                                       std::int32_t last, bool preembedded) {
        auto call = layout.scope();
        if (mtp_hc) {
            (void)workspace::mtp_hc_tail_column(layout, config);
        } else {
            matrix(layout, DType::BF16, dimension(config.hidden_size), 1);
            matrix(layout, DType::BF16, dimension(config.hidden_size), 1);
        }
        {
            auto bulk = layout.scope();
            mtp_stem(layout, last, preembedded);
            matrix(layout, DType::BF16, dimension(config.attention->key_width()), last);
            matrix(layout, DType::BF16, dimension(config.attention->key_width()), last);
            scratch(layout, execution::mtp_kv_workspace_bytes(parameters.mtp->projection,
                                                              *config.attention, first, last));
            matrix(layout, DType::BF16, dimension(config.attention->key_width()), last);
        }
        matrix(layout, DType::BF16, dimension(config.attention->query_width()), 1);
        matrix(layout, DType::BF16, dimension(config.attention->query_width()), 1);
        scratch(layout, execution::mtp_query_gate_workspace_bytes(parameters.mtp->projection,
                                                                  *config.attention, 1, 1));
        matrix(layout, DType::BF16, dimension(config.attention->query_width()), 1);
        matrix(layout, DType::I32, 3, 1);
        matrix(layout, DType::BF16, dimension(config.attention->query_width()), 1);
        scratch(layout, ops::causal_softmax_attention_workspace_capacity_bytes(
                            {dimension(config.attention->head_dim),
                             dimension(config.attention->num_attention_heads),
                             dimension(config.attention->num_key_value_heads)},
                            plan.kv_storage, text_envelope, 1, 1, 1, device_execution));
        matrix(layout, DType::BF16, dimension(config.hidden_size), 1);
        matrix(layout, DType::BF16, dimension(config.hidden_size), 1);
        mtp_post_mixer(layout, 1, 1);
        mtp_hc_mix_scratch(layout, 1, 1);
        proposal_scratch(layout, 1);
    };

    WorkspacePlan out;
    WorkspaceLayoutBuilder text_prefill;
    text_common_root(text_prefill, chunk);
    // Q67/S1 (merged prefill): a merged pass keeps its rectangle metadata live across the whole
    // layer call - ids/positions/rope as [width, batch] (width*batch <= chunk columns) plus four
    // I32 row selectors - and the single-lane chunk's equivalents live in text_prefill_roots, so
    // the merged form's share is planned beside them. Without this the plan misses a few KiB that
    // the layer peak has no room for: at chunk 512 the FFN's wide workspace leaves 4 KiB of slack
    // and the merged metadata is 6 KiB, which is exactly the "wants 186613760, holds 214929408"
    // three-KiB shortfall the first live merge run hit.
    matrix(text_prefill, DType::I32, chunk, 3);
    matrix(text_prefill, DType::I32, 1, 4 * static_cast<std::int32_t>(plan.max_concurrency));
    target_body(text_prefill, 1, chunk, text_arch::TextPhase::Prefill, GdnWorkspacePath::Prefill, 1,
                1, chunk, text_envelope);
    // D1.0 / ledger 279: the GGML-expert FFN branch's first 1024-column chunk asks for 9,043,968
    // bytes at offset 109,339,904 inside a 117,631,488-byte arena - 752,384 bytes past the plan,
    // so layer 0 dies with "bad allocation" on any prompt whose first chunk reaches 1024 columns
    // (<= 768-column prompts are fine). The pricer prices the item path's products while the launch
    // also asks for the route scratch; until the two agree byte for byte, hold a fixed 2 MiB slack
    // in the text-prefill layout. It is per-layer and only affects the prefill plan.

    if (!plan.causal_scoring) {
        scratch(text_prefill,
                ops::sampling_workspace_capacity_bytes(
                    dimension(parameters.model.resources().public_token_count), 1, 1));
    }
    // D1.0 / ledger 279: the GGML-expert FFN branch's first 1024-column chunk asks for 9,043,968
    // bytes at offset 109,339,904 inside this arena - 752,384 bytes past the plan - so layer 0 dies
    // with "bad allocation" on any prompt whose first chunk reaches 1024 columns (<= 768 columns is
    // fine). The layout's peak is owned by inner scopes, so the slack has to be added to the returned
    // size rather than to the builder's cursor. 2 MiB covers the measured 735 KiB shortfall with room.
    out.text_prefill = finish(text_prefill) + (std::size_t{2} << 20);
    // S0: the width classes, and what each one costs. Printed from the same planner that sizes the
    // arena, so the number next to a class IS its memory bound - the criterion that X1 (1x.4e) was
    // missing when a 921-column request outgrew a plan built for 1024.
    if (std::getenv("NINFER_SHAPE_REPORT") != nullptr) {
        // The class set comes from one place (shape_class.h) instead of an inline list here: S0's
        // whole point is that a width is rounded up to a class, so the classes have to be named once.
        for (const std::int32_t width : execution::kPrefillShapeClasses) {
            if (width > static_cast<std::int32_t>(plan.prefill_chunk)) { continue; }
            WorkspaceLayoutBuilder probe;
            text_common_root(probe, width);
            target_body(probe, 1, width, text_arch::TextPhase::Prefill, GdnWorkspacePath::Prefill, 1,
                        1, width, text_envelope);
            std::fprintf(stderr, "[shape] class width=%d bytes=%zu\n", width, finish(probe));
            std::fflush(stderr);
        }
    }

    if (plan.causal_scoring) {
        WorkspaceLayoutBuilder causal_score;
        matrix(causal_score, DType::BF16, dimension(config.vocab_size),
               static_cast<std::int32_t>(kCausalScoreTile));
        matrix(causal_score, DType::I32, 1, static_cast<std::int32_t>(kCausalScoreTile));
        matrix(causal_score, DType::FP32, 1, static_cast<std::int32_t>(kCausalScoreTile));
        // The top-K view of the same tile: kScoreTopkCapacity candidates per column, plus the
        // per-column log-normalizer. Planned unconditionally (0.5 MiB at 1024 columns) so a scoring
        // engine can answer either entry point without a second plan.
        matrix(causal_score, DType::I32, static_cast<std::int32_t>(kScoreTopkCapacity),
               static_cast<std::int32_t>(kCausalScoreTile));
        matrix(causal_score, DType::FP32, static_cast<std::int32_t>(kScoreTopkCapacity),
               static_cast<std::int32_t>(kCausalScoreTile));
        matrix(causal_score, DType::FP32, 1, static_cast<std::int32_t>(kCausalScoreTile));
        linear_scratch(causal_score, parameters.text.output_head, 1, kCausalScoreTile);
        out.causal_score = finish(causal_score);
    }

    if (!plan.causal_scoring) {
        for (std::int32_t batch = 1; batch <= static_cast<std::int32_t>(plan.max_concurrency);
             ++batch) {
            WorkspaceLayoutBuilder ordinary;
            matrix(ordinary, DType::BF16, dimension(config.hidden_size), batch);
            text_hc_root(ordinary, batch);
            target_body(ordinary, batch, batch, text_arch::TextPhase::Verify,
                        GdnWorkspacePath::Snapshot, batch, 1, 1, text_envelope);
            scratch(ordinary,
                    ops::sampling_workspace_capacity_bytes(
                        dimension(parameters.model.resources().public_token_count), batch, batch));
            out.ordinary_round = std::max(out.ordinary_round, finish(ordinary));
        }
    }

    if (plan.features.mtp()) {
        WorkspaceLayoutBuilder mtp_prefill;
        text_common_root(mtp_prefill, chunk);
        target_body(mtp_prefill, 1, chunk, text_arch::TextPhase::Prefill, GdnWorkspacePath::Prefill,
                    1, 1, chunk, text_envelope);
        matrix(mtp_prefill, DType::I32, 1, chunk);
        if (plan.features.vision) {
            matrix(mtp_prefill, DType::BF16, dimension(config.hidden_size), chunk);
            (void)workspace::visual_scatter_indices(mtp_prefill, chunk);
        }
        mtp_prefill_chunk(mtp_prefill, 1, chunk, plan.features.vision);
        if (mtp_qsa_planned) {
            (void)workspace::mtp_attention_projection(mtp_prefill, config, chunk);
            scratch(mtp_prefill, execution::mtp_projection_workspace_bytes(
                                     parameters.mtp->projection, chunk, chunk));
            mtp_qsa_scratch(mtp_prefill, chunk, chunk, 1);
        }
        for (std::int32_t i = 1; i < drafts; ++i) {
            matrix(mtp_prefill, DType::BF16, dimension(config.hidden_size), 1);
            mtp_full_call(mtp_prefill, 1, text_envelope, true);
        }
        out.mtp_prefill = finish(mtp_prefill);

        WorkspaceLayoutBuilder mtp_batch;
        mtp_full_call(mtp_batch, verify, text_envelope, false);
        WorkspaceLayoutBuilder mtp_ar;
        mtp_full_call(mtp_ar, 1, text_envelope, true);
        WorkspaceLayoutBuilder mtp_align;
        mtp_full_call(mtp_align, 1, text_envelope, false);
        WorkspaceLayoutBuilder mtp_proposal;
        proposal_scratch(mtp_proposal, 1);
        const std::size_t accept = ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(
            dimension(parameters.model.resources().public_token_count), drafts, drafts, 1, 1);
        out.mtp_round = std::max({accept, finish(mtp_batch), finish(mtp_ar), finish(mtp_proposal)});
        out.ordinary_round = std::max(out.ordinary_round, finish(mtp_align));

        for (std::int32_t batch = 1; batch <= static_cast<std::int32_t>(plan.max_concurrency);
             ++batch) {
            const std::int32_t aggregate = batch * verify;
            WorkspaceLayoutBuilder target;
            matrix(target, DType::BF16, mtp_frame, aggregate);
            target_body(target, aggregate, aggregate, text_arch::TextPhase::Verify,
                        GdnWorkspacePath::ReplayRecord, batch, verify, verify, text_envelope);

            const auto mtp_decode_core = [&](WorkspaceLayoutBuilder& layout, std::int32_t width) {
                const std::int32_t tokens = batch * width;
                auto core                 = layout.scope();
                mtp_stem(layout, tokens, false);
                (void)workspace::mtp_attention_projection(layout, config, tokens);
                scratch(layout, execution::mtp_projection_workspace_bytes(
                                    parameters.mtp->projection, tokens, tokens));
                (void)workspace::mtp_attention_results(layout, config, tokens);
                scratch(layout,
                        ops::causal_softmax_attention_workspace_capacity_bytes(
                            {dimension(config.attention->head_dim),
                             dimension(config.attention->num_attention_heads),
                             dimension(config.attention->num_key_value_heads)},
                            plan.kv_storage, text_envelope, batch, width, width, device_execution));
                mtp_qsa_scratch(layout, tokens, width, batch);
                if (!mtp_hc) { (void)workspace::mtp_post_attention(layout, config, tokens); }
                mtp_post_mixer(layout, tokens, tokens);
                mtp_hc_mix_scratch(layout, 1, tokens);
            };

            WorkspaceLayoutBuilder alignment;
            mtp_decode_core(alignment, verify);
            WorkspaceLayoutBuilder ar;
            mtp_decode_core(ar, 1);
            WorkspaceLayoutBuilder proposal;
            proposal_scratch(proposal, batch);
            const std::size_t batch_accept =
                ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(
                    dimension(parameters.model.resources().public_token_count), drafts, drafts,
                    batch, batch);
            out.mtp_round = std::max({out.mtp_round, finish(target), finish(alignment), finish(ar),
                                      finish(proposal), batch_accept});
        }
    }

    if (plan.features.masked_draft()) {
        {
            const auto* draft                  = &*parameters.model.config().draft;
            const bool pack_draft              = draft->pack_native;
            const auto dflash_context_capacity = [&](std::int32_t width, std::int32_t batch,
                                                     bool compact_input) {
                const auto tokens = width * batch;
                WorkspaceLayoutBuilder layout;
                if (compact_input) {
                    matrix(layout, DType::BF16,
                           dimension(config.hidden_size *
                                     std::uint64_t(draft->target_layer_ids.size())),
                           tokens);
                }
                if (pack_draft) {
                    // The pack-native drafter owns its context buffers and rings outright; the
                    // engine only converts the taps in its own scratch.
                    return finish(layout);
                }
                if (draft->dflash2.has_value()) {
                    const auto local_width =
                        std::min(width, dimension(draft->sliding_window.value_or(0)));
                    (void)workspace::dflash_context(layout, config, *draft, local_width * batch);
                    linear_scratch(layout, parameters.draft->feature_projection,
                                   local_width * batch, local_width * batch);
                    scratch(layout, ops::context_kv_materialize_workspace_capacity_bytes(
                                        batch, local_width, local_width));
                    return finish(layout);
                }
                (void)workspace::dflash_context(layout, config, *draft, tokens);
                linear_scratch(layout, parameters.draft->feature_projection, tokens, tokens);
                {
                    auto layer = layout.scope();
                    (void)workspace::dflash_context_layer(layout, config, *draft, tokens);
                }
                return finish(layout);
            };
            const auto dflash_proposal_capacity = [&](std::int32_t width, std::int32_t batch) {
                WorkspaceLayoutBuilder layout;
                const std::int32_t tokens = width * batch;
                matrix(layout, DType::BF16, dimension(config.hidden_size), tokens);
                if (pack_draft) {
                    // Two plain Linears (our head and the pack's selector projection run outside the
                    // arena; the pack drafter owns its own buffers): the block's embedded rows,
                    // the head's input rectangle and its unary scores. A window of at most seven
                    // drafts runs the pack's trained eight-row block; a wider window runs the true
                    // sixteen-row block (anchor + fifteen masks), whose extra rows are real
                    // proposals, so the head rectangle is sized to the wider of the two.
                    const std::int32_t kPackBlockRows = drafts > 7 ? 16 : 8;
                    const auto mask_columns = drafts * batch;
                    const auto real_columns =
                        std::min<std::int32_t>(mask_columns, kPackBlockRows - 1);
                    matrix(layout, DType::I32, kPackBlockRows, 1);
                    matrix(layout, DType::BF16, dimension(config.hidden_size), kPackBlockRows);
                    matrix(layout, DType::BF16, dimension(config.hidden_size), real_columns);
                    matrix(layout, DType::FP32, dimension(draft->dflash2->selector_top_k),
                           real_columns);
                    if (const char* force = std::getenv("NINFER_DFLASH2_BLOCK16");
                        force != nullptr && force[0] != '0') {
                        matrix(layout, DType::I32, 16, 1);
                        matrix(layout, DType::BF16, dimension(config.hidden_size), 16);
                        matrix(layout, DType::BF16, dimension(config.hidden_size), mask_columns);
                        matrix(layout, DType::FP32, dimension(draft->dflash2->selector_top_k),
                               mask_columns);
                    }
                    const auto& head = parameters.text.output_head;
                    const auto head_columns =
                        std::max<std::int32_t>(real_columns, batch * drafts > 7 ? mask_columns : 0);
                    // T16 task-79: reserve the per-producer log-sum-exp partials too, so the
                    // optional log_z_tail output can be requested at run time (NINFER_DF2_TREE16_SINK)
                    // without an arena overflow; nullptr still skips the reductions.
                    scratch(layout, ops::linear_topk_workspace_capacity_bytes(
                                        head.weight.qtype, head.weight.n, head.weight.k,
                                        head_columns, head_columns, /*with_log_z_tail=*/true));
                    // NINFER_DFLASH2_PACK_HEAD=linear: the A/B arm runs the engine's plain Q5
                    // Linear into full logits and the reference df2_topk. Its buffers are sized
                    // here too, once, because the planner is the only place that can.
                    if (const char* head_mode = std::getenv("NINFER_DFLASH2_PACK_HEAD");
                        head_mode != nullptr && std::string(head_mode) == "linear") {
                        const std::int32_t vocab = dimension(config.vocab_size);
                        const std::int32_t top_k =
                            dimension(draft->dflash2->selector_top_k);
                        matrix(layout, DType::BF16, vocab, real_columns);
                        matrix(layout, DType::FP32, real_columns * vocab, 1);
                        matrix(layout, DType::I32, real_columns * top_k, 1);
                        matrix(layout, DType::FP32, real_columns * top_k, 1);
                    }
                    return finish(layout);
                }
                if (draft->dflash2.has_value()) {
                    // The block's own K/V planes outlive every pass (one pair per draft layer), so
                    // they are allocated beside the residual and outside the per-layer scope.
                    for (std::size_t i = 0; i < parameters.draft->layers.size(); ++i) {
                        matrix(layout, DType::BF16, dimension(draft->attention.key_width()), tokens);
                        matrix(layout, DType::BF16, dimension(draft->attention.key_width()), tokens);
                    }
                    const auto prepare = [&] {
                        (void)workspace::dflash2_branch(layout, config, *draft, width, batch);
                        scratch(layout,
                                ops::rmsnorm_dynamic_grouped_conv_prepare_workspace_capacity_bytes(
                                    dimension(config.hidden_size), width, width, batch, batch));
                    };
                    {
                        auto attention = layout.scope();
                        prepare();
                        matrix(layout, DType::BF16, dimension(draft->attention.query_width()),
                               tokens);
                        matrix(layout, DType::BF16, dimension(draft->attention.key_width()),
                               tokens);
                        matrix(layout, DType::BF16, dimension(draft->attention.key_width()),
                               tokens);
                        matrix(layout, DType::BF16, dimension(draft->attention.query_width()),
                               tokens);
                        scratch(layout, ops::sliding_window_attention_workspace_capacity_bytes(
                                            {dimension(draft->attention.head_dim),
                                             dimension(draft->attention.num_attention_heads),
                                             dimension(draft->attention.num_key_value_heads)},
                                            dimension(draft->sliding_window.value_or(0)),
                                            {0, plan.capacity}, width, width, batch));
                        scratch(layout,
                                ops::linear_dynamic_grouped_conv_add_workspace_capacity_bytes(
                                    dimension(config.hidden_size),
                                    dimension(draft->attention.query_width()), width, width, batch,
                                    batch));
                    }
                    {
                        auto mlp = layout.scope();
                        prepare();
                        matrix(layout, DType::BF16, dimension(draft->intermediate_size), tokens);
                        for (const auto& block : parameters.draft->layers) {
                            const auto& p = block.mlp.gate_up;
                            scratch(layout, ops::linear_swiglu_workspace_capacity_bytes(
                                                p.weight.qtype, p.weight.n, p.weight.k, p.policy,
                                                tokens, tokens));
                        }
                        scratch(
                            layout,
                            ops::linear_dynamic_grouped_conv_add_workspace_capacity_bytes(
                                dimension(config.hidden_size),
                                dimension(draft->intermediate_size), width, width, batch, batch));
                    }
                    const auto mask_columns = drafts * batch;
                    matrix(layout, DType::BF16, dimension(config.hidden_size), mask_columns);
                    matrix(layout, DType::FP32, dimension(draft->dflash2->selector_top_k),
                           mask_columns);
                    const auto& head = plan.proposal_head == ProposalHead::Optimized
                                           ? parameters.proposal->head
                                           : parameters.draft->output_head;
                    scratch(layout, ops::linear_topk_workspace_capacity_bytes(
                                        head.weight.qtype, head.weight.n, head.weight.k,
                                        mask_columns, mask_columns, /*with_log_z_tail=*/true));
                    matrix(layout, DType::BF16, dimension(draft->dflash2->selector_rank),
                           mask_columns);
                    linear_scratch(layout, parameters.draft->selector->hidden_projection,
                                   mask_columns, mask_columns);
                    scratch(layout, ops::candidate_selector_path_workspace_capacity_bytes(
                                        drafts, drafts, batch, batch));
                    return finish(layout);
                }
                {
                    auto attention = layout.scope();
                    (void)workspace::dflash_attention(layout, config, *draft, tokens);
                    scratch(layout,
                            std::max(ops::sliding_window_attention_workspace_capacity_bytes(
                                         {dimension(draft->attention.head_dim),
                                          dimension(draft->attention.num_attention_heads),
                                          dimension(draft->attention.num_key_value_heads)},
                                         dimension(draft->sliding_window.value_or(0)),
                                         {0, plan.capacity}, width, width, batch),
                                     ops::context_softmax_attention_workspace_capacity_bytes(
                                         {dimension(draft->attention.head_dim),
                                          dimension(draft->attention.num_attention_heads),
                                          dimension(draft->attention.num_key_value_heads)},
                                         {0, plan.capacity}, width, width, batch)));
                    for (const auto& block : parameters.draft->layers) {
                        add_scratch(layout, block.output, tokens, tokens);
                    }
                }
                {
                    auto mlp = layout.scope();
                    (void)workspace::dflash_mlp(layout, config, *draft, tokens);
                    for (const auto& block : parameters.draft->layers) {
                        const auto& p = block.mlp.gate_up;
                        scratch(layout, ops::linear_swiglu_workspace_capacity_bytes(
                                            p.weight.qtype, p.weight.n, p.weight.k, p.policy,
                                            tokens, tokens));
                    }
                    for (const auto& block : parameters.draft->layers) {
                        add_scratch(layout, block.mlp.down, tokens, tokens);
                    }
                }
                matrix(layout, DType::BF16, dimension(config.hidden_size), drafts * batch);
                matrix(layout, DType::BF16, dimension(config.hidden_size), drafts * batch);
                if (plan.proposal_head == ProposalHead::Optimized) {
                    matrix(layout, DType::BF16, dimension(parameters.proposal->rows),
                           drafts * batch);
                } else {
                    matrix(layout, DType::BF16, dimension(config.vocab_size), drafts * batch);
                }
                const auto& head = plan.proposal_head == ProposalHead::Optimized
                                       ? parameters.proposal->head
                                       : parameters.draft->output_head;
                linear_scratch(layout, head, drafts * batch, drafts * batch);
                return finish(layout);
            };

            out.dflash_context = dflash_context_capacity(chunk, 1, false);
            for (std::int32_t batch = 1; batch <= static_cast<std::int32_t>(plan.max_concurrency);
                 ++batch) {
                const std::int32_t aggregate = verify * batch;
                WorkspaceLayoutBuilder target;
                matrix(target, DType::BF16, dimension(config.hidden_size), aggregate);
                target_body(target, aggregate, aggregate, text_arch::TextPhase::Verify,
                            GdnWorkspacePath::ReplayRecord, batch, verify, verify, text_envelope);
                const std::size_t accept =
                    draft->dflash2.has_value()
                        ? ops::speculative_accept_sparse_drafts_workspace_capacity_bytes(
                              dimension(parameters.model.resources().public_token_count), {false},
                              drafts, drafts, batch, batch)
                        : ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(
                              dimension(parameters.model.resources().public_token_count), drafts,
                              drafts, batch, batch);
                const std::size_t proposal = dflash_proposal_capacity(verify, batch);
                out.dflash_round =
                    std::max({out.dflash_round, finish(target), accept,
                              dflash_context_capacity(verify, batch, true), proposal});
            }
        }
    }

    if (std::getenv("NINFER_ALLOC_DEBUG") != nullptr) {
        // Which of the seven stages actually sizes the work arena, and by how much. Without this
        // the capacity is one opaque number and a request that outgrows it cannot be attributed to
        // a stage.
        std::fprintf(stderr,
                     "[stage] workspace: prefill %zu round %zu mtp_prefill %zu mtp_round %zu "
                     "dflash_ctx %zu dflash_round %zu causal_score %zu chunk %u\n",
                     out.text_prefill, out.ordinary_round, out.mtp_prefill, out.mtp_round,
                     out.dflash_context, out.dflash_round, out.causal_score, plan.prefill_chunk);
        std::fflush(stderr);
    }
    out.general_capacity =
        std::max({out.text_prefill, out.ordinary_round, out.mtp_prefill, out.mtp_round,
                  out.dflash_context, out.dflash_round, out.causal_score});
    // DFlash merged prefill keeps its compact [feature,width,batch] tap plane transient inside the
    // general work arena. Reserve it in the general budget (before vision handoff placement) so
    // masked-draft merged passes can use the full prefill_chunk columns instead of a tiny 512-wide
    // rectangle. Only pack-native multi-sequence scenes allocate this plane.
    if (const auto& draft = parameters.model.config().draft;
        draft && draft->pack_native && plan.max_concurrency > 1 && plan.prefill_chunk > 0) {
        const std::size_t feature_width =
            static_cast<std::size_t>(dimension(parameters.model.config().text.hidden_size)) *
            draft->target_layer_ids.size();
        out.dflash_prefill_features =
            feature_width * static_cast<std::size_t>(plan.prefill_chunk) * 2U;
        out.general_capacity += out.dflash_prefill_features + 65536U;
    }
    out.capacity = out.general_capacity;
    if (plan.features.vision) {
        std::uint32_t merged = static_cast<std::uint32_t>(
            std::min<std::uint64_t>(plan.capacity, kMaximumVisionItemTokens));
        // The vision encode workspace is sized for the largest image item; at a long max_context
        // that reservation competes with the streamed-QSA/drafter footprint. A bounded override
        // keeps the vision capability while fitting a memory-constrained concurrent scene; an
        // image whose merged token count exceeds the bound is rejected by request planning.
        if (const char* cap = std::getenv("NINFER_VISION_MAX_MERGED_TOKENS")) {
            const long parsed = std::strtol(cap, nullptr, 10);
            if (parsed > 0 && parsed < static_cast<long>(merged)) {
                merged = static_cast<std::uint32_t>(parsed);
                std::fprintf(stderr, "[vision] workspace max merged tokens capped to %u (env)\n",
                             merged);
            }
        }
        out.vision = execution::VisionContext::plan_workspace(
            *parameters.model.config().vision, *parameters.vision, merged, out.general_capacity);
        out.capacity = std::max(out.capacity, out.vision->capacity_bytes);
    }
    if (std::getenv("NINFER_ALLOC_DEBUG") != nullptr) {
        std::fprintf(stderr, "[stage] workspace total=%zu text=%zu vision_cap=%zu\n",
                     out.capacity, out.general_capacity,
                     out.vision ? out.vision->capacity_bytes : 0U);
        std::fflush(stderr);
    }
    return out;
}

void validate_target_options(const execution::Parameters& parameters, DeviceContext& device,
                             const EngineOptions& options) {
    if (!parameters.model.config().text.attention ||
        parameters.model.config().text.full_attention_layers == 0) {
        throw std::invalid_argument("Qwen3.5 Program requires at least one full-attention layer");
    }
    if (parameters.model.options() != models::load_options(options)) {
        throw std::invalid_argument(
            "loaded components do not match the requested execution options");
    }
    // appendix FR: the draft's trained position capacity. Verified before touching this: it is read
    // NOWHERE else in the tree (no buffer, profile or kernel is sized by it) and the draft's RoPE
    // angle is computed from the position, so exceeding it is mathematically well defined - the
    // guard is a POLICY check whose only stake is the draft's proposal quality. The text model is
    // allowed past ITS trained capacity through YaRN (scaled_position_capacity below); the draft has
    // no scaling, so it is the binding constraint and caps the engine at 256K whenever dflash2 is on.
    // NINFER_DRAFT_ALLOW_POSITION_OVERRUN=<nonzero> requests the overrun explicitly, so its real
    // consequence (acceptance rate beyond the trained range) can be measured instead of assumed.
    // appendix FS (S-A): this used to REFUSE the whole engine when max_context exceeded the draft's
    // trained range. It no longer does. The policy now lives in draft_needs_ordinary_fallback, which
    // marks such work for the ordinary round: decode.cpp routes those batches there, graphs.cpp
    // builds that family alongside the draft's, and the sequence planner pays its allowance. So the
    // draft's range stops being a deployment limit while the draft itself still never runs outside
    // it (unless NINFER_DRAFT_ALLOW_POSITION_OVERRUN asks for exactly that).
    const std::uint64_t position_capacity =
        parameters.model.config().text.rope_parameters
            ? parameters.model.config().text.rope_parameters->scaled_position_capacity(
                  parameters.model.config().text.max_position_embeddings)
            : parameters.model.config().text.max_position_embeddings;
    if (options.max_context == 0 || options.max_context > position_capacity) {
        throw std::invalid_argument("max_context exceeds the configured position capacity");
    }
    if (options.prefill_chunk == 0 || options.prefill_chunk % kPrefillChunkAlignment != 0) {
        throw std::invalid_argument("prefill_chunk must be a nonzero multiple of 128");
    }
    if (options.max_concurrency == 0 || options.max_concurrency > kMaximumConcurrency) {
        throw std::invalid_argument("max_concurrency must be in [1,8]");
    }
    const std::uint32_t logical_pages = page_count(options.max_context);
    const std::uint32_t minimum_pages = std::max(logical_pages, options.max_concurrency);
    const std::uint64_t maximum_pages64 =
        static_cast<std::uint64_t>(options.max_concurrency) * logical_pages;
    if (maximum_pages64 > std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("maximum Main KV page count exceeds uint32");
    }
    switch (options.kv_capacity.mode) {
    case KvCapacityMode::Explicit: {
        if (options.kv_capacity.explicit_tokens < options.max_context) {
            throw std::invalid_argument("kv_capacity must be at least max_context");
        }
        const std::uint32_t requested_pages = page_count(options.kv_capacity.explicit_tokens);
        if (requested_pages < minimum_pages || requested_pages > maximum_pages64) {
            throw std::invalid_argument(
                "kv_capacity is outside the usable range for max_context and max_concurrency");
        }
        break;
    }
    case KvCapacityMode::Automatic:
        break;
    default:
        throw std::invalid_argument("unknown kv_capacity policy");
    }
    switch (options.speculative.backend) {
    case SpeculativeBackend::None:
        if (options.speculative.draft_tokens != 0 ||
            options.speculative.proposal_head != ProposalHead::Full) {
            throw std::invalid_argument(
                "disabled speculative decoding requires draft_tokens=0 and the full proposal head");
        }
        break;
    case SpeculativeBackend::Mtp:
        if (options.speculative.draft_tokens == 0 ||
            options.speculative.draft_tokens > kMaximumMtpDraftTokens) {
            throw std::invalid_argument("MTP draft window must be in [1,15]");
        }
        break;
    case SpeculativeBackend::DFlash:
    case SpeculativeBackend::DFlash2: {
        const bool pack_native =
            parameters.model.config().draft && parameters.model.config().draft->pack_native;
        if ((!parameters.draft && !pack_native) ||
            (options.speculative.backend == SpeculativeBackend::DFlash2) !=
                parameters.model.config().draft->dflash2.has_value()) {
            throw std::invalid_argument(
                "selected masked draft backend is not supported by this target");
        }
        if (options.speculative.draft_tokens == 0 || options.speculative.draft_tokens > 15) {
            throw std::invalid_argument("masked draft window must be in [1,15]");
        }
        break;
    }
    }
    // RTX 5090 (sm_120a) runs the full format matrix including NVFP4 weights and NVFP4 KV.
    // RTX 4090 (sm_89) and RTX 2080 Ti (sm_75) run every groupwise-int path plus FP8 weights
    // (plain FP8 tensor core MMA) and BF16/INT8/FP8/K8V4 KV; NVFP4 dispatch rejects those
    // weights and KV storages with explicit errors instead.
    const int capability = device.compute_capability();
    if (capability != 120 && capability != 89 && capability != 75) {
        throw std::invalid_argument(
            "Qwen3.5 family runtime requires an RTX 5090 (compute capability 12.0), an "
            "RTX 4090 (compute capability 8.9) or an RTX 2080 Ti (compute capability 7.5)");
    }
}

std::unique_ptr<SequencePlanImpl> build_sequence_candidate(const SequencePlanningInputs& inputs,
                                                           std::uint32_t main_page_groups,
                                                           std::uint32_t resident_page_groups) {
    if (main_page_groups == 0) {
        throw std::invalid_argument("Main KV physical page count must be positive");
    }
    auto impl                  = std::make_unique<SequencePlanImpl>();
    impl->parameters           = inputs.parameters;
    impl->capacity             = inputs.capacity;
    impl->main_page_groups     = main_page_groups;
    // The execution table is sized by the logical count; only the Device page pool follows the
    // resident one. Both zero means "fully resident", which is what the persistent layout then does.
    impl->logical_page_groups  = main_page_groups;
    impl->resident_page_groups = resident_page_groups;
    impl->kv_capacity          = static_cast<std::uint32_t>(checked_i32(
        static_cast<std::uint64_t>(main_page_groups) * static_cast<std::uint32_t>(kPagedKVPageSize),
        "resolved Paged KV capacity exceeds int32"));
    impl->max_concurrency      = inputs.max_concurrency;
    impl->prefill_chunk        = inputs.prefill_chunk;
    impl->draft_window         = inputs.draft_window;
    impl->adaptive_draft_window = inputs.adaptive_draft_window;
    impl->speculative_backend  = inputs.speculative_backend;
    impl->proposal_head        = inputs.proposal_head;
    impl->draft_conf           = inputs.draft_conf;
    impl->features             = inputs.features;
    impl->use_cuda_graph       = inputs.use_cuda_graph;
    impl->causal_scoring       = inputs.causal_scoring;
    impl->device               = inputs.device;
    impl->state_image_vmm_granularity = inputs.state_image_vmm_granularity;
    impl->multiprocessor_count = inputs.multiprocessor_count;
    impl->context_cache        = inputs.context_cache;
    impl->kv_storage           = inputs.kv_storage;
    impl->persistent           = persistent_layout(*impl);
    if (!impl->context_cache.host_capacity_bytes) {
        // Default Host capacity covers 8 GiB of KV bytes plus eight complete StateImages.
        impl->context_cache.host_capacity_bytes =
            checked_add(8ULL * 1024 * 1024 * 1024,
                        checked_mul(8, impl->persistent.state_images.host.image_bytes,
                                    "Host context state default overflow"),
                        "Host context default overflow");
    }
    impl->workspace = build_workspace_plan(*impl);
    if (impl->use_cuda_graph) {
        // Definitions remain per execution profile, but only one executable is instantiated for
        // each reachable node-topology class. These bounds cover the largest profile installed in
        // each class and the driver/module state materialized while qualifying all definitions.
        if (impl->speculative_backend == SpeculativeBackend::None) {
            impl->graph_allowance_bytes = checked_mul(12ULL * kMiB, impl->max_concurrency,
                                                      "ordinary exact-b graph allowance");
        } else if (impl->speculative_backend == SpeculativeBackend::Mtp) {
            const auto profiles = mtp_graph_profiles(impl->capacity, impl->draft_window);
            const std::size_t per_batch_allowance = graph_topology_allowance(
                profiles,
                [&](GraphExecutionProfile profile) {
                    const std::uint64_t final_visible = std::min<std::uint64_t>(
                        impl->capacity,
                        static_cast<std::uint64_t>(profile.max) + 2ULL * impl->draft_window);
                    return (final_visible <= 4096 ? 12ULL : 82ULL) * kMiB;
                },
                "MTP graph allowance");
            impl->graph_allowance_bytes = checked_mul(per_batch_allowance, impl->max_concurrency,
                                                      "MTP exact-b graph allowance");
        } else {
            // task126 measured envelope (2026-12-25, q4native 262k, release build):
            //   C1 k1..7 +548.0..+554.5 MiB; C2 k3 +412.0 MiB;
            //   C4 k1..7 +582.5..+695.0 MiB (k1 +695.0, k4 +655.4); C8 k3 +742.3 MiB.
            // DFlash2 captures only the Finish family. graphs.cpp collapses every frontier profile
            // to topology_class 0 before the per-batch multiplier, so one executable topology is
            // built per captured batch (up to 6 frontier profiles each), not the six forward
            // topology classes that dflash_graph_profiles() describes. The old 6-class × 64 MiB +
            // 8 MiB allowance was therefore both structurally stale and ~0.2 GiB too small.
            // task132: graphs.cpp captures only batches 1..dflash2_finish_batch_limit(max_concurrency)
            // (default 1; env 0 restores all batches). Price the reserve from that same capture
            // limit instead of max_concurrency so a C4/C8 engine that only captures batch 1 does
            // not reserve 96/224 MiB of executable headroom it never uses: 640 MiB + 32 MiB *
            // (captured_batches - 1). Worst measured multi-exec C4 (695) fits its 736 reserve when
            // all batches are captured; C1 (554.5) has 85.5 MiB margin at the 640 baseline. The
            // batch-1-only C4 capture still has to be measured against 640 (`[graph] capture
            // measured`); if it exceeds, increase the 640 base rather than silently recapturing.
            const std::uint32_t finish_batch_limit =
                dflash2_finish_batch_limit(impl->max_concurrency);
            const std::size_t batch_topologies =
                finish_batch_limit > 1 ? static_cast<std::size_t>(finish_batch_limit - 1U)
                                       : std::size_t{0};
            impl->graph_allowance_bytes = checked_add(
                640ULL * kMiB,
                checked_mul(batch_topologies, 32ULL * kMiB,
                            "DFlash Finish per-batch graph allowance"),
                "DFlash Finish graph allowance");
        }
        // appendix FS: when the draft cannot cover the capacity, graphs.cpp builds the ordinary family
        // AS WELL to serve those rounds, so its allowance is paid on top of the backend's - the same
        // 12 MiB per exact B that an ordinary-backend engine pays above (line 909).
        if (draft_needs_ordinary_fallback(*impl->parameters, impl->capacity)) {
            impl->graph_allowance_bytes = checked_add(
                impl->graph_allowance_bytes,
                checked_mul(12ULL * kMiB, impl->max_concurrency,
                            "ordinary fallback graph allowance"),
                "sequence graph allowance");
        }
    }

    impl->device_reservation_bytes = checked_add(
        checked_add(
            checked_add(impl->persistent.bytes, impl->persistent.state_image_vmm_bytes,
                        "sequence state image memory plan"),
            impl->workspace.capacity, "sequence memory plan"),
        impl->graph_allowance_bytes, "sequence graph allowance");
    // P1b (KV tier plan): the candidate already knows the three terms its total is made of. A dump
    // under NINFER_DUMP_SEQUENCE_PLAN names them, so a backend that costs 7 GB more than another can
    // be attributed to persistent memory, workspace or graphs instead of argued about.
    if (std::getenv("NINFER_DUMP_SEQUENCE_PLAN") != nullptr) {
        std::fprintf(stderr,
                     "[seq-plan] lanes=%u persistent=%zu state_image_vmm=%zu workspace=%zu "
                     "graph=%zu total=%zu\n",
                     impl->max_concurrency, impl->persistent.bytes,
                     impl->persistent.state_image_vmm_bytes, impl->workspace.capacity,
                     impl->graph_allowance_bytes, impl->device_reservation_bytes);
        std::fflush(stderr);
    }
    return impl;
}

} // namespace

std::size_t reprice_graph_allowance(SequencePlannerImpl& planner, bool capture_graphs) {
    if (planner.minimum == nullptr) { return 0; }
    const std::size_t      before = planner.minimum->graph_allowance_bytes;
    SequencePlanningInputs inputs = planner.inputs;
    inputs.use_cuda_graph         = capture_graphs;
    // Same minimum page count, same layout inputs: only the graph decision moves, so the rebuilt
    // anchor differs from the old one by exactly the graph term. The resident pool stays logical
    // (0 = fully resident), which is what the anchor always was.
    auto              rebuilt = build_sequence_candidate(inputs, planner.minimum->main_page_groups, 0);
    const std::size_t after   = rebuilt->graph_allowance_bytes;
    if (before == after) {
        // Nothing to reprice (the decision already matched the plan): keep the plan that exists.
        planner.inputs.use_cuda_graph   = capture_graphs;
        planner.minimum->use_cuda_graph = capture_graphs;
        return 0;
    }
    planner.inputs.use_cuda_graph   = capture_graphs;
    planner.minimum                 = std::move(rebuilt);
    // The residency solver reads the anchor's fixed part as `minimum_device_reservation_bytes`
    // minus the payload of the minimum page count, so the curve has to move with the plan; the
    // per-page stride and the residency strides do not (the graph term is page-count independent).
    planner.curve.minimum_device_reservation_bytes = planner.minimum->device_reservation_bytes;
    return before > after ? before - after : 0;
}

// The DFlash2 block is eight trained rows (anchor plus seven masks), but the masked verify path
// accepts a wider window: the planner admits a masked draft window in [1,15] and the wide verify
// commits up to 16 rows (upstream's >8-row wide-verify path, a15edeefe). The window is clamped to
// that admitted range rather than to the trained row count so the acceptance curve can be measured
// at 12/15 on the Qwen4 draft; the older Flash-Next path measured 8 worse than 7 (0.0400 vs
// 0.0968), which is why this used to stop at seven.
constexpr std::uint32_t kDFlash2MaximumDraftTokens = 15;

std::uint32_t clamped_draft_window(const execution::Parameters& parameters,
                                   const EngineOptions& options) {
    const std::uint32_t requested = options.speculative.draft_tokens;
    if (options.speculative.backend != SpeculativeBackend::DFlash2 ||
        requested <= kDFlash2MaximumDraftTokens) {
        return requested;
    }
    static const bool told = [] {
        std::fprintf(stderr,
                     "[dflash2] the block is eight rows: draft window clamped to %u draft tokens\n",
                     kDFlash2MaximumDraftTokens);
        std::fflush(stderr);
        return true;
    }();
    (void)told;
    return kDFlash2MaximumDraftTokens;
}

// V11-02: NINFER_DRAFT_WINDOW=cost takes the width from core/draft_window.h's rule (after strata's
// DraftPolicy::best_rows) instead of the configured K. The rule needs a row cost, a fixed cost and
// the expected per-column acceptance, and the engine has no per-round row timer to supply the first
// two yet, so they are explicit knobs and a missing row cost is an error rather than a guess:
//
//   NINFER_DRAFT_WINDOW=cost        select the width with the rule
//   NINFER_DRAFT_ROW_MS=<ms>        one draft+verify row (required when the switch is on)
//   NINFER_DRAFT_FIXED_MS=<ms>      per-round fixed cost (default 0)
//   NINFER_DRAFT_EXPECTED_P=<0..1>  per-column acceptance probability (default 0.8)
//
// The choice never goes below one row: draft_tokens=0 means "no speculation" to the planner, and a
// cost rule that cannot pay for a single row is a configuration the caller should see, not a silent
// shutdown of the backend.
std::uint32_t cost_aware_draft_window(std::uint32_t requested) {
    const char* mode = std::getenv("NINFER_DRAFT_WINDOW");
    if (mode == nullptr || std::string_view(mode) != "cost") { return requested; }
    const char* row_env = std::getenv("NINFER_DRAFT_ROW_MS");
    if (row_env == nullptr || *row_env == '\0') {
        throw std::invalid_argument(
            "NINFER_DRAFT_WINDOW=cost needs NINFER_DRAFT_ROW_MS (one draft+verify row in ms)");
    }
    const double row_ms   = std::atof(row_env);
    const double fixed_ms = [] {
        const char* env = std::getenv("NINFER_DRAFT_FIXED_MS");
        return env != nullptr && *env != '\0' ? std::atof(env) : 0.0;
    }();
    const double expected_p = [] {
        const char* env = std::getenv("NINFER_DRAFT_EXPECTED_P");
        return env != nullptr && *env != '\0' ? std::atof(env) : 0.8;
    }();
    const int width = core::cost_aware_width(expected_p, row_ms, fixed_ms, static_cast<int>(requested));
    // By value: this is a function-local static, and a captured reference would dangle on the second
    // construction in the same process.
    static const bool told = [=] {
        std::fprintf(stderr,
                     "[draft] window=cost row=%.3f ms fixed=%.3f ms p=%.2f -> %d of %u draft rows\n",
                     row_ms, fixed_ms, expected_p, std::max(1, width), requested);
        std::fflush(stderr);
        return true;
    }();
    (void)told;
    return static_cast<std::uint32_t>(std::max(1, width));
}

// P0: keep a second, narrower MTP decode frame so the runner can trade draft rows for verify rows
// from round to round without re-planning or re-capturing. The frame is built once at startup; the
// default is opt-in so existing fixed-window measurements are untouched unless the switch is set.
// NINFER_MTP_SPEC_COST=1 (Strata STRATA_SPEC_COST=1, speculative/mtp_cost_window.h) chooses between
// the planned frames, so it plans the narrow frame too and decode.cpp selects with the cost-aware
// rule; NINFER_MTP_ADAPTIVE=1 without it keeps the prototype two-width policy.
std::uint32_t adaptive_mtp_draft_window(const EngineOptions& options, std::uint32_t wide) {
    const bool spec_cost = mtp_spec_cost_env_enabled();
    if (!spec_cost && (mtp_spec_cost_probs_env_enabled() || mtp_spec_cost_persist_env_enabled())) {
        static const bool told = [] {
            std::fprintf(stderr,
                         "[draft] NINFER_MTP_SPEC_COST_PROBS/_PERSIST need NINFER_MTP_SPEC_COST=1; "
                         "ignored\n");
            std::fflush(stderr);
            return true;
        }();
        (void)told;
    }
    if (options.speculative.backend != SpeculativeBackend::Mtp || wide <= 1) {
        if (spec_cost) {
            static const bool told = [] {
                std::fprintf(stderr,
                             "[draft] NINFER_MTP_SPEC_COST=1 has no effect: it needs the MTP "
                             "backend with at least two draft tokens\n");
                std::fflush(stderr);
                return true;
            }();
            (void)told;
        }
        return 0;
    }
    const char* enabled = std::getenv("NINFER_MTP_ADAPTIVE");
    const bool adaptive_on =
        enabled != nullptr && *enabled != '\0' && std::string_view(enabled) != "0";
    if (!adaptive_on && !spec_cost) { return 0; }
    std::uint32_t low = wide / 2;
    if (const char* text = std::getenv("NINFER_MTP_ADAPTIVE_LOW");
        text != nullptr && *text != '\0') {
        char* end        = nullptr;
        const long value = std::strtol(text, &end, 10);
        if (end == text || *end != '\0' || value < 1 ||
            value >= static_cast<long>(wide)) {
            throw std::invalid_argument(
                "NINFER_MTP_ADAPTIVE_LOW must be an integer in [1, draft_tokens)");
        }
        low = static_cast<std::uint32_t>(value);
    }
    if (low == 0 || low >= wide) { return 0; }
    if (spec_cost) {
        static const bool told = [=] {
            std::fprintf(stderr, "[draft] cost-aware adaptive MTP window wide=%u low=%u\n", wide,
                         low);
            std::fflush(stderr);
            return true;
        }();
        (void)told;
    } else {
        static const bool told = [=] {
            std::fprintf(stderr, "[draft] adaptive MTP window wide=%u low=%u\n", wide, low);
            std::fflush(stderr);
            return true;
        }();
        (void)told;
    }
    if (spec_cost && (mtp_spec_cost_probs_env_enabled() || mtp_spec_cost_persist_env_enabled())) {
        static const bool told = [] {
            std::fprintf(stderr,
                         "[draft] MTP SPEC_COST V2: proposal_q probability buckets=%d, persistent "
                         "per-lane tables=%d\n",
                         mtp_spec_cost_probs_env_enabled() ? 1 : 0,
                         mtp_spec_cost_persist_env_enabled() ? 1 : 0);
            std::fflush(stderr);
            return true;
        }();
        (void)told;
    }
    return low;
}

// The draft-confidence floor is a per-round policy rather than a plan shape, so it rides the plan to
// the round instead of resizing anything. NINFER_DRAFT_CONF overrides the option for A/Bs; zero keeps
// every column, which is the shipped behaviour and leaves every number unchanged.
float resolved_draft_conf(const EngineOptions& options) {
    float value = options.speculative.draft_conf;
    if (const char* env = std::getenv("NINFER_DRAFT_CONF"); env != nullptr && *env != '\0') {
        value = static_cast<float>(std::atof(env));
    }
    if (!(value >= 0.0F && value <= 1.0F)) {
        throw std::invalid_argument("draft confidence must be within [0,1]");
    }
    if (value > 0.0F) {
        static const bool told = [&] {
            std::fprintf(stderr, "[draft] confidence floor %.3f: columns below it end the window\n",
                         value);
            std::fflush(stderr);
            return true;
        }();
        (void)told;
    }
    return value;
}

std::unique_ptr<text_arch::detail::SequencePlannerImpl>
make_sequence_planner_impl(const execution::Parameters& parameters, DeviceContext& device,
                           const EngineOptions& options) {
    validate_target_options(parameters, device, options);
    // A KV arena smaller than the logical context is only sound when attention never needs a
    // demoted page. That holds for a model whose mixers are all linear or windowed - their history
    // is a state, not a page run. It does not hold here: this family keeps full-attention mixers,
    // and those read the whole history on every step, so every demoted page is a page attention
    // can no longer see. Measured on the 35B-A3B artifact: a 16-page arena for an 8192-token
    // request changes the greedy output of a fixed prompt.
    //
    // The two tiers are not interchangeable: the experts are read top-k per step, so moving them
    // out costs bytes, while the KV is read in full, so moving it out costs correctness. Shrink
    // the expert side instead.
    // V10-79: with the demand page-in leg (NINFER_KV_PAGE_IN) an arena smaller than the context IS
    // servable here, so the refusal below is exactly the leg-off arm: a demoted page has no reader,
    // and a window that masks pages changes the output by design. With the leg on, the same arena
    // is legal as long as one step's addressed history fits it, and the step's own guard says so
    // with the numbers (program/storage/sequence.cpp, ensure_sequence_kv_mapped).
    if (std::getenv("NINFER_KV_EVICT_CAPACITY") != nullptr &&
        parameters.model.config().text.full_attention_layers != 0 && !page_in_leg_requested()) {
        throw std::invalid_argument(
            "NINFER_KV_EVICT_CAPACITY cannot be used with this model: it keeps " +
            std::to_string(parameters.model.config().text.full_attention_layers) +
            " full-attention layers, and those read the whole history every step, so a KV arena "
            "smaller than the context changes the output. Keep the KV resident and layer the MoE "
            "experts instead (NINFER_EXPERT_CACHE_MB), or leave the page-in leg on (it is the "
            "default; NINFER_KV_NO_PAGE_IN=1 or NINFER_KV_PAGE_IN=0 is what turned it off for this "
            "run) so a page the Device does not hold is copied back from the Host tier before the "
            "step that reads it.");
    }
    // The eviction window is a decode-side idea: it releases the pages a moving attention window
    // has left behind. Scoring prefills a whole window in one pass and needs every page of it
    // mapped at once, so the two cannot be combined. Say so instead of failing later inside the
    // scoring job with a bare "bad allocation".
    if (options.purpose == EnginePurpose::CausalScoring) {
        if (const char* resident = std::getenv("NINFER_KV_EVICT_CAPACITY");
            resident != nullptr && *resident != '\0') {
            throw std::invalid_argument(
                "NINFER_KV_EVICT_CAPACITY is a decode-side window and cannot be combined with "
                "causal scoring: scoring maps a whole window at once. Drop the variable, or score "
                "with the full arena.");
        }
    }
    const std::size_t state_image_vmm_granularity =
        vmm_allocation_granularity(Device::cuda(device.device));
    const std::uint32_t resolved_draft_window =
        cost_aware_draft_window(clamped_draft_window(parameters, options));
    SequencePlanningInputs inputs{
        .parameters           = &parameters,
        .capacity             = options.max_context,
        .max_concurrency      = options.max_concurrency,
        .prefill_chunk        = std::min(options.prefill_chunk, options.max_context),
        .draft_window         = resolved_draft_window,
        .adaptive_draft_window = adaptive_mtp_draft_window(options, resolved_draft_window),
        .speculative_backend  = options.speculative.backend,
        .kv_storage           = options.kv_cache,
        .proposal_head        = options.speculative.proposal_head,
        .draft_conf           = resolved_draft_conf(options),
        .features             = models::load_options(options),
        .use_cuda_graph       = options.use_cuda_graph,
        .causal_scoring       = options.purpose == EnginePurpose::CausalScoring,
        .device               = options.device,
        .state_image_vmm_granularity = state_image_vmm_granularity,
        .multiprocessor_count = device.multiprocessor_count(),
        .context_cache        = options.context_cache,
    };
    const std::uint32_t logical_pages = page_count(inputs.capacity);
    // P1a: the lanes that can hold a Device-resident image at once are the physical StateImage
    // count, not the configured queue depth - the store keeps every other lane as a Host replica.
    // The one-page-per-lane term of the anchor follows that reachable count, so a queue of eight
    // behind two images no longer sizes the resident floor from max_concurrency. The LOGICAL page
    // count is untouched: --kv-capacity keeps what the caller asked for and still pages from Host.
    const std::uint32_t reachable_lanes = std::min<std::uint32_t>(
        inputs.max_concurrency,
        text_arch::detail::device_state_image_slots(inputs.max_concurrency));
    const std::uint32_t minimum_pages = std::max(logical_pages, reachable_lanes);
    const std::uint64_t maximum_pages64 =
        static_cast<std::uint64_t>(inputs.max_concurrency) * logical_pages;
    if (maximum_pages64 > std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("maximum Main KV page count exceeds uint32");
    }
    // appendix FN: with a declared resident budget (the eviction contract's
    // NINFER_KV_EVICT_CAPACITY) the Device reservation does NOT grow with the logical page count,
    // so the curve is flat BY CONSTRUCTION: the arena is the budget, every lane still gets its full
    // logical capacity, and the overflow is handled by the eviction contract. An "expandable"
    // curve over a pinned arena is what the runtime validator rejects - and it is genuinely
    // meaningless here, because that growth is paid for by eviction, not by bytes.
    // An automatic capacity stops at max_concurrency x max_context, which is exactly what a prefix of
    // max_context length needs -- and a restore must also leave the pool a reserve, because the cache
    // client holds back an eighth of the pool so the request's own decode still finds pages. The
    // reserve is proportional, so the ceiling has to be too: need + need/8 <= capacity means
    // capacity >= need * 8/7. Measured on the way there: an eighth on top of 512 pages gave 576, the
    // reserve then became 72, and the restore was still refused ("512 + 72 of 576").
    // Agent-scheduling auto capacity: a shared arena does not need max_context for every lane when
    // max_context is long. Reserving c x max_context (x 8/7 for the prefix-cache reserve) on a
    // 24 GB card assigns ~8.5 GiB to KV at c=4, 262k and leaves the streamed-expert pool only half
    // its ask; the controller's measured plan then fills experts on every decode step. The auto
    // ceiling gives the first lane its full max_context and each additional lane a bounded agent
    // budget (32k tokens). max_context <= 32k is unchanged (c x max_context); the operator can
    // still ask for the old ceiling explicitly via --kv-capacity (validated up to c x max_context).
    // Requests whose aggregate live context would exceed this ceiling wait for pages; they are
    // never dropped, and one lane can always grow to the full max_context.
    constexpr std::uint64_t kAutomaticLaneAgentTokens = 32768;
    // Operator override for the per-extra-lane budget above. The 32k heuristic was measured on the
    // dense (non-streamed) KV scene, where c x max_context really did cost ~8.5 GiB at c=4/262k.
    // With streamed QSA the main KV arena is a 64-token page plane of dummy planes (2560 B/page at
    // rk4v4) and 8 x 262k is only 80 MiB, so the operator needs a way to let the automatic ceiling
    // cover every lane's whole max_context without switching to a fixed --kv-capacity. Unset keeps
    // 32768 exactly as before; 0/"max"/"full" (or any value >= max_context) means max_context.
    std::uint64_t automatic_lane_agent_tokens = kAutomaticLaneAgentTokens;
    if (const char* value = std::getenv("NINFER_KV_AUTO_LANE_TOKENS");
        value != nullptr && *value != '\0') {
        const bool full = std::strcmp(value, "max") == 0 || std::strcmp(value, "full") == 0;
        char* end = nullptr;
        const unsigned long long parsed = full ? 0ULL : std::strtoull(value, &end, 10);
        if (full || (end != value && *end == '\0')) {
            automatic_lane_agent_tokens =
                parsed == 0 ? std::uint64_t{options.max_context}
                            : std::min<std::uint64_t>(parsed, options.max_context);
            std::fprintf(stderr,
                         "[kv-plan] automatic lane budget: NINFER_KV_AUTO_LANE_TOKENS=%s -> %llu "
                         "tokens beyond the first lane (default 32768)\n",
                         value, static_cast<unsigned long long>(automatic_lane_agent_tokens));
            std::fflush(stderr);
        } else {
            std::fprintf(stderr,
                         "[kv-plan] NINFER_KV_AUTO_LANE_TOKENS='%s' is not a non-negative integer "
                         "or max/full; keeping %llu\n",
                         value, static_cast<unsigned long long>(automatic_lane_agent_tokens));
            std::fflush(stderr);
        }
    }
    std::uint64_t automatic_base_pages = maximum_pages64;
    if (options.kv_capacity.mode == KvCapacityMode::Automatic && options.max_concurrency > 1) {
        const std::uint64_t per_lane_extra =
            std::min<std::uint64_t>(options.max_context, automatic_lane_agent_tokens);
        const std::uint64_t base_tokens =
            static_cast<std::uint64_t>(options.max_context) +
            static_cast<std::uint64_t>(options.max_concurrency - 1) * per_lane_extra;
        automatic_base_pages = std::min<std::uint64_t>(
            maximum_pages64, (base_tokens + kPagedKVPageSize - 1) / kPagedKVPageSize);
    }
    const std::uint64_t automatic_ceiling =
        options.kv_capacity.mode == KvCapacityMode::Automatic ? (automatic_base_pages + 6) / 7 : 0;
    if (automatic_base_pages + automatic_ceiling > std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("automatic KV page ceiling exceeds uint32");
    }
    const std::uint32_t maximum_pages =
        declared_resident_pages(minimum_pages).has_value()
            ? minimum_pages
            : static_cast<std::uint32_t>(automatic_base_pages + automatic_ceiling);

    auto planner     = std::make_unique<text_arch::detail::SequencePlannerImpl>();
    planner->inputs  = inputs;
    planner->minimum = build_sequence_candidate(inputs, minimum_pages, 0);
    planner->curve   = runtime::SequenceCapacityCurve{
          .main_page_tokens                     = static_cast<std::uint32_t>(kPagedKVPageSize),
          .minimum_main_page_groups             = minimum_pages,
          .maximum_main_page_groups             = maximum_pages,
          .minimum_device_reservation_bytes     = planner->minimum->device_reservation_bytes,
          .bytes_per_additional_main_page_group = 0,
    };
    // appendix FN: a declared resident budget pins the Device arena, so two adjacent logical
    // candidates reserve exactly the same bytes and the stride IS zero - by design, not by a layout
    // bug. The guard can only mean something when the arena follows the logical page count; with a
    // budget in force, requiring a positive stride made every max_concurrency > 1 fail at startup
    // ("nonpositive KV capacity stride"), which is precisely the multi-lane 1M case.
    if (!declared_resident_pages(minimum_pages).has_value() && minimum_pages < maximum_pages) {
        auto adjacent = build_sequence_candidate(inputs, minimum_pages + 1U, 0);
        if (adjacent->device_reservation_bytes <= planner->minimum->device_reservation_bytes) {
            throw std::logic_error("Qwen3.5 sequence layout has a nonpositive KV capacity stride");
        }
        planner->curve.bytes_per_additional_main_page_group =
            adjacent->device_reservation_bytes - planner->minimum->device_reservation_bytes;
    }
    // port (sm_89): the residency split, measured from the same two-point step rather than assumed.
    // A candidate with one more PHYSICAL page group at the same logical count prices the payload of a
    // resident page; one with one more LOGICAL page at the same physical count prices the ledger
    // (block table plus page-score planes) that exists for every logical page regardless of
    // residency. Building both is layout arithmetic only - no allocation happens here. The pair is
    // left at zero when the model keeps no full-attention pages (nothing to tier) and kv_capacity.cpp
    // then keeps the fully resident path.
    if (inputs.parameters != nullptr &&
        inputs.parameters->model.config().text.full_attention_layers != 0) {
        const std::size_t anchor = planner->minimum->device_reservation_bytes;
        const std::uint32_t extra_physical =
            minimum_pages < std::numeric_limits<std::uint32_t>::max() ? minimum_pages + 1U
                                                                     : minimum_pages;
        const auto with_payload = build_sequence_candidate(inputs, minimum_pages, extra_physical);
        const auto with_ledger  = build_sequence_candidate(inputs, extra_physical, minimum_pages);
        if (with_payload->device_reservation_bytes > anchor &&
            with_ledger->device_reservation_bytes >= anchor) {
            planner->residency_strides.payload_bytes_per_resident_page_group =
                with_payload->device_reservation_bytes - anchor;
            planner->residency_strides.ledger_bytes_per_logical_page_group =
                with_ledger->device_reservation_bytes - anchor;
        }
    }
    return planner;
}

std::unique_ptr<SequencePlanImpl>
finalize_sequence_plan_impl(std::unique_ptr<text_arch::detail::SequencePlannerImpl> planner,
                            std::uint32_t main_page_groups, std::uint32_t resident_page_groups,
                            std::size_t host_kv_payload_bytes) {
    if (planner == nullptr || planner->minimum == nullptr) {
        throw std::invalid_argument("Qwen3.5 sequence planner is empty");
    }
    // port (sm_89): a residency plan is priced by the residency formula (the anchor's fixed part plus
    // payload for the resident pages plus ledger for every logical page); the fully resident plan is
    // the same formula with resident == logical, which is exactly curve.reservation_bytes().
    const std::uint32_t resident_pages =
        resident_page_groups != 0 ? resident_page_groups : main_page_groups;
    if (resident_pages > main_page_groups) {
        // Only the planner's own stride probes build a candidate with more physical than logical
        // pages; a plan that would execute with one is a caller bug, not a layout.
        throw std::invalid_argument("resident KV page groups exceed the logical page groups");
    }
    const bool tiered = resident_pages != main_page_groups;
    // A plan that places fewer pages than the curve minimum is exactly the anchor-tiered plan; the
    // resolution that produced it priced it with the same switch, so the check below is priced with
    // it too.
    runtime::KvResidencyStrides strides = planner->residency_strides;
    if (resident_pages < planner->curve.minimum_main_page_groups) {
        strides.tier_minimum_residency = true;
    }
    const std::size_t expected =
        tiered ? runtime::residency_device_bytes(planner->curve, strides, main_page_groups,
                                                 resident_pages)
               : planner->curve.reservation_bytes(main_page_groups);
    // Read the minimum's numbers before it may be moved out below; the diagnostic must not touch a
    // plan it no longer owns.
    const std::size_t min_persistent = planner->minimum->persistent.bytes;
    const std::size_t min_workspace  = planner->minimum->workspace.capacity;
    const std::size_t min_graph      = planner->minimum->graph_allowance_bytes;
    const std::size_t min_actual     = planner->minimum->device_reservation_bytes;
    std::unique_ptr<SequencePlanImpl> plan;
    if (main_page_groups == planner->curve.minimum_main_page_groups && !tiered) {
        plan = std::move(planner->minimum);
    } else {
        // port (sm_89): the curve was sized before the expert pool existed, so its allowance is the
        // one the minimum plan carries. The graph decision may have been revisited since - a pool
        // that streams cannot keep a captured graph - and building the candidate with the new
        // decision would cost less than the curve predicts, which is a stale basis rather than a
        // layout bug. Build on the basis the curve used, then record the live decision on the plan.
        auto basis           = planner->inputs;
        // The flag itself may already have been revisited; what the curve was computed with is
        // the allowance the minimum plan actually carries.
        basis.use_cuda_graph = planner->minimum->graph_allowance_bytes != 0 ||
                               planner->minimum->use_cuda_graph;
        plan                 = build_sequence_candidate(basis, main_page_groups, resident_pages);
        plan->use_cuda_graph = planner->inputs.use_cuda_graph;
    }
    plan->host_kv_payload_bytes = host_kv_payload_bytes;
    if (tiered) {
        // The Host tier has to be able to hold every logical page that is not resident; the default
        // Host budget is "8 GiB of KV plus eight StateImages", which a 256K plan exceeds. Raise it
        // to the payload the resolution priced, and keep the existing default when that is larger.
        const std::size_t needed = checked_add(
            host_kv_payload_bytes,
            checked_mul(8, plan->persistent.state_images.host.image_bytes,
                        "Host context state requirement overflow"),
            "Host KV residency requirement overflow");
        const auto current = plan->context_cache.host_capacity_bytes.value_or(0);
        plan->context_cache.host_capacity_bytes = std::max(current, needed);
    }
    // An O1 graph opt-in can set use_cuda_graph after the residency curve was priced; when the
    // only difference is exactly the graph allowance, the plan's reservation already includes it.
    const bool graph_only_delta =
        plan->graph_allowance_bytes != 0 &&
        plan->device_reservation_bytes == expected + plan->graph_allowance_bytes;
    if (plan->device_reservation_bytes != expected && !graph_only_delta) {
        // port (sm_89): the curve predicts the reservation from a two-point step, so any component
        // that rounds with the page count lands here. Name the numbers: otherwise a caller only
        // learns that concurrency is unavailable, with no way to tell which term moved.
        throw std::logic_error(
            std::string("Qwen3.5 physical sequence layout is not affine in Main KV page capacity:") +
            " groups=" + std::to_string(main_page_groups) +
            " resident=" + std::to_string(resident_pages) +
            " min_groups=" + std::to_string(planner->curve.minimum_main_page_groups) +
            " actual=" + std::to_string(plan->device_reservation_bytes) +
            " expected=" + std::to_string(expected) +
            " stride=" + std::to_string(planner->curve.bytes_per_additional_main_page_group) +
            " payload_stride=" +
            std::to_string(planner->residency_strides.payload_bytes_per_resident_page_group) +
            " ledger_stride=" +
            std::to_string(planner->residency_strides.ledger_bytes_per_logical_page_group) +
            " persistent=" + std::to_string(plan->persistent.bytes) +
            " state_image_vmm=" + std::to_string(plan->persistent.state_image_vmm_bytes) +
            " workspace=" + std::to_string(plan->workspace.capacity) +
            " graph=" + std::to_string(plan->graph_allowance_bytes) +
            " min_persistent=" + std::to_string(min_persistent) +
            " min_workspace=" + std::to_string(min_workspace) +
            " min_graph=" + std::to_string(min_graph) +
            " min_actual=" + std::to_string(min_actual));
    }
    return plan;
}

} // namespace ninfer::models::text_arch::detail
