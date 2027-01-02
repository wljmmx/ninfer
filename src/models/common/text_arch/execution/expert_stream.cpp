#include "models/common/text_arch/execution/expert_stream.h"
#include "models/common/text_arch/execution/partition_counters.h"
#include "models/common/text_arch/expert_priority.h"
#include "models/common/text_arch/execution/expert_prefetch.h"
#include "models/common/text_arch/execution/expert_path_control.h"
#include "models/common/text_arch/execution/prefill_staging_policy.h"
#include "models/common/text_arch/execution/cpu_path_policy.h"
#include "models/common/text_arch/execution/layer_capture.h"
#include "models/common/text_arch/execution/host_expert_residency.h"
#include "core/expert_stage_stats.h"
#include "core/device.h"
#include "core/expert_route_adaptive.h"
#include "core/memory_budget.h"
#include "core/tier_reset.h"
#include "core/runtime_policy_observation.h"
#include "core/dynamic_state_lanes.h"
#include "core/prediction_policy.h"
#include "core/transfer.h"
#include "ninfer/ops/moe.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <numeric>
#include <chrono>
#include <map>
#include <unordered_map>
#include <mutex>
#include <cstdio>
#include <cstdlib>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <cstring>

namespace ninfer::models::text_arch::execution {
namespace {

// One read of the switch per process: the fill path asks this on every layer, and a getenv scan
// there is pure overhead when the trace is off (which is always, outside a diagnosis).
inline bool freeze_trace() {
    static const bool enabled = std::getenv("NINFER_FREEZE_TRACE") != nullptr;
    return enabled;
}

// port (sm_89): Q68a. Each bank remembers what it routed on its last small-batch step, so a probe
// can ask the question the read-ahead's next selection depends on: do adjacent layers route the
// same experts? Indices are compared, not bytes - different layers own different matrices; the
// hypothesis is that the router prefers similar indices from one layer to the next, and that is
// exactly what this measures. Nothing here changes behaviour; it only counts.
struct LayerTrace {
    std::array<std::vector<std::int32_t>, 64> sets;
    std::array<bool, 64> valid{};
};

LayerTrace& layer_trace() {
    static LayerTrace trace;
    return trace;
}


std::uint64_t rows_of(const WeightGeometry& parent, std::uint64_t elements) {
    if (parent.shape.empty() || parent.shape.back() == 0) {
        throw std::invalid_argument("streamed expert parent has no column axis");
    }
    return elements / parent.shape.back();
}

// port (sm_89): how the hot set of a bank follows the router. Only small batches train it, so a
// prefill chunk (which touches most experts anyway) cannot wash the ranking out; the score decays
// so the set follows the conversation instead of remembering the first prompt forever.
constexpr std::int32_t kHotSetUpdateTokens  = 4;
constexpr std::uint32_t kHotSetReorderPeriod = 32;

// port (sm_89): Q11/Q12. The freeze rule is judged on a window, not on the last layer: the controller
// uses 32 agreeing layers for its own actuators, and the same number here keeps the two from
// disagreeing about what "a while" means.
constexpr std::int32_t kFreezeWindowCalls = 32;

// port (sm_89): Q11/Q12. The old rule was a percentage copied from 1y.3. A percentage cannot answer
// the question a freeze has to answer - "does holding the set still earn more than following it" -
// and 99% was never met on the pool sizes this box runs. The rule now has two halves:
//
//   freeze  when the last 32 layers were all clean. That is a state, not a threshold: the pool
//           answered every route, so there is nothing for the router to buy.
//   keep    only if the freeze raised the static rate or did not lower throughput. If it did
//           neither, it is churn that bought nothing, and the set goes back to following.
//
// Either way the decision is made from this run's numbers. NINFER_FREEZE_RULE=1 enables it; the old
// NINFER_FREEZE_ON_NO_MISS name is accepted as the same switch, with its number deliberately
// ignored - keeping it would keep the threshold the rule exists to remove.
bool freeze_rule_enabled() {
    static const bool value = [] {
        if (const char* text = std::getenv("NINFER_FREEZE_RULE"); text != nullptr && text[0] != '0') {
            return true;
        }
        if (const char* text = std::getenv("NINFER_FREEZE_ON_NO_MISS");
            text != nullptr && text[0] != '\0') {
            std::fprintf(stderr,
                         "[freeze] NINFER_FREEZE_ON_NO_MISS is now a switch: the measured rule "
                         "replaces the percentage\n");
            std::fflush(stderr);
            return text[0] != '0';
        }
        return false;
    }();
    return value;
}

// port (sm_89): how long the ranking remembers. The 32-step half-life is ~64 tokens of memory, which
// is too short for a fixed hot set to mean anything: the plan asked for a long window or an offline
// profile (section 6, item 3). NINFER_EXPERT_DECAY_STEPS overrides it, 0 keeps the scores forever.
std::uint32_t hot_decay_period() {
    static const std::uint32_t period = [] {
        const char* value = std::getenv("NINFER_EXPERT_DECAY_STEPS");
        // 256 steps is ~8x the old 32 (~64 tokens of memory): a conversation's hot set is stable
        // over hundreds of tokens, and a short half-life chased the last few dozen instead.
        if (value == nullptr || *value == '\0') { return std::uint32_t{256}; }
        return static_cast<std::uint32_t>(std::strtoul(value, nullptr, 10));
    }();
    return period;
}

// port (sm_89): an offline hot-set profile. One float32 row per bank, `count` experts each, in bank
// order - what NINFER_EXPERT_PROFILE_DUMP writes at exit. A later run starts with the set already
// known instead of learning it from the first 64 tokens, which is the difference between "the fixed
// set covers the routes" and "the fixed set is a guess" (section 6, item 3).
const std::vector<float>& profile_rows() {
    static const std::vector<float> rows = [] {
        std::vector<float> out;
        const char* path = std::getenv("NINFER_EXPERT_PROFILE");
        if (path == nullptr || *path == '\0') { return out; }
        std::FILE* file = std::fopen(path, "rb");
        if (file == nullptr) {
            std::fprintf(stderr, "[experts] profile %s cannot be read, learning the set instead\n",
                         path);
            return out;
        }
        std::fseek(file, 0, SEEK_END);
        const auto bytes = static_cast<std::size_t>(std::ftell(file));
        std::fseek(file, 0, SEEK_SET);
        out.resize(bytes / sizeof(float));
        if (!out.empty() && std::fread(out.data(), sizeof(float), out.size(), file) != out.size()) {
            out.clear();
        }
        std::fclose(file);
        std::fprintf(stderr, "[experts] profile %s: %zu floats\n", path, out.size());
        return out;
    }();
    return rows;
}

// One bank's row of the profile: the routing frequency of every expert this bank holds, or empty
// when the profile does not cover the bank. This is the seed the split form uses: the gate run's row
// is the whole layer's routing frequency, because all three runs route to the same expert ids - the
// router decides who is hot, not the matrix.
std::vector<float> profile_scores(std::uint32_t bank, std::uint32_t count) {
    const auto& rows = profile_rows();
    if (rows.empty() || count == 0) { return {}; }
    const auto stride = static_cast<std::size_t>(count);
    if ((static_cast<std::size_t>(bank) + 1) * stride > rows.size()) { return {}; }
    const auto* row = rows.data() + static_cast<std::size_t>(bank) * stride;
    return std::vector<float>(row, row + stride);
}

// The frozen set a profile asks for: its top `capacity` experts for this bank, or empty when the
// profile does not cover it.
std::vector<std::uint32_t> profile_top_experts(std::uint32_t bank, std::uint32_t count,
                                               std::uint32_t capacity) {
    const auto& rows = profile_rows();
    if (rows.empty() || count == 0) { return {}; }
    const auto stride = static_cast<std::size_t>(count);
    if ((static_cast<std::size_t>(bank) + 1) * stride > rows.size()) { return {}; }
    const auto* row = rows.data() + static_cast<std::size_t>(bank) * stride;
    std::vector<std::uint32_t> order(count);
    std::iota(order.begin(), order.end(), 0U);
    std::stable_sort(order.begin(), order.end(),
                     [row](std::uint32_t a, std::uint32_t b) { return row[a] > row[b]; });
    order.resize(std::min<std::size_t>(capacity, order.size()));
    return order;
}

// Dump support: every bank registers its scores, one file at exit.
std::mutex& profile_mutex() {
    static std::mutex mutex;
    return mutex;
}
std::map<std::uint32_t, const std::vector<float>*>& profile_registry() {
    // Intentionally never destroyed, like the request-boundary list above: entries are deregistered
    // by ~ExpertStream(), which may itself run during static teardown.
    static auto* registry = new std::map<std::uint32_t, const std::vector<float>*>();
    return *registry;
}
void dump_profiles() {
    const char* path = std::getenv("NINFER_EXPERT_PROFILE_DUMP");
    if (path == nullptr || *path == '\0') { return; }
    std::lock_guard<std::mutex> lock(profile_mutex());
    auto& registry = profile_registry();
    // Rows are borrowed from the live streams, so a dump only happens while they exist. Writing
    // only the rows that are still owned keeps an empty registry from truncating a good snapshot.
    std::size_t rows = 0, width = 0;
    for (const auto& [bank, scores] : registry) {
        (void)bank;
        if (!scores->empty()) {
            ++rows;
            width = scores->size();
        }
    }
    if (rows == 0) { return; }
    std::FILE* file = std::fopen(path, "wb");
    if (file == nullptr) { return; }
    for (const auto& [bank, scores] : registry) {
        (void)bank;
        if (scores->size() == width) {
            std::fwrite(scores->data(), sizeof(float), scores->size(), file);
        }
    }
    std::fclose(file);
}

void register_profile_dump(std::uint32_t bank, const std::vector<float>* scores) {
    const char* path = std::getenv("NINFER_EXPERT_PROFILE_DUMP");
    if (path == nullptr || *path == '\0') { return; }
    std::lock_guard<std::mutex> lock(profile_mutex());
    profile_registry()[bank] = scores;
}
// port (sm_89): the switches that used to be refused on the gate/up/down form are applied per run
// now (see ensure_split / publish_split_run / freeze_split / stage_predicted): a tier bank, a GH3
// placement word, a freeze placement and a prediction region exist once per matrix, which is exactly
// what three pool runs need. The one mechanism that needed its caller wired per run is the
// device-admitted ring:
//
//   device_admit_ring() used to copy one whole pool slot out of one whole tier slot and refuse
//   unless `host_->slot_bytes() == cache_->slot_bytes()`. A tier prices every bank at ONE slot size -
//   slot_bytes_for(widest entry), host_expert_residency.h - while a three-run layer has three
//   different pool strides (0.87 MiB for the q4 runs, 1.28 MiB for the q6 run), so the whole-slot
//   copy could not serve the split form and NINFER_RING_DEVICE_ADMIT was reported as host-side.
//   The copy is plane by plane now (plane_offsets() gives the six spans; both sides store the same
//   entry image), and ensure_split() calls it once per run with that run's own candidate table, so
//   the split form's ring is Device-side too when NINFER_RING_DEVICE_ADMIT is set.

} // namespace

// The request boundary (see the declaration in the header). attach() registers a stream here and
// ~ExpertStream() removes it again: the registry must only ever hold live streams, because a
// process that tears one Engine down and builds the next (a test, a serving reload) would
// otherwise leave freed streams in the list. The mutex exists because the boundary fires from
// the request path while a second model could be loading on another thread. The list itself is
// intentionally never destroyed: a deregistration during static teardown must not touch a
// vector that already died.
namespace {
std::mutex g_request_boundary_mutex;
std::vector<ExpertStream*>& request_boundary_streams() {
    static auto* streams = new std::vector<ExpertStream*>();
    return *streams;
}

// One freeze-window resolver per form, declared here because the stream's own defaults are read by
// init_stream_state(). The split form owns three per-run sets, so a short warm-up window is what
// stops each run from re-scanning its slots; the fused form owns one set and its measured default is
// always-rerank, because a frozen single set cannot admit a new route without a host read.
// NINFER_EXPERT_FREEZE overrides either default.
std::uint32_t freeze_after_for_form(bool split) {
    if (const char* value = std::getenv("NINFER_EXPERT_FREEZE"); value != nullptr && *value != '\0') {
        return static_cast<std::uint32_t>(std::strtoul(value, nullptr, 10));
    }
    return split ? std::uint32_t{4} : std::uint32_t{0};
}

// P4.2a: the running model's streams, so the first decode step can install the permanent partition on
// every bank in one place instead of lazily per layer. Same lifetime discipline as the request
// boundary above: attach() registers and ~ExpertStream() removes, and the list is intentionally never
// destroyed. The state is 0 = dynamic path, 1 = pool sets installed, 2 = fixed tables published.
std::mutex g_pivot_mutex;
std::vector<ExpertStream*>& pivot_streams() {
    static auto* streams = new std::vector<ExpertStream*>();
    return *streams;
}
std::uint32_t& pivot_state() {
    static std::uint32_t state = 0;
    return state;
}
const void*& pivot_owner() {
    static const void* owner = nullptr;
    return owner;
}
} // namespace

void note_expert_request_begin() {
    std::lock_guard<std::mutex> guard(g_request_boundary_mutex);
    for (auto* stream : request_boundary_streams()) { stream->note_request_begin(); }
}

ExpertStream::ExpertStream(std::uint32_t count, WeightBankLayout gate_up, WeightBankLayout down,
                           WeightGeometry gate_up_parent, WeightGeometry down_parent,
                           std::uint64_t gate_up_object, std::uint64_t down_object)
    : ExpertStream(count, gate_up, down, std::move(gate_up_parent), std::move(down_parent),
                   std::vector<std::uint64_t>(count, gate_up_object),
                   std::vector<std::uint64_t>(count, down_object)) {}

ExpertStream::ExpertStream(std::uint32_t count, WeightBankLayout gate_up, WeightBankLayout down,
                           WeightGeometry gate_up_parent, WeightGeometry down_parent,
                           std::vector<std::uint64_t> gate_up_objects,
                           std::vector<std::uint64_t> down_objects)
    : count_(count), gate_up_(gate_up), down_(down), gate_up_parent_(std::move(gate_up_parent)),
      down_parent_(std::move(down_parent)), gate_up_objects_(std::move(gate_up_objects)),
      down_objects_(std::move(down_objects)) {
    if (gate_up_objects_.size() != count_ || down_objects_.size() != count_) {
        throw std::invalid_argument("expert stream needs one object per expert");
    }
    // A bank whose experts all live in one object is the fused layout: the loader describes that
    // object once and addresses experts by row range.
    per_expert_objects_ =
        std::any_of(gate_up_objects_.begin(), gate_up_objects_.end(),
                    [&](std::uint64_t object) { return object != gate_up_objects_.front(); }) ||
        std::any_of(down_objects_.begin(), down_objects_.end(),
                    [&](std::uint64_t object) { return object != down_objects_.front(); });
    if (std::getenv("NINFER_EXPERT_TIMING") != nullptr) {
        // One line, once: which artifact layout this bank is built from. The two are described and
        // materialized differently (per-expert objects vs one fused object addressed by row range),
        // and without this line a run cannot be attributed to either.
        static bool artifact_logged = false;
        if (!artifact_logged) {
            artifact_logged = true;
            std::fprintf(stderr, "[experts] artifact layout: %s\n",
                         per_expert_objects_ ? "per-expert objects (e2)"
                                             : "fused (one object per bank)");
            std::fflush(stderr);
        }
    }
    const std::array<std::uint64_t, 2> gate_up_shape{gate_up_.region.rows, gate_up_.columns};
    const std::array<std::uint64_t, 2> down_shape{down_.region.rows, down_.columns};
    gate_up_expert_ = weight_geometry(gate_up_.format, gate_up_.layout, gate_up_shape);
    down_expert_    = weight_geometry(down_.format, down_.layout, down_shape);
    init_stream_state();
}

// port (sm_89): the gate/up/down form. Each descriptor is one artifact bank (its own layout, parent
// and one object per expert), and the three expert geometries are derived from each layout exactly
// as the fused form derives its two: `region.rows` is the rows of one expert, `columns` its width.
ExpertStream::ExpertStream(std::uint32_t count, ExpertMatrixBankDesc gate, ExpertMatrixBankDesc up,
                           ExpertMatrixBankDesc down)
    : count_(count) {
    split_banks_      = true;
    split_[0].desc    = std::move(gate);
    split_[1].desc    = std::move(up);
    split_[2].desc    = std::move(down);
    for (std::size_t run = 0; run < split_.size(); ++run) {
        auto& entry = split_[run];
        if (entry.desc.objects.size() != count_) {
            throw std::invalid_argument("expert stream needs one object per expert per bank");
        }
        const std::array<std::uint64_t, 2> shape{entry.desc.layout.region.rows,
                                                 entry.desc.layout.columns};
        entry.expert = weight_geometry(entry.desc.layout.format, entry.desc.layout.layout, shape);
        // The parent is metadata for a loader that names the objects, but it must describe the same
        // matrix the layout does: a parent of another format or width would size the operator
        // against one matrix and stream another.
        if (entry.desc.parent.format != entry.desc.layout.format ||
            entry.desc.parent.layout != entry.desc.layout.layout ||
            entry.desc.parent.shape.size() != 2 ||
            entry.desc.parent.shape.back() != entry.desc.layout.columns) {
            throw std::invalid_argument(
                "expert stream: a bank's parent does not describe its layout");
        }
        entry.offsets.assign(count_, 0);
        entry.mask.assign(count_, 0);
    }
    // Every bank stores its experts as its own objects on this artifact; the flag is derived the
    // same way as the fused form's so a bank that repeats one handle stays describable.
    per_expert_objects_ = false;
    for (const auto& run : split_) {
        for (const auto object : run.desc.objects) {
            if (object != run.desc.objects.front()) {
                per_expert_objects_ = true;
                break;
            }
        }
    }
    if (std::getenv("NINFER_EXPERT_TIMING") != nullptr) {
        static bool artifact_logged = false;
        if (!artifact_logged) {
            artifact_logged = true;
            std::fprintf(stderr, "[experts] artifact layout: %s\n",
                         "gate/up/down, one object per expert per bank");
            std::fflush(stderr);
        }
    }
    init_stream_state();
}

// The ranking buffer, the per-expert keys and the policy switches: identical for both forms, so the
// fused path and the three-run path cannot disagree about a knob.
void ExpertStream::init_stream_state() {
    keys_.reserve(count_);
    for (std::uint32_t expert = 0; expert < count_; ++expert) {
        keys_.push_back(ExpertCacheKey{0, expert});
    }
    hot_score_.assign(count_, 0.0F);
    // The policy is chosen per process: NINFER_EXPERT_POLICY=slru switches the streaming path to the
    // 50/50 segmented LRU. Everything measured so far was taken with the score fill, so the default
    // stays there until this one is measured against it.
    epoch_steps_ = [] {
        const char* value = std::getenv("NINFER_EXPERT_EPOCH");
        return value != nullptr ? static_cast<std::uint32_t>(std::strtoul(value, nullptr, 10)) : 0U;
    }();
    auto_slru_ = [] {
        const char* value = std::getenv("NINFER_EXPERT_AUTO_SLRU");
        return value == nullptr || value[0] != 0;
    }();
    regions_ = [] {
        if (const char* value = std::getenv("NINFER_EXPERT_REGIONS");
            value != nullptr && *value != '\0') {
            return value[0] != '0';
        }
        // Q20: host-direct is the path with a device-side second leg, and the fixed-S ring is what
        // gives that path an R2 region whose shape does not move. Measured at 8 GiB: S = 8 moved
        // 8.4% of routes off the host leg (21.1% -> 12.7%) at neutral throughput (46.6 vs 46.4);
        // S = 16 and 32 cost 1-5% for little more coverage, so the default stays the same fixed few
        // slots the split path already measured. NINFER_EXPERT_RING_SLOTS overrides; 0 disables.
        return std::getenv("NINFER_HOST_DIRECT") != nullptr;
    }();
    slru_policy_ = [] {
        const char* value = std::getenv("NINFER_EXPERT_POLICY");
        return value != nullptr && std::strcmp(value, "slru") == 0;
    }();
    static_warm_ = std::getenv("NINFER_WARM_STATIC") != nullptr &&
                   std::getenv("NINFER_HOST_WARM") != nullptr &&
                   std::getenv("NINFER_HOST_DIRECT") != nullptr;
    // P1: the per-layer frozen set. A separate mode rather than a sixth environment variable to
    // remember: with NINFER_HOST_FREEZE the static set is not "a feature you can also enable", it is
    // the placement, and a run that forgot one of the three switches above would silently be the
    // streaming path wearing a freeze label. The mode implies the warm tier; the caller still owns
    // the arena and the budget.
    freeze_mode_ = [] {
        const char* value = std::getenv("NINFER_HOST_FREEZE");
        return value != nullptr && value[0] != '\0' && value[0] != '0';
    }();
    if (freeze_mode_) { static_warm_ = true; }
    freeze_after_ = [] {
        const char* value = std::getenv("NINFER_EXPERT_FREEZE");
        // The form is not known until attach_split(), so the default is the split form's window
        // here and the fused form's zero is applied at its own use site
        // (freeze_after_for_form(/*split=*/false)). An explicit value applies to both.
        return value != nullptr && *value != '\0'
                   ? static_cast<std::uint32_t>(std::strtoul(value, nullptr, 10))
                   : freeze_after_for_form(/*split=*/true);
    }();
    freeze_refresh_ = [] {
        const char* value = std::getenv("NINFER_FREEZE_REFRESH");
        return value != nullptr && *value != '\0'
                   ? static_cast<std::uint32_t>(std::strtoul(value, nullptr, 10))
                   : 0U;
    }();
    thaw_on_request_ = [] {
        const char* value = std::getenv("NINFER_FREEZE_THAW_REQUEST");
        return value != nullptr && value[0] != '\0' && value[0] != '0';
    }();
    // P4.1b: the startup-fixed pool placement. A separate switch, not a value of the freeze knobs:
    // the freeze machinery holds a set and lets the misses fall through to the CPU half, which is
    // bit-different (f88fcf054), while this mode must admit every route to stay on the device form.
    static_placement_ = [] {
        const char* value = std::getenv("NINFER_STATIC_PLACEMENT");
        return value != nullptr && value[0] != '\0' && value[0] != '0';
    }();
}

// V10-14: the cold-start prior, in the model's own form (a permutation of every logical expert id,
// highest priority first) turned into the rank row the seat comparator reads. The validation here is
// belt-and-braces - the loader's parser refuses anything that is not a permutation before a row ever
// reaches a stream - but a stream is also a public model-side object, and a bad row must degrade to
// "no prior" instead of seating an expert twice.
void ExpertStream::set_cold_expert_priority(std::span<const std::uint32_t> order) {
    cold_rank_.clear();
    if (order.empty()) { return; }
    if (order.size() != count_) {
        std::fprintf(stderr,
                     "[experts] bank=%u: cold priority row has %zu entries for %u experts - ignored\n",
                     bank_, order.size(), count_);
        std::fflush(stderr);
        return;
    }
    std::vector<std::uint8_t> seen(count_, 0);
    std::vector<std::uint32_t> rank(count_, kNoColdPriority);
    for (std::size_t position = 0; position < order.size(); ++position) {
        const auto expert = order[position];
        if (expert >= count_ || seen[expert] != 0) {
            std::fprintf(stderr,
                         "[experts] bank=%u: cold priority row is not a permutation of %u experts "
                         "(entry %zu is expert %u) - ignored\n",
                         bank_, count_, position, expert);
            std::fflush(stderr);
            return;
        }
        seen[expert] = 1;
        rank[expert] = static_cast<std::uint32_t>(position);
    }
    cold_rank_ = std::move(rank);
}

ExpertStream::~ExpertStream() {
    // port (sm_89): both process-wide registries hold raw pointers into this object, and the old
    // "registration is process-lifetime" assumption behind them is only true for a process that
    // never tears an Engine down. ninfer_qwen3_5_dflash_real_test builds a Vision Engine, destroys
    // it, then builds the next one; the destroyed Engine's streams stayed registered, and the
    // next Engine's first admitted request walked them: note_expert_request_begin() called
    // note_request_begin() on freed memory, where the reused bytes made every thaw() guard read
    // as true, and static_member_.assign() then wrote into and freed a stale heap block - c0000374
    // at the next free (RTX 4090, cdb: note_expert_request_begin+0x116 -> vector<uint8_t>::assign
    // -> free_base). Unregister here so a registry only ever holds streams that are still alive.
    if (boundary_registered_) {
        std::lock_guard<std::mutex> guard(g_request_boundary_mutex);
        auto& streams = request_boundary_streams();
        const auto it = std::find(streams.begin(), streams.end(), this);
        if (it != streams.end()) { streams.erase(it); }
        boundary_registered_ = false;
    }
    {
        std::lock_guard<std::mutex> guard(g_pivot_mutex);
        auto& streams = pivot_streams();
        const auto it = std::find(streams.begin(), streams.end(), this);
        if (it != streams.end()) { streams.erase(it); }
        // A model teardown invalidates the pivot: the next Engine's streams must pivot again before
        // its decode may use the fixed form.
        if (streams.empty()) {
            pivot_state() = 0;
            pivot_owner() = nullptr;
        }
    }
    // The profile rows are borrowed from the live streams too, and the registry is keyed by bank:
    // a second Engine reuses bank numbers, so only drop entries that point at THIS stream's row.
    std::lock_guard<std::mutex> guard(profile_mutex());
    auto& registry = profile_registry();
    for (auto it = registry.begin(); it != registry.end();) {
        if (it->second == &hot_score_) {
            it = registry.erase(it);
        } else {
            ++it;
        }
    }
    // S2: the slot-table mirror and the lookup scratch are this object's own cudaMalloc'd memory, so
    // they go with it (the registries above never reference them).
    release_slot_mirror_device();
    if (lookup_slots_dev_ != nullptr) {
        if (const auto status = cudaFree(lookup_slots_dev_); status != cudaSuccess) {
            std::fprintf(stderr, "[pf-mirror] cudaFree(id->slot scratch) failed: %s\n",
                         cudaGetErrorString(status));
            std::fflush(stderr);
        }
        lookup_slots_dev_ = nullptr;
        lookup_capacity_  = 0;
    }
    if (lookup_misses_dev_ != nullptr) {
        if (const auto status = cudaFree(lookup_misses_dev_); status != cudaSuccess) {
            std::fprintf(stderr, "[pf-mirror] cudaFree(miss counter) failed: %s\n",
                         cudaGetErrorString(status));
            std::fflush(stderr);
        }
        lookup_misses_dev_ = nullptr;
    }
    // P1: the prediction ring is this object's own Device memory too, and it is read by a kernel, so it
    // goes with the stream rather than with any host container.
    release_pred_ring();
    // P4.1b: one line per stream, so the A/B post-processor can add the static-placement counters up
    // over the 48 layers (144 runs) from the run log instead of a new process-wide registry. The
    // trace switch prints it on the plain arm too, which is how the baseline's publish count for the
    // same token count is read from the same counter.
    const bool static_trace =
        static_placement_ || std::getenv("NINFER_PLACEMENT_TRACE") != nullptr;
    if (static_trace) {
        std::fprintf(stderr,
                     "[static-placement] bank=%u seats=%zu/%zu/%zu builds=%llu admits=%llu "
                     "changed=%llu publishes=%llu decode_pubs=%llu decode_entries=%llu "
                     "decode_expands=%llu\n",
                     bank_, static_set_[0].size(), static_set_[1].size(), static_set_[2].size(),
                     static_cast<unsigned long long>(static_builds_),
                     static_cast<unsigned long long>(static_admits_),
                     static_cast<unsigned long long>(static_changed_),
                     static_cast<unsigned long long>(publish_calls_),
                     static_cast<unsigned long long>(decode_pubs_),
                     static_cast<unsigned long long>(decode_entries_),
                     static_cast<unsigned long long>(decode_expands_));
        std::fflush(stderr);
    }
}

void ExpertStream::attach_host(std::shared_ptr<HostExpertResidency> host) noexcept {
    host_      = host.get();
    host_weak_ = std::move(host);
    // P4.6a: the tier's seat plan (if it made one) fixes where the complement lives, so this stream
    // has to keep the pool's set on the id home run the plan assumes. See static_host_seats_.
    static_host_seats_ = host_ != nullptr && host_->static_seats();
    // Q53: the second-chance band's admission compares this bank's score against the occupant it would
    // displace, so the tier needs the ranking. The vector is allocated once in the constructor, so
    // the pointer stays valid for the stream's life. On the three-run form every run is its own tier
    // bank, and each one's fill is scored by the same ranking (the router names the expert, not the
    // matrix), so all three registers point at this stream's row.
    if (host_ != nullptr) {
        host_->attach_scores(bank_, hot_score_.data(), count_);
        if (split_banks_) {
            for (const auto& run : split_) {
                host_->attach_scores(run.bank, hot_score_.data(), count_);
            }
        }
    }
    // Q20/B: the static stripe must exist before the first dynamic fill - configuring it later moves
    // the dynamic bump pointer under a pointer that has already advanced, and the next eviction then
    // scans untouched slots and reports "nothing to evict" (the tier now refuses that ordering
    // outright). The quota is a process-wide decision, so the first stream installs it and the rest
    // are no-ops. The freeze route always installs it: its S stripe is the placement, not an option.
    //
    // The three-run form keeps its frozen placement in the pool (freeze_split) and lets the tier's
    // dynamic range serve the rest: the stripe's quota is ONE number per bank, while these three runs
    // have three different complement sizes (count - capacity(bank)), so a single stripe would either
    // overflow the narrowest run or waste the widest. The dynamic range has no such shape.
    if (host_ != nullptr && !split_banks_ && static_warm_ &&
        (freeze_mode_ || std::getenv("NINFER_WARM_STATIC_RESERVE") != nullptr)) {
        host_->configure_static_slots(static_quota());
    }
}

// port (sm_89), ledger 98: the tier's slot -> byte offset table, on the Device.
//
// `moe_expand_expert_placements` used to derive a host slot's byte offset as `slot * host_slot_bytes`,
// which was right only while the tier charged every bank the widest bank's slot. It now lays each
// bank out at its own width, so the offsets are a table the tier publishes and the Device reads. The
// upload happens once per layout generation (the geometry is fixed before the first fill), and the
// copy is synchronous: the table is 8 bytes a slot and this runs at the first publication, not in a
// captured layer.
const std::uint64_t* ExpertStream::host_slot_offset_table() {
    if (host_ == nullptr) { return nullptr; }
    const auto offsets = host_->slot_offsets();
    if (offsets.empty()) { return nullptr; }
    const auto bytes = offsets.size() * sizeof(std::uint64_t);
    const auto layout = host_->layout_generation();
    if (host_slot_offsets_device_ == nullptr || host_slot_offsets_device_->bytes < bytes) {
        host_slot_offsets_device_ = std::make_unique<DeviceBuffer>(bytes);
        host_slot_offsets_layout_ = 0;
    }
    if (host_slot_offsets_layout_ != layout) {
        host_slot_offsets_device_->copy_from_host(offsets.data(), bytes);
        host_slot_offsets_layout_ = layout;
    }
    return static_cast<const std::uint64_t*>(host_slot_offsets_device_->p);
}

void ExpertStream::prepare_host_slot_offsets() { (void)host_slot_offset_table(); }

void ExpertStream::attach(ExpertCache& cache, std::uint32_t bank, const ExpertBankLayout& entry) {
    if (split_banks_) {
        throw std::logic_error("expert stream: attach() describes one fused bank; this stream was "
                               "built from gate/up/down - use attach_split()");
    }
    register_profile_dump(bank, &hot_score_);
    if (bank > 0xffffU || cache.capacity_bytes() < entry.entry_bytes) {
        throw std::invalid_argument("expert stream cannot attach to this cache");
    }
    cache_ = &cache;
    bank_  = bank;
    entry_ = entry;
    // Once attached, this bank can act on the request boundary. attach() runs once per stream at
    // model wiring, so the flag also guards a hypothetical second call.
    if (!boundary_registered_) {
        boundary_registered_ = true;
        std::lock_guard<std::mutex> guard(g_request_boundary_mutex);
        request_boundary_streams().push_back(this);
        std::lock_guard<std::mutex> pivot_guard(g_pivot_mutex);
        pivot_streams().push_back(this);
    }
    if (host_ != nullptr) { host_->attach_scores(bank_, hot_score_.data(), count_); }
    for (auto& key : keys_) { key.bank = bank; }
    

    const auto pool = cache.pool();
    const auto base = static_cast<const std::byte*>(pool.data);
    auto& gate_up_view = experts_.bank.gate_up;
    gate_up_view.codes = base + entry.codes.offset;
    gate_up_view.high  = entry.high.bytes ? base + entry.high.offset : nullptr;
    gate_up_view.scales = base + entry.scales.offset;
    gate_up_view.code_stride  = cache.slot_stride(bank);
    gate_up_view.high_stride  = entry.high.bytes ? cache.slot_stride(bank) : 0;
    gate_up_view.scale_stride = cache.slot_stride(bank);
    auto& down_view   = experts_.bank.down;
    down_view         = gate_up_view;
    down_view.codes   = base + entry.down_codes.offset;
    down_view.high    = entry.down_high.bytes ? base + entry.down_high.offset : nullptr;
    down_view.scales  = base + entry.down_scales.offset;
    down_view.code_stride  = cache.slot_stride(bank);
    down_view.high_stride  = entry.down_high.bytes ? cache.slot_stride(bank) : 0;
    down_view.scale_stride = cache.slot_stride(bank);
    experts_.bank.count  = count_;
    experts_.bank.device = pool.device;

    // Publish the per-expert offset table. port (sm_89): the pool is a flat slot space, so an entry
    // is its global slot times the slot stride; the kernel reads its plane base through this table,
    // so a partial resident set only rewrites the entries.
    offsets_.assign(count_, 0);
    std::vector<std::int32_t> mask(count_, 0);
    for (std::uint32_t expert = 0; expert < count_; ++expert) {
        const auto slot = cache.expert_slot(bank, expert);
        if (!slot) { continue; }
        offsets_[expert] = cache.slot_offset(static_cast<std::uint32_t>(*slot));
        mask[expert]     = 1;
    }
    const auto table_bytes = offsets_.size() * sizeof(std::uint64_t);
    offsets_device_        = std::make_unique<DeviceBuffer>(table_bytes);
    const auto copied      = cudaMemcpy(offsets_device_->p, offsets_.data(), table_bytes,
                                        cudaMemcpyHostToDevice);
    if (copied != cudaSuccess) {
        throw std::runtime_error(std::string("expert offset table: ") + cudaGetErrorString(copied));
    }
    const auto* table = static_cast<const std::uint64_t*>(offsets_device_->p);
    gate_up_view.offsets = table;
    down_view.offsets    = table;
    // Indexed addressing names its backing store, so the pool has to travel with the table.
    gate_up_view.indexed_storage = pool;
    down_view.indexed_storage    = pool;

    // Publish which experts the pool will hold. With room for the whole layer every entry is set;
    // otherwise only the experts that own a slot are, and the caller masks the rest out of the GPU
    // job list.
    mask_device_ = std::make_unique<DeviceBuffer>(mask.size() * sizeof(std::int32_t));
    mask_host_   = mask;
    const auto mask_bytes = mask.size() * sizeof(std::int32_t);
    const auto mask_copy  = cudaMemcpy(mask_device_->p, mask.data(), mask_bytes,
                                       cudaMemcpyHostToDevice);
    if (mask_copy != cudaSuccess) {
        throw std::runtime_error(std::string("expert residency mask: ") + cudaGetErrorString(mask_copy));
    }
    // Q20: the ring was reserved by the cache at construction (a slice of each bank's window).
    // Read its size here; configuring it after seeding would need slots the pool does not have.
    device_ring_slots_ = cache.ring_slot_count(bank);
    // port (sm_89): with a fixed slot run per bank the resident set never changes, so this stream
    // can skip the routing round trip entirely and a captured graph stays valid.
    pinned_ = cache.can_hold_every_layer();
}

void ExpertStream::rebase_window() {
    // port (sm_89): the pool is a flat slot space, so a bank has no per-bank origin to add; only
    // the pool base and the entry's plane offsets matter, and both are fixed for the pool's life.
    const auto base = static_cast<const std::byte*>(cache_->pool().data);
    experts_.bank.gate_up.codes  = base + entry_.codes.offset;
    experts_.bank.gate_up.high   = entry_.high.bytes ? base + entry_.high.offset : nullptr;
    experts_.bank.gate_up.scales = base + entry_.scales.offset;
    experts_.bank.down.codes     = base + entry_.down_codes.offset;
    experts_.bank.down.high      = entry_.down_high.bytes ? base + entry_.down_high.offset : nullptr;
    experts_.bank.down.scales    = base + entry_.down_scales.offset;
}

// port (sm_89): one run of the three-run form. The view this builds is exactly what the operator
// reads for that matrix: plane bases inside the run's entry image, the run's own slot stride, the
// per-expert offset table this stream publishes, and the pool as the indexed backing.
void ExpertStream::attach_split_one(std::size_t index, ExpertCache& cache, std::uint32_t bank,
                                    const ExpertBankLayout& entry) {
    auto& run  = split_[index];
    const auto pool = cache.pool();
    const auto base = static_cast<const std::byte*>(pool.data);
    const auto stride = cache.slot_stride(bank);
    auto& view = mutable_view(index);
    view = ExpertMatrixDeviceView{};
    view.codes  = base + entry.codes.offset;
    view.high   = entry.high.bytes ? base + entry.high.offset : nullptr;
    view.scales = entry.scales.bytes ? base + entry.scales.offset : nullptr;
    view.code_stride  = stride;
    view.high_stride  = entry.high.bytes ? stride : 0;
    view.scale_stride = entry.scales.bytes ? stride : 0;
    run.bank      = bank;
    run.entry     = entry;
    run.attached  = true;
    // Publish the table the pool already seeds: the cache gives a fresh bank the identity mapping
    // up to its seat count, so a stream attached to a pinned pool is addressable before the first
    // ensure() - the same contract the fused attach() has.
    run.offsets.assign(count_, 0);
    run.mask.assign(count_, 0);
    for (std::uint32_t expert = 0; expert < count_; ++expert) {
        const auto slot = cache.expert_slot(bank, expert);
        if (!slot) { continue; }
        run.offsets[expert] = cache.slot_offset(static_cast<std::uint32_t>(*slot));
        run.mask[expert]    = 1;
    }
    run.resident = static_cast<std::uint32_t>(
        std::count(run.mask.begin(), run.mask.end(), std::int32_t{1}));
    run.offsets_device = std::make_unique<DeviceBuffer>(run.offsets.size() * sizeof(std::uint64_t));
    run.mask_device    = std::make_unique<DeviceBuffer>(run.mask.size() * sizeof(std::int32_t));
    const auto table_bytes = run.offsets.size() * sizeof(std::uint64_t);
    const auto mask_bytes  = run.mask.size() * sizeof(std::int32_t);
    auto status = cudaMemcpy(run.offsets_device->p, run.offsets.data(), table_bytes,
                             cudaMemcpyHostToDevice);
    if (status == cudaSuccess) {
        status = cudaMemcpy(run.mask_device->p, run.mask.data(), mask_bytes,
                            cudaMemcpyHostToDevice);
    }
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string("expert split tables: ") + cudaGetErrorString(status));
    }
    view.offsets         = static_cast<const std::uint64_t*>(run.offsets_device->p);
    view.indexed_storage = pool;
    // The generation the two tables now hold: the cache's own counters for this run, so the A3b
    // check in ensure_split() compares like with like (the same rule the fused form uses).
    run.pub_hot = run.table_hot = cache.hot_generation(bank);
    run.pub_step = run.table_step = cache.step_generation(bank);
    run.pub_prefetch = run.table_prefetch = cache.prefetch_generation(bank);
    run.published = true;
}

void ExpertStream::attach_split(ExpertCache& cache, std::uint32_t gate_bank,
                                const ExpertBankLayout& gate_entry, std::uint32_t up_bank,
                                const ExpertBankLayout& up_entry, std::uint32_t down_bank,
                                const ExpertBankLayout& down_entry) {
    if (!split_banks_) {
        throw std::logic_error("expert stream: attach_split() requires the gate/up/down form");
    }
    // A tier attached before the cache is kept: it is the second leg of these three runs.
    const std::array<std::uint32_t, 3> banks{gate_bank, up_bank, down_bank};
    const std::array<const ExpertBankLayout*, 3> entries{&gate_entry, &up_entry, &down_entry};
    for (std::size_t index = 0; index < banks.size(); ++index) {
        if (banks[index] > 0xffffU || cache.capacity_bytes() < entries[index]->entry_bytes) {
            throw std::invalid_argument("expert stream cannot attach to this cache");
        }
        if (banks[index] == banks[(index + 1) % 3]) {
            throw std::invalid_argument("expert stream needs three distinct cache banks");
        }
    }
    // The gate run is the layer's identity: diagnostics, graph keys and the score registry all name
    // one number per layer, and the router's own matrix is the one they mean.
    //
    // All three runs register: the dump is addressed by bank id, and this form's banks are three per
    // layer. Registering only the gate bank wrote 48 rows that the loader then read at the wrong
    // offsets (bank 3 -> row 3 instead of row 1), which is why a profile could not round-trip here.
    register_profile_dump(gate_bank, &hot_score_);
    register_profile_dump(up_bank, &hot_score_);
    register_profile_dump(down_bank, &hot_score_);
    cache_ = &cache;
    bank_  = gate_bank;
    // P3: a profile names this layer's routing frequency before the first token, so the pool's seed
    // stops being "whatever the first prompt happened to route to" - the difference between a fixed
    // set that covers the routes and one that is a guess (the freeze arm measured 4.2 tok/s against
    // 13.1 with the cold-start prior). Seeding the score is the one place that reaches every reader:
    // the decode ranking, the host fill order, and freeze_split() all rank through it.
    if (auto row = profile_scores(gate_bank, count_); row.size() == count_) {
        hot_score_ = std::move(row);
        static bool announced = false;
        if (!announced) {
            announced = true;
            std::fprintf(stderr,
                         "[experts] profile: seeding each layer's score from its gate bank's row "
                         "(%u experts)\n",
                         count_);
            std::fflush(stderr);
        }
    }
    for (auto& key : keys_) { key.bank = gate_bank; }
    if (!boundary_registered_) {
        boundary_registered_ = true;
        std::lock_guard<std::mutex> guard(g_request_boundary_mutex);
        request_boundary_streams().push_back(this);
        std::lock_guard<std::mutex> pivot_guard(g_pivot_mutex);
        pivot_streams().push_back(this);
    }
    for (std::size_t index = 0; index < banks.size(); ++index) {
        attach_split_one(index, cache, banks[index], *entries[index]);
    }
    // The fused view must stay empty: the operator refuses a request that names both forms at once,
    // and a leftover pointer here would be exactly that request.
    experts_.bank.gate_up = ExpertMatrixDeviceView{};
    experts_.bank.count   = count_;
    experts_.bank.device  = cache.pool().device;
    // port (sm_89): the device-admitted ring is wired per run now - ensure_split() calls
    // device_admit_ring() once for each of the three runs, with that run's own candidate table and
    // ring window, and the copy is plane by plane because the tier's single slot size cannot match
    // three pool strides. `device_ring_slots_` stays 0 here: the per-run seat count comes from the
    // cache (`ring_slot_count(bank)`), not from one number on the stream. See the note at the top of
    // this file and the admission block in ensure_split().
    device_ring_slots_ = 0;
    if (std::getenv("NINFER_RING_DEVICE_ADMIT") != nullptr) {
        static bool announced = false;
        if (!announced) {
            announced = true;
            std::fprintf(stderr,
                         "[ring] NINFER_RING_DEVICE_ADMIT: per-run admission on the gate/up/down "
                         "form - one admit call per matrix, each with that run's own tier table\n");
            std::fflush(stderr);
        }
    }
    pinned_ = cache.can_hold_every_layer();
    // Ledger 294: the ring is a third addressing leg on the indexed form only, and only when the
    // probe actually allocated it (NINFER_EXPERT_PIN + NINFER_RING2). A pool that already holds
    // every layer never needs it, and the fast path there returns before any publication.
    ring_view_on_ = cache.ring_ready() && !pinned_;
    if (ring_view_on_) {
        static bool announced = false;
        if (!announced) {
            announced = true;
            std::fprintf(stderr,
                         "[ring2] stream: the third leg is wired (ring %.1f MiB, layer half = "
                         "layer & 1); the complement of each layer is fed from the pinned tier\n",
                         double(cache.ring_bytes()) / 1048576.0);
            std::fflush(stderr);
        }
    }
}

void ExpertStream::rebase_split() {
    // The pool is one flat reservation, so no plane base moves; re-reading them keeps the views
    // honest against a re-attach or a pool that was rebased before this layer (the fused path's
    // rebase_window has the same contract).
    const auto pool = cache_->pool();
    const auto base = static_cast<const std::byte*>(pool.data);
    for (std::size_t index = 0; index < split_.size(); ++index) {
        auto& run  = split_[index];
        auto& view = mutable_view(index);
        const auto stride = cache_->slot_stride(run.bank);
        view.codes  = base + run.entry.codes.offset;
        view.high   = run.entry.high.bytes ? base + run.entry.high.offset : nullptr;
        view.scales = run.entry.scales.bytes ? base + run.entry.scales.offset : nullptr;
        view.code_stride  = stride;
        view.high_stride  = run.entry.high.bytes ? stride : 0;
        view.scale_stride = run.entry.scales.bytes ? stride : 0;
        view.offsets         = static_cast<const std::uint64_t*>(run.offsets_device->p);
        view.indexed_storage = pool;
    }
    experts_.bank.gate_up = ExpertMatrixDeviceView{};
    experts_.bank.count   = count_;
    experts_.bank.device  = pool.device;
}

void ExpertStream::rebase_host_leg_partition() noexcept {
    if (!split_banks_ || cache_ == nullptr) { return; }
    // ensure_split's host-leg fast path calls pivot_partition(), which validates the permanent
    // partition across every registered stream. spec_verify_device_prepare arms all streams once;
    // the others only re-point their device views (and clear the last step cost) like that path.
    decode_step_ = true;
    rebase_split();
    last_cost_ = StepCost{};
}

const ExpertMatrixBankDesc& ExpertStream::split_desc(ExpertMatrixRole role) const {
    if (!split_banks_) {
        throw std::logic_error("expert stream: this stream is not in the gate/up/down form");
    }
    return split_[split_index(role)].desc;
}

const ExpertMatrixDeviceView& ExpertStream::view_for(std::size_t index) const noexcept {
    if (index == split_index(ExpertMatrixRole::Gate)) { return experts_.gate; }
    if (index == split_index(ExpertMatrixRole::Up)) { return experts_.up; }
    return experts_.bank.down;
}

ExpertMatrixDeviceView& ExpertStream::mutable_view(std::size_t index) noexcept {
    if (index == split_index(ExpertMatrixRole::Gate)) { return experts_.gate; }
    if (index == split_index(ExpertMatrixRole::Up)) { return experts_.up; }
    return experts_.bank.down;
}

std::uint32_t ExpertStream::split_resident_capacity(ExpertMatrixRole role) const noexcept {
    if (!split_banks_ || cache_ == nullptr) { return 0; }
    return cache_->resident_capacity(split_[split_index(role)].bank);
}

std::uint64_t ExpertStream::split_slot_bias(ExpertMatrixRole role) const noexcept {
    if (!split_banks_ || cache_ == nullptr) { return 0; }
    return cache_->slot_bias(split_[split_index(role)].bank);
}

std::uint64_t ExpertStream::split_slot_stride(ExpertMatrixRole role) const noexcept {
    if (!split_banks_ || cache_ == nullptr) { return 0; }
    return cache_->slot_stride(split_[split_index(role)].bank);
}

std::optional<std::uint32_t> ExpertStream::split_expert_slot(ExpertMatrixRole role,
                                                             std::uint32_t expert) const {
    if (!split_banks_ || cache_ == nullptr) { return std::nullopt; }
    return cache_->expert_slot(split_[split_index(role)].bank, expert);
}

bool ExpertStream::split_seat_snapshot(ExpertMatrixRole role, std::vector<std::int32_t>& slots,
                                       std::vector<std::uint32_t>& free_list) const {
    if (!split_banks_ || cache_ == nullptr) { return false; }
    slots.assign(static_cast<std::size_t>(count_), -1);
    cache_->snapshot_seat_state(split_[split_index(role)].bank, slots, free_list);
    return true;
}

void ExpertStream::resync_split_set_from_seats() {
    if (!split_banks_ || cache_ == nullptr) { return; }
    static const ExpertMatrixRole kRoles[3] = {ExpertMatrixRole::Gate, ExpertMatrixRole::Up,
                                               ExpertMatrixRole::Down};
    for (int r = 0; r < 3; ++r) {
        const auto role = kRoles[r];
        auto& set = static_set_[split_index(role)];
        set.clear();
        for (std::uint32_t expert = 0; expert < static_cast<std::uint32_t>(count_); ++expert) {
            if (cache_->expert_slot(split_[split_index(role)].bank, expert).has_value()) {
                set.push_back(expert);
            }
        }
    }
}

std::size_t ExpertStream::split_seat_host_upload_layer(
    const std::int32_t* const new_slots[3], const std::uint32_t* const new_free_slots[3],
    const std::size_t new_free_count[3], std::vector<std::int32_t>* const previous_slots[3],
    cudaStream_t side_stream, const std::int32_t* const routed_ids[3],
    const int routed_values[3], void* done_device, std::uint32_t done_generation) {
    if (!split_banks_ || cache_ == nullptr) { return 0; }
    const std::size_t count = static_cast<std::size_t>(count_);
    static const bool upload_probe = std::getenv("NINFER_POOL_UPLOAD_TIMING") != nullptr;
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<ExpertCacheKey> keys;
    keys.reserve(count);
    std::vector<std::uint8_t> in_keys(count, 0);
    const std::size_t runs = std::min<std::size_t>(split_.size(), std::size_t{3});
    for (std::size_t r = 0; r < runs; ++r) {
        auto& run = split_[r];
        cache_->restore_seat_state(run.bank, std::span<const std::int32_t>(new_slots[r], count),
                                   std::span<const std::uint32_t>(new_free_slots[r],
                                                                  new_free_count[r]));
        std::fill(in_keys.begin(), in_keys.end(), std::uint8_t{0});
        auto& previous = *previous_slots[r];
        for (std::size_t e = 0; e < count; ++e) {
            if (new_slots[r][e] < 0) {
                cache_->invalidate_ready(run.bank, static_cast<std::uint32_t>(e));
                continue;
            }
            if (e < previous.size() && previous[e] == new_slots[r][e]) { continue; }
            cache_->invalidate_ready(run.bank, static_cast<std::uint32_t>(e));
            in_keys[e] = 1;
            keys.push_back(ExpertCacheKey{run.bank, static_cast<std::uint32_t>(e)});
        }
        // Same rule as the per-run form: every routed expert is named, not just the seat-delta set,
        // because a seat that did not move can still be holding stale bytes ready == 0.
        if (routed_ids[r] != nullptr) {
            for (int i = 0; i < routed_values[r]; ++i) {
                const int raw = routed_ids[r][i];
                if (raw < 0 || raw >= static_cast<int>(count)) { continue; }
                const std::size_t e = static_cast<std::size_t>(raw);
                if (new_slots[r][e] < 0 || in_keys[e] != 0) { continue; }
                in_keys[e] = 1;
                keys.push_back(ExpertCacheKey{run.bank, static_cast<std::uint32_t>(e)});
            }
        }
        previous.assign(new_slots[r], new_slots[r] + count);
    }
    const auto t_keys = std::chrono::steady_clock::now();
    auto t_sort = t_keys, t_prep = t_keys, t_wait = t_keys;
    const bool server_upload = ninfer_upload_server_active();
    const bool dry_run       = warm_dry_run();
    if (!keys.empty()) {
        std::sort(keys.begin(), keys.end(), [](const ExpertCacheKey& a, const ExpertCacheKey& b) {
            return a.bank != b.bank ? a.bank < b.bank : a.expert < b.expert;
        });
        t_sort = std::chrono::steady_clock::now();
        // This is the seat upload service's own non-blocking stream, not a compute stream. Keep
        // the turn DMAs in its FIFO instead of adding cross-stream consumer/turn event pairs.
        // With the GPU upload server, its acknowledgement and the following host-side done word
        // publish happen only after every copy of the turn has completed. Without the server the
        // sync below (or the device-raised done word) provides the same ordering.
        if (!dry_run) {
            cache_->prepare(keys, side_stream, /*same_stream_copies=*/true,
                            /*device_gated_copies=*/server_upload || done_device != nullptr);
        }
        t_prep = std::chrono::steady_clock::now();
        if (!dry_run) { cache_->wait_for_progress(side_stream); }
        t_wait = std::chrono::steady_clock::now();
    }
    // task-57 P2c: with a completion word the side stream raises it after the copies (opt-in
    // NINFER_POOL_DONE_DEVICE). The raise is a stream memory write (cuStreamWriteValue32): a tiny
    // kernel writing the mapped-pinned word was never observed by the captured wait kernel even
    // with a system-scope / cache-volatile load, while the stream write is. The default stays the
    // host sync + host write, which measured slightly faster.
    if (done_device != nullptr) {
        ops::moe_doorbell_stream_write(done_device, done_generation, side_stream);
    } else if (!server_upload && !dry_run) {
        (void)cudaStreamSynchronize(side_stream);
    }
    const auto t_sync = std::chrono::steady_clock::now();
    const std::uint32_t actually_uploaded = cache_->last_uploaded();
    if (upload_probe) {
        static std::uint64_t calls = 0, key_sum = 0, up_sum = 0;
        static double total_ms = 0.0, keys_ms = 0.0, sort_ms = 0.0, prep_ms = 0.0, wait_ms = 0.0,
                      sync_ms = 0.0;
        const auto ms = [](auto a, auto b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        ++calls;
        key_sum += keys.size();
        up_sum += actually_uploaded;
        keys_ms += ms(t0, t_keys);
        sort_ms += ms(t_keys, t_sort);
        prep_ms += ms(t_sort, t_prep);
        wait_ms += ms(t_prep, t_wait);
        sync_ms += ms(t_wait, t_sync);
        total_ms += ms(t0, t_sync);
        if (calls % 40 == 0) {
            std::fprintf(stderr,
                         "[poolupload-svc-layer] layers=%llu per-layer ms=%.3f "
                         "(keys %.3f sort %.3f prepare %.3f wait %.3f sync %.3f) keys=%.1f "
                         "actual_uploaded=%.1f\n",
                         static_cast<unsigned long long>(calls), total_ms / 40.0, keys_ms / 40.0,
                         sort_ms / 40.0, prep_ms / 40.0, wait_ms / 40.0, sync_ms / 40.0,
                         static_cast<double>(key_sum) / 40.0,
                         static_cast<double>(up_sum) / 40.0);
            std::fflush(stderr);
            key_sum = up_sum = 0;
            total_ms = keys_ms = sort_ms = prep_ms = wait_ms = sync_ms = 0.0;
        }
    }
    return keys.size();
}

void ExpertStream::expand_split_from_device(ExpertMatrixRole role,
                                            const std::uint32_t* placement_device,
                                            cudaStream_t stream) {
    auto& run = split_[split_index(role)];
    ops::moe_expand_expert_placements(
        placement_device, static_cast<int>(count_), cache_->slot_stride(run.bank),
        cache_->slot_bias(run.bank), run.host_leg ? host_->stride_of_bank(run.bank) : 0,
        run.host_leg ? host_slot_offset_table() : nullptr,
        static_cast<std::uint64_t*>(run.offsets_device->p),
        static_cast<std::int32_t*>(run.mask_device->p),
        run.host_leg ? static_cast<std::uint64_t*>(run.host_offsets_device->p) : nullptr,
        run.host_leg ? static_cast<std::int32_t*>(run.host_flags_device->p) : nullptr, stream);
}

void ExpertStream::expand_split_from_device_batch(const std::uint32_t* const placement_device[3],
                                                  cudaStream_t stream) {
    static const ExpertMatrixRole kRoles[3] = {ExpertMatrixRole::Gate, ExpertMatrixRole::Up,
                                               ExpertMatrixRole::Down};
    ops::ExpertPlacementRun runs[3];
    for (int r = 0; r < 3; ++r) {
        auto& run = split_[split_index(kRoles[r])];
        runs[r].placements        = placement_device[r];
        runs[r].pool_slot_bytes   = cache_->slot_stride(run.bank);
        runs[r].pool_bias_bytes   = cache_->slot_bias(run.bank);
        runs[r].host_slot_bytes   = run.host_leg ? host_->stride_of_bank(run.bank) : 0;
        runs[r].host_slot_offsets = run.host_leg ? host_slot_offset_table() : nullptr;
        runs[r].pool_offsets      = static_cast<std::uint64_t*>(run.offsets_device->p);
        runs[r].pool_mask         = static_cast<std::int32_t*>(run.mask_device->p);
        runs[r].host_offsets =
            run.host_leg ? static_cast<std::uint64_t*>(run.host_offsets_device->p) : nullptr;
        runs[r].host_flags =
            run.host_leg ? static_cast<std::int32_t*>(run.host_flags_device->p) : nullptr;
    }
    ops::moe_expand_expert_placements_batch(runs, 3, static_cast<int>(count_), stream);
}

std::uint32_t ExpertStream::spill_slots(std::uint32_t capacity) const noexcept {
    // Still a fixed eight, and the measurement below says why: on the 35B at a 12 GiB pool the
    // measured p99 of a decode step's churn against the previous set is exactly eight - one token's
    // routing - so a quantile rule reproduces the constant and buys nothing, and the earlier report
    // measured a *smaller* measured size (six) at 63-68 tok/s against 82-86 for eight. The histogram
    // is therefore a diagnostic: it now holds real counts (it used to read zero by construction, see
    // the sampling site), and a future decision - for example one per generation rather than per step
    // - can read it without changing this placement.
    return std::min<std::uint32_t>(8U, std::max<std::uint32_t>(2U, capacity / 3));
}

void ExpertStream::refresh_spill_measure(std::uint32_t capacity) noexcept {
    // Sixteen decode layers per window; the histogram itself decays by halves every 256 samples, so a
    // window reads the recent tail rather than the whole run.
    constexpr std::uint32_t kWindow = 16;
    if (++spill_window_samples_ < kWindow) { return; }
    spill_window_samples_ = 0;
    ++spill_windows_;
    std::uint64_t total = 0;
    for (const auto bucket : miss_hist_) { total += bucket; }
    if (total < kWindow) { return; }
    // p99, not p95: the region has to hold the tail of a step, and the two quantiles differ by one
    // slot while getting it wrong costs a host read per miss.
    const auto threshold =
        static_cast<std::uint64_t>(static_cast<double>(total) * 0.99 + 0.5);
    std::uint64_t cumulative = 0;
    std::uint32_t p99        = 0;
    for (std::uint32_t bucket = 0; bucket < miss_hist_.size(); ++bucket) {
        cumulative += miss_hist_[bucket];
        if (cumulative >= threshold) {
            p99 = bucket;
            break;
        }
    }
    const std::uint32_t upper = std::max<std::uint32_t>(2U, capacity / 2);
    spill_measured_           = std::min(std::max<std::uint32_t>(2U, p99), upper);
    if (bank_ == 0 && std::getenv("NINFER_SPILL_TRACE") != nullptr) {
        std::fprintf(stderr, "[spill] window=%u p99=%u (ring stays %u, capacity %u)\n",
                     spill_windows_, p99, spill_slots(capacity), capacity);
        std::fflush(stderr);
    }
}

bool ExpertStream::fully_resident() const noexcept {
    // This stream's own bank, not the narrowest one: a wider bank may hold its whole layer while a
    // narrower one cannot, and the answer decides whether this layer needs the split path at all.
    if (split_banks_) {
        // Three runs, so the layer is only resident when all three can hold it: the narrowest run
        // (the q6 down matrix) is the binding one and it is read from its own seats.
        if (cache_ == nullptr) { return false; }
        for (const auto& run : split_) {
            if (cache_->resident_capacity(run.bank) < count_) { return false; }
        }
        return true;
    }
    return cache_ != nullptr && cache_->resident_capacity(bank_) >= count_;
}

// S1/C1: two mirrors, one per table, each with its own generation.
//
// The PLACEMENT mirror (expert -> pool slot, export_slots) is versioned by step_generation(bank): the
// counter the pool bumps whenever a bank's set changes. It legitimately re-exports every layer on a
// streaming pool, because the addresses really did move - that table answers "where are this expert's
// bytes", which is a question about the resident set.
//
// The REGION mirror (region slot -> expert, export_prefetch_owners) is versioned by
// prefetch_generation(bank): the counter the pool bumps only when set_prefetch_experts() places
// something. That table answers "what is in the prediction ring", which is a question about a
// placement, not about residency. Before this split both questions read the placement table with the
// step generation, so the fill path's view of the region was only as fresh as the last residency move
// and the mirror re-exported once per bank per layer (measured 9921 re-exports on a decode run).
//
// S2: each mirror is also uploaded to one contiguous Device image, in the same bank order the host
// accumulated it in, so `mirror.dev + mirror.off[bank]` is exactly the table the export returned.
// Nothing here decides placement or size: the bank count comes from the pool, each segment's length
// from the export's return value, and the offsets from those lengths.
namespace {
// `~0` is never a generation the pool reports (they start at 0 and only move up), so it means "the
// Device copy is not the staged generation" for both "never uploaded" and "the buffer was rebuilt".
constexpr std::uint64_t kMirrorStaleGeneration = std::numeric_limits<std::uint64_t>::max();
constexpr std::size_t   kMirrorProbeEntries   = 4096; // export reports the real count and we resize

// C5: the read-ahead's logical clock. One tick per offer and ONE clock for the process, because the
// forty banks are forty layers of the same step: a per-bank clock would let one bank's backlog expire
// against another's progress. Both the demand path's offer (ensure) and the prediction's fill ask for
// it here, so the two cannot drift into two windows.
std::atomic<std::uint64_t>& prefetch_layer_tick() {
    static std::atomic<std::uint64_t> tick{0};
    return tick;
}
std::uint64_t prefetch_window() {
    static const std::uint64_t window = [] {
        const char* value = std::getenv("NINFER_PREFETCH_WINDOW");
        if (value != nullptr && *value != '\0') {
            return static_cast<std::uint64_t>(std::strtoull(value, nullptr, 10));
        }
        return std::uint64_t{40};
    }();
    return window;
}
// Defined with the prediction ring below; declared here because stage_predicted() asks whether the
// `prev` signal owns this hand-off (it does, and stage_history() already offered the read).
bool history_signal_switched();
// The form in which a prediction region is actually staged. Read here as well as in
// stage_predicted() because the offer of a read is only worth making on a path that will place the
// bytes: a read-ahead into a region nothing stages is pure I/O.
enum class PrefetchForm { Vram, Fill, Warm };
PrefetchForm prefetch_region_form();
const char* prefetch_form_name(PrefetchForm form);
const char* prefetch_region_mode_text();
bool prefetch_region_form_defaulted();
bool prefetch_vram_mode();
} // namespace

void ExpertStream::release_mirror_device(SlotMirror& mirror) noexcept {
    if (mirror.dev != nullptr) {
        const auto status = cudaFree(mirror.dev);
        if (status != cudaSuccess) {
            std::fprintf(stderr, "[pf-mirror] cudaFree(%zu bytes) failed: %s\n", mirror.bytes,
                         cudaGetErrorString(status));
            std::fflush(stderr);
            ++mirror.dev_fails;
        }
        mirror.dev = nullptr;
    }
    mirror.bytes = 0;
    std::fill(mirror.dev_gen.begin(), mirror.dev_gen.end(), kMirrorStaleGeneration);
    std::fill(mirror.dev_off.begin(), mirror.dev_off.end(), 0U);
}

void ExpertStream::release_slot_mirror_device() noexcept {
    release_mirror_device(placement_mirror_);
    release_mirror_device(prefetch_mirror_);
}

bool ExpertStream::serves_bank(std::uint32_t bank) const noexcept {
    if (split_.empty()) { return bank == bank_; }
    for (const auto& run : split_) {
        if (run.bank == bank) { return true; }
    }
    return false;
}

const std::uint32_t* ExpertStream::mirror_segment(const SlotMirror& mirror, std::uint32_t bank,
                                                  std::uint32_t* entries) const noexcept {
    if (entries != nullptr) { *entries = 0; }
    if (mirror.dev == nullptr || !serves_bank(bank) || bank >= mirror.off.size()) {
        return nullptr;
    }
    // Also require the Device copy to be this bank's current generation: a pointer to bytes that the
    // last upload left behind would answer every id with the previous placement's slot, which is worse
    // than no answer at all.
    if (bank >= mirror.dev_gen.size() || mirror.dev_gen[bank] != mirror.gen[bank]) {
        return nullptr;
    }
    if (entries != nullptr) {
        *entries = bank < mirror.host.size() ? static_cast<std::uint32_t>(mirror.host[bank].size())
                                             : 0U;
    }
    return mirror.dev + mirror.off[bank];
}

const std::uint32_t* ExpertStream::slot_mirror_segment(std::uint32_t bank, std::uint32_t* entries,
                                                       ops::RouteTableKind kind) const noexcept {
    return kind == ops::RouteTableKind::PrefetchRegion
               ? mirror_segment(prefetch_mirror_, bank, entries)
               : mirror_segment(placement_mirror_, bank, entries);
}

void ExpertStream::sync_mirror(SlotMirror& mirror, ops::RouteTableKind kind, cudaStream_t stream) {
    if (cache_ == nullptr) { return; }
    const bool region = kind == ops::RouteTableKind::PrefetchRegion;
    if (region && cache_->prefetch_slots_per_bank() == 0) {
        // No region was carved, so there is no table to mirror. Staging one empty row per bank and
        // counting that as an upload would put 144 meaningless re-exports on the panel and make the
        // region's upload count unreadable exactly when it should read zero.
        release_mirror_device(mirror);
        mirror.gen.clear();
        mirror.host.clear();
        mirror.dev_gen.clear();
        mirror.dev_off.clear();
        mirror.off.clear();
        return;
    }
    const auto banks = cache_->bank_count();
    if (mirror.gen.size() != banks) {
        // A different bank count means every offset below is invalid, so the Device image goes too.
        release_mirror_device(mirror);
        mirror.gen.assign(banks, kMirrorStaleGeneration);
        mirror.host.assign(banks, {});
        mirror.dev_gen.assign(banks, kMirrorStaleGeneration);
        mirror.dev_off.assign(banks, 0);
        mirror.entries = 0;
    }
    // 1) Re-export the banks whose own generation moved, and only those. The generation is the pool's,
    //    and it is the one that belongs to THIS table: step_generation for the placement table,
    //    prefetch_generation for the region's.
    for (std::uint32_t bank = 0; bank < banks; ++bank) {
        const auto generation = region ? cache_->prefetch_generation(bank)
                                       : cache_->step_generation(bank);
        if (mirror.gen[bank] == generation) { continue; }
        auto& staged = mirror.host[bank];
        staged.assign(kMirrorProbeEntries, 0);   // probe buffer: the real count comes back from the export
        const auto entries = region ? cache_->export_prefetch_owners(bank, staged)
                                    : cache_->export_slots(bank, staged);
        staged.resize(entries);
        mirror.gen[bank] = generation;
        ++mirror.uploads;
        mirror.entries += entries;
    }
    // 2) The Device layout: bank order, each segment as long as that bank's export. Recomputed rather
    //    than cached, because an export that returns a different length must move every later segment.
    mirror.off.assign(banks, 0);
    std::size_t total = 0;
    for (std::uint32_t bank = 0; bank < banks; ++bank) {
        mirror.off[bank] = static_cast<std::uint32_t>(total);
        total += mirror.host[bank].size();
    }
    if (total == 0) { return; }
    // 3) (Re)allocate when the image is absent or a bank outgrew it. A rebuild makes every segment's
    //    Device copy stale, so each one is uploaded again below.
    if (mirror.dev == nullptr || total > mirror.bytes / sizeof(std::uint32_t)) {
        release_mirror_device(mirror);
        const std::size_t bytes = total * sizeof(std::uint32_t);
        void*  allocated        = nullptr;
        const auto status       = cudaMalloc(&allocated, bytes);
        if (status != cudaSuccess) {
            ++mirror.dev_fails;
            std::fprintf(stderr,
                         "[pf-mirror] cudaMalloc(%zu bytes for %zu entries over %u banks, %s) "
                         "failed: %s\n",
                         bytes, total, banks, region ? "region" : "placement",
                         cudaGetErrorString(status));
            std::fflush(stderr);
            return;
        }
        mirror.dev   = static_cast<std::uint32_t*>(allocated);
        mirror.bytes = bytes;
    }
    // 4) Upload the segments whose Device copy is not the staged generation - but only the banks this
    //    stream resolves (its own runs). The image is per stream and the pool has banks for every layer
    //    in it, so uploading the whole pool from each of them would copy the same bytes once per layer
    //    per step for tables no consumer of this stream ever reads. `serves_bank()` is the same test the
    //    lookup uses, so "current" and "readable" cannot drift apart.
    for (std::uint32_t bank = 0; bank < banks; ++bank) {
        if (!serves_bank(bank)) { continue; }
        const auto& staged = mirror.host[bank];
        if (staged.empty()) { continue; }
        if (mirror.dev_gen[bank] == mirror.gen[bank] && mirror.dev_off[bank] == mirror.off[bank]) {
            continue;
        }
        const auto bytes = staged.size() * sizeof(std::uint32_t);
        if (!slot_mirror_stage_ || slot_mirror_stage_->size() < bytes) {
            try {
                slot_mirror_stage_ = std::make_unique<PinnedHostBuffer>(bytes);
            } catch (const std::exception& error) {
                ++mirror.dev_fails;
                std::fprintf(stderr, "[pf-mirror] pinned staging (%zu bytes) failed: %s\n", bytes,
                             error.what());
                std::fflush(stderr);
                return;
            }
        }
        std::memcpy(slot_mirror_stage_->data(), staged.data(), bytes);
        // V10-12: the direction is an argument. The sites that report the driver's code keep it
        // (copy_bytes_status); the ones that only branch on the outcome use try_copy_bytes.
        const auto status = core::copy_bytes_status(mirror.dev + mirror.off[bank],
                                                    slot_mirror_stage_->data(), bytes,
                                                    core::TransferDirection::HostToDevice, stream);
        if (status != cudaSuccess) {
            // Leave the generation stale: the next pass retries instead of trusting a short copy.
            ++mirror.dev_fails;
            std::fprintf(stderr,
                         "[pf-mirror] cudaMemcpyAsync bank=%u entries=%zu -> dev+%u (%zu bytes, %s) "
                         "failed: %s\n",
                         bank, staged.size(), mirror.off[bank], bytes,
                         region ? "region" : "placement", cudaGetErrorString(status));
            std::fflush(stderr);
            continue;
        }
        mirror.dev_gen[bank] = mirror.gen[bank];
        mirror.dev_off[bank] = mirror.off[bank];
        ++mirror.dev_uploads;
        mirror.dev_bytes += bytes;
    }
}

void ExpertStream::sync_slot_mirror(cudaStream_t stream) {
    sync_mirror(placement_mirror_, ops::RouteTableKind::Placement, stream);
    sync_mirror(prefetch_mirror_, ops::RouteTableKind::PrefetchRegion, stream);
}


// S2-5/C2: the staging path's own consumer of the mirrors. The caller names WHICH table it is
// resolving against, because the two answers are in different spaces:
//
//   Placement      - pool slots (addresses). "Where are this expert's bytes."
//   PrefetchRegion - region indices (positions in this bank's ring, 0..slots-1). "Does the fill's
//                    target already hold this expert, and in which region slot."
//
// The routes the table cannot answer (id outside the bank, or nothing held) are counted where they
// happen and shown in the [pf-mirror] line. Explicit switch only on the demand path: the shipped
// placement does not consume the pool slots yet, so NINFER_SLOT_LOOKUP is the only thing that makes
// the placement lookup run - and that is what keeps the default path bit-identical to S1.
void ExpertStream::lookup_routed_slots(const void* device_ids, std::int32_t id_values,
                                       cudaStream_t stream, ops::RouteTableKind kind, bool armed) {
    static const bool switched = std::getenv("NINFER_SLOT_LOOKUP") != nullptr;
    const bool enabled         = switched || armed;
    if (!enabled || device_ids == nullptr || id_values <= 0) { return; }
    const bool region = kind == ops::RouteTableKind::PrefetchRegion;
    SlotMirror& mirror = region ? prefetch_mirror_ : placement_mirror_;
    if (mirror.dev == nullptr) {
        // No image means there is nothing to resolve against. Said out loud once, because a silently
        // skipped lookup reads exactly like a lookup that found every id.
        static bool said[2] = {false, false};
        if (!said[region ? 1 : 0]) {
            said[region ? 1 : 0] = true;
            std::fprintf(stderr,
                         "[pf-mirror] id->%s lookup armed with no Device image (region slots=%u)\n",
                         region ? "region" : "slot",
                         cache_ != nullptr ? cache_->prefetch_slots_per_bank() : 0U);
            std::fflush(stderr);
        }
        return;
    }
    const auto values = static_cast<std::size_t>(id_values);
    // Output scratch: one word per id, per space. Grown, never shrunk, freed with the stream.
    if (lookup_capacity_ < values) {
        for (auto** pointer : {&lookup_slots_dev_, &lookup_region_dev_}) {
            if (*pointer == nullptr) { continue; }
            const auto free_status = cudaFree(*pointer);
            *pointer              = nullptr;
            if (free_status != cudaSuccess) {
                ++mirror.dev_fails;
                std::fprintf(stderr, "[pf-mirror] cudaFree(id->slot scratch) failed: %s\n",
                             cudaGetErrorString(free_status));
                std::fflush(stderr);
                return;
            }
        }
        lookup_capacity_ = 0;
        const auto bytes = values * sizeof(std::uint32_t);
        for (auto** pointer : {&lookup_slots_dev_, &lookup_region_dev_}) {
            void*      allocated = nullptr;
            const auto status    = cudaMalloc(&allocated, bytes);
            if (status != cudaSuccess) {
                ++mirror.dev_fails;
                std::fprintf(stderr,
                             "[pf-mirror] cudaMalloc(%zu bytes, id->%s scratch) failed: %s\n", bytes,
                             pointer == &lookup_region_dev_ ? "region" : "slot",
                             cudaGetErrorString(status));
                std::fflush(stderr);
                return;
            }
            *pointer = static_cast<std::uint32_t*>(allocated);
        }
        lookup_capacity_ = values;
    }
    // One cumulative miss counter per space: zeroed once so the print can report a total, and never
    // reset, which keeps the read-back off the layer path.
    auto& miss_counter = region ? lookup_region_misses_dev_ : lookup_misses_dev_;
    if (miss_counter == nullptr) {
        void*      allocated = nullptr;
        const auto status    = cudaMalloc(&allocated, sizeof(std::uint32_t));
        if (status != cudaSuccess) {
            ++mirror.dev_fails;
            std::fprintf(stderr, "[pf-mirror] cudaMalloc(%s miss counter) failed: %s\n",
                         region ? "region" : "slot", cudaGetErrorString(status));
            std::fflush(stderr);
            return;
        }
        miss_counter = static_cast<std::uint32_t*>(allocated);
        if (const auto zeroed = cudaMemset(miss_counter, 0, sizeof(std::uint32_t));
            zeroed != cudaSuccess) {
            ++mirror.dev_fails;
            std::fprintf(stderr, "[pf-mirror] cudaMemset(%s miss counter) failed: %s\n",
                         region ? "region" : "slot", cudaGetErrorString(zeroed));
            std::fflush(stderr);
            return;
        }
    }
    auto& out    = region ? lookup_region_dev_ : lookup_slots_dev_;
    auto& calls  = region ? lookup_region_calls_ : lookup_calls_;
    // C2: the two spaces are stated once, at the point where their sizes are known, so a reader of the
    // panel can see that a region index is not a pool slot on this bank rather than take it on trust.
    static bool spaces_said = false;
    if (region && !spaces_said && cache_ != nullptr) {
        spaces_said = true;
        const auto first = split_.empty() ? bank_ : split_.front().bank;
        const auto slot0 = cache_->prefetch_region_slot(first, 0);
        std::fprintf(stderr,
                     "[pf-space] bank=%u region index space 0..%u | it is NOT a pool slot space "
                     "(region slot 0 names pool slot %u; this bank has %u experts)\n",
                     first, cache_->prefetch_slots_per_bank() - 1,
                     slot0 ? *slot0 : kAbsentSlot, count_);
        std::fflush(stderr);
    }
    // One lookup per matrix run of this layer: the three runs place independently, so an id can have a
    // slot in one and none in another - resolving only the gate run would hide exactly that. The
    // segment comes from the accessor, so a bank this stream does not keep current resolves to null and
    // is reported rather than read as stale bytes.
    std::size_t resolved_runs = 0;
    const auto resolve = [&](std::uint32_t bank) {
        std::uint32_t       entries = 0;
        const std::uint32_t* table  = mirror_segment(mirror, bank, &entries);
        if (table == nullptr || entries == 0) {
            ++mirror.dev_fails;
            std::fprintf(stderr,
                         "[pf-mirror] id->%s skipped for bank %u: no current Device segment "
                         "(served=%d, entries=%u)\n",
                         region ? "region" : "slot", bank, int(serves_bank(bank)), entries);
            std::fflush(stderr);
            return;
        }
        if (region) {
            ops::moe_route_region_slots(static_cast<const std::int32_t*>(device_ids),
                                        static_cast<int>(values), table, entries, out, miss_counter,
                                        stream);
        } else {
            ops::moe_route_slots(static_cast<const std::int32_t*>(device_ids),
                                 static_cast<int>(values), table, entries, out, miss_counter, stream);
        }
        ++calls;
    };
    if (split_.empty()) {
        resolve(bank_);
        resolved_runs = 1;
    } else {
        for (const auto& run : split_) { resolve(run.bank); }
        resolved_runs = split_.size();
    }
    // S3-3: a prediction set has to reach every matrix run the layer has, so the number of runs that
    // were actually fed is checked against what the layout reports instead of being assumed. A fused
    // layer has one run, the gate/up/down form three; a disagreement means a run is cold that the
    // layer will read, and it is said out loud rather than left to a hit rate.
    if (armed) {
        ++predicted_runs_resolved_;
        const auto expected = static_cast<std::size_t>(runs());
        if (resolved_runs != expected) {
            ++predicted_run_mismatches_;
            std::fprintf(stderr,
                         "[pf-pred] run mismatch on bank %u: fed %zu run(s), layout reports %u "
                         "(split=%d, ids=%zu)\n",
                         bank_, resolved_runs, runs(), int(split_banks_), values);
            std::fflush(stderr);
        }
    }
    if (const auto status = cudaGetLastError(); status != cudaSuccess) {
        ++mirror.dev_fails;
        std::fprintf(stderr, "[pf-mirror] id->%s launch (bank=%u, %zu ids) failed: %s\n",
                     region ? "region" : "slot", bank_, values, cudaGetErrorString(status));
        std::fflush(stderr);
    }
}

// C2: one space used as the other. The check needs both numbers, so it runs where both are on the
// host: `value` is a region index and `cache_->prefetch_region_slot(bank, value)` is the pool slot it
// names. Equal is the only correct answer for a value that came from the region table; anything else
// (an index outside the region, an index whose slot is not a region slot, or a pool slot passed where
// an index was expected) is counted and printed with both values.
void ExpertStream::note_slot_space(std::uint32_t bank, ops::RouteTableKind kind, std::uint32_t value) {
    if (cache_ == nullptr || value == kAbsentSlot) { return; }
    if (kind == ops::RouteTableKind::PrefetchRegion) {
        const auto region = cache_->prefetch_slots_per_bank();
        const auto slot   = cache_->prefetch_region_slot(bank, value);
        if (value >= region || !slot) {
            ++slot_space_mixes_;
            std::fprintf(stderr,
                         "[pf-space] MIX bank=%u: %u is not a region index (region holds %u slot(s)); "
                         "as a pool slot it would be %s\n",
                         bank, value, region,
                         cache_->prefetch_slot(value) ? "a region slot" : "a non-region slot");
            std::fflush(stderr);
            return;
        }
        if (!cache_->prefetch_slot(*slot)) {
            ++slot_space_mixes_;
            std::fprintf(stderr,
                         "[pf-space] MIX bank=%u: region index %u names pool slot %u, which is not a "
                         "region slot (region=%u)\n",
                         bank, value, *slot, region);
            std::fflush(stderr);
        }
        return;
    }
    // A placement slot that turns out to be a region slot means the region's numbers were read as the
    // placement's. The region index is printed beside it, because that is the value that was meant.
    if (cache_->prefetch_slot(value)) {
        const auto index = cache_->prefetch_region_index(bank, value);
        ++slot_space_mixes_;
        std::fprintf(stderr,
                     "[pf-space] MIX bank=%u: placement slot %u is a REGION slot (region holds %u "
                     "slot(s), region index %d)\n",
                     bank, value, cache_->prefetch_slots_per_bank(), index ? int(*index) : -1);
        std::fflush(stderr);
    }
}

namespace {
// [pf-mirror] is a diagnostic summary of the device slot mirrors. It used to read the two device
// miss counters back and print once every 8 gh1_report() calls, on every run. The slot-mirror
// synchronization below is part of the data path and must stay unconditional; only the read-back
// and summary are opt-in, with both a call-count stride and a wall-clock rate limit so a long run
// cannot flood the log.
struct PfMirrorLogPolicy {
    bool enabled = false;
    std::uint64_t every = 64;
    std::chrono::milliseconds min_interval{1000};
};

PfMirrorLogPolicy pf_mirror_log_policy() noexcept {
    PfMirrorLogPolicy out;
    const char* enabled = std::getenv("NINFER_PF_MIRROR_LOG");
    out.enabled = enabled != nullptr && *enabled != '\0' && std::strcmp(enabled, "0") != 0;
    if (!out.enabled) return out;
    const auto read_u64 = [](const char* name, std::uint64_t fallback) {
        const char* value = std::getenv(name);
        if (value == nullptr || *value == '\0') return fallback;
        char* end = nullptr;
        const unsigned long long parsed = std::strtoull(value, &end, 10);
        return end != value ? static_cast<std::uint64_t>(parsed) : fallback;
    };
    out.every = std::max<std::uint64_t>(1, read_u64("NINFER_PF_MIRROR_LOG_EVERY", 64));
    out.min_interval = std::chrono::milliseconds(
        static_cast<std::int64_t>(read_u64("NINFER_PF_MIRROR_LOG_MIN_MS", 1000)));
    return out;
}
} // namespace

void ExpertStream::gh1_report(cudaStream_t stream) {
    sync_slot_mirror(stream);
    {
        static const PfMirrorLogPolicy policy = pf_mirror_log_policy();
        static std::uint64_t reported = 0;
        static std::chrono::steady_clock::time_point last_log{};
        const auto now = std::chrono::steady_clock::now();
        const bool count_due = policy.enabled && (++reported % policy.every == 0);
        const bool time_due = policy.min_interval.count() == 0 ||
                              last_log.time_since_epoch().count() == 0 ||
                              now - last_log >= policy.min_interval;
        if (count_due && time_due) {
            last_log = now;
            // The id->slot misses are counted where they happen (an atomic add in the kernel), so the
            // only read-back is here, once per print. Nothing else touches this counter.
            std::uint32_t lookup_misses = 0;
            if (lookup_misses_dev_ != nullptr) {
                const auto status = cudaMemcpy(&lookup_misses, lookup_misses_dev_,
                                               sizeof(lookup_misses), cudaMemcpyDeviceToHost);
                if (status != cudaSuccess) {
                    std::fprintf(stderr, "[pf-mirror] read-back of the id->slot miss counter failed: %s\n",
                                 cudaGetErrorString(status));
                    std::fflush(stderr);
                }
            }
            std::uint32_t region_misses = 0;
            if (lookup_region_misses_dev_ != nullptr) {
                const auto status = cudaMemcpy(&region_misses, lookup_region_misses_dev_,
                                               sizeof(region_misses), cudaMemcpyDeviceToHost);
                if (status != cudaSuccess) {
                    std::fprintf(stderr,
                                 "[pf-mirror] read-back of the region miss counter failed: %s\n",
                                 cudaGetErrorString(status));
                    std::fflush(stderr);
                }
            }
            // C1's two rows: the placement mirror and the region mirror, side by side because their
            // upload counts are the evidence that they are driven by different events. `uploads` is a
            // host re-export, so it is the number that used to be one per bank per layer.
            std::fprintf(stderr,
                         "[pf-mirror] banks=%u | placement(entries=%llu uploads=%llu dev_upload=%llu "
                         "dev_bytes=%llu fails=%llu) | region(entries=%llu uploads=%llu "
                         "dev_upload=%llu dev_bytes=%llu fails=%llu) | lookup calls=%llu absent=%u "
                         "region_calls=%llu region_absent=%u region_stale=%llu space_mix=%llu\n",
                         cache_ != nullptr ? cache_->bank_count() : 0U,
                         static_cast<unsigned long long>(placement_mirror_.entries),
                         static_cast<unsigned long long>(placement_mirror_.uploads),
                         static_cast<unsigned long long>(placement_mirror_.dev_uploads),
                         static_cast<unsigned long long>(placement_mirror_.dev_bytes),
                         static_cast<unsigned long long>(placement_mirror_.dev_fails),
                         static_cast<unsigned long long>(prefetch_mirror_.entries),
                         static_cast<unsigned long long>(prefetch_mirror_.uploads),
                         static_cast<unsigned long long>(prefetch_mirror_.dev_uploads),
                         static_cast<unsigned long long>(prefetch_mirror_.dev_bytes),
                         static_cast<unsigned long long>(prefetch_mirror_.dev_fails),
                         static_cast<unsigned long long>(lookup_calls_), lookup_misses,
                         static_cast<unsigned long long>(lookup_region_calls_), region_misses,
                         static_cast<unsigned long long>(prefetch_region_stale_),
                         static_cast<unsigned long long>(slot_space_mixes_));
            std::fflush(stderr);
        }
    }
    // The prediction region's own hit rate. `[pf]`'s `hit=` is the WARM TIER's, a different question:
    // this one is "of the routes this layer had, how many the region already held", which is the only
    // number that says whether the slots it took are earning their keep.
    //
    // S3-4 fixes the denominator: it used to be `prefetch_calls_`, the warm tier's ask count, which is
    // zero unless NINFER_PREFETCH attaches a queue - so the percentage printed 0/0 as 0.0% and read as
    // "the region never hits" on runs where it was never even asked. It now counts the routes the hit
    // loop examined (`prefetch_route_samples_`), which is the same population as the numerator.
    if (cache_ != nullptr && cache_->prefetch_slots_per_bank() != 0) {
        // The form belongs on this line: `hits=0` means "the region never held the route" only when
        // something stages into it. With no form (explicit fill/warm) the zero is a property of the
        // switch, and saying so here is what keeps the reading from blaming the caller.
        const auto form = prefetch_region_form();
        // P2.2: the fill's own numbers, because a hit rate cannot say whether a zero came from a guess
        // that was wrong or a placement that never happened. `select` counts the layers a selection was
        // launched for, `placed` the pairs the Device wrote, `applied` the ones the pool took; the gap
        // between the last two is a prediction for an expert that turned out to be resident already.
        std::uint64_t fill_launched = 0, fill_placed = 0, fill_applied = 0, fill_skipped = 0;
        std::uint64_t fill_failed = 0, fill_overflow = 0;
        for (const auto& fill : fill_) {
            fill_launched += fill.launched;
            fill_placed += fill.requested;
            fill_applied += fill.applied;
            fill_skipped += fill.skipped;
            fill_failed += fill.failed;
            fill_overflow += fill.overflow;
        }
        std::fprintf(stderr,
                     "[pf-region] bank=%u %u slot(s)/bank | form=%s%s staged=%d | hits=%llu calls=%llu "
                     "(%.1f%%) | fill=dev(select=%llu placed=%llu applied=%llu already=%llu "
                     "ring-full=%llu undrained=%llu) | "
                     "routes examined, "
                     "all runs must hold the expert in a region slot\n",
                     bank_, cache_->prefetch_slots_per_bank(), prefetch_form_name(form),
                     prefetch_region_form_defaulted() ? "(default)" : "(explicit)",
                     form == PrefetchForm::Vram ? 1 : 0,
                     static_cast<unsigned long long>(prefetch_hits_),
                     static_cast<unsigned long long>(prefetch_route_samples_),
                     prefetch_route_samples_ != 0
                         ? 100.0 * static_cast<double>(prefetch_hits_) /
                               static_cast<double>(prefetch_route_samples_)
                         : 0.0,
                     static_cast<unsigned long long>(fill_launched),
                     static_cast<unsigned long long>(fill_placed),
                     static_cast<unsigned long long>(fill_applied),
                     static_cast<unsigned long long>(fill_skipped),
                     static_cast<unsigned long long>(fill_overflow),
                     static_cast<unsigned long long>(fill_failed));
        std::fflush(stderr);
    }
    if (std::getenv("NINFER_EXPERT_TIMING") == nullptr || gh1_calls_ % 8 != 0) { return; }
    const auto pct = [](std::uint64_t part, std::uint64_t all) {
        return all == 0 ? 0.0 : 100.0 * static_cast<double>(part) / static_cast<double>(all);
    };
    // static/no_miss are per STEP on the split path, capturable is per CALL (layer). Saying which
    // denominator each number uses is the difference between a metric and a mystery.
    //
    // Q20: `capturable` and `capt_free` are printed side by side on purpose. The first is a capacity
    // statement ("the pool could hold the layer"), the second is the execution statement ("the layer
    // did not touch the host"). F3 was the first number standing in for the second.
    //
    // The three fail counters attribute the gap between capt_free and capt_ready. A rate names the
    // problem; the counters name whose lifetime caused it - an unaddressable route is the data path,
    // a publish is the placement, an upload is the loader - and a controller can only act on the
    // second kind. They can overlap on one layer, so they print as attribution, not as a partition.
    std::fprintf(stderr,
                 "[gh1] bank=%u calls=%llu static=%.1f%% no_miss=%.1f%% capturable=%.1f%% "
                 "capt_free=%.1f%% capt_ready=%.1f%% fail_unaddr=%llu fail_publish=%llu "
                 "fail_upload=%llu residency=%.1f%% (%llu/%llu routed experts were held by every "
                 "run) | published_slot=%.1f%% (%llu/%llu published routes had slot+offset - a publish "
                 "rate, not residency)\n",
                  bank_, static_cast<unsigned long long>(gh1_calls_),
                  pct(gh1_static_calls_, gh1_calls_), pct(gh1_no_miss_calls_, gh1_calls_),
                  pct(gh1_calls_ - gh1_split_calls_, gh1_calls_),
                  pct(gh1_capt_free_calls_, gh1_calls_),
                  pct(gh1_capt_ready_calls_, gh1_calls_),
                  static_cast<unsigned long long>(gh1_captfail_unaddressable_),
                  static_cast<unsigned long long>(gh1_captfail_publish_),
                  static_cast<unsigned long long>(gh1_captfail_upload_),
                  pct(residency_inside_, residency_routes_),
                  static_cast<unsigned long long>(residency_inside_),
                  static_cast<unsigned long long>(residency_routes_),
                  pct(coverage_.inside, coverage_.routes),
                  static_cast<unsigned long long>(coverage_.inside),
                  static_cast<unsigned long long>(coverage_.routes));
    std::fflush(stderr);

}
// port (sm_89): Q10's instrument. The plan's gate is "static ≥95%", and `static` is incremented in
// two places - the covered fast path and "the placement moved nothing" - so the number alone does not
// say what to fix. This separates the reasons a layer is not static:
//
//   absent  : a route has no slot at all      -> the placement policy is not holding it
//   unready : a route has a slot, image not in -> the upload did not land before the next layer
//   moved   : rows that changed in the table   (ins + outs; only ins cost an upload)
//
// and it is a counter, not an inference: it prints every 400 layers on one stream. Off by default -
// the probe adds two hash lookups per route, which is the thing being measured.
namespace {
void static_probe(std::uint32_t bank, std::int32_t tokens, bool covered, std::uint32_t absent,
                  std::uint32_t unready, std::uint64_t moved, std::uint64_t ins,
                  std::uint64_t staged, bool capt_free) {
    static const bool on = std::getenv("NINFER_STATIC_PROBE") != nullptr;
    if (!on) { return; }
    struct Totals {
        std::uint64_t calls = 0, cov = 0, absent = 0, absent_layers = 0;
        std::uint64_t unready = 0, unready_layers = 0, moved = 0, ins = 0, staged = 0;
        // Step accounting. A round is 40 layers and a graph is captured per round, so layer coverage
        // says nothing about it: if one layer in forty misses, the round cannot be replayed from a
        // captured graph at all. A step is closed when bank 0 comes round again.
        //
        // Q20 keeps TWO step rates, because "clean" has been asked to mean two things:
        //   clean      - no layer was absent (a capacity statement: the pool held every route)
        //   clean_capt - no layer needed the host (an execution statement: nothing was fetched,
        //                published or uploaded). This is the one a capture can be built on.
        std::uint64_t steps = 0, clean_steps = 0, clean_capt_steps = 0, step_layers = 0;
        bool step_dirty = false;
        bool step_capt  = true;
    };
    static thread_local Totals narrow_win, narrow_all;  // decode: one (or two) tokens a call
    static thread_local Totals wide_all;                // prefill: many tokens a call
    // The split is not cosmetic. A prefill call carries tokens x top_k routes at once - a 2,300-token
    // prompt is 18,000 routes in ONE call - so a counter that mixes the two widths reports the prompt
    // length, not the pool. Every number this probe is asked for is a decode property.
    Totals& t   = tokens <= 2 ? narrow_win : wide_all;
    Totals& all = tokens <= 2 ? narrow_all : wide_all;
    if (tokens <= 2) {
        if (bank == 0 && t.step_layers != 0) {
            ++t.steps;
            ++all.steps;
            if (!t.step_dirty) { ++t.clean_steps; ++all.clean_steps; }
            if (t.step_capt) { ++t.clean_capt_steps; ++all.clean_capt_steps; }
            t.step_layers = 0;
            t.step_dirty  = false;
            t.step_capt   = true;
        }
        ++t.step_layers;
        if (absent != 0) { t.step_dirty = true; }
        if (!capt_free) { t.step_capt = false; }
    }
    ++t.calls;
    ++all.calls;
    if (covered) { ++t.cov; ++all.cov; }
    if (absent != 0) { t.absent += absent; ++t.absent_layers; all.absent += absent; ++all.absent_layers; }
    if (unready != 0) { t.unready += unready; ++t.unready_layers; all.unready += unready; ++all.unready_layers; }
    t.moved += moved; all.moved += moved;
    t.ins += ins; all.ins += ins;
    t.staged += staged; all.staged += staged;
    if (tokens > 2 || narrow_win.calls % 400 != 0) { return; }
    const double n  = static_cast<double>(narrow_win.calls);
    const double na = static_cast<double>(narrow_all.calls);
    const double ns = static_cast<double>(narrow_all.steps);
    std::fprintf(stderr,
                 "[st] win=%llu decode_layers=%llu | window covered=%.1f%% absent=%llu (%llu L) "
                 "unready=%llu | cum covered=%.1f%% absent=%.3f/L | steps=%llu clean=%.1f%% "
                 "clean_capt=%.1f%% "
                 "| moved=%.2f ins=%.2f staged=%.2f | prefill calls=%llu absent=%llu\n",
                 static_cast<unsigned long long>(narrow_all.calls / 400),
                 static_cast<unsigned long long>(narrow_win.calls),
                 100.0 * static_cast<double>(narrow_win.cov) / n,
                 static_cast<unsigned long long>(narrow_win.absent),
                 static_cast<unsigned long long>(narrow_win.absent_layers),
                 static_cast<unsigned long long>(narrow_win.unready),
                 100.0 * static_cast<double>(narrow_all.cov) / na,
                 static_cast<double>(narrow_all.absent) / na,
                 static_cast<unsigned long long>(narrow_all.steps),
                 100.0 * static_cast<double>(narrow_all.clean_steps) / ns,
                 100.0 * static_cast<double>(narrow_all.clean_capt_steps) / ns,
                 static_cast<double>(narrow_win.moved) / n, static_cast<double>(narrow_win.ins) / n,
                 static_cast<double>(narrow_win.staged) / n,
                 static_cast<unsigned long long>(wide_all.calls),
                 static_cast<unsigned long long>(wide_all.absent));
    std::fflush(stderr);
    narrow_win = Totals{};
}
} // namespace

bool ExpertStream::set_predicted_device(const std::int32_t* ids, std::int32_t count,
                                        cudaStream_t stream) {
    // A prediction that cannot be stored must not linger: the previous layer's ids would be placed as
    // if they were this one's, which is a silently wrong placement rather than a missing one.
    predicted_device_active_ = false;
    predicted_device_count_  = 0;
    predicted_.clear();
    if (ids == nullptr || count <= 0) {
        ++predicted_device_failures_;
        std::fprintf(stderr, "[pf-pred] hand-off refused: %s (count=%d)\n",
                     ids == nullptr ? "no Device ids" : "empty id list", count);
        std::fflush(stderr);
        return false;
    }
    const std::size_t bytes = static_cast<std::size_t>(count) * sizeof(std::int32_t);
    if (!predicted_ids_device_ || predicted_ids_device_->bytes < bytes) {
        try {
            predicted_ids_device_ = std::make_unique<DeviceBuffer>(bytes);
        } catch (const std::exception& error) {
            ++predicted_device_failures_;
            std::fprintf(stderr, "[pf-pred] Device buffer (%zu bytes) failed: %s\n", bytes,
                         error.what());
            std::fflush(stderr);
            return false;
        }
    }
    // Device-to-Device on the caller's stream, so the ids are ready for the layer that consumes them
    // and the workspace arena the router wrote into can be recycled in the meantime. No host wait.
    const auto status = core::copy_bytes_status(predicted_ids_device_->p, ids, bytes,
                                                core::TransferDirection::DeviceToDevice, stream);
    if (status != cudaSuccess) {
        ++predicted_device_failures_;
        std::fprintf(stderr, "[pf-pred] Device hand-off copy (%zu bytes) failed: %s\n", bytes,
                     cudaGetErrorString(status));
        std::fflush(stderr);
        return false;
    }
    predicted_device_count_  = count;
    predicted_device_active_ = true;
    ++predicted_device_handoffs_;
    return true;
}

// C5: hand one fill's BYTE SOURCE to the process-wide read-ahead worker. What moves is the artifact
// read (the slow part: a pageable read is measured at 8.6 ms an expert on this box, a page-cache hit at
// 0.2 ms). The region's placement and the Device copy stay on the calling thread, because they must be
// ordered before the GEMM that consumes them - a stream is a queue, and a copy submitted from another
// thread is not ordered against this one without an event and a wait, which is exactly the per-layer
// synchronise this path does not have. So the worker fills the pinned tier under the layer that is
// computing, and `cache_->prepare()` then finds the bytes in pinned memory instead of behind a read.
//
// The offer goes through the existing queue, so the budget, the deadline and the usefulness counters
// are the ones that were already measured (`[pf] ... ran= expired= useful=`). A closed gate or a full
// window refuses the offer; a refused read-ahead is simply not done (the fill that follows reads the
// artifact, which is what it did before this existed).
std::size_t ExpertStream::queue_prefetch_fill(std::span<const std::uint32_t> experts,
                                              std::uint32_t bank, std::uint64_t tick,
                                              std::uint64_t window) {
    if (host_ == nullptr || experts.empty()) { return 0; }
    auto& queue = ExpertPrefetchQueue::instance();
    if (!queue.gate_open()) { return 0; }
    std::size_t offered = 0;
    const auto  tick_at = tick == 0 ? prefetch_layer_tick().load() : tick;
    const auto  due     = tick_at + (window == 0 ? prefetch_window() : window);
    for (const auto expert : experts) {
        if (expert > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max())) {
            continue;
        }
        const std::int32_t one[1] = {static_cast<std::int32_t>(expert)};
        if (queue.enqueue(host_weak_, bank, std::span<const std::int32_t>(one, 1),
                          static_cast<std::size_t>(host_->slot_bytes()), due, tick_at)) {
            ++offered;
        }
    }
    return offered;
}

// C3/C4: the port, assembled from what this stream measured. One function so the arming decision and
// the line printed beside it cannot disagree - the same rule the controller's other ports follow
// (nothing on the prediction side decides its own size).
PrefetchPlan ExpertStream::prefetch_plan() const {
    PrefetchSignals signals;
    signals.cold_share = residency_rate(); // 1 - residency: the share a prediction would have to add
    if (signals.cold_share < 0.0) {
        // The static-seat (fixed-profile seed) path does not sample the dynamic pool's residency
        // here. Fall back to the controller's seat-profile cold-share estimate so the plan still
        // has a real prior instead of defaulting to 100% cold (which computed cutoff 0 and never
        // armed an auto-enabled region).
        const double prior = ninfer::prediction_cold_prior();
        if (prior >= 0.0) { signals.cold_share = prior; }
    }
    // The region's own rate, from the population the panel counts (routes examined), not the warm
    // tier's ask count - that one is zero on this path and would leave the rate permanently unknown.
    signals.hit_rate = prefetch_route_samples_ == 0
                           ? -1.0
                           : static_cast<double>(prefetch_hits_) /
                                 static_cast<double>(prefetch_route_samples_);
    const auto& ledger = cpu_path_ledger();
    signals.cpu_share  = ledger.routes_seen == 0
                             ? -1.0
                             : static_cast<double>(ledger.cpu_routes) /
                                   static_cast<double>(ledger.routes_seen);
    signals.staging_reachable =
        cache_ != nullptr && cache_->prefetch_slots_per_bank() != 0 && prefetch_vram_mode();
    signals.freeze_active       = frozen_;
    // The region's demand follows the controller's current dynamic StateImage lane count
    // (state grow/shrink), never a configured C ceiling or a hardcoded 1.
    signals.lanes = static_cast<int>(ninfer::current_dynamic_state_lanes());
    // The model's routing width, not this guess's width: a prefill guess is tens of ids and a decode
    // guess is ten, and the region's demand must not change with the prompt length.
    signals.top_k               = static_cast<int>(top_k_);
    signals.runs_per_layer      = static_cast<int>(runs());
    signals.pool_slots_per_bank = static_cast<int>(pool_slots_per_bank());
    signals.region_slots = cache_ != nullptr ? static_cast<int>(cache_->prefetch_slots_per_bank()) : 0;
    const int per_layer = std::max(1, static_cast<int>(runs()));
    signals.layers      = pool_banks() != 0 ? static_cast<int>(pool_banks()) / per_layer : 0;
    signals.ring_depth  = static_cast<int>(ring_depth_);
    // 0: the controller derives the depth cap from the model's layer count and the ring, which is what
    // C3 asks for - a caller-chosen number here would be the magic constant the cutoff exists to avoid.
    signals.max_layers_ahead = 0;
    note_prefetch_signals(signals);
    const auto plan = decide_prefetch_plan();
    // Publish the runtime plan only when it changes (lanes/cutoff/slots move with the dynamic state
    // store and the measured rate); the hot path stays a thread-local compare.
    static thread_local PrefetchPlan last_plan;
    static thread_local bool have_last = false;
    if (!have_last || plan.armed != last_plan.armed ||
        plan.slots_per_bank != last_plan.slots_per_bank || plan.cutoff != last_plan.cutoff ||
        plan.delta_per_layer != last_plan.delta_per_layer || plan.lanes != last_plan.lanes ||
        std::strcmp(plan.why, last_plan.why) != 0) {
        ninfer::mutate_prediction_policy_observation([&](auto& obs) {
            obs.plan_armed = plan.armed;
            obs.plan_slots_per_bank = plan.slots_per_bank;
            obs.plan_cutoff_layers = plan.cutoff;
            obs.plan_delta_per_layer = plan.delta_per_layer;
            obs.plan_lanes = plan.lanes;
            obs.plan_reason = plan.why;
        });
        last_plan = plan;
        have_last = true;
    }
    return plan;
}

void ExpertStream::stage_predicted(cudaStream_t stream) {
    const PrefetchForm form = prefetch_region_form();
    const bool vram         = form == PrefetchForm::Vram;
    // One line for the first few calls, whatever the reason: "no placement happened" and "the region
    // is off" look identical in the counters, and that ambiguity already cost a measurement round.
    static std::uint64_t calls = 0;
    // Entry trace, deliberately NOT gated on the bank: the per-call trace below only speaks for the
    // first four banks, so "every bank says nothing" and "stage_predicted is never called" read the
    // same. This line answers the second question first, with the bank that asked.
    static std::uint64_t entries = 0;
    if (std::getenv("NINFER_EXPERT_TIMING") != nullptr && ++entries <= 8) {
        std::fprintf(stderr,
                     "[pfv] enter #%llu bank=%u vram=%d cache=%d predicted=%zu device=%d region=%u\n",
                     (unsigned long long)entries, bank_, vram ? 1 : 0, cache_ != nullptr ? 1 : 0,
                     predicted_.size(), int(predicted_is_device()),
                     cache_ != nullptr ? cache_->prefetch_slots_per_bank() : 0U);
        std::fflush(stderr);
    }
    const bool trace =
        bank_ < 4 && std::getenv("NINFER_EXPERT_TIMING") != nullptr && ++calls <= 6;
    const auto say = [&](const char* why) {
        if (!trace) { return; }
        std::fprintf(stderr,
                     "[pfv] skip bank=%u: %s (vram=%d cache=%d predicted=%zu device=%d region=%u)\n",
                     bank_, why, vram ? 1 : 0, cache_ != nullptr ? 1 : 0, predicted_.size(),
                     int(predicted_is_device()),
                     cache_ != nullptr ? cache_->prefetch_slots_per_bank() : 0U);
        std::fflush(stderr);
    };
    if (!vram) {
        // Armed but no staging form. This branch used to be timing-gated only, so outside
        // NINFER_EXPERT_TIMING the run said nothing here and `[pf-region] hits=0` carried the whole
        // verdict - which reads as "no caller" when the truth is "no form". One line, rate-limited,
        // names the switch that is missing and what the counters will look like without it.
        static std::uint64_t form_said = 0;
        if (++form_said <= 3) {
            std::fprintf(stderr,
                         "[pf-ctl] region armed=%u slot(s)/bank but form=none "
                         "(NINFER_PREFETCH_MODE=%s -> %s): the region stages only in vram, so nothing "
                         "is placed and [pf-region] hits stay 0 by construction. Set "
                         "NINFER_PREFETCH_MODE=vram to give the armed region a form.\n",
                         cache_ != nullptr ? cache_->prefetch_slots_per_bank() : 0U,
                         prefetch_region_mode_text(), prefetch_form_name(form));
            std::fflush(stderr);
        }
        say("form is not vram");
        return;
    }
    if (cache_ == nullptr) { say("no cache"); return; }

    // S3: the two forms of the same hand-off.
    //
    // Device form (S3-1): the ids never crossed PCIe. S3-2's resolution half runs where they are -
    // moe_route_slots() against the pool's own slot mirror, once per matrix run, so an expert's slot in
    // the gate run and its absence from the down run are both visible.
    //
    // P2.2 closes the placement half the same way. The words set_prefetch_experts() writes (owner,
    // region cursor, generation, entry readiness) are the pool's own tables, and every publication
    // reads them on the host - that half cannot move, and the house precedent for "the Device decides,
    // the host applies" is device_admit_ring(). What was missing was a decision maker for it: the host
    // cannot say which predicted expert is already resident without the ids, so the region was never
    // filled. ops::moe_prefetch_select is that decision - it resolves the ids against this run's
    // placement mirror and this bank's ring cursor, both on the Device, and leaves (expert, region)
    // pairs behind. The host applies them at the next layer's own synchronise; the byte copy stays on
    // the pool's upload path, because the only Device-addressable source is the pinned tier and an
    // expert the tier holds is already addressed without a copy.
    if (predicted_is_device()) {
        const auto count = predicted_device_count();
        ++predicted_layers_;
        if (cache_->prefetch_slots_per_bank() != 0) {
            lookup_routed_slots(predicted_device_ids(), count, stream,
                                ops::RouteTableKind::PrefetchRegion, /*armed=*/true);
            stage_predicted_device(stream);
        }
        static std::uint64_t reports = 0;
        // One line per eight hand-offs on the first stream, behind the region being armed: a run short
        // enough to be read (a 24-token generation) still gets the fill's accounting out.
        if (bank_ == 0 && (++reports % 8) == 0) {
            std::uint64_t launched = 0, requested = 0, applied = 0, skipped = 0, overflow = 0;
            std::uint64_t out_of_range = 0, duplicates = 0, failed = 0;
            for (const auto& fill : fill_) {
                launched += fill.launched;
                requested += fill.requested;
                applied += fill.applied;
                skipped += fill.skipped;
                overflow += fill.overflow;
                out_of_range += fill.out_of_range;
                duplicates += fill.duplicates;
                failed += fill.failed;
            }
            std::fprintf(stderr,
                         "[pf-pred] Device form: layers=%llu handoffs=%llu handoff_fail=%llu | "
                         "runs_resolved=%llu run_mismatch=%llu | ids/layer=%d | "
                         "fill=dev(select=%llu placed=%llu applied=%llu already=%llu ring-full=%llu "
                         "oob=%llu dup=%llu failed=%llu) bytes via the pool's upload path\n",
                         (unsigned long long)predicted_layers_,
                         (unsigned long long)predicted_device_handoffs_,
                         (unsigned long long)predicted_device_failures_,
                         (unsigned long long)predicted_runs_resolved_,
                         (unsigned long long)predicted_run_mismatches_, int(count),
                         (unsigned long long)launched, (unsigned long long)requested,
                         (unsigned long long)applied, (unsigned long long)skipped,
                         (unsigned long long)overflow, (unsigned long long)out_of_range,
                         (unsigned long long)duplicates, (unsigned long long)failed);
            std::fflush(stderr);
        }
        return;
    }

    if (predicted_.empty()) { say("predicted_ is empty"); return; }
    if (cache_->prefetch_slots_per_bank() == 0) { say("no region"); return; }
    // C3/C4: the arm/cutoff decision, taken once per call from what this stream measured. `armed` is
    // a RESULT (slots x cold delta x measured rate), not a switch: a region whose rate does not clear
    // the bar computes zero slots, and a region too small to hold one layer's cold delta computes a
    // zero cutoff. Both are printed with the reason, on the same line as the numbers they came from.
    const auto plan = prefetch_plan();
    {
        const auto& port = prefetch_signals();
        if (pf_ctl_reports_++ % 64 == 0) {
            std::fprintf(stderr,
                         "[pf-ctl] cutoff=%d armed=%s slots=%d reason=%s | form=%s%s "
                         "armed_by=%s region=%u/bank | lanes=%d cold=%.1f%% hit=%.1f%% "
                         "cpu=%.1f%% delta=%d layer(s)=%d ring=%d top_k=%d\n",
                         plan.cutoff, plan.armed ? "Y" : "N", plan.slots_per_bank, plan.why,
                         prefetch_form_name(form),
                         prefetch_region_form_defaulted() ? "(default)" : "(explicit)",
                         std::getenv("NINFER_PREFETCH_SLOTS") != nullptr ? "env" : "controller",
                         cache_ != nullptr ? cache_->prefetch_slots_per_bank() : 0U,
                         plan.lanes, port.cold_share >= 0.0 ? 100.0 * port.cold_share : -1.0,
                         port.hit_rate >= 0.0 ? 100.0 * port.hit_rate : -1.0,
                         port.cpu_share >= 0.0 ? 100.0 * port.cpu_share : -1.0,
                         plan.delta_per_layer, port.layers, port.ring_depth, port.top_k);
            std::fflush(stderr);
        }
        if (!plan.armed) {
            // A shut region is a decision, not an absence: the fill is refused and counted, and the
            // reason is on the line above. Nothing is staged, so the next layer stays a demand miss.
            ++predicted_shut_layers_;
            return;
        }
    }
    // port (sm_89): the prediction region exists per bank, so the three-run form stages the same
    // predicted set into each of its runs. One run's region is sized per bank by the cache, so a run
    // that cannot take the whole set takes what fits and the rest stays a demand miss next layer.
    std::array<std::uint32_t, 4> banks{};
    std::size_t bank_count = 1;
    banks[0] = bank_;
    if (split_banks_) {
        bank_count = split_.size();
        for (std::size_t index = 0; index < split_.size(); ++index) { banks[index] = split_[index].bank; }
    }
    // S3-3: every run the layer has is fed, and the count is checked against the layout instead of
    // assumed - a fused layer has one run, gate/up/down has three, and a disagreement leaves a run
    // cold that this layer will read.
    const std::size_t expected_runs = static_cast<std::size_t>(runs());
    if (bank_count != expected_runs) {
        ++predicted_run_mismatches_;
        std::fprintf(stderr,
                     "[pf-pred] run mismatch on bank %u: feeding %zu run(s), layout reports %zu "
                     "(split=%d, top_k=%d)\n",
                     bank_, bank_count, expected_runs, int(split_banks_),
                     static_cast<int>(predicted_.size()));
        std::fflush(stderr);
    }
    for (std::size_t index = 0; index < bank_count; ++index) {
        const auto bank = banks[index];
        std::vector<std::uint32_t> absent;
        absent.reserve(predicted_.size());
        for (const auto expert : predicted_) {
            if (expert < 0 || static_cast<std::uint32_t>(expert) >= count_) {
                // Out of this bank's range: a prediction that cannot be placed is counted, not dropped
                // silently - it means the router and the pool disagree about the bank's width.
                ++prefetch_out_of_range_;
                continue;
            }
            const auto id = static_cast<std::uint32_t>(expert);
            // C2: the two spaces, checked where both numbers are on the host. An expert the region
            // already holds has a region index AND a pool slot. If the index names no slot at all, or
            // names a pool slot that is not a region slot, the two spaces have been used as one -
            // counted and printed, never smoothed over. A row whose expert the placement has since
            // moved is NOT a mix: a prediction is not a member of the resident set, so the resident set
            // recomputes every layer and leaves the region row behind. That case gets its own counter
            // (`prefetch_region_stale_`) so the mix count stays meaningful.
            if (const auto region_index = cache_->prefetch_region_index(bank, id); region_index) {
                note_slot_space(bank, ops::RouteTableKind::PrefetchRegion, *region_index);
                const auto from_index = cache_->prefetch_region_slot(bank, *region_index);
                const auto direct     = cache_->expert_slot(bank, id);
                if (from_index && (!direct || *direct != *from_index)) {
                    ++prefetch_region_stale_;
                }
            }
            if (cache_->expert_slot(bank, id)) { continue; } // already resident: not a prediction
            absent.push_back(id);
        }
        prefetch_delta_ += absent.size();
        // C5: the read ahead of the copy. Offered to the process-wide worker first, so the artifact
        // read happens under this layer's compute; the placement and the Device copy stay ordered on
        // `stream` below. A closed gate refuses and nothing changes - the copy then reads the artifact
        // exactly as it did before this existed.
        //
        // Not offered here on the `prev` path: stage_history() already offered the same set one hook
        // earlier (before this layer's GEMM), and offering it twice would spend the window's budget on
        // a read that is then immediately duplicated by the inline one this call still does.
        const bool offered_early = history_signal_switched() && !history_.empty();
        if (!absent.empty() && !offered_early) {
            const auto tick = prefetch_layer_tick().fetch_add(1) + 1;
            const auto window = prefetch_window();
            if (window != 0 && (tick % window) == 0) { ExpertPrefetchQueue::instance().advance(tick); }
            const auto offered = queue_prefetch_fill(
                std::span<const std::uint32_t>(absent), bank, tick, window);
            prefetch_queued_ += offered;
        }
        std::vector<ExpertCacheKey> placed;
        const auto filled = absent.empty()
                                ? 0U
                                : cache_->set_prefetch_experts(bank, absent, placed);
        if (filled != 0) {
            cache_->prepare(std::span<const ExpertCacheKey>(placed), stream);
            (void)cache_->progress(stream);
            prefetch_placed_ += placed.size();
            ++predicted_runs_filled_;
            // C5/D4: the read-ahead's bytes that the copy actually used. The pool prefers the pinned
            // tier when it holds an expert, so a slot the worker filled before this call shows up here
            // - and on this path that is the ONLY consumer of those bytes (the experts go to the
            // Device, not to the CPU half), which is why the routed-hit counter reads zero.
            if (host_ != nullptr) {
                if (const auto marks = host_->take_prefetch_marks(bank, absent); marks != 0) {
                    ExpertPrefetchQueue::instance().note_used(
                        static_cast<std::size_t>(marks) * host_->slot_bytes());
                }
            }
        } else if (!absent.empty()) {
            // A non-empty delta that placed nothing is a refusal (no region on this bank, or the bank
            // is outside the pool), and it has to be visible rather than read as "nothing to do".
            ++predicted_fill_failures_;
            std::fprintf(stderr,
                         "[pf-pred] fill refused bank=%u: %zu absent expert(s), name no slot "
                         "(region=%u)\n",
                         bank, absent.size(), cache_->prefetch_slots_per_bank());
            std::fflush(stderr);
        }
    }
    static std::uint64_t reports = 0;
    if (bank_ < 4 && (++reports % 40) == 0) {
        // C5: the read-ahead's own counters, on the line the fill produces them from. The split path
        // never reaches the fused path's `[pf]` panel, so without this the queue could run, expire and
        // be useful without a single number saying so.
        const auto queued = ExpertPrefetchQueue::instance().stats();
        std::fprintf(stderr,
                     "[pfv] bank=%u delta=%llu queued=%llu placed=%llu hits=%llu region=%u/bank | "
                     "runs=%zu filled=%llu fill_fail=%llu out_of_range=%llu mismatch=%llu shut=%llu | "
                     "guess ids=%llu hit=%llu over=%llu layer(s) (%.1f%%) | q enq=%llu ran=%llu "
                     "expired=%llu useful=%.2f pending=%zu\n",
                     bank_, (unsigned long long)prefetch_delta_,
                     (unsigned long long)prefetch_queued_,
                     (unsigned long long)prefetch_placed_,
                     (unsigned long long)prefetch_hits_, cache_->prefetch_slots_per_bank(),
                     expected_runs, (unsigned long long)predicted_runs_filled_,
                     (unsigned long long)predicted_fill_failures_,
                     (unsigned long long)prefetch_out_of_range_,
                     (unsigned long long)predicted_run_mismatches_,
                     (unsigned long long)predicted_shut_layers_,
                     (unsigned long long)prediction_ids_seen_,
                     (unsigned long long)prediction_overlap_,
                     (unsigned long long)prediction_layers_checked_,
                     prediction_ids_seen_ != 0
                         ? 100.0 * static_cast<double>(prediction_overlap_) /
                               static_cast<double>(prediction_ids_seen_)
                         : 0.0,
                     (unsigned long long)queued.queue.enqueued, (unsigned long long)queued.ran,
                     (unsigned long long)queued.expired, queued.queue.usefulness(),
                     queued.pending);
        std::fflush(stderr);
    }
}

// ---- P2.2: the prediction region's placement, decided on the Device -------------------------------
//
// The three calls below are one hand-off, split the same way the prediction ring is split: the launch
// happens where the guess is made (stage_predicted, at the end of the layer that produced it), the
// drain's copies are queued in front of the consumer layer's own route synchronise, and the adoption
// reads them after it. Nothing here adds a synchronise, and nothing here reads the ids on the host.
//
// Why the ring position has to live on the Device: it is the one value that decides WHERE a placement
// goes, and if the host supplied it the "which region slot" decision would be back on the host - the
// pair list would then be the host's own answer written down twice. `fill_[i].cursor` is advanced by
// the selector kernel (atomicAdd), so the host learns the positions only by reading the result.
cudaStream_t ExpertStream::upload_stream() {
    if (upload_stream_ == nullptr) {
        CUDA_CHECK(cudaStreamCreateWithFlags(&upload_stream_, cudaStreamNonBlocking));
    }
    return upload_stream_;
}

bool ExpertStream::ensure_fill(std::size_t index) {
    if (cache_ == nullptr || index >= fill_.size()) { return false; }
    const auto regions = cache_->prefetch_slots_per_bank();
    if (regions == 0) { return false; }
    auto& fill = fill_[index];
    if (fill.cursor == nullptr || fill.counts == nullptr) {
        try {
            fill.cursor = std::make_unique<DeviceBuffer>(sizeof(std::uint32_t));
            fill.counts = std::make_unique<DeviceBuffer>(6 * sizeof(std::uint32_t));
        } catch (const std::exception& error) {
            ++fill.failed;
            std::fprintf(stderr, "[pf-fill] run %zu Device buffers failed: %s\n", index, error.what());
            std::fflush(stderr);
            return false;
        }
        if (const auto status = cudaMemset(fill.cursor->p, 0, sizeof(std::uint32_t));
            status != cudaSuccess) {
            ++fill.failed;
            std::fprintf(stderr, "[pf-fill] cursor reset failed: %s\n", cudaGetErrorString(status));
            std::fflush(stderr);
            return false;
        }
    }
    if (fill.capacity < regions || fill.pairs == nullptr || fill.stage == nullptr) {
        fill.capacity = regions;
        try {
            fill.pairs = std::make_unique<DeviceBuffer>(2 * std::size_t{regions} * sizeof(std::uint32_t));
            fill.stage = std::make_unique<PinnedHostBuffer>(6 * sizeof(std::uint32_t) +
                                                           2 * std::size_t{regions} * sizeof(std::uint32_t));
        } catch (const std::exception& error) {
            ++fill.failed;
            fill.pairs.reset();
            fill.stage.reset();
            std::fprintf(stderr, "[pf-fill] run %zu pair buffers (%u slot(s)) failed: %s\n", index,
                         regions, error.what());
            std::fflush(stderr);
            return false;
        }
    }
    fill.regions = regions;
    return true;
}

void ExpertStream::stage_predicted_device(cudaStream_t stream) {
    if (cache_ == nullptr) { return; }
    const auto ids = predicted_device_ids();
    if (ids == nullptr || predicted_device_count() <= 0) { return; }
    // The fused form's ensure() has no unconditional synchronise to drain behind, so its fill would be
    // applied a layer late; the split form (the artifacts this port targets) has exactly one. Said
    // here rather than left to a hit count: a region that stages on one form and not the other is a
    // fact a reader of `[pf-region]` needs.
    if (!split_banks_) {
        static bool said = false;
        if (!said) {
            said = true;
            std::fprintf(stderr,
                         "[pf-fill] bank=%u: the Device fill is wired on the gate/up/down form only "
                         "(its ensure() has the route synchronise the drain rides); this fused stream "
                         "resolves and counts, and places nothing\n",
                         bank_);
            std::fflush(stderr);
        }
        return;
    }
    const auto count = static_cast<int>(predicted_device_count());
    for (std::size_t index = 0; index < split_.size(); ++index) {
        if (!ensure_fill(index)) { continue; }
        auto& fill = fill_[index];
        const auto bank = split_[index].bank;
        // A selection whose drain never happened is dropped here rather than applied now: the pairs
        // buffer is about to be overwritten, and a placement applied a layer late would be counted as
        // a hit for a layer that never predicted it.
        if (fill.pending) {
            ++fill.failed;
            fill.pending = false;
        }
        if (const auto cleared = cudaMemsetAsync(fill.counts->p, 0, 6 * sizeof(std::uint32_t), stream);
            cleared != cudaSuccess) {
            ++fill.failed;
            std::fprintf(stderr, "[pf-fill] bank=%u counts reset failed: %s\n", bank,
                         cudaGetErrorString(cleared));
            std::fflush(stderr);
            continue;
        }
        // The placement mirror is the same table the demand path resolves through: "does the pool
        // already hold this expert" is read where that answer lives, not reconstructed. A null
        // segment (no current image) degrades to "assume absent": the adoption below still refuses a
        // duplicate, so a degraded run places fewer, never wrong ones.
        std::uint32_t entries     = 0;
        const auto* placement     = slot_mirror_segment(bank, &entries, ops::RouteTableKind::Placement);
        ops::moe_prefetch_select(ids, count, placement, count_,
                                 static_cast<std::uint32_t*>(fill.cursor->p), fill.regions,
                                 static_cast<std::uint32_t*>(fill.pairs->p), fill.capacity,
                                 static_cast<std::uint32_t*>(fill.counts->p), stream);
        if (const auto status = cudaGetLastError(); status != cudaSuccess) {
            ++fill.failed;
            std::fprintf(stderr, "[pf-fill] bank=%u select launch (%d ids) failed: %s\n", bank, count,
                         cudaGetErrorString(status));
            std::fflush(stderr);
            continue;
        }
        fill.pending = true;
        ++fill.launched;
    }
}

void ExpertStream::prefetch_fill_begin_fetch(cudaStream_t stream) {
    if (cache_ == nullptr || !split_banks_) {
        for (auto& fill : fill_) { fill.pending = false; }
        return;
    }
    for (std::size_t index = 0; index < split_.size(); ++index) {
        auto& fill = fill_[index];
        if (!fill.pending || fill.stage == nullptr || fill.counts == nullptr) {
            fill.pending = false;
            continue;
        }
        const std::size_t counts_bytes = 6 * sizeof(std::uint32_t);
        const std::size_t pairs_bytes  = 2 * std::size_t{fill.capacity} * sizeof(std::uint32_t);
        auto* landing = static_cast<char*>(fill.stage->data());
        if (!core::try_copy_bytes(landing, fill.counts->p, counts_bytes,
                                  core::TransferDirection::DeviceToHost, stream) ||
            !core::try_copy_bytes(landing + counts_bytes, fill.pairs->p, pairs_bytes,
                                  core::TransferDirection::DeviceToHost, stream)) {
            ++fill.failed;
            fill.pending = false;
            std::fprintf(stderr, "[pf-fill] run %zu drain copy failed: %s\n", index,
                         cudaGetErrorString(cudaGetLastError()));
            std::fflush(stderr);
        }
    }
}

void ExpertStream::prefetch_fill_apply() {
    if (cache_ == nullptr || !split_banks_) { return; }
    for (std::size_t index = 0; index < split_.size(); ++index) {
        auto& fill = fill_[index];
        if (!fill.pending || fill.stage == nullptr) { continue; }
        fill.pending = false;
        const auto* counts = static_cast<const std::uint32_t*>(fill.stage->data());
        const auto placed  = std::min<std::uint32_t>(counts[0], fill.capacity);
        fill.requested += placed;
        fill.skipped += counts[1];
        fill.overflow += counts[2];
        fill.out_of_range += counts[4];
        fill.duplicates += counts[5];
        if (placed == 0) { continue; }
        const auto* words = reinterpret_cast<const std::uint32_t*>(
            static_cast<const char*>(fill.stage->data()) + 6 * sizeof(std::uint32_t));
        fill_pairs_.resize(placed);
        for (std::uint32_t i = 0; i < placed; ++i) {
            fill_pairs_[i] = PrefetchPlacement{words[2 * i], words[2 * i + 1]};
        }
        // The pairs are in the region's space; the pool converts them (and refuses anything that is
        // not one of its own region slots). The keys come back because the bytes are not in the pool
        // yet - the copy is the layer's own upload turn.
        fill_applied_.clear();
        const auto adopted = cache_->adopt_prefetch_placements(
            split_[index].bank, std::span<const PrefetchPlacement>(fill_pairs_), fill_applied_);
        fill.applied += adopted;
        for (const auto& key : fill_applied_) { fill_upload_keys_.push_back(key); }
    }
}


// port (sm_89): P1 - the prediction hand-off as a ring the Device writes and the host drains.
//
// What this is for. The prediction is made by a kernel at the end of layer L-1 and consumed by the
// host at layer L. S3's hand-off is one Device buffer, which answers "the last ids the producer
// wrote" - enough for one reader that always wants the latest, and blind to the two things a pipeline
// needs: whether the entry the host read is the one produced for the layer it is placing, and whether
// it missed one. The ring answers both with one monotonic counter (moe_pred_ring_write, ops level) and
// three consequences for the host:
//
//   * the drain issues its copies in `begin_fetch`, in front of the layer's own existing
//     cudaStreamSynchronize (ensure_split, the route read-back). Nothing here waits: the copies ride
//     the same stream, ordered behind the producer's kernel and in front of nothing but the call the
//     layer already makes. That is the constructive half of "no new per-layer synchronise" - the layer
//     had a synchronise before this change and has exactly one after it;
//   * `complete` reads the pinned bytes and says what it got: entries drained, ids drained, entries it
//     never saw (a producer that outran the consumer), entries whose slot was overwritten, entries
//     addressed to another layer, and a guess wider than an entry. Every one of those is a refusal to
//     place, counted where it is detected;
//   * nothing is written down: the id capacity is the guess's own length (a layer's top_k times the
//     tokens it ran), the depth is what the in-flight bound allows (see ensure_pred_ring).
//
// Explicit switch only. The shipped path (no NINFER_PREFETCH*/SLOT_LOOKUP) never allocates here, so
// the gate's numbers cannot move because of this file.
namespace {
bool pred_ring_switched() {
    const char* v = std::getenv("NINFER_PRED_RING");
    if (v != nullptr && *v != '\0') { return std::strtol(v, nullptr, 10) != 0; }
    return ninfer::prediction_pred_ring_auto();
}
// The prediction region's FORM. One variable used to answer two different questions - which stripe a
// demand fill lands in (fill / warm) and whether the region stages at all (vram) - and "unset" meant
// "fill" to the fill path and "no staging" here. That is how `NINFER_PREFETCH_SLOTS=16` carved 16
// slot(s)/bank, staged nothing, and printed `[pf-region] hits=0 calls=640 (0.0%)`: a reading that
// blames the caller for a missing form.
//
// The merge: the region's EXISTENCE is the decision (the controller's slots, or the experiment
// override that sets them), the mode only selects the form, and the form defaults to vram because it
// is the only one the region stages in. An explicit fill/warm says the DEMAND path wants that stripe
// and leaves the region alone - which stage_predicted() now states on its own line instead of
// skipping under a counter that reads as zero.
const char* prefetch_form_name(PrefetchForm form) {
    switch (form) {
        case PrefetchForm::Vram: return "vram";
        case PrefetchForm::Warm: return "warm";
        case PrefetchForm::Fill: return "fill";
    }
    return "fill";
}

// The raw spelling, for the diagnostic: which value is actually in the environment is the half of the
// answer a reader cannot infer from a resolved form.
const char* prefetch_region_mode_text() {
    const char* v = std::getenv("NINFER_PREFETCH_MODE");
    return v == nullptr || *v == '\0' ? "unset" : v;
}

bool prefetch_region_form_defaulted() {
    const char* v = std::getenv("NINFER_PREFETCH_MODE");
    return v == nullptr || *v == '\0';
}

PrefetchForm prefetch_region_form() {
    static const PrefetchForm value = [] {
        const char* v = std::getenv("NINFER_PREFETCH_MODE");
        if (v == nullptr || *v == '\0') { return PrefetchForm::Vram; } // default: the region's only form
        if (std::strcmp(v, "vram") == 0) { return PrefetchForm::Vram; }
        if (std::strcmp(v, "warm") == 0) { return PrefetchForm::Warm; }
        if (std::strcmp(v, "fill") == 0) { return PrefetchForm::Fill; }
        // The numeric spellings param_bus documents (0=fill 1=warm 2=vram), so the two readers of the
        // same variable cannot disagree about what "2" means.
        const double numeric = std::strtod(v, nullptr);
        if (numeric == 2.0) { return PrefetchForm::Vram; }
        if (numeric == 1.0) { return PrefetchForm::Warm; }
        return PrefetchForm::Fill;
    }();
    return value;
}

bool prefetch_vram_mode() { return prefetch_region_form() == PrefetchForm::Vram; }
// P2: the signal source. `residual` is the default and the only one that needs a kernel; `prev` is
// this layer's own routes from the previous step, which the host already holds. `mtp` has no source on
// this artifact (see predict_next_layer in ffn.cpp) and parses here only so the two sites agree on the
// spelling instead of one silently treating it as the default.
bool history_signal_switched() {
    const char* v = std::getenv("NINFER_PREFETCH_SIGNAL");
    if (v != nullptr && *v != '\0') { return std::strcmp(v, "prev") == 0; }
    return ninfer::prediction_history_auto();
}
} // namespace

bool ExpertStream::pred_ring_armed() const noexcept { return pred_ring_switched(); }

std::uint64_t ExpertStream::host_fill_ahead_outstanding() const noexcept {
    return host_ != nullptr ? host_->fill_ahead_outstanding() : 0;
}

void ExpertStream::release_pred_ring() noexcept {
    const auto drop = [](auto*& pointer, const char* what) {
        if (pointer == nullptr) { return; }
        const auto status = cudaFree(pointer);
        if (status != cudaSuccess) {
            std::fprintf(stderr, "[pf-pred] cudaFree(%s) failed: %s\n", what,
                         cudaGetErrorString(status));
            std::fflush(stderr);
        }
        pointer = nullptr;
    };
    drop(ring_headers_dev_, "ring headers");
    drop(ring_ids_dev_, "ring ids");
    drop(ring_head_dev_, "ring head");
    ring_depth_       = 0;
    ring_id_capacity_ = 0;
    ring_tail_        = 0;
}

// The ring's two dimensions, both derived rather than chosen:
//
//   * id capacity = the guess's own length. The producer knows it (top_k times the tokens the layer
//     ran), and it is the only number that changes with the model - a top_k of 10 and an eight-token
//     verify rectangle need 80 ids, a single decode token needs 10, and neither is a constant here;
//   * depth = one entry in flight plus the one being drained. The in-flight bound is structural, not
//     a policy: the consumer drains at its own ensure(), and that call synchronises for the route
//     read-back (ensure_split), so at most one produced entry can be waiting to be drained. Two is
//     therefore the smallest depth at which head and tail never alias, and a "full" ring is
//     detectable instead of being read as an empty one. NINFER_PRED_RING_DEPTH widens it for an
//     experiment; it is clamped to the pool's own layer count, because a ring deeper than the pool
//     has banks cannot be filled by a walk over them.
bool ExpertStream::ensure_pred_ring(std::int32_t ids) noexcept {
    if (ids <= 0) { return false; }
    const auto capacity = static_cast<std::uint32_t>(ids);
    if (ring_headers_dev_ != nullptr && ring_id_capacity_ >= capacity) { return true; }
    // A wider guess rebuilds the ring: the entry stride changes, so the old image cannot be reused
    // with a new `id_capacity` (that is exactly the mixture the sequence check exists to catch).
    release_pred_ring();
    std::uint32_t depth = 2;
    if (const char* value = std::getenv("NINFER_PRED_RING_DEPTH");
        value != nullptr && *value != '\0') {
        const auto asked = std::strtoul(value, nullptr, 10);
        if (asked != 0) { depth = static_cast<std::uint32_t>(asked); }
    }
    if (cache_ != nullptr) {
        const auto layers = cache_->bank_count();
        if (layers != 0 && depth > layers) { depth = layers; }
    }
    if (depth < 2) { depth = 2; }
    void* headers = nullptr;
    void* entry   = nullptr;
    void* head    = nullptr;
    auto status   = cudaMalloc(&headers, static_cast<std::size_t>(depth) *
                                             sizeof(ops::PredRingHeader));
    if (status == cudaSuccess) {
        status = cudaMalloc(&entry, static_cast<std::size_t>(depth) * capacity * sizeof(std::int32_t));
    }
    if (status == cudaSuccess) { status = cudaMalloc(&head, sizeof(unsigned long long)); }
    if (status != cudaSuccess) {
        ++ring_stats_.copy_failures;
        std::fprintf(stderr,
                     "[pf-pred] ring cudaMalloc(depth=%u ids=%u, %zu bytes) failed: %s\n", depth,
                     capacity,
                     static_cast<std::size_t>(depth) * capacity * sizeof(std::int32_t),
                     cudaGetErrorString(status));
        std::fflush(stderr);
        if (headers != nullptr) { (void)cudaFree(headers); }
        if (entry != nullptr) { (void)cudaFree(entry); }
        return false;
    }
    // The head starts at zero, and that is the only host write into the ring's Device memory - it
    // happens once, at construction, never on a layer.
    if (const auto zeroed = cudaMemset(head, 0, sizeof(unsigned long long)); zeroed != cudaSuccess) {
        ++ring_stats_.copy_failures;
        std::fprintf(stderr, "[pf-pred] ring cudaMemset(head) failed: %s\n",
                     cudaGetErrorString(zeroed));
        std::fflush(stderr);
        (void)cudaFree(headers);
        (void)cudaFree(entry);
        (void)cudaFree(head);
        return false;
    }
    ring_headers_dev_  = static_cast<ops::PredRingHeader*>(headers);
    ring_ids_dev_      = static_cast<std::int32_t*>(entry);
    ring_head_dev_     = static_cast<unsigned long long*>(head);
    ring_depth_        = depth;
    ring_id_capacity_  = capacity;
    ring_tail_         = 0;
    ring_fetch_armed_  = false;
    return true;
}

bool ExpertStream::pred_ring_write(const std::int32_t* ids, std::int32_t count,
                                   std::uint32_t source_bank, std::uint32_t layer,
                                   cudaStream_t stream) {
    if (!pred_ring_switched()) { return false; }
    if (!ensure_pred_ring(count)) { return false; }
    if (static_cast<std::uint32_t>(count) > ring_id_capacity_) {
        ++ring_stats_.truncated;
        std::fprintf(stderr,
                     "[pf-pred] ring refuses %d id(s): the entry holds %u (bank=%u layer=%u)\n",
                     count, ring_id_capacity_, bank_, layer);
        std::fflush(stderr);
        return false;
    }
    ops::moe_pred_ring_write(ids, count, source_bank, bank_, layer, ring_headers_dev_,
                             ring_ids_dev_, ring_id_capacity_, ring_depth_, ring_head_dev_, stream);
    if (const auto status = cudaGetLastError(); status != cudaSuccess) {
        ++ring_stats_.copy_failures;
        std::fprintf(stderr, "[pf-pred] ring write launch (bank=%u, %d ids) failed: %s\n", bank_,
                     count, cudaGetErrorString(status));
        std::fflush(stderr);
        return false;
    }
    ++ring_stats_.entries_written;
    ring_stats_.ids_written += static_cast<std::uint64_t>(count);
    if (ring_stats_.entries_written == 1) {
        // Once per stream: which bank owns the ring, how deep it is and what one entry holds. The
        // whole hand-off is invisible otherwise - a consumer that never sees a write and a producer
        // that wrote into nothing look the same in the drain counts.
        std::fprintf(stderr, "[pf-pred] ring armed bank=%u depth=%u capacity=%u ids=%d from bank=%u\n",
                     bank_, ring_depth_, ring_id_capacity_, count, source_bank);
        std::fflush(stderr);
    }
    static std::uint64_t reports = 0;
    if ((++reports % 64) == 0) {
        std::fprintf(stderr,
                     "[pf-pred] written=%llu ids=%llu (bank=%u) | drained=%llu ids=%llu empty=%llu "
                     "dropped=%llu\n",
                     static_cast<unsigned long long>(ring_stats_.entries_written),
                     static_cast<unsigned long long>(ring_stats_.ids_written), bank_,
                     static_cast<unsigned long long>(ring_stats_.entries_drained),
                     static_cast<unsigned long long>(ring_stats_.ids_drained),
                     static_cast<unsigned long long>(ring_stats_.empty_fetches),
                     static_cast<unsigned long long>(ring_stats_.dropped));
        std::fflush(stderr);
    }
    return true;
}

void ExpertStream::pred_ring_begin_fetch(cudaStream_t stream) {
    ring_fetch_armed_ = false;
    if (!pred_ring_switched() || ring_head_dev_ == nullptr || ring_headers_dev_ == nullptr) {
        if (pred_ring_switched() && ring_head_dev_ == nullptr) {
            // A consumer with no ring has nothing to drain: either no layer has predicted into this
            // one yet (the first layer), or the producer wrote elsewhere. Printed once so the two are
            // distinguishable from a drain that found an empty ring.
            static bool said = false;
            if (!said) {
                said = true;
                std::fprintf(stderr,
                             "[pf-pred] drain armed with no ring on bank=%u (no entry has been "
                             "written for this stream yet)\n",
                             bank_);
                std::fflush(stderr);
            }
        }
        return;
    }
    const std::size_t header_bytes =
        static_cast<std::size_t>(ring_depth_) * sizeof(ops::PredRingHeader);
    const std::size_t id_bytes = static_cast<std::size_t>(ring_depth_) * ring_id_capacity_ *
                                 sizeof(std::int32_t);
    const std::size_t total = sizeof(unsigned long long) + header_bytes + id_bytes;
    if (!ring_stage_ || ring_stage_->size() < total) {
        try {
            ring_stage_ = std::make_unique<PinnedHostBuffer>(total);
        } catch (const std::exception& error) {
            ++ring_stats_.copy_failures;
            std::fprintf(stderr, "[pf-pred] ring pinned staging (%zu bytes) failed: %s\n", total,
                         error.what());
            std::fflush(stderr);
            return;
        }
    }
    auto* base = static_cast<std::byte*>(ring_stage_->data());
    const auto copy = [&](void* destination, const void* source, std::size_t bytes) {
        const auto status = core::copy_bytes_status(destination, source, bytes,
                                                    core::TransferDirection::DeviceToHost, stream);
        if (status != cudaSuccess) {
            ++ring_stats_.copy_failures;
            std::fprintf(stderr, "[pf-pred] ring drain copy (%zu bytes) failed: %s\n", bytes,
                         cudaGetErrorString(status));
            std::fflush(stderr);
            return false;
        }
        return true;
    };
    if (!copy(base, ring_head_dev_, sizeof(unsigned long long))) { return; }
    if (!copy(base + sizeof(unsigned long long), ring_headers_dev_, header_bytes)) { return; }
    if (!copy(base + sizeof(unsigned long long) + header_bytes, ring_ids_dev_, id_bytes)) { return; }
    ring_fetch_armed_ = true;
}

std::int32_t ExpertStream::pred_ring_complete(std::vector<std::int32_t>& ids,
                                              std::int32_t expected) {
    ids.clear();
    if (!ring_fetch_armed_) { return 0; }
    ring_fetch_armed_ = false;
    const auto* base = static_cast<const std::byte*>(ring_stage_->data());
    unsigned long long head = 0;
    std::memcpy(&head, base, sizeof(head));
    const auto* headers =
        reinterpret_cast<const ops::PredRingHeader*>(base + sizeof(unsigned long long));
    const auto* entry_ids = reinterpret_cast<const std::int32_t*>(
        base + sizeof(unsigned long long) + static_cast<std::size_t>(ring_depth_) *
                                                sizeof(ops::PredRingHeader));
    ring_stats_.head = static_cast<std::uint64_t>(head);
    if (head == ring_tail_) {
        ++ring_stats_.empty_fetches;
        return 0;
    }
    // A producer that outran this consumer left entries in slots that have since been reused. Those
    // entries are gone, not stale-but-readable, so they are counted and skipped rather than placed.
    if (head - ring_tail_ > ring_depth_) {
        // The entries between `tail_` and `head - depth` left no slot behind: their count is what the
        // pipeline lost, so it is added as a count, not as "this drain found one problem".
        ring_stats_.dropped += head - ring_tail_ - ring_depth_;
        ring_tail_ = head - ring_depth_;
    }
    std::int32_t delivered = 0;
    for (auto sequence = ring_tail_; sequence < head; ++sequence) {
        const auto slot = static_cast<std::uint32_t>(sequence % ring_depth_);
        const auto& header = headers[slot];
        if (header.sequence != sequence) {
            // The slot was overwritten between the producer's write and this drain: the entry the
            // ticket named is not there any more.
            ++ring_stats_.stale;
            continue;
        }
        if (header.target_bank != bank_) {
            ++ring_stats_.wrong_target;
            std::fprintf(stderr,
                         "[pf-pred] ring entry seq=%llu was addressed to bank %u, drained by bank "
                         "%u\n",
                         static_cast<unsigned long long>(sequence), header.target_bank, bank_);
            std::fflush(stderr);
            continue;
        }
        if (header.truncated != 0) {
            ++ring_stats_.truncated;
            std::fprintf(stderr,
                         "[pf-pred] ring entry seq=%llu dropped: %u id(s) did not fit %u\n",
                         static_cast<unsigned long long>(sequence), header.count, header.capacity);
            std::fflush(stderr);
            continue;
        }
        if (header.count > ring_id_capacity_) {
            ++ring_stats_.count_mismatch;
            std::fprintf(stderr,
                         "[pf-pred] ring entry seq=%llu claims %u id(s), the entry holds %u\n",
                         static_cast<unsigned long long>(sequence), header.count,
                         ring_id_capacity_);
            std::fflush(stderr);
            continue;
        }
        const auto* source = entry_ids + static_cast<std::size_t>(slot) * ring_id_capacity_;
        for (std::uint32_t i = 0; i < header.count; ++i) {
            const auto expert = source[i];
            if (expert < 0 || static_cast<std::uint32_t>(expert) >= count_) {
                // The producer and this bank disagree about the bank's width: counted, not used.
                ++ring_stats_.out_of_range;
                continue;
            }
            ids.push_back(expert);
        }
        ++ring_stats_.entries_drained;
        ring_stats_.ids_drained += header.count;
        delivered += static_cast<std::int32_t>(header.count);
    }
    ring_tail_ = static_cast<std::uint64_t>(head);
    // The acceptance question for the hand-off, asked where the answer is: did every id the producer
    // wrote arrive? A short delivery is a lost prediction, not a wrong one, so it is counted apart
    // from the guess's own precision.
    if (expected > 0 && delivered != expected) {
        ++ring_stats_.count_mismatch;
        std::fprintf(stderr,
                     "[pf-pred] drain count mismatch bank=%u: %d id(s) arrived, this layer's route "
                     "grid is %d (depth=%u capacity=%u)\n",
                     bank_, delivered, expected, ring_depth_, ring_id_capacity_);
        std::fflush(stderr);
    }
    // One line per 8 drains: entries in and out, ids in and out, and the two failure kinds that mean
    // the pipeline lost a prediction rather than that the guess was wrong.
    static std::uint64_t reports = 0;
    if ((++reports % 8) == 0) {
        std::fprintf(stderr,
                     "[pf-pred] drained=%llu ids=%llu dropped=%llu gen=%llu | written=%llu "
                     "ids=%llu empty=%llu stale=%llu truncated=%llu target=%llu range=%llu "
                     "depth=%u capacity=%u\n",
                     static_cast<unsigned long long>(ring_stats_.entries_drained),
                     static_cast<unsigned long long>(ring_stats_.ids_drained),
                     static_cast<unsigned long long>(ring_stats_.dropped),
                     static_cast<unsigned long long>(ring_stats_.head),
                     static_cast<unsigned long long>(ring_stats_.entries_written),
                     static_cast<unsigned long long>(ring_stats_.ids_written),
                     static_cast<unsigned long long>(ring_stats_.empty_fetches),
                     static_cast<unsigned long long>(ring_stats_.stale),
                     static_cast<unsigned long long>(ring_stats_.truncated),
                     static_cast<unsigned long long>(ring_stats_.wrong_target),
                     static_cast<unsigned long long>(ring_stats_.out_of_range), ring_depth_,
                     ring_id_capacity_);
        std::fflush(stderr);
    }
    return delivered;
}

// P2: `prev` - the signal that can actually be prefetched. A layer's routes on the previous step are
// on the host before the current layer runs, so the fill can be queued while the PREVIOUS layer's
// kernels execute (text.cpp, before ffn()). That is the one placement order the pool rewards: the
// bytes are already in the slot by the time the route asks for it. The residual signal cannot be
// staged that way by construction - it is produced at the end of the layer it predicts for, and the
// host cannot read it before that layer's own synchronise without adding one.
void ExpertStream::note_routes(std::span<const std::int32_t> ids) {
    if (!history_signal_switched()) { return; }
    history_.assign(ids.begin(), ids.end());
    std::sort(history_.begin(), history_.end());
    history_.erase(std::unique(history_.begin(), history_.end()), history_.end());
    ++history_notes_;
    history_ids_ += history_.size();
}

// V13 P3m: queue this stream's own layer's bytes one layer early.
//
// Called from the layer that precedes this one, with that layer's prediction of OUR routes: the next
// layer's router scored against the residual the previous layer just produced, which is exactly the
// input our router will see, so the set is the same one ensure() will derive - not a guess.
//
// `prepare` is idempotent (a key the pool already holds, or already has queued, costs a dedup), so
// the demand call in ensure() stays correct and simply finds the read and the transfer already on
// their way. The savings are the interval between the two layers - the next layer's attention and
// router - which is the only host work that can hide a 254 MB tier read.
void ExpertStream::plan_next_layer(std::span<const std::int32_t> ids, std::uint32_t tokens) {
    if (cache_ == nullptr || split_.empty() || ids.empty() || tokens == 0) { return; }
    // V13 P3q: the plan is an ADDRESS or it is nothing. `prepare()`/`prefetch()` both drop every key
    // that has no pool slot (`slot_of[bank][expert] == kAbsentSlot`), so a plan built at the
    // predecessor's tail queues no copy at all until this layer's own install seats the set - which is
    // why P3m/P3p measured neutral and why the pump arm (P3n) had to address through the entry table
    // it was about to have rewritten. So install the set HERE, in the order ensure_split() will ask for
    // it (router order first, hot-score fill after), and let the copies follow the slots the install
    // just froze: the slot a planned key gets is the slot the layer's own set_resident keeps, because
    // that call never moves an expert that stays in the wanted set.
    //
    // This is safe against the layer still in flight: the prediction path synchronised the execution
    // stream to read the ids back, so nothing this layer launched can still be reading these slots.
    // A planned key that the layer's install ends up evicting loses its ready bit and its demand read
    // falls back to the host tier - slower, never stale. A slot handed to another expert at the
    // install is re-uploaded by the demand front, and that copy is queued after the plan's on the same
    // upload stream, so the last bytes to land are always the right ones.
    static const bool seat_plan = []() {
        const char* value = std::getenv("NINFER_PLAN_SEAT");
        return value == nullptr || value[0] != '0';
    }();
    if (seat_plan) {
        std::array<std::vector<std::uint32_t>, 3> routes;
        std::array<std::vector<std::uint8_t>, 3> chosen;
        std::array<std::uint32_t, 3> banks{};
        for (std::size_t index = 0; index < split_.size(); ++index) {
            chosen[index].assign(count_, 0);
            routes[index].reserve(ids.size() / 8U + 16U);
            banks[index] = split_[index].bank;
        }
        for (const auto id : ids) {
            if (id < 0) { continue; }
            const auto expert = static_cast<std::uint32_t>(id);
            if (expert >= count_) { continue; }
            for (std::size_t index = 0; index < split_.size(); ++index) {
                if (chosen[index][expert] != 0) { continue; }
                // Marked before the filter, exactly as ensure_split() marks it: the CPU-only expert
                // is not part of the set, and a later repeat must not add it back.
                chosen[index][expert] = 1;
                if (!split_cpu_only_[index].empty() && split_cpu_only_[index][expert] != 0) { continue; }
                routes[index].push_back(expert);
            }
        }
        std::vector<ExpertCacheKey> keys;
        keys.reserve(ids.size() / 8U * split_.size());
        std::array<std::size_t, 3> seated{};
        cache_->begin_step(std::span<const std::uint32_t>(banks.data(), split_.size()));
        for (std::size_t index = 0; index < split_.size(); ++index) {
            if (routes[index].empty()) { continue; }
            // P4.9 fix: a 4K prefill chunk routes 170-330 experts per layer while a run's seat count
            // can be smaller (measured: routes 274/326/978 keys against cap 225 on the canonical
            // static partition). Seating more than capacity made the plan evict and re-seat inside
            // its own install, and the layer's demand ensure then re-read the churned experts -
            // +7 ms/layer of pure churn. The plan seats exactly the prefix the demand install keeps
            // (routes first, hot-score fill after), and the demand call supplies the rest.
            const std::size_t seat_limit = cache_->resident_capacity(banks[index]);
            if (routes[index].size() > seat_limit) {
                routes[index].resize(std::min(routes[index].size(), seat_limit));
            }
            // P3q: grow this bank's window to its whole static run BEFORE freezing addresses. The
            // layer's own install asks place_window() for its demand, and a growth that cannot extend
            // in place relocates the window - evict_window() frees every seat of the bank, so every
            // address the plan froze moves and every byte it moved has to move again. With the window
            // already at the static share, the install (want <= capacity) returns early and the frozen
            // addresses survive; the cost is that a window can no longer borrow beyond its own run.
            (void)cache_->preset_window(banks[index], cache_->resident_capacity(banks[index]));
            (void)cache_->set_resident_experts(banks[index], routes[index],
                                               static_cast<std::uint32_t>(routes[index].size()));
            for (const auto expert : routes[index]) {
                keys.push_back(ExpertCacheKey{banks[index], expert});
            }
            seated[index] = routes[index].size();
        }
        plan_layer_ = split_.front().bank / 3U;
        plan_keys_ = keys.size();
        ++plan_calls_;
        // V13 P3q probe: remember the addresses the seat actually handed out.
        plan_frozen_keys_.clear();
        plan_frozen_slots_.clear();
        for (const auto& key : keys) {
            const auto slot = cache_->expert_slot(key.bank, key.expert);
            if (!slot.has_value()) { continue; }
            plan_frozen_keys_.push_back(key);
            plan_frozen_slots_.push_back(*slot);
        }
        static const bool plan_upload = []() {
            const char* value = std::getenv("NINFER_PLAN_UPLOAD");
            return value == nullptr || value[0] != '0';
        }();
        if (plan_upload && !keys.empty()) { cache_->prefetch(keys, upload_stream()); }
        if (std::getenv("NINFER_PLAN_DEBUG") != nullptr) {
            std::fprintf(stderr,
                         "[plan] layer=%u keys=%zu seated %zu/%zu/%zu routes %zu/%zu/%zu ids=%zu "
                         "tokens=%u seat=%u/%u cap=%u/%u\n",
                         plan_layer_, keys.size(), seated[0], seated[1], seated[2], routes[0].size(),
                         routes[1].size(), routes[2].size(), ids.size(), tokens,
                         cache_->seat_count(banks[0]), cache_->seat_count(banks[1]),
                         cache_->resident_capacity(banks[0]), cache_->resident_capacity(banks[1]));
            if (plan_layer_ < 2) {
                std::fprintf(stderr, "[plan] layer=%u ids[0..15]=", plan_layer_);
                for (std::size_t i = 0; i < ids.size() && i < 16; ++i) {
                    std::fprintf(stderr, "%d ", ids[i]);
                }
                std::fprintf(stderr, "\n");
            }
            std::fflush(stderr);
        }
        return;
    }
    // The plan pays a byte for every key it queues, and the prediction is a union over all tokens:
    // the distinct set of a 4050-token layer runs to ~320 experts per bank against ~136 that the
    // real router picks. Queueing the whole union costs 2.4x the bytes it saves, which is exactly
    // why the first cut measured neutral (4.7 s/865 vs 4.6-4.8 baseline). So keep only the experts
    // with the most `top_k` votes - the votes are a confidence - and drop those already resident.
    const auto cap_env    = std::getenv("NINFER_PLAN_MAX_KEYS");
    const auto max_keys   = cap_env != nullptr ? static_cast<std::size_t>(std::atoi(cap_env))
                                               : std::size_t{450};
    const auto min_count  = std::size_t{3};
    std::unordered_map<std::uint64_t, std::uint32_t> votes;
    votes.reserve(ids.size() * split_.size() / 16);
    for (std::size_t index = 0; index < split_.size(); ++index) {
        const auto& run = split_[index];
        for (const auto id : ids) {
            if (id < 0) { continue; }
            const auto expert = static_cast<std::uint32_t>(id);
            if (expert >= count_) { continue; }
            // The CPU-only filter is the one ensure() applies: an expert the host tier serves must
            // not be uploaded, or the plan pays link time for bytes the Device never reads.
            if (!split_cpu_only_[index].empty() && split_cpu_only_[index][expert] != 0) { continue; }
            votes[(static_cast<std::uint64_t>(run.bank) << 32U) | expert] += 1;
        }
    }
    if (votes.empty()) { return; }
    struct Candidate {
        std::uint32_t bank   = 0;
        std::uint32_t expert = 0;
        std::uint32_t votes  = 0;
    };
    std::vector<Candidate> candidates;
    candidates.reserve(votes.size());
    std::size_t skipped = 0;
    for (const auto& entry : votes) {
        if (entry.second < min_count) { ++skipped; continue; }
        Candidate candidate;
        candidate.bank   = static_cast<std::uint32_t>(entry.first >> 32U);
        candidate.expert = static_cast<std::uint32_t>(entry.first & 0xffffffffU);
        candidate.votes  = entry.second;
        // Already in the pool: the layer will not pay for it again, so there is nothing to prefetch.
        if (cache_->offset(ExpertCacheKey{candidate.bank, candidate.expert}).has_value()) {
            ++skipped;
            continue;
        }
        candidates.push_back(candidate);
    }
    if (candidates.empty()) { return; }
    const auto more_votes = [](const Candidate& a, const Candidate& b) {
        if (a.votes != b.votes) { return a.votes > b.votes; }
        if (a.bank != b.bank) { return a.bank > b.bank; }
        return a.expert > b.expert;
    };
    std::sort(candidates.begin(), candidates.end(), more_votes);
    if (candidates.size() > max_keys) { candidates.resize(max_keys); }
    std::vector<ExpertCacheKey> keys;
    keys.reserve(candidates.size());
    for (const auto& candidate : candidates) {
        keys.push_back(ExpertCacheKey{candidate.bank, candidate.expert});
    }
    const auto less = [](const ExpertCacheKey& a, const ExpertCacheKey& b) {
        return a.bank != b.bank ? a.bank < b.bank : a.expert < b.expert;
    };
    std::sort(keys.begin(), keys.end(), less);
    plan_layer_ = split_.front().bank / 3U;
    plan_keys_  = keys.size();
    ++plan_calls_;
    cache_->prefetch(keys, upload_stream());
    // Ledger 129: the plan's keys are known a layer early, so the next layer's window is placed here,
    // before anything is pumped. `set_resident` then finds `place_window` a no-op and the slots the
    // pumped turns name are the slots that layer reads - which is what the 2.8 s measurement below
    // was missing. `NINFER_PLAN_PRESET=0` restores the plain (neutral) planner for an A/B.
    static const bool preset = std::getenv("NINFER_PLAN_PRESET") == nullptr ||
                               std::atoi(std::getenv("NINFER_PLAN_PRESET")) != 0;
    if (preset) {
        std::uint32_t counts[3] = {0, 0, 0};
        for (const auto& key : keys) {
            const std::uint32_t slot_bank = key.bank % 3u;
            if (slot_bank < 3u) { ++counts[slot_bank]; }
        }
        for (std::uint32_t b = 0; b < 3u; ++b) {
            if (counts[b] != 0) { (void)cache_->preset_window(b, counts[b]); }
        }
    }
    if (std::getenv("NINFER_PLAN_PUMP") != nullptr) {
        cache_->pump_uploads(upload_stream());
    }
    if (std::getenv("NINFER_PLAN_DEBUG") != nullptr) {
        std::fprintf(stderr, "[plan] layer=%u keys=%zu (votes=%zu capped>=%zu skipped=%zu) ids=%zu\n",
                     plan_layer_, keys.size(), candidates.size(), max_keys, skipped, ids.size());
        std::fflush(stderr);
    }
}

void ExpertStream::stage_history(cudaStream_t stream) {

    if (!history_signal_switched() || history_.empty()) { return; }
    predicted_               = history_;
    predicted_device_active_ = false;
    predicted_device_count_  = 0;
    // C5: the READ, and only the read, is offered here - this hook runs BEFORE the layer's routed
    // GEMM (text.cpp's first call), which is the one interval where a cold read can hide. The
    // placement and the Device copy stay at the post-GEMM stage_predicted() call, because the copy
    // must be ordered before the layer that reads it while the read must not be in front of anything.
    //
    // The old shape did the whole fill here, and that is the serialisation the worker exists to remove:
    // set_prefetch_experts() + prepare() + progress() read the artifact on the calling thread in the
    // same breath, so the copy's source could never be a read-ahead that had not happened yet
    // (measured: `ran` climbed while `useful` stayed 0.00).
    if (host_ != nullptr && cache_ != nullptr && cache_->prefetch_slots_per_bank() != 0 &&
        prefetch_vram_mode()) {
        const auto plan = prefetch_plan();
        if (plan.armed) {
            std::vector<std::uint32_t> absent;
            absent.reserve(predicted_.size());
            for (const auto expert : predicted_) {
                if (expert < 0 || static_cast<std::uint32_t>(expert) >= count_) { continue; }
                const auto id = static_cast<std::uint32_t>(expert);
                if (cache_->expert_slot(bank_, id)) { continue; }
                // NOT filtered by "the tier already holds it": a re-offer of an expert the arena
                // already holds costs no read (fill_locked's hit path) and is the same evidence -
                // those bytes were fetched ahead and are being used. Filtering here made the offer
                // disappear exactly when the read-ahead was working, which left `queued=0` and
                // `useful` undefined (a ratio with a zero denominator).
                absent.push_back(id);
            }
            if (!absent.empty()) {
                const auto tick = prefetch_layer_tick().fetch_add(1) + 1;
                const auto window = prefetch_window();
                if (window != 0 && (tick % window) == 0) {
                    ExpertPrefetchQueue::instance().advance(tick);
                }
                prefetch_queued_ += queue_prefetch_fill(std::span<const std::uint32_t>(absent),
                                                        bank_, tick, window);
            }
        }
    }
}

std::uint32_t ExpertStream::publish_static_table() {
    ring_snapshot_host_.assign(count_, ops::kRingAdmitAbsent);
    host_->snapshot_slots(bank_, ring_snapshot_host_);
    std::uint32_t present = 0;
    for (const auto slot : ring_snapshot_host_) {
        if (slot != HostExpertResidency::kAbsentSlot) { ++present; }
    }
    const std::size_t bytes = static_cast<std::size_t>(count_) * sizeof(std::uint32_t);
    if (!ring_candidates_device_ || ring_candidates_device_->bytes < bytes) {
        ring_candidates_device_ = std::make_unique<DeviceBuffer>(bytes);
    }
    ring_candidates_device_->copy_from_host(ring_snapshot_host_.data(), bytes);
    ++static_table_refreshes_;
    static_candidates_ready_ = true;
    static_candidates_count_ = present;
    static_table_generation_ = host_->bank_slot_generation(bank_);
    if (bank_ == 0 && std::getenv("NINFER_RING_PROBE") != nullptr) {
        std::fprintf(stderr, "[warm-static] table copy #%llu present=%u\n",
                     static_cast<unsigned long long>(static_table_refreshes_), present);
        std::fflush(stderr);
    }
    return present;
}

std::uint32_t ExpertStream::static_quota() const {
    if (host_ == nullptr) { return 0; }
    const auto room = host_->routed_slots_per_bank() > 1
                          ? host_->routed_slots_per_bank() - 1
                          : 0;
    if (const char* value = std::getenv("NINFER_WARM_STATIC_SLOTS");
        value != nullptr && *value != '\0') {
        const auto requested = static_cast<std::uint32_t>(std::strtoul(value, nullptr, 10));
        const auto clamped    = std::min({requested, room, count_});
        if (clamped != requested) {
            static bool warned = false;
            if (!warned) {
                warned = true;
                std::fprintf(stderr,
                             "[freeze] bank=%u: NINFER_WARM_STATIC_SLOTS=%u clamped to %u "
                             "(routed/bank=%u, count=%u) - a stripe with no dynamic slot would be "
                             "refused\n",
                             bank_, requested, clamped, host_->routed_slots_per_bank(), count_);
                std::fflush(stderr);
            }
        }
        return clamped;
    }
    if (freeze_mode_ && cache_ != nullptr) {
        // The host set is the complement of the Device set: the pool keeps the top `capacity`
        // experts, the tier keeps the rest of the bank. Clamped to the routed grant minus one
        // dynamic slot, because the static stripe and the dynamic stripe share it.
        const auto device = std::min(cache_->resident_capacity(bank_), count_);
        const auto keep   = count_ - device;
        return std::min({keep, room, count_});
    }
    const auto banks = std::max<std::uint32_t>(1U, host_->bank_count());
    auto quota = std::max<std::uint32_t>(8U, host_->routed_capacity() / banks);
    return std::min(quota, count_);
}

void ExpertStream::refresh_static_candidates() {
    if (!static_warm_ || host_ == nullptr) { return; }
    // P1: a frozen set is not refreshed. Re-ranking while the Device holds the set is exactly what
    // made the two halves disagree - the table moved every epoch while the pool did not, and every
    // move cost a republish.
    if (static_frozen_) { return; }
    const auto keep = static_quota();
    std::vector<std::uint32_t> ranked(count_);
    std::iota(ranked.begin(), ranked.end(), 0U);
    std::stable_sort(ranked.begin(), ranked.end(),
                     [&](std::uint32_t a, std::uint32_t b) {
                         return precedes(a, b, hot_score_, cold_rank_);
                     });
    // P3: the host set is the complement of the Device set, not another copy of it. Both were taking
    // the top of the same score, so the 12 host slots named experts the pool already held and served
    // none of the routes that actually reached the host (measured: static_present=12, route_static=0).
    // Slicing at the Device's per-bank capacity makes the two sets disjoint by construction.
    std::size_t offset = 0;
    if (std::getenv("NINFER_WARM_STATIC_SLICE") != nullptr && cache_ != nullptr) {
        // Sliced at this bank's capacity: the host set must be the complement of this bank's Device
        // set, and per-bank pricing makes that a different number for a wide bank.
        offset = std::min<std::size_t>(cache_->resident_capacity(bank_), ranked.size());
        if (offset + keep > ranked.size()) {
            offset = ranked.size() - std::min<std::size_t>(keep, ranked.size());
        }
    }
    std::vector<std::int32_t> candidates(
        ranked.begin() + static_cast<std::ptrdiff_t>(offset),
        ranked.begin() + static_cast<std::ptrdiff_t>(offset + keep));
    static_member_.assign(count_, 0);
    for (const auto expert : candidates) {
        static_member_[static_cast<std::size_t>(expert)] = 1;
    }
    // Q20/B: with the split on, the set gets its own stripe and the fill may only evict inside it.
    // Without the split the old shared-range fill is kept byte-identical.
    static const bool reserve = std::getenv("NINFER_WARM_STATIC_RESERVE") != nullptr;
    if (reserve && !static_frozen_) { host_->configure_static_slots(keep); }
    host_->ensure_scored(ExpertBankId{bank_}, candidates, hot_score_.data(), reserve && !static_frozen_);
    publish_static_table();
    if (bank_ == 0 && std::getenv("NINFER_RING_PROBE") != nullptr) {
        std::fprintf(stderr, "[warm-static] bank=%u asked=%u held=%u per_bank=%u\n", bank_, keep,
                     static_candidates_count_, host_->static_slots_per_bank());
        std::fflush(stderr);
    }
}

// P1: choose the whole placement once, from one ranking, and never let the two halves drift.
//
// The Device keeps the top `capacity` of the decayed score; the host keeps the next `q`, so the
// two sets are disjoint by construction. `q` is the complement of the Device set (clamped to the
// routed grant), which is the capacity the plan measured: a host tier smaller than the complement
// churns, one equal to it never misses.
//
// The fill is synchronous on purpose. The set is 150 slots a bank on this model, and a freeze
// happens once per bank: the alternative - backfilling across layers - leaves routes outside both
// halves during the transition, which is the CPU divergence the gate exists to catch. One stall at
// the boundary is the honest trade until the backfill can be shown to be complete before a layer
// needs it.
void ExpertStream::probe_tables(const char* where) const {
    if (std::getenv("NINFER_TABLE_PROBE") == nullptr || bank_ != 0) { return; }
    std::uint64_t placement = 1469598103934665603ULL;
    std::uint64_t flags     = 1469598103934665603ULL;
    for (const auto word : placement_) {
        placement ^= word;
        placement *= 1099511628211ULL;
    }
    for (const auto flag : host_flags_) {
        flags ^= static_cast<std::uint64_t>(static_cast<std::uint32_t>(flag));
        flags *= 1099511628211ULL;
    }
    std::fprintf(stderr, "[table] bank=0 where=%s placement=%016llx flags=%016llx pool0=%d\n",
                 where, static_cast<unsigned long long>(placement),
                 static_cast<unsigned long long>(flags),
                 static_cast<int>(pool_slot_.empty() ? -2 : pool_slot_[0]));
    std::fflush(stderr);
}

void ExpertStream::probe_device_tables(const char* where, const void* device_ids,
                                       std::size_t id_values) const {
    if (std::getenv("NINFER_DEVICE_TABLE_PROBE") == nullptr || bank_ != 0) { return; }
    if (!offsets_device_ || !mask_device_ || !host_offsets_device_ || !host_flags_device_) { return; }
    static std::uint32_t shown = 0;
    if (shown >= 48) { return; }
    const auto seq = shown++;
    const auto hash_of = [](const void* device, std::size_t bytes) {
        std::vector<std::uint8_t> host(bytes);
        if (cudaMemcpy(host.data(), device, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
            (void)cudaGetLastError();
            return std::uint64_t{0};
        }
        std::uint64_t h = 1469598103934665603ULL;
        for (const auto byte : host) {
            h ^= byte;
            h *= 1099511628211ULL;
        }
        return h;
    };
    const auto offsets = hash_of(offsets_device_->p, count_ * sizeof(std::uint64_t));
    const auto mask    = hash_of(mask_device_->p, count_ * sizeof(std::int32_t));
    const auto hoffs   = hash_of(host_offsets_device_->p, count_ * sizeof(std::uint64_t));
    const auto hflags  = hash_of(host_flags_device_->p, count_ * sizeof(std::int32_t));
    const auto ids     = device_ids == nullptr
                             ? std::uint64_t{0}
                             : hash_of(device_ids, id_values * sizeof(std::int32_t));
    std::uint64_t host_placement = 1469598103934665603ULL;
    for (const auto word : placement_) {
        host_placement ^= word;
        host_placement *= 1099511628211ULL;
    }
    // The last input the kernel has that no table hash covers: the bytes at the address the table
    // names. Same offset on a different base, or a different payload at the same offset, both read
    // as "identical addressing" from the tables alone.
    const auto base = reinterpret_cast<const std::byte*>(experts_.bank.gate_up.codes);
    const auto down_base = reinterpret_cast<const std::byte*>(experts_.bank.down.codes);
    std::int32_t first_id = -1;
    std::uint64_t slot_off = ~std::uint64_t{0};
    if (device_ids != nullptr) {
        if (cudaMemcpy(&first_id, device_ids, sizeof(first_id), cudaMemcpyDeviceToHost) !=
            cudaSuccess) {
            (void)cudaGetLastError();
            first_id = -1;
        }
    }
    if (first_id >= 0 && static_cast<std::size_t>(first_id) < count_) {
        std::vector<std::uint64_t> offs(count_);
        if (cudaMemcpy(offs.data(), offsets_device_->p, count_ * sizeof(std::uint64_t),
                       cudaMemcpyDeviceToHost) == cudaSuccess) {
            slot_off = offs[static_cast<std::size_t>(first_id)];
        } else {
            (void)cudaGetLastError();
        }
    }
    // NOTE: `codes + offsets[e]` is NOT the expert's payload - measuring it reads zero padding and
    // reports the same hash for different experts. Sampling the weights needs the plane addressing
    // (stride/layout), so this probe deliberately stops at the pointers and the offset value.
    std::fprintf(stderr,
                 "[devtab] seq=%u where=%s offsets=%016llx mask=%016llx host_offsets=%016llx "
                 "host_flags=%016llx ids=%016llx placement=%016llx gu=%p dn=%p hgu=%p id=%d "
                 "off=%llu\n",
                 seq, where, static_cast<unsigned long long>(offsets),
                 static_cast<unsigned long long>(mask), static_cast<unsigned long long>(hoffs),
                 static_cast<unsigned long long>(hflags), static_cast<unsigned long long>(ids),
                 static_cast<unsigned long long>(host_placement), static_cast<const void*>(base),
                 static_cast<const void*>(down_base),
                 static_cast<const void*>(experts_.bank.gate_up.host_codes), first_id,
                 static_cast<unsigned long long>(slot_off));
    std::fflush(stderr);
}

void ExpertStream::freeze_now(std::uint32_t /*tokens*/, cudaStream_t stream) {
    if (frozen_ || host_ == nullptr || cache_ == nullptr) { return; }
    if (freeze_trace()) {
        std::fprintf(stderr, "[freeze] bank=%u enter clock=%llu\n", bank_,
                     static_cast<unsigned long long>(freeze_clock_));
        std::fflush(stderr);
    }
    std::vector<std::uint32_t> ranked(count_);
    std::iota(ranked.begin(), ranked.end(), 0U);
    std::stable_sort(ranked.begin(), ranked.end(), [&](std::uint32_t a, std::uint32_t b) {
        // V10-14: heat first, the cold-start prior breaking the tie, the id keeping a run reproducible.
        return precedes(a, b, hot_score_, cold_rank_);
    });
    // The frozen Device set is this bank's seats, so it is this bank's capacity that sizes it.
    const auto capacity = std::min<std::size_t>(cache_->resident_capacity(bank_), ranked.size());
    frozen_wanted_.assign(ranked.begin(), ranked.begin() + static_cast<std::ptrdiff_t>(capacity));
    const auto q = static_quota();
    std::vector<std::int32_t> candidates;
    const auto offset = std::min<std::size_t>(capacity, ranked.size());
    const auto take   = std::min<std::size_t>(q, ranked.size() - offset);
    candidates.reserve(take);
    for (std::size_t i = 0; i < take; ++i) {
        candidates.push_back(static_cast<std::int32_t>(ranked[offset + i]));
    }
    static_member_.assign(count_, 0);
    for (const auto expert : candidates) {
        static_member_[static_cast<std::size_t>(expert)] = 1;
    }
    // The stripe was installed at attach_host; if it was refused there is no static range to fill
    // into, and a static fill would silently fall back to the dynamic one. Say so once.
    if (host_->static_slots_per_bank() == 0 && !candidates.empty()) {
        std::fprintf(stderr,
                     "[freeze] bank=%u: static stripe is not configured (routed/bank=%u) - the "
                     "freeze keeps the Device set only\n",
                     bank_, host_->routed_slots_per_bank());
        std::fflush(stderr);
    }
    // Replace the warm-up contents wholesale. The reset refuses while a slot is still being read;
    // the holds rotate every layer, so a retry on the next ensure always succeeds. Freezing before
    // the rewrite lands would publish a table that names a half-rewritten stripe.
    if (host_->static_slots_per_bank() != 0 && !candidates.empty() &&
        !host_->reset_static_stripe(bank_)) {
        return;
    }
    if (freeze_trace()) {
        std::fprintf(stderr, "[freeze] bank=%u reset ok candidates=%zu\n", bank_,
                     candidates.size());
        std::fflush(stderr);
    }
    frozen_         = true;
    static_frozen_  = true;
    freeze_table_published_ = false;
    freeze_members_ = static_cast<std::uint32_t>(candidates.size());
    if (host_->static_slots_per_bank() != 0) { host_->set_static_frozen(bank_, false); }
    if (!candidates.empty()) {
        host_->ensure_scored(ExpertBankId{bank_}, candidates, hot_score_.data(),
                             /*static_fill=*/true);
    }
    if (host_->static_slots_per_bank() != 0) { host_->set_static_frozen(bank_, true); }
    freeze_present_ = host_->static_present(bank_, candidates);
    // Install the frozen device set NOW. The layer's normal `set_resident_experts` is gated on
    // `refresh`, which is false during prefill - so the freeze boundary could otherwise publish a
    // placement for a pool that still held the streaming set.
    if (cache_ != nullptr && !frozen_wanted_.empty()) {
        (void)cache_->set_resident_experts(bank_, frozen_wanted_,
                                           static_cast<std::uint32_t>(frozen_wanted_.size()));
        // Materialise the whole set before publishing anything. set_resident_experts only assigns
        // slots: every expert it places comes back `ready == false`, and a mask built from the
        // mapping alone calls 133 of 163 experts resident while the pool still holds the bytes of
        // whoever used those slots before. The layer then runs the right arithmetic on the wrong
        // weights, which is silent until the tokens drift. `covers_all` is a promise that a route
        // needs no read-back to be served, so it has to be a promise about the bytes.
        std::vector<ExpertCacheKey> keys;
        keys.reserve(frozen_wanted_.size());
        for (const auto expert : frozen_wanted_) { keys.push_back(ExpertCacheKey{bank_, expert}); }
        for (std::uint32_t turn = 0; turn < 256; ++turn) {
            if (cache_->unready_count(bank_, frozen_wanted_) == 0) { break; }
            cache_->prepare(keys, stream);
            cache_->wait_for_progress(stream);
        }
        freeze_pool_unready_ = cache_->unready_count(bank_, frozen_wanted_);
    }
    // Can every route be addressed without reading the ids back? This is the property a fully
    // static layer would need; kept as a counter, not as a branch (see the note at the covered
    // check: the 0.5 ms fetch is in ffn, not in ensure).
    const auto device = std::min<std::uint32_t>(cache_->resident_capacity(bank_), count_);
    std::uint32_t pool_missing = 0;
    for (const auto expert : frozen_wanted_) {
        if (!cache_->expert_slot(bank_, expert)) { ++pool_missing; }
    }
    freeze_pool_missing_ = pool_missing;
    freeze_covers_all_ = (freeze_members_ == count_ - device) &&
                         (freeze_present_ == freeze_members_) && (pool_missing == 0) &&
                         (freeze_pool_unready_ == 0);
    publish_static_table();
    std::fprintf(stderr,
                 "[freeze] bank=%u state=frozen device=%zu host_static=%u present=%u d=%u c=%u "
                 "p=%u covers_all=%d pool_missing=%u pool_unready=%u clock=%llu\n",
                 bank_, frozen_wanted_.size(), freeze_members_, freeze_present_,
                 host_->dynamic_slots_per_bank(), host_->second_chance_per_bank(),
                 host_->prefetch_slots_per_bank(), int(freeze_covers_all_),
                 freeze_pool_missing_, freeze_pool_unready_,
                 static_cast<unsigned long long>(freeze_clock_));
    std::fflush(stderr);
    ++freeze_membership_moves_; // the one move a set is allowed: the move into the freeze
}

void ExpertStream::set_freeze_policy(const FreezePolicy& policy) {
    freeze_after_    = policy.freeze_after;
    freeze_refresh_  = policy.reselect_after;
    thaw_on_request_ = policy.thaw_on_request;
    if (bank_ == 0) {
        std::fprintf(stderr,
                     "[freeze] policy: freeze_after=%u reselect_after=%u thaw_on_request=%d\n",
                     freeze_after_, freeze_refresh_, int(thaw_on_request_));
        std::fflush(stderr);
    }
}

ExpertStream::FreezePolicy ExpertStream::freeze_policy() const noexcept {
    return FreezePolicy{freeze_after_, freeze_refresh_, thaw_on_request_};
}

bool ExpertStream::freeze_armed() const noexcept {
    // freeze_mode_ is NINFER_HOST_FREEZE (the mode installs its own set on a clock); the rule is
    // the Q11/Q12 measured freeze (NINFER_FREEZE_RULE, or the old switch name). Either way the
    // freeze decision is live in this stream, and the controller should say so.
    return freeze_mode_ || freeze_rule_enabled();
}

void ExpertStream::note_request_begin() {
    if (thaw_on_request_) { thaw(); }
    // task-70: a new accepted request must not start from the previous request's graph-churned
    // planned-tier cache. The device seat kernels move the pool's seats every verify round and
    // resync_split_set_from_seats() copies that list into static_set_; the request's prefill tail
    // (<= 8 columns, planned-tier branch) would then use it as the seat-plan core and hand routes
    // that should be pool-resident to the CPU half (measured: 7/40 unaddressable -> request 2
    // drift, 7d5dbcd7 vs eager efd884a1). Drop the cached set at the request boundary; the next
    // planned-tier ensure rebuilds it from the installed seat plan.
    if (split_banks_ && static_host_seats_ && host_ != nullptr && host_->seat_plan_installed()) {
        for (auto& set : static_set_) { set.clear(); }
    }
    // NINFER_TIER_RESET (Strata v0.2.49 b08e6074c): put the first request's pool residency back
    // before this request runs, while the adaptive tier stays free to keep running between
    // requests. Opt-in: resolve_tier_reset_policy() is false (and nothing below is touched) on
    // the default path.
    if (cache_ != nullptr && ninfer::resolve_tier_reset_policy().active) {
        tier_reset_at_request_begin();
    }
}

void ExpertStream::tier_reset_at_request_begin() {
    if (cache_ == nullptr || count_ == 0) { return; }
    const std::size_t runs = split_banks_ ? 3U : 1U;
    for (std::size_t index = 0; index < runs; ++index) {
        const std::uint32_t bank = split_banks_ ? split_[index].bank : bank_;
        auto& snap = tier_reset_seats_[index];
        // First request after attach, or the pool geometry changed underneath the snapshot (an
        // elastic resize re-lays out the slot ids): capture a fresh baseline from the state the
        // request actually starts from instead of restoring stale slot ids into a new mapping.
        const std::uint32_t capacity = cache_->resident_capacity(bank);
        if (!snap.captured || snap.capacity != capacity) {
            snap.slots.assign(count_, -1);
            snap.free_list.clear();
            cache_->snapshot_seat_state(bank, snap.slots, snap.free_list);
            snap.capacity = capacity;
            snap.captured = true;
            continue;
        }
        const auto outcome = cache_->reset_seat_state(bank, snap.slots, snap.free_list);
        if (outcome == ExpertCache::SeatResetOutcome::refused) {
            // The snapshot no longer fits this geometry (a slot fell outside the bank's live
            // window, became reserved, or the free list disagrees): rebase to a fresh snapshot,
            // exactly upstream's "rebase the first-request snapshot" guard.
            snap.slots.assign(count_, -1);
            snap.free_list.clear();
            cache_->snapshot_seat_state(bank, snap.slots, snap.free_list);
            snap.capacity = capacity;
            static bool announced = false;
            if (!announced) {
                announced = true;
                std::fprintf(stderr,
                             "[tier-reset] bank %u: first-request seat snapshot rebased (slot no "
                             "longer mapped or reserved)\n",
                             bank);
                std::fflush(stderr);
            }
        }
    }
}

void ExpertStream::thaw() {
    if (!freeze_mode_ || (!frozen_ && !static_frozen_)) { return; }
    frozen_         = false;
    static_frozen_  = false;
    freeze_clock_   = 0;
    freeze_present_ = 0;
    freeze_covers_all_ = false;
    freeze_table_published_ = false;
    frozen_wanted_.clear();
    for (auto& set : split_frozen_) { set.clear(); }
    static_member_.assign(count_, 0);
    // The stripe returns to warm-up: its fill may churn again until the next freeze rewrites it.
    if (host_ != nullptr) { host_->set_static_frozen(bank_, false); }
    if (bank_ == 0) {
        std::fprintf(stderr, "[freeze] bank=0 thawed (placement follows the router again)\n");
        std::fflush(stderr);
    }
}

// One bank's admission turn. `bank` is a parameter, not `bank_`: the gate/up/down form needs this
// decision once per run, each with its own candidate table, ring window and pool stride, while the
// fused form calls it for its single bank. `tier_candidates`, when given, is a per-expert table of
// the tier slots this run's fill just placed (expert -> host slot, kAbsentSlot where the tier holds
// none) - the split form's answer to the fused form's static candidate table.
std::size_t ExpertStream::device_admit_ring(const void* device_ids, std::int32_t values,
                                            std::uint32_t bank, std::uint32_t ring_base,
                                            std::uint32_t ring_slots, cudaStream_t stream,
                                            std::vector<std::uint32_t>& wanted,
                                            std::vector<bool>& chosen,
                                            const std::vector<std::uint32_t>* tier_candidates) {
    static const bool enabled = [] {
        const char* value = std::getenv("NINFER_RING_DEVICE_ADMIT");
        return value != nullptr && *value != '\0' && std::strtol(value, nullptr, 10) != 0;
    }();
    if (!enabled || host_ == nullptr || device_ids == nullptr || values <= 0 || ring_slots == 0 ||
        count_ == 0) {
        return 0;
    }
    const std::byte* arena = host_->arena_device_base();
    if (arena == nullptr) {
        static bool warned = false;
        if (!warned) {
            warned = true;
            std::fprintf(stderr,
                         "[ring] device admission disabled: the driver did not map the tier arena\n");
            std::fflush(stderr);
        }
        return 0;
    }
    // port (sm_89): a slot is replicated PLANE BY PLANE, not as one block. The tier prices every bank
    // at ONE slot size - slot_bytes_for(widest entry) - while the pool prices each run at its own
    // stride (0.87 MiB for the q4 runs, 1.28 MiB for the q6 run on Qwen4Exp), so a whole-slot copy is
    // refused on the split form by construction and the ring stayed host-side. Both sides store the
    // SAME entry image (host_expert_residency.h: "one uniform slot per expert using the same entry
    // image the Device pool stores"), so the six planes keep their offsets and only the base moves:
    // the tier's uniform stride on one side, the pool's per-bank slot address on the other.
    HostExpertResidency::SlotPlane planes[6];
    std::uint64_t entry_bytes = 0;
    if (!host_->plane_offsets(bank, planes, entry_bytes)) { return 0; }
    if (entry_bytes > cache_->slot_stride(bank) || entry_bytes > host_->stride_of_bank(bank)) {
        static bool warned = false;
        if (!warned) {
            warned = true;
            std::fprintf(stderr,
                         "[ring] device admission disabled: bank %u entry %llu does not fit its "
                         "strides (pool %llu, tier slot %llu)\n",
                         bank_, static_cast<unsigned long long>(entry_bytes),
                         static_cast<unsigned long long>(cache_->slot_stride(bank)),
                         static_cast<unsigned long long>(host_->stride_of_bank(bank)));
            std::fflush(stderr);
        }
        return 0;
    }

    const std::size_t candidate_bytes = static_cast<std::size_t>(count_) * sizeof(std::uint32_t);
    if (!ring_candidates_device_ || ring_candidates_device_->bytes < candidate_bytes) {
        ring_candidates_device_ = std::make_unique<DeviceBuffer>(candidate_bytes);
    }
    if (!ring_resident_device_ || ring_resident_device_->bytes < candidate_bytes) {
        ring_resident_device_ = std::make_unique<DeviceBuffer>(candidate_bytes);
    }
    if (!ring_descriptors_device_) {
        ring_descriptors_device_ =
            std::make_unique<DeviceBuffer>(
                static_cast<std::size_t>(cache_->resident_capacity(bank)) *
                sizeof(ops::RingAdmitDescriptor));
    }
    if (!ring_count_device_) { ring_count_device_ = std::make_unique<DeviceBuffer>(sizeof(std::uint32_t)); }
    // Membership at this instant, not the previous layer's published mask: "already resident" is
    // what makes an expert not a miss, and a hot expert admitted into the ring would lose its slot.
    ring_resident_host_.assign(count_, 0);
    for (std::uint32_t expert = 0; expert < count_; ++expert) {
        if (cache_->expert_slot(bank, expert)) { ring_resident_host_[expert] = 1; }
    }
    ring_resident_device_->copy_from_host(ring_resident_host_.data(), candidate_bytes);
    std::size_t candidates_seen = static_candidates_count_;
    if (tier_candidates != nullptr) {
        // The caller's table is this run's own answer, so the generation dance below does not apply:
        // it was snapshotted under the tier's lock in this same layer, after that run's fill.
        ring_candidates_device_->copy_from_host(tier_candidates->data(), candidate_bytes);
        candidates_seen = static_cast<std::size_t>(
            std::count_if(tier_candidates->begin(), tier_candidates->end(),
                          [](std::uint32_t slot) { return slot != HostExpertResidency::kAbsentSlot; }));
    } else if (!split_banks_) {
        // The Device-side table is only valid for the warm tier generation it was copied at. Any fill
        // (this bank's uncovered fallback, or another bank's fill) bumps that generation; a mismatch
        // means a slot this table names may already hold another expert, so refresh before admitting.
        if (!(static_warm_ && static_candidates_ready_ &&
              host_->bank_slot_generation(bank) == static_table_generation_)) {
            candidates_seen = publish_static_table();
        }
    } else {
        candidates_seen = 0;
    }
    if (std::getenv("NINFER_RING_PROBE") != nullptr) {
        static int shown = 0;
        if (shown++ < 9) {
            std::fprintf(stderr,
                         "[ring] admit call bank=%u values=%d ring=%u base=%u candidates=%zu\n",
                         bank, values, ring_slots, ring_base, candidates_seen);
            std::fflush(stderr);
        }
    }
    ring_count_device_->fill(0);
    const auto capacity = std::min(cache_->resident_capacity(bank), ring_slots);
    ops::ring_admit_launch(device_ids, values,
                           static_cast<const std::uint32_t*>(ring_candidates_device_->p),
                           static_cast<const std::int32_t*>(ring_resident_device_->p), count_,
                           ring_base, ring_slots,
                           static_cast<ops::RingAdmitDescriptor*>(ring_descriptors_device_->p),
                           static_cast<std::uint32_t*>(ring_count_device_->p), capacity, stream);
    // The queue head is the only thing the host must see before it can act; the copies themselves
    // stay on the stream and are ordered before the layer that reads them.
    if (cudaStreamSynchronize(stream) != cudaSuccess) {
        throw std::runtime_error(std::string("ring admission: ") +
                                 cudaGetErrorString(cudaGetLastError()));
    }
    std::uint32_t requested = 0;
    ring_count_device_->copy_to_host(&requested, sizeof(requested));
    requested = std::min(requested, capacity);
    if (std::getenv("NINFER_RING_PROBE") != nullptr) {
        static int shown = 0;
        if (shown++ < 9) {
            std::fprintf(stderr, "[ring] descriptors bank=%u requested=%u capacity=%u\n", bank,
                         requested, capacity);
            std::fflush(stderr);
        }
    }
    if (requested == 0) { return 0; }
    ring_descriptors_host_.resize(requested);
    ring_descriptors_device_->copy_to_host(
        ring_descriptors_host_.data(),
        static_cast<std::size_t>(requested) * sizeof(ops::RingAdmitDescriptor));
    std::size_t admitted = 0;
    for (const auto& descriptor : ring_descriptors_host_) {
        if (descriptor.expert >= count_ || descriptor.ring_slot >= ring_slots) { continue; }
        const auto mapped = cache_->ring_slot(bank, descriptor.ring_slot);
        if (!mapped) { continue; }
        const std::uint32_t ring_slot = *mapped;
        // port (sm_89), ledger 98: the slot's byte offset comes from the tier, not from
        // `slot * slot_bytes` - each bank owns its own width now.
        const std::byte* source = arena + host_->slot_offset(descriptor.host_slot);
        std::byte* destination =
            const_cast<std::byte*>(static_cast<const std::byte*>(cache_->pool().data)) +
            cache_->slot_offset(ring_slot);
        // The copy reads the pinned slot asynchronously; keep the tier from handing it out until a
        // later layer has waited on the stream.
        host_->hold_for_device(bank, descriptor.expert);
        for (const auto& plane : planes) {
            if (plane.bytes == 0) { continue; }
            if (!core::try_copy_bytes(destination + plane.offset, source + plane.offset, plane.bytes,
                                      core::TransferDirection::DeviceToDevice, stream)) {
                throw std::runtime_error(std::string("ring admission copy: ") +
                                         cudaGetErrorString(cudaGetLastError()));
            }
        }
        if (!cache_->adopt_resident_slot(bank, descriptor.expert, ring_slot)) { continue; }
        if (std::getenv("NINFER_RING_PROBE") != nullptr) {
            static bool checked = false;
            if (!checked) {
                checked = true;
                const auto image_bytes = static_cast<std::size_t>(entry_bytes);
                std::vector<std::byte> from_pool(image_bytes), from_host(image_bytes);
                CUDA_CHECK(cudaStreamSynchronize(stream));
                CUDA_CHECK(cudaMemcpy(from_pool.data(), destination, image_bytes,
                                      cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(from_host.data(), source, image_bytes,
                                      cudaMemcpyDeviceToHost));
                std::fprintf(stderr, "[ring] copy check bank=%u expert=%u slot=%u entry=%zu %s\n",
                             bank, descriptor.expert, ring_slot, image_bytes,
                             std::memcmp(from_pool.data(), from_host.data(), image_bytes) == 0
                                 ? "identical"
                                 : "MISMATCH");
                std::fflush(stderr);
            }
        }
        if (!chosen[descriptor.expert]) {
            chosen[descriptor.expert] = true;
            wanted.push_back(descriptor.expert);
        }
        ++admitted;
    }
    return admitted;
}

// port (sm_89): the layer as three runs.
//
// The router names an expert, not a matrix, so all three runs hold the same expert *identity* - but
// sized per run, because the cache prices each run at its own stride and the q6 down matrix is wider
// than the q4 gate/up pair (on Qwen4Exp: 1.28 MiB against 0.87 MiB, so the down run keeps fewer
// experts for the same bytes). Everything below is per-run; nothing is derived from a sibling run's
// slot numbering.
//
// Order inside the layer, and why it is this order:
//
//   1. read the routes back (or take the caller's copy) - the placement needs them;
//   2. per run: the set is this step's routes first (or the held/frozen set), then the decayed
//      score, capped by that run's own seat count; set_resident_experts() installs it;
//   3. the pinned tier is asked to hold, per run, the routes that run's pool will NOT hold. The fill
//      happens before the tables are built because the tables name slots: a fill that ran afterwards
//      would name the previous layer's expert (the fused path measured exactly that);
//   4. per run: one placement word per expert (pool slot / pinned slot / absent) is expanded on the
//      Device into that run's offsets, mask and host flags - with that run's pool stride and bias;
//   5. one prepare()/wait_for_progress() for all three runs' routed keys - the uploader is per key,
//      so the three runs share one turn instead of three;
//   6. rebase the views and compare each run's published generation against the cache's.
//
// The mask that reaches the kernels means "this route resolves to an address" (pool or pinned tier),
// which is the same rule GH3 writes and the same rule ffn's CPU complement reads: MaskZeros over it
// is "neither leg has this expert", not "the pool lacks it".
namespace {
// The layer policy constants, shared with the fused path (see the notes at their use sites there).
constexpr std::int32_t kSplitSetUpdateTokens = 8;
// V13 P2.4: the ring's static-complement feed is a streaming shape - it moves the whole complement
// whatever the routing says - so it only pays from a chunk size where nearly every expert is routed
// anyway. Below this limit the route-driven feed (the staged shape) is the right one: a 57-token
// prompt used to stream ~27 GB of complement per chunk. Strata's own staged/streamed crossover on
// this artifact class is ~1.5-2.3k tokens; 1,536 is the conservative end.
constexpr std::int32_t kRingComplementMinTokens = 1536;
// One criterion instead of two constants: a pool that seats fewer than this many experts of a layer
// cannot hold a layer's working set, so a set built from a prefill is a set decode did not ask for
// and neither form protects it. Both forms used to spell this number out separately.
constexpr std::uint32_t kPoolCoversLayerSlots = 96;
constexpr bool pool_covers_layer(std::uint32_t slots) { return slots >= kPoolCoversLayerSlots; }

// Accounting only, behind NINFER_EXPERT_UNION: the expert union a CHUNK's prefill needs, as
// (bank, expert) pairs and as bytes at each bank's own stride.
//
// Why a union and not the sum over routes: the bytes a layer needs are the distinct experts any token
// of the chunk routed to, each read once. Summing per route counts an expert once per token and
// therefore prices a chunk in proportion to its width, which is the error that made "4096 is slower
// than 1024" look like a scheduling problem when it was a byte-model problem.
//
// Why at the layer and not at the chunk: the ids arrive one layer at a time, so the accumulator keeps
// a per-layer bitset and folds it into chunk totals. The bitset is cleared per layer, so the chunk's
// union is the SUM of the 48 per-layer unions (an expert is per-layer state, never shared across
// layers) - the "union over all 48 layers of the (bank, expert) pairs" is exactly this sum.
//
// The prefix curve is recorded because the interesting number is not the union at the width this run
// happened to use, but what it converges to: a chunk twice as wide does not have twice the union, and
// the curve says by how much it grows before it saturates. The projection in the printout is a fit of
// that curve, labelled as a fit.
class ChunkExpertUnion {
public:
    static constexpr std::size_t kStops      = 7;
    static constexpr std::uint64_t kStopTokens[kStops] = {64, 128, 256, 512, 1024, 2048, 4096};

    // `gate_bank == 0` is the first layer of a pass (attach assigns banks in layer order), which is
    // the only place a chunk boundary is visible from here. A pass of any width closes the previous
    // one, so a prefill is flushed by the decode step that follows it.
    void add(const std::int32_t* ids, std::size_t tokens, std::size_t top_k, std::uint32_t experts,
             std::uint64_t stride_sum, bool first_layer) {
        if (open_ && first_layer) { close(); }
        const bool count = tokens >= 47; // the same width gate the grouped expert kernels use
        if (!count) { return; }
        if (!open_) {
            open_      = true;
            tokens_    = tokens;
            experts_   = experts;
            layers_    = 0;
            union_experts_ = 0;
            bytes_     = 0;
            stride_sum_ = 0;
            for (std::size_t stop = 0; stop < kStops; ++stop) {
                stop_layers_[stop]  = 0;
                stop_experts_[stop] = 0;
                stop_bytes_[stop]  = 0;
            }
            seen_.assign(experts, 0);
        }
        if (tokens != tokens_) { close(); add(ids, tokens, top_k, experts, stride_sum, true); return; }
        std::fill(seen_.begin(), seen_.end(), std::uint8_t{0});
        std::size_t stop = 0;
        std::size_t live = 0;
        for (std::size_t token = 0; token < tokens; ++token) {
            // ids are top_k-major: id of route k of this token is ids[k * tokens + token].
            for (std::size_t k = 0; k < top_k; ++k) {
                const auto expert = ids[k * tokens + token];
                if (expert >= 0 && static_cast<std::size_t>(expert) < seen_.size() &&
                    seen_[static_cast<std::size_t>(expert)] == 0) {
                    seen_[static_cast<std::size_t>(expert)] = 1;
                    ++live;
                }
            }
            while (stop < kStops && token + 1 == kStopTokens[stop]) {
                stop_experts_[stop] += live;
                stop_bytes_[stop] += static_cast<std::uint64_t>(live) * stride_sum;
                ++stop_layers_[stop];
                ++stop;
            }
        }
        union_experts_ += live;
        bytes_ += static_cast<std::uint64_t>(live) * stride_sum;
        stride_sum_ += stride_sum;
        ++layers_;
    }

    void close() {
        if (!open_ || layers_ == 0) { open_ = false; return; }
        const double denom = static_cast<double>(tokens_) * static_cast<double>(layers_) * 1024.0;
        std::fprintf(stderr,
                     "[union] chunk: tokens=%llu layers=%llu experts/layer=%u pairs=%llu of %llu "
                     "bytes=%lluMiB per-token-per-layer=%.1fKiB\n",
                     static_cast<unsigned long long>(tokens_),
                     static_cast<unsigned long long>(layers_), experts_,
                     static_cast<unsigned long long>(3ULL * union_experts_),
                     static_cast<unsigned long long>(3ULL * experts_ * layers_),
                     static_cast<unsigned long long>(bytes_ >> 20),
                     static_cast<double>(bytes_) / denom);
        // The prefix curve, KiB/token/layer at each width this pass was wide enough to reach.
        std::fprintf(stderr, "[union] curve");
        for (std::size_t stop = 0; stop < kStops; ++stop) {
            if (stop_layers_[stop] == 0) { continue; }
            const double curve_denom =
                static_cast<double>(kStopTokens[stop]) * static_cast<double>(stop_layers_[stop]) *
                1024.0;
            std::fprintf(stderr, " %llu=%.1fK",
                         static_cast<unsigned long long>(kStopTokens[stop]),
                         static_cast<double>(stop_bytes_[stop]) / curve_denom);
        }
        // Saturation fit: u(W) = S (1 - exp(-W/tau)), tau from the two widest stops this pass reached.
        // Ceiling = every expert of every layer, in bytes: experts/layer x layers of per-layer stride.
        // (Pairs are three a layer, so they are NOT the multiplier here - the stride sum already
        // spans the layer's three banks.)
        const std::uint64_t ceiling =
            static_cast<std::uint64_t>(experts_) * layers_ * (layers_ != 0 ? stride_sum_ / layers_ : 0);
        std::size_t last = kStops, prev = kStops;
        for (std::size_t stop = 0; stop < kStops; ++stop) {
            if (stop_layers_[stop] != 0) { prev = last; last = stop; }
        }
        double tau = 0.0;
        const double full = static_cast<double>(experts_) * static_cast<double>(layers_);
        if (last != kStops && full > 0.0) {
            const double u1 = static_cast<double>(stop_experts_[last]);
            const double left1 = 1.0 - u1 / full;
            if (prev != kStops && left1 > 0.0) {
                const double u0 = static_cast<double>(stop_experts_[prev]);
                const double left0 = 1.0 - u0 / full;
                if (left0 > left1 && left0 > 0.0 && left1 > 0.0) {
                    const double w0 = static_cast<double>(kStopTokens[prev]);
                    const double w1 = static_cast<double>(kStopTokens[last]);
                    const double rate = (std::log(left0) - std::log(left1)) / (w1 - w0);
                    if (rate > 0.0) { tau = 1.0 / rate; }
                }
            }
        }
        std::fputc('\n', stderr);
        if (last == kStops || tau <= 0.0) {
            // A pass narrower than the first stop has no curve to fit, so it prints no projection
            // rather than the ceiling dressed up as one.
            std::fprintf(stderr,
                         "[union] projection: none (this pass is too narrow for the curve; "
                         "ceiling=%lluMiB)\n",
                         static_cast<unsigned long long>(ceiling >> 20));
            std::fflush(stderr);
            open_ = false;
            return;
        }
        std::fprintf(stderr, "[union] projection");
        for (const std::uint64_t width : {4096ULL, 8192ULL}) {
            double fraction = 1.0;
            if (tau > 0.0) { fraction = 1.0 - std::exp(-static_cast<double>(width) / tau); }
            const double bytes = fraction * static_cast<double>(ceiling);
            const double per   = static_cast<double>(layers_) > 0.0
                                     ? bytes / (static_cast<double>(width) * layers_ * 1024.0)
                                     : 0.0;
            std::fprintf(stderr, " %llu=%lluMiB(%.0fK)",
                         static_cast<unsigned long long>(width),
                         static_cast<unsigned long long>(bytes / 1048576.0), per);
        }
        std::fprintf(stderr, " tau=%.0f ceiling=%lluMiB (fit from the curve, not a measurement)\n",
                     tau, static_cast<unsigned long long>(ceiling >> 20));
        std::fflush(stderr);
        open_ = false;
    }

private:
    bool open_ = false;
    std::uint64_t tokens_ = 0;
    std::uint64_t layers_ = 0;
    std::uint32_t experts_ = 0;
    std::uint64_t union_experts_ = 0; // distinct experts summed over layers (pairs are three each)
    std::uint64_t bytes_ = 0;
    std::uint64_t stride_sum_ = 0;
    std::uint64_t stop_layers_[kStops] = {};
    std::uint64_t stop_experts_[kStops] = {};
    std::uint64_t stop_bytes_[kStops] = {};
    std::vector<std::uint8_t> seen_;
};
} // namespace

void ExpertStream::refresh_split_placement(cudaStream_t stream) {
    if (!split_banks_ || host_ == nullptr) { return; }
    if (host_->arena_device_base() == nullptr) { return; }
    if (std::getenv("NINFER_SKIP_PLACEMENT") != nullptr) { return; }
    // Same gate ensure_split() uses for the per-step publication (decode-only here; an eager
    // prefill chunk keeps the ordinary dynamic path).
    if (!decode_step_) { return; }
    // Stream-level fast path: with permanent host seats, no prefetch region and no active ring,
    // the pool's slot map and the host seat map can only move through the global generations
    // below. When all three are unchanged since the last all-fast refresh, every run's Device
    // table is still exact and no hold re-arm is needed (permanent seats never move).
    const bool global_fast =
        refresh_all_fast_ && host_->static_seats() && !ring_layer_active_ &&
        cache_->prefetch_slots_per_bank() == 0 &&
        host_->slot_generation() == refresh_fast_host_slots_ &&
        host_->layout_generation() == refresh_fast_host_layout_ &&
        cache_->layout_generation() == refresh_fast_cache_layout_;
    if (global_fast) {
        return;
    }
    const auto host_layout = host_->layout_generation();
    bool all_fast = true;
    for (std::size_t index = 0; index < split_.size(); ++index) {
        auto& run = split_[index];
        // Fast path: the Device tables published for this run are still exact when the pool's
        // expert->slot map, the prefetch region and this bank's host seat map all kept the same
        // generation since the last full publication, the last publication addressed the host
        // tier, and neither the CPU-only set nor the ring changed. Re-arm the rotating slot holds
        // (begin_layer releases them per layer) and skip the O(experts) rescan + snapshot.
        const bool fast_skip =
            run.published && run.pub_placement_host && !run.pub_ring_active &&
            !ring_layer_active_ && split_cpu_only_[index].empty() &&
            run.pub_step == cache_->step_generation(run.bank) &&
            run.pub_hot == cache_->hot_generation(run.bank) &&
            run.pub_prefetch == cache_->prefetch_generation(run.bank) &&
            run.pub_host_slot == host_->bank_slot_generation(run.bank) &&
            run.pub_host_layout == host_layout;
        if (fast_skip) {
            if (!run.placed_slots.empty()) { host_->hold_slots(run.placed_slots); }
            continue;
        }
        all_fast = false;
        publish_split_run(index, stream, /*placement_mode=*/true);
    }
    refresh_all_fast_ = all_fast && host_->static_seats() && !ring_layer_active_ &&
                        cache_->prefetch_slots_per_bank() == 0;
    if (refresh_all_fast_) {
        refresh_fast_host_slots_ = host_->slot_generation();
        refresh_fast_host_layout_ = host_->layout_generation();
        refresh_fast_cache_layout_ = cache_->layout_generation();
    }
}

// port (sm_89): one run's tables, from one placement word.
//
// `placement_mode` says the pinned tier can be addressed by the Device. It is re-derived on EVERY
// layer even when the pool's set did not move: the tier keeps churning while the pool sits still, so
// "the pool did not move" says nothing about whether a host slot still holds the expert the table
// names. The held set (`hold_slots`) is exactly the slots this layer's table names.
void ExpertStream::publish_split_run(std::size_t index, cudaStream_t stream, bool placement_mode) {
    auto& run = split_[index];
    // Diagnostic: one marker per call, so a trace can be read per token instead of as one stream.
    if (const char* wanted = std::getenv("NINFER_SLOT_TRACE")) {
        if (static_cast<std::uint32_t>(std::atoi(wanted)) == run.bank) {
            static std::FILE* calls = std::fopen((std::string(wanted) + ".calls").c_str(), "wb");
            if (calls != nullptr) {
                static std::uint64_t seq = 0;
                std::fprintf(calls, "%llu %u %u\n", static_cast<unsigned long long>(++seq),
                             run.bank, count_);
                std::fflush(calls);
            }
        }
    }
    if (run.pool_slot.size() != count_) { run.pool_slot.assign(count_, -1); }
    for (std::uint32_t expert = 0; expert < count_; ++expert) {
        const auto slot       = cache_->expert_slot(run.bank, expert);
        const auto previous   = run.pool_slot[expert];
        run.pool_slot[expert] = slot ? static_cast<std::int32_t>(*slot) : -1;
        // Leaving the pool is the one signal that says "this expert was hot and is not hot enough
        // any more": it is the warm tier's admission criterion, and the gate run's journal is the
        // one the model reads.
        if (previous >= 0 && run.pool_slot[expert] < 0 && index == 0) {
            demoted_.push_back(static_cast<std::int32_t>(expert));
        }
    }
    if (run.placement.size() != count_) {
        run.placement.assign(count_, ops::kExpertPlacementAbsent);
        run.placement_published.assign(count_, ops::kExpertPlacementAbsent);
        run.host_slots.assign(count_, HostExpertResidency::kAbsentSlot);
        run.host_flags.assign(count_, 0);
    }
    const auto* host_base = placement_mode ? host_->arena_device_base() : nullptr;
    bool tier_usable      = host_base != nullptr;
    // task-70 candidate C (env NINFER_PUBLISH_FILL_WINDOW): hold the host fill window across the
    // snapshot -> hold section so a concurrent ahead fill cannot re-claim a slot the published
    // table names. Default-off for the A/B.
    static const bool publish_fill_window_env = [] {
        const char* value = std::getenv("NINFER_PUBLISH_FILL_WINDOW");
        return value != nullptr && value[0] != '\0' && value[0] != '0';
    }();
    std::unique_ptr<HostExpertResidency::FillWindowGuard> publish_fill_window;
    if (tier_usable) {
        HostExpertResidency::SlotPlane planes[6];
        std::uint64_t entry_bytes = 0;
        if (host_->plane_offsets(run.bank, planes, entry_bytes)) {
            for (std::size_t k = 0; k < 3; ++k) { run.host_plane[k] = planes[k].offset; }
            run.host_high_bytes = planes[1].bytes;
            run.host_scales_bytes = planes[2].bytes;
            if (publish_fill_window_env) {
                publish_fill_window =
                    std::make_unique<HostExpertResidency::FillWindowGuard>(*host_);
            }
            host_->snapshot_slots(run.bank, run.host_slots);
        } else {
            // The tier cannot describe this bank: nothing it holds is offerable, so every route the
            // pool does not hold goes to the CPU half rather than to a slot table we cannot trust.
            tier_usable = false;
        }
    }

    bool changed = !run.placement_published_once;
    run.placed_slots.clear();
    run.placed_slots.reserve(count_);
    // Hoisted out of the 512-row loop: std::getenv() walks the environment block on this platform,
    // and running it once per expert (x3 banks a layer) measured 3.2 ms of pure CPU per layer -
    // more than the upload it was sitting next to. The trace switch is read once per publish.
    static const char* const slot_trace_env = std::getenv("NINFER_SLOT_TRACE");
    const bool trace_bank =
        slot_trace_env != nullptr &&
        static_cast<std::uint32_t>(std::atoi(slot_trace_env)) == run.bank;
    static std::FILE* slot_trace_file = nullptr;
    static bool slot_trace_opened     = false;
    if (trace_bank && !slot_trace_opened) {
        slot_trace_file =
            std::fopen((std::string(slot_trace_env) + ".slots").c_str(), "wb");
        slot_trace_opened = true;
    }
    // P4.1b diagnostic: a per-call header so the position-change log can be split into prefill and
    // decode without new artifacts - the acceptance metric counts decode steps only.
    if (trace_bank && slot_trace_file != nullptr) {
        static std::uint64_t slot_trace_calls = 0;
        std::fprintf(slot_trace_file, "# call %llu decode=%d\n",
                     static_cast<unsigned long long>(++slot_trace_calls), decode_step_ ? 1 : 0);
        std::fflush(slot_trace_file);
    }
    std::uint64_t changed_entries = 0; // P4.1b: expert-level churn, for the A/B report
    for (std::uint32_t expert = 0; expert < count_; ++expert) {
        // The pool wins a tie: an expert resident in both is addressed in video memory.
        //
        // P3: an expert the layer's CPU half owns is absent as far as this publication is
        // concerned - even if a pool seat still happens to hold it, and even if the pinned tier
        // does. The mask is what the GEMM's MaskOnes subset reads, so marking it absent here is
        // what makes the CPU half's half of the routes the CPU's: one place decides, and the
        // Device never sees an address for a route it is not supposed to compute.
        const bool cpu_half =
            !split_cpu_only_[index].empty() && split_cpu_only_[index][expert] != 0;
        std::uint32_t placement = ops::kExpertPlacementAbsent;
        if (!cpu_half) {
            if (run.pool_slot[expert] >= 0) {
                placement = static_cast<std::uint32_t>(run.pool_slot[expert]);
            } else if (tier_usable && run.host_slots[expert] != HostExpertResidency::kAbsentSlot) {
                placement = ops::kExpertPlacementHost | run.host_slots[expert];
            }
        }
        if (placement != run.placement_published[expert]) {
            changed = true;
            ++changed_entries;
        }
        run.placement[expert] = placement;
        // Diagnostic: NINFER_SLOT_TRACE=<bank> records every placement change of one bank, so two
        // artifacts that upload identical images can be compared on what the kernel is told.
        if (trace_bank && placement != run.placement_published[expert] &&
            slot_trace_file != nullptr) {
            std::fprintf(slot_trace_file, "%u %u %d %d\n", run.bank, expert,
                         static_cast<int>(run.placement_published[expert]),
                         static_cast<int>(placement));
            std::fflush(slot_trace_file);
        }
        const bool absent     = placement == ops::kExpertPlacementAbsent;
        const bool on_host    = !absent && (placement & ops::kExpertPlacementHost) != 0;
        run.host_flags[expert] = on_host ? 1 : 0;
        if (on_host) { run.placed_slots.push_back(placement & ~ops::kExpertPlacementHost); }
    }
    if (tier_usable) {
        host_->hold_slots(run.placed_slots);
        // The hold is in place; let fills run again.
        publish_fill_window.reset();
    }

    // The host mirror of the tables the Device derives. Readers that are not kernels ask for these
    // (the tests, the coverage attribution, the demotion journal); they are the same four rules
    // `moe_expand_expert_placements` applies, so the two cannot disagree about a resident expert.
    if (run.offsets.size() != count_) { run.offsets.assign(count_, 0); }
    if (run.mask.size() != count_) { run.mask.assign(count_, 0); }
    std::uint32_t pool_resident = 0, host_resident = 0;
    for (std::uint32_t expert = 0; expert < count_; ++expert) {
        const auto placement = run.placement[expert];
        const bool absent    = placement == ops::kExpertPlacementAbsent;
        const bool on_host   = !absent && (placement & ops::kExpertPlacementHost) != 0;
        run.mask[expert]    = absent ? 0 : 1;
        run.offsets[expert] = absent || on_host
                                  ? 0
                                  : cache_->slot_offset(static_cast<std::uint32_t>(placement));
        pool_resident += on_host || absent ? 0U : 1U;
        host_resident += on_host ? 1U : 0U;
    }
    run.resident        = pool_resident;
    run.host_routes     = 0; // filled by ensure_split from the routes it just placed
    run.host_leg        = tier_usable && host_resident != 0;

    // P5.2: the three runs of one layer publish back-to-back on one stream, so their table
    // expansions are one launch when NINFER_EXPAND_GROUP is not 0 (the default). Read once - this
    // function runs per layer per run, and std::getenv walks the environment block on this platform.
    static const bool expand_group = [] {
        const char* value = std::getenv("NINFER_EXPAND_GROUP");
        return value == nullptr || std::atoi(value) != 0;
    }();
    if (expand_group) {
        static const bool announced = [] {
            std::fprintf(stderr, "[experts] expand: one launch per layer's three runs "
                                 "(NINFER_EXPAND_GROUP=0 restores per-run launches)\n");
            return true;
        }();
        (void)announced;
    }

    if (run.placement_device == nullptr) {
        run.placement_device   = std::make_unique<DeviceBuffer>(count_ * sizeof(std::uint32_t));
        run.placement_stage[0] = std::make_unique<PinnedHostBuffer>(count_ * sizeof(std::uint32_t));
        run.placement_stage[1] = std::make_unique<PinnedHostBuffer>(count_ * sizeof(std::uint32_t));
    }
    if (run.host_leg) {
        if (run.host_offsets_device == nullptr) {
            run.host_offsets_device = std::make_unique<DeviceBuffer>(count_ * sizeof(std::uint64_t));
            run.host_flags_device   = std::make_unique<DeviceBuffer>(count_ * sizeof(std::int32_t));
        }
    }
    auto& view = mutable_view(index);
    if (run.host_leg) {
        view.host_codes   = host_base + run.host_plane[0];
        view.host_high    = run.host_high_bytes != 0 ? host_base + run.host_plane[1] : nullptr;
        view.host_scales  =
            run.host_scales_bytes != 0 ? host_base + run.host_plane[2] : nullptr;
        view.host_offsets = static_cast<const std::uint64_t*>(run.host_offsets_device->p);
        view.host_flags   = static_cast<const std::int32_t*>(run.host_flags_device->p);
    } else {
        // Leaving last layer's addresses behind would be worse than having none: the kernel would
        // keep reading the tier for a route the pool now expects to own.
        view.host_codes   = nullptr;
        view.host_high    = nullptr;
        view.host_scales  = nullptr;
        view.host_offsets = nullptr;
        view.host_flags   = nullptr;
    }
    // Ledger 294: this run's ring leg. The ring half was fed earlier in this layer (ensure_split,
    // asynchronously, after the set was installed); here only the per-expert table changes, because
    // the half and the pitch are per (layer, bank). The table is CACHE-OWNED and Device-resident:
    // fill_ring_offsets rewrites its host mirror and queues the 4 KiB H2D on the ring's copy stream.
    // ring_wait_ready() then orders the compute stream after it once, at the layer's batch boundary.
    if (ring_layer_active_) {
        const std::uint32_t layer = run.bank / 3U;
        const std::uint32_t bank_in_layer = run.bank % 3U;
        const auto* ring_table = cache_->fill_ring_offsets(layer, bank_in_layer, stream);
        if (ring_table != nullptr) {
            const auto* ring_base = static_cast<const std::byte*>(cache_->ring_base());
            view.ring.codes   = ring_base + run.entry.codes.offset;
            view.ring.high    = run.entry.high.bytes ? ring_base + run.entry.high.offset : nullptr;
            view.ring.scales  = run.entry.scales.bytes ? ring_base + run.entry.scales.offset : nullptr;
            view.ring.offsets = ring_table;
            view.ring.pitch   = cache_->ring_pitch(layer, bank_in_layer);
            view.ring.storage = ConstMemorySpan(cache_->ring_base(),
                                                std::size_t(cache_->ring_bytes()),
                                                cache_->pool().device);
        } else {
            // The feed moved nothing for this bank, so the layer's pool addresses cover every route
            // it has. Publishing 512 absent entries would only add a 4 KiB copy and an event; no
            // ring leg is the honest description and is exactly the pool-only layer.
            view.ring = ExpertRingSource{};
        }
    } else if (view.ring.offsets != nullptr) {
        // A layer that could not take the feed (capture, or a bank layout the ring cannot address)
        // must not leave the previous layer's table naming bytes in a half that was not rewritten.
        view.ring = ExpertRingSource{};
    }

    if (changed) {
        // The publication is one word per expert: 4 bytes x 512 = 2 KiB, which the Device expands
        // into the four tables the GEMM reads. A whole-table copy is cheaper than the bookkeeping a
        // per-row batch would need at this size - and the driver refused the batch form on this
        // platform (cudaMemcpyBatchAsync -> invalid argument, measured here), so the table goes over
        // in one submission per run.
        auto& stage = run.placement_stage[run.placement_stage_next];
        run.placement_stage_next ^= 1;
        std::memcpy(stage->data(), run.placement.data(), count_ * sizeof(std::uint32_t));
        if (!core::try_copy_bytes(run.placement_device->p, stage->data(),
                                  count_ * sizeof(std::uint32_t),
                                  core::TransferDirection::HostToDevice, stream)) {
            throw std::runtime_error(std::string("expert split placement copy: ") +
                                     cudaGetErrorString(cudaGetLastError()));
        }
        if (expand_group) {
            // P5.2: stage this run's expansion arguments; the third publish flushes the layer's three
            // changed runs as one launch (after the changed block). The arguments are the single-run
            // call's, so a flushed batch is bit-identical to the per-run expansions.
            auto& pending = pending_expand_[index];
            pending.run.placements =
                static_cast<const std::uint32_t*>(run.placement_device->p);
            pending.run.pool_slot_bytes = cache_->slot_stride(run.bank);
            pending.run.pool_bias_bytes = cache_->slot_bias(run.bank);
            pending.run.host_slot_bytes = run.host_leg ? host_->stride_of_bank(run.bank) : 0;
            pending.run.host_slot_offsets = run.host_leg ? host_slot_offset_table() : nullptr;
            pending.run.pool_offsets = static_cast<std::uint64_t*>(run.offsets_device->p);
            pending.run.pool_mask    = static_cast<std::int32_t*>(run.mask_device->p);
            pending.run.host_offsets =
                run.host_leg ? static_cast<std::uint64_t*>(run.host_offsets_device->p) : nullptr;
            pending.run.host_flags =
                run.host_leg ? static_cast<std::int32_t*>(run.host_flags_device->p) : nullptr;
            pending.armed = true;
        } else {
            ops::moe_expand_expert_placements(
                static_cast<const std::uint32_t*>(run.placement_device->p),
                static_cast<int>(count_), cache_->slot_stride(run.bank), cache_->slot_bias(run.bank),
                run.host_leg ? host_->stride_of_bank(run.bank) : 0,
                run.host_leg ? host_slot_offset_table() : nullptr,
                static_cast<std::uint64_t*>(run.offsets_device->p),
                static_cast<std::int32_t*>(run.mask_device->p),
                run.host_leg ? static_cast<std::uint64_t*>(run.host_offsets_device->p) : nullptr,
                run.host_leg ? static_cast<std::int32_t*>(run.host_flags_device->p) : nullptr,
                stream);
        }
        run.placement_published = run.placement;
        run.placement_published_once = true;
        publish_calls_ += 1;
        if (decode_step_) {
            ++decode_pubs_;
            decode_entries_ += changed_entries;
        }
        publish_bytes_ += static_cast<std::uint64_t>(count_) * sizeof(std::uint32_t);
        // The batched path's launch error is checked by the flush that issues it.
        if (!expand_group) {
            if (const auto latched = cudaGetLastError(); latched != cudaSuccess) {
                // A placement that did not reach the Device is not a slowdown: the kernels would read
                // the previous layer's table. Refuse it here rather than compute with it.
                throw std::runtime_error(std::string("expert split placement publish: ") +
                                         cudaGetErrorString(latched));
            }
        }
    }
    // P5.2: the third run is the layer's last publication, so every table the layer needs is staged
    // by now - one launch derives all three runs' tables before any kernel reads them.
    if (expand_group && index + 1 == split_.size()) { flush_pending_expands(stream); }

    run.published    = true;
    run.pub_hot      = cache_->hot_generation(run.bank);
    run.pub_step     = cache_->step_generation(run.bank);
    run.pub_prefetch = cache_->prefetch_generation(run.bank);
    run.pub_host_slot   = host_ != nullptr ? host_->bank_slot_generation(run.bank) : 0;
    run.pub_host_layout = host_ != nullptr ? host_->layout_generation() : 0;
    run.pub_placement_host = placement_mode && tier_usable;
    run.pub_ring_active    = ring_layer_active_;
    run.table_hot      = run.pub_hot;
    run.table_step     = run.pub_step;
    run.table_prefetch = run.pub_prefetch;
    // Any explicit publication (in particular a prefill/ring one with placement_mode=false)
    // invalidates the stream-level all-fast cache; the next graph decode refresh re-validates.
    refresh_all_fast_ = false;
}

void ExpertStream::flush_pending_expands(cudaStream_t stream) {
    std::array<ops::ExpertPlacementRun, ops::kExpertPlacementBatchMaxRuns> runs{};
    int run_count = 0;
    for (auto& pending : pending_expand_) {
        if (!pending.armed) { continue; }
        pending.armed = false;
        runs[static_cast<std::size_t>(run_count++)] = pending.run;
    }
    if (run_count == 0) { return; }
    if (decode_step_) { ++decode_expands_; }
    ops::moe_expand_expert_placements_batch(runs.data(), run_count, static_cast<int>(count_),
                                            stream);
    if (const auto latched = cudaGetLastError(); latched != cudaSuccess) {
        // Same contract as the per-run publish: a table that did not reach the Device is a wrong
        // token waiting to happen, not a slowdown.
        throw std::runtime_error(std::string("expert split placement publish: ") +
                                 cudaGetErrorString(latched));
    }
}

// The frozen pool set: this run's seats, taken from the decayed ranking once and held. The pinned
// tier keeps filling whatever the pool does not hold, layer by layer; what the freeze removes is the
// pool's churn, not the second leg.
void ExpertStream::freeze_split(cudaStream_t stream) {
    if (frozen_ || cache_ == nullptr) { return; }
    std::vector<std::uint32_t> ranked(count_);
    std::iota(ranked.begin(), ranked.end(), 0U);
    // P4.6a: on a tier with permanent host seats the seat plan already fixed the partition as
    // "pool holds [0, held), the seats hold the rest", so the pool's set is the id prefix - ranking
    // by heat here would leave experts below `held` that the ranking dropped with neither a pool
    // slot nor a seat (the tier has no dynamic slack left to fill them), and the layer would fall
    // to the CPU-half form. The ranking stays the default on every tier without a seat plan.
    if (!static_host_seats_) {
        std::stable_sort(ranked.begin(), ranked.end(), [&](std::uint32_t a, std::uint32_t b) {
            // V10-14: heat first, the cold-start prior breaking the tie, the id keeping a run reproducible.
            return precedes(a, b, hot_score_, cold_rank_);
        });
    }
    std::vector<ExpertCacheKey> preload;
    for (std::size_t index = 0; index < split_.size(); ++index) {
        const auto bank_seats = std::min<std::size_t>(
            cache_->resident_capacity(split_[index].bank), ranked.size());
        auto& set = split_frozen_[index];
        set.assign(ranked.begin(), ranked.begin() + static_cast<std::ptrdiff_t>(bank_seats));
        (void)cache_->set_resident_experts(split_[index].bank, set,
                                           static_cast<std::uint32_t>(set.size()));
        for (const auto expert : set) {
            preload.push_back(ExpertCacheKey{split_[index].bank, expert});
        }
    }
    // Materialise the whole set before anything publishes it: a mask built from the mapping alone
    // calls an expert resident while the pool still holds whoever used that slot before.
    for (std::uint32_t turn = 0; turn < 256 && !preload.empty(); ++turn) {
        bool unready = false;
        for (std::size_t index = 0; index < split_.size() && !unready; ++index) {
            if (cache_->unready_count(split_[index].bank, split_frozen_[index]) != 0) {
                unready = true;
            }
        }
        if (!unready) { break; }
        cache_->prepare(std::span<const ExpertCacheKey>(preload), stream);
        cache_->wait_for_progress(stream);
    }
    frozen_ = true;
    std::fprintf(stderr,
                 "[freeze] bank=%u state=frozen gate/up/down sets=%zu/%zu/%zu (the pool placement "
                 "is held; the pinned tier keeps serving the rest every layer, and the static host "
                 "stripe stays on the fused form because its quota is one number per bank while "
                 "these three runs have three complement sizes)\n",
                 bank_, split_frozen_[0].size(), split_frozen_[1].size(), split_frozen_[2].size());
    std::fflush(stderr);
}

// P4.2a: the permanent-partition form. The pinned tier already holds, per bank, the profile
// complement (the seat plan seats it at construction and the preheat fills exactly those pages), so
// the pool's fixed set is not a ranking choice any more: it is the complement of what the tier holds.
// Asking the tier - instead of re-ranking here - is what keeps the two halves disjoint and the totals
// at 24,704 pool + 49,024 host seats. Every expert of every run then has exactly one address for the
// rest of the run, so each run publishes one table and the decode never ranks, installs, uploads,
// republishes or reads the route ids back. Prefill keeps today's dynamic path (tier_alias and
// placement_mode are decode-only) and a later prefill re-arms the pivot in ensure_split().
namespace {
// NINFER_HOST_LEG_GRAPH_BATCH: the largest decode batch (columns) the permanent host-leg partition
// serves. The measured form is one token per step, so the default stays 1 and the whole change is
// opt-in. The limit is clamped to kSplitSetUpdateTokens (8) because a wider step is a prefill chunk
// and must keep the upload-turn path (and reset the pivot). It only takes effect with the
// NINFER_HOST_LEG_GRAPH switch on, the same gate the whole-token capture uses.
std::int32_t host_leg_decode_batch_limit() noexcept {
    static const std::int32_t limit = [] {
        const char* graph = std::getenv("NINFER_HOST_LEG_GRAPH");
        if (graph == nullptr || graph[0] == '\0' || graph[0] == '0') { return std::int32_t{1}; }
        const char* value = std::getenv("NINFER_HOST_LEG_GRAPH_BATCH");
        if (value == nullptr || value[0] == '\0') { return std::int32_t{1}; }
        char* end = nullptr;
        const long parsed = std::strtol(value, &end, 10);
        if (end == value || parsed <= 0) { return std::int32_t{1}; }
        return static_cast<std::int32_t>(
            parsed < kSplitSetUpdateTokens ? parsed : kSplitSetUpdateTokens);
    }();
    return limit;
}
} // namespace

bool verify_host_leg_enabled() noexcept {
    // Round 20: default on. Measured on Flash-Next IQ3: the wide-verify upload path re-seats and
    // uploads the host complement every layer (host_exposed 94-104 ms/round) while the mapped
    // host-alias verify form reads the pinned partition directly (60-80 ms/round) and lets the
    // T=1 Finish graph capture. NINFER_VERIFY_HOST_LEG=0/false/off/no opts back out.
    const char* const text = std::getenv("NINFER_VERIFY_HOST_LEG");
    if (text == nullptr || *text == '\0') { return true; }
    std::string lowered(text);
    for (char& ch : lowered) {
        if (ch >= 'A' && ch <= 'Z') { ch = static_cast<char>(ch - 'A' + 'a'); }
    }
    return !(lowered == "0" || lowered == "false" || lowered == "off" || lowered == "no");
}

bool ExpertStream::host_leg_decode(int columns) const noexcept {
  if (draft_block_) { return false; }
  // One token per decode step is the shape this form is measured for. A prefill chunk (or a wider
  // decode step) keeps the upload-turn path, which is also the pivot seam: the pivot happens on the
  // first columns==1 step, after the prefill's last chunk has been announced.
  //
  // P0 (task-57): a wide verify rectangle (or the MTP alignment block) must not take the fixed
  // host-leg partition by default. Its sparse routes hit the PCIe host alias much more often than
  // a single token's top-k, and this branch skips ensure()'s dynamic seat update; measured ~3x
  // decode regression. Refuse >1 column while the verification phase is active; columns==1 draft
  // AR steps and ordinary C=4 decode keep the host-leg path (the latter never sets the flag).
  // task-85: NINFER_VERIFY_HOST_LEG opts wide verification into the static partition so the
  // captured Finish body can read the mapped host alias directly instead of uploading the
  // host-complement experts every layer through the device seat-upload service.
  const bool verification_wide = columns > 1 && ::verification_pass();
  if (verification_wide && !verify_host_leg_enabled()) { return false; }
  // task-57 P0: the fused MTP draft block (extra expert banks 120-122 on q4native) must not use
  // the fixed host-leg partition at all. Its one-token step takes the same host-leg branch that
  // works for the 40 text layers but fails at the first MTP round with 123 banks seated.
  if (::mtp_draft_block()) { return false; }
  //
  // NINFER_HOST_LEG_PREFILL=1 removes that split: the startup pivot publishes one address per
    // expert, so a chunk can read the same partition the decode reads (VRAM seats plus the pinned
    // Host alias) instead of re-streaming the expert bytes through the upload ring. The caller skips
    // ensure() in that mode, so the partition is never re-armed.
    if (columns != 1) {
        const bool prefill_alias =
            std::getenv("NINFER_HOST_LEG_PREFILL") != nullptr && columns > 1 && host_leg_built_;
        const bool graph_batch =
            columns > 1 && columns <= host_leg_decode_batch_limit();
        const bool verify_alias = verification_wide && verify_host_leg_enabled();
        if (!prefill_alias && !graph_batch && !verify_alias) {
            return false;
        }
    }
    if (!static_placement_ || host_leg_refused_ || split_.empty() || count_ == 0) { return false; }
    if (host_ == nullptr || host_->arena_device_base() == nullptr) { return false; }
    if (!host_->static_host_leg_feasible() || !host_->static_seats()) { return false; }
    if (std::getenv("NINFER_SKIP_PLACEMENT") != nullptr) { return false; }
    const char* off = std::getenv("NINFER_HOST_LEG");
    return off == nullptr || off[0] != '0';
}

// Phase A of the pivot: install this stream's fixed pool sets and hand back the complement host
// slots, so the caller can hold them once for the whole run. False = the tier holds a different
// number than the pool can seat, or a routed expert lives on the CPU half; the caller then refuses
// the whole form, because publishing a table that names an address for an expert nothing holds
// would be a lying mask.
bool ExpertStream::pivot_install(std::vector<std::uint32_t>& hold_slots_out) {
    if (host_ == nullptr || split_.empty() || count_ == 0) { return false; }
    std::vector<std::uint32_t> host_slot(count_, HostExpertResidency::kAbsentSlot);
    std::uint64_t pool_experts = 0;
    std::uint64_t host_experts = 0;
    std::uint64_t uploads = 0;
    for (std::size_t index = 0; index < split_.size(); ++index) {
        const auto bank  = split_[index].bank;
        const auto seats = std::min<std::size_t>(cache_->resident_capacity(bank),
                                                 static_cast<std::size_t>(count_));
        host_->snapshot_slots(bank, host_slot);
        // NINFER_PREFILL_HOST_FULL fills every expert of every bank into the pinned arena, so
        // snapshot_slots() names the pool core as well as the plan complement. Only the installed
        // seat plan's complement belongs to the host leg: the core must stay in the pool, otherwise
        // pivot_install() sees all 256 host-held experts and refuses ("tier holds 0 ...").
        std::vector<std::uint8_t> plan_seat;
        if (host_->seat_plan_installed()) {
            plan_seat.assign(static_cast<std::size_t>(count_), 0);
            for (const auto expert : host_->static_seat_experts(bank)) {
                if (expert < plan_seat.size()) { plan_seat[expert] = 1; }
            }
        }
        auto& set = static_set_[index];
        set.clear();
        set.reserve(seats);
        std::uint32_t held = 0;
        for (std::uint32_t expert = 0; expert < static_cast<std::uint32_t>(count_); ++expert) {
            const bool on_host = host_slot[expert] != HostExpertResidency::kAbsentSlot &&
                                 (plan_seat.empty() ||
                                  (expert < plan_seat.size() && plan_seat[expert] != 0));
            if (!on_host) {
                set.push_back(expert);
            } else {
                ++held;
                hold_slots_out.push_back(host_slot[expert]);
            }
        }
        if (set.size() != seats) {
            std::fprintf(stderr,
                         "[pivot] bank=%u refused: the tier holds %u experts but the pool has %zu "
                         "seats (the seat plan must seat exactly the profile complement: "
                         "NINFER_HOST_STATIC_SEATS=1 NINFER_EXPERT_PROFILE=...)\n",
                         bank, static_cast<unsigned>(count_) - held, seats);
            std::fflush(stderr);
            return false;
        }
        // The CPU half's experts keep no pool seat even when the prefix names them; a partition that
        // cannot address one of them must refuse rather than publish a table with a hole.
        if (!split_cpu_only_[index].empty()) {
            for (const auto expert : set) {
                if (split_cpu_only_[index][expert] != 0) {
                    std::fprintf(stderr, "[pivot] bank=%u refused: expert %u lives on the CPU half\n",
                                 bank, expert);
                    std::fflush(stderr);
                    return false;
                }
            }
        }
        (void)cache_->set_resident_experts(bank, set, static_cast<std::uint32_t>(set.size()));
        pool_experts += set.size();
        host_experts += held;
        for (const auto expert : set) {
            if (!cache_->offset(ExpertCacheKey{bank, expert}).has_value()) { ++uploads; }
        }
    }
    host_leg_pool_    = pool_experts;
    host_leg_host_    = host_experts;
    host_leg_uploads_ = uploads;
    return true;
}

void ExpertStream::pivot_publish(cudaStream_t stream) {
    for (std::size_t index = 0; index < split_.size(); ++index) {
        publish_split_run(index, stream, true);
    }
    flush_pending_expands(stream);
}

bool ExpertStream::pivot_partition(cudaStream_t stream) {
    std::lock_guard<std::mutex> guard(g_pivot_mutex);
    auto& registered = pivot_streams();
    // task-57: the fused MTP draft block keeps the split path (see draft_block()/
    // mark_draft_block()); it is excluded from the permanent host-leg partition and its pivot
    // publication (its extra banks 120-122 have no text-layer seat mapping).
    std::vector<ExpertStream*> streams;
    streams.reserve(registered.size());
    for (auto* s : registered) {
        if (!s->draft_block()) { streams.push_back(s); }
    }
    if (streams.empty() || cache_ == nullptr || host_ == nullptr) { return false; }
    if (!host_->static_host_leg_feasible() || !host_->static_seats()) { return false; }
    const auto owner = static_cast<const void*>(cache_);
    if (pivot_state() == 2 && pivot_owner() == owner) {
        // The fast path must verify that the permanent partition is still intact: a cache
        // operation after the install (e.g. place_window when decode_pinned was left false) can
        // evict the installed sets, and pivot_state()==2 alone does not prove the tables still
        // name them. On a violation refuse the host-leg form for every stream (dynamic fallback).
        bool intact = true;
        for (auto* s : streams) {
            for (std::size_t index = 0; index < s->split_.size() && intact; ++index) {
                const auto bank = s->split_[index].bank;
                for (const auto e : s->static_set_[index]) {
                    if (!s->cache_->expert_slot(bank, e).has_value()) { intact = false; break; }
                }
                if (intact && s->split_[index].placement_published_once) {
                    for (std::uint32_t e = 0; e < s->count_; ++e) {
                        if (s->split_[index].placement_published.size() <= e ||
                            s->split_[index].placement_published[e] ==
                                ops::kExpertPlacementAbsent) {
                            intact = false;
                            break;
                        }
                    }
                }
            }
            if (!intact) { break; }
        }
        if (intact) { return true; }
        for (auto* s : streams) { s->host_leg_refused_ = true; }
        std::fprintf(stderr,
                     "[pivot] permanent partition no longer intact; refusing the host-leg form\n");
        std::fflush(stderr);
        return false;
    }
    // task-57 P0d: pivot_install() rewrites every bank's resident set and slot table. Drain any
    // upload turns left by the prefill (including the fused MTP draft block's extra banks, which
    // are not part of this pivot) and wait for their copies to land before touching the cache.
    // Without this a still-in-flight upload can write an old owner's bytes into a slot that the
    // pivot has just reassigned; observed as a rare MTP warmup cudaErrorLaunchFailure right after
    // the first post-prefill pivot. `wait_for_progress` orders the upload turns on this stream;
    // the synchronize is what actually keeps the host from mutating the tables while they land.
    cache_->wait_for_progress(stream);
    if (cudaStreamSynchronize(stream) != cudaSuccess) { return false; }
    // Install the permanent partition with decode residency pinned and the windows settled home.
    // The host-leg early return in ensure_split skips the normal decode-side settle, so at a
    // post-prefill pivot decode_pinned is still false and the windows are not home;
    // set_resident_experts would then run place_window() for every bank, and its eviction of
    // other banks' windows undoes the installs pivot_install just made. Doing it here (before
    // pivot_install) covers every caller: ensure_split, pivot_experts_for_decode, the startup
    // pivot and repivot / pool resize.
    cache_->set_decode_residency(true);
    (void)cache_->settle_home_windows();
    pivot_state() = 0;
    pivot_owner() = owner;
    const auto began = std::chrono::steady_clock::now();
    for (auto* s : registered) {
        s->host_leg_refused_ = false;
        s->host_leg_built_   = false;
    }
    std::vector<std::vector<std::uint32_t>> holds(streams.size());
    std::uint64_t pool = 0;
    std::uint64_t host = 0;
    std::uint64_t uploads = 0;
    for (std::size_t i = 0; i < streams.size(); ++i) {
        auto* s = streams[i];
        if (s->cache_ != cache_) {
            std::fprintf(stderr, "[pivot] refused: the registered streams belong to another model\n");
            std::fflush(stderr);
            for (auto* other : streams) { other->host_leg_refused_ = true; }
            return false;
        }
        holds[i].clear();
        if (!s->pivot_install(holds[i])) {
            for (auto* other : streams) { other->host_leg_refused_ = true; }
            std::fflush(stderr);
            return false;
        }
        pool += s->host_leg_pool_;
        host += s->host_leg_host_;
    uploads += s->host_leg_uploads_;
    }
    // Every expert the pivot installed must own a pool slot after the whole install loop; earlier
    // banks used to be wiped by later banks' place_window calls.
    for (auto* s : streams) {
        for (std::size_t index = 0; index < s->split_.size(); ++index) {
            const auto bank = s->split_[index].bank;
            for (const auto e : s->static_set_[index]) {
                if (!s->cache_->expert_slot(bank, e).has_value()) {
                    std::fprintf(stderr,
                                 "[pivot] refused: installed partition lost bank=%u expert=%u\n",
                                 bank, e);
                    std::fflush(stderr);
                    for (auto* other : streams) { other->host_leg_refused_ = true; }
                    return false;
                }
            }
        }
    }
    // One rotation for the whole model: from here on the complement pages are held, so no claim can
    // move the expert behind a published host slot. Prefill's holds are cleared; decode's are not.
    host_->begin_layer();
    for (const auto& hold : holds) {
        if (!hold.empty()) { host_->hold_slots(std::span<const std::uint32_t>(hold)); }
    }
    const auto installed = std::chrono::steady_clock::now();
    // Phase B: materialise the pool sets once. This is the only upload of the decode partition and
    // the only place the pivot can stall on the expert source (SSD for its cold part).
    std::vector<ExpertCacheKey> preload;
    for (auto* s : streams) {
        for (std::size_t index = 0; index < s->split_.size(); ++index) {
            const auto bank = s->split_[index].bank;
            for (const auto expert : s->static_set_[index]) {
                const ExpertCacheKey key{bank, expert};
                if (!s->cache_->offset(key).has_value()) { preload.push_back(key); }
            }
        }
    }
    std::uint64_t upload_bytes = 0;
    for (const auto& key : preload) { upload_bytes += cache_->slot_stride(key.bank); }
    constexpr std::size_t kPivotBatch = 256;
    for (std::size_t off = 0; off < preload.size(); off += kPivotBatch) {
        const auto count = std::min(kPivotBatch, preload.size() - off);
        cache_->prepare(std::span<const ExpertCacheKey>(preload).subspan(off, count), stream);
        // The pipeline holds one turn's copies; let it land before the next batch so the waits below
        // stay bounded by the pipeline depth, not by the batch count.
        cache_->wait_for_progress(stream);
    }
    bool ready = true;
    for (std::uint32_t turn = 0; turn < 4096; ++turn) {
        ready = true;
        for (auto* s : streams) {
            for (std::size_t index = 0; index < s->split_.size(); ++index) {
                if (s->cache_->unready_count(s->split_[index].bank, s->static_set_[index]) != 0) {
                    ready = false;
                }
            }
        }
        if (ready) { break; }
        cache_->wait_for_progress(stream);
    }
    const auto materialised = std::chrono::steady_clock::now();
    if (!ready) {
        std::fprintf(stderr, "[pivot] refused: not every pool expert materialised\n");
        std::fflush(stderr);
        for (auto* other : streams) { other->host_leg_refused_ = true; }
        return false;
    }
    // Phase C: one table per run for the rest of the run.
    for (auto* s : streams) { s->pivot_publish(stream); }
    // After publication every expert of every run must name an address (pool seat or host page);
    // an absent entry is a hole the kernels would read at offset 0.
    for (auto* s : streams) {
        for (std::size_t index = 0; index < s->split_.size(); ++index) {
            const auto& published = s->split_[index].placement_published;
            for (std::uint32_t e = 0; e < s->count_; ++e) {
                if (published.size() <= e || published[e] == ops::kExpertPlacementAbsent) {
                    std::fprintf(stderr,
                                 "[pivot] refused: published table has an absent expert bank=%u "
                                 "expert=%u\n",
                                 s->split_[index].bank, e);
                    std::fflush(stderr);
                    for (auto* other : streams) { other->host_leg_refused_ = true; }
                    return false;
                }
            }
        }
    }
    for (auto* s : streams) { s->host_leg_built_ = true; }
    pivot_state() = 2;
    const auto published = std::chrono::steady_clock::now();
    const auto millis = [](auto from, auto to) {
        return std::chrono::duration<double, std::milli>(to - from).count();
    };
    std::fprintf(stderr,
                 "[pivot] streams=%zu pool=%llu host=%llu uploads=%zu (%.1f MB) install=%.1f ms "
                 "materialise=%.1f ms publish=%.1f ms total=%.1f ms\n",
                 streams.size(), static_cast<unsigned long long>(pool),
                 static_cast<unsigned long long>(host),
                 static_cast<std::size_t>(preload.size()),
                 static_cast<double>(upload_bytes) / (1024.0 * 1024.0), millis(began, installed),
                 millis(installed, materialised), millis(materialised, published),
                 millis(began, published));
    std::fflush(stderr);
    return true;
}

// P4.2b: the request path's prefill->decode hand-off. The pivot itself is the ordinary one: it
// installs every attached stream's fixed pool set from the tier complement, holds the complement,
// materialises the pool once and publishes one table per run. Doing it here means the first decode
// step finds pivot_state()==2 and pays nothing.
bool pivot_experts_for_decode(cudaStream_t stream) {
    const char* placement = std::getenv("NINFER_STATIC_PLACEMENT");
    if (placement == nullptr || *placement == '\0' || std::strtol(placement, nullptr, 10) == 0) {
        return false;
    }
    auto& streams = pivot_streams();
    if (streams.empty()) { return false; }
    return streams.front()->pivot_partition(stream);
}
bool repivot_experts_for_decode(cudaStream_t stream) {
    ExpertStream::pivot_reset();
    return pivot_experts_for_decode(stream);
}
void ExpertStream::refresh_host_static_mode() noexcept {
    static_host_seats_ = host_ != nullptr && host_->static_seats();
    host_leg_refused_ = false;
    for (auto& set : static_set_) { set.clear(); }
    pivot_reset();
}

void ExpertStream::pivot_reset() noexcept {
    std::lock_guard<std::mutex> guard(g_pivot_mutex);
    pivot_state() = 0;
    pivot_owner() = nullptr;
}

bool ExpertStream::prefill_segment_masks(const void* host_ids, std::int32_t top_k,
                                         std::int32_t tokens, std::vector<std::int32_t>& mask_a,
                                         std::vector<std::int32_t>& mask_b) {
    const bool verification_wide = ::verification_pass() && tokens > 1;
    static const bool on = [] {
        const char* value = std::getenv("NINFER_PREFILL_SEGMENTED");
        return value != nullptr && value[0] != '\0' && value[0] != '0';
    }();
    if (!on || cache_ == nullptr || split_.empty() || host_ids == nullptr ||
        (tokens <= kSplitSetUpdateTokens && !verification_wide)) {
        return false;
    }
    // Only the host-alias prefill form guarantees every wanted expert stays addressable after
    // ensure (the pool's complement is served by the mapped tier); without it the second masked
    // pass would read an address the publication never offered.
    if (std::getenv("NINFER_PREFILL_HOST_ALIAS") == nullptr || host_ == nullptr ||
        host_->arena_device_base() == nullptr) {
        return false;
    }
    const std::size_t values = static_cast<std::size_t>(top_k) * static_cast<std::size_t>(tokens);
    const auto* ids = static_cast<const std::int32_t*>(host_ids);
    std::vector<std::uint8_t> in(static_cast<std::size_t>(count_), 0);
    for (std::size_t i = 0; i < values; ++i) {
        const auto expert = ids[i];
        if (expert >= 0 && expert < count_) { in[static_cast<std::size_t>(expert)] = 1; }
    }
    std::size_t distinct = 0;
    for (const auto flag : in) { distinct += flag != 0 ? 1U : 0U; }
    if (distinct == 0) { return false; }
    // Only split when the bank's own capacity covers the wanted set; a smaller capacity would
    // make set_resident_experts call place_window and possibly move a neighbour's slots while
    // mask A's GEMM reads them. (seat_count() is 0 for this pool layout; resident_capacity(bank)
    // is the 188 seats per bank the install really sees.)
    for (std::size_t index = 0; index < split_.size(); ++index) {
        if (distinct > cache_->resident_capacity(split_[index].bank)) { return false; }
    }
    mask_a.assign(static_cast<std::size_t>(count_), 0);
    mask_b.assign(static_cast<std::size_t>(count_), 0);
    std::size_t held = 0, uploading = 0;
    for (std::uint32_t expert = 0; expert < count_; ++expert) {
        if (in[expert] == 0) { continue; }
        bool resident = true;
        for (std::size_t index = 0; index < split_.size(); ++index) {
            if (!cache_->expert_slot(split_[index].bank, expert).has_value()) {
                resident = false;
                break;
            }
        }
        if (resident) {
            mask_a[expert] = 1;
            ++held;
        } else {
            mask_b[expert] = 1;
            ++uploading;
        }
    }
    return held != 0 && uploading != 0;
}

namespace {

// NINFER_PREFILL_HOST_STAGE arena: one reusable device scratch per host thread. A layer's copies
// are queued on the compute stream before the routed GEMM and the next layer reuses the same
// region on that same stream, so the stream order is the lifetime boundary. The table buffers are
// one per run (three runs at most) and hold scratch offsets for host-flagged experts.
struct PrefillHostStageArena {
    void* device              = nullptr;
    std::size_t capacity      = 0;
    std::uint64_t* tables_dev = nullptr;
    std::uint64_t* tables_host = nullptr;
    bool refused              = false;
    // task-77: a free-VRAM budget denial is transient. next_retry_ms gates the next
    // cudaMemGetInfo/cudaMalloc attempt (0 = ready now); last_denied_log_ms throttles the
    // denial log. refused stays reserved for process-budget/table allocation failures.
    std::uint64_t next_retry_ms     = 0;
    std::uint64_t last_denied_log_ms = 0;
};

constexpr std::size_t kPrefillStageTableSlots = 1024;

PrefillHostStageArena& prefill_host_stage_arena() {
    static thread_local PrefillHostStageArena arena;
    return arena;
}

// Process-wide cap across per-thread arenas. Prefill runs on the engine worker thread today, so
// the normal case is one arena; the cap is the guard that keeps a future second execution thread
// (or a second engine instance) from multiplying the persistent ~248 MiB reservation.
std::atomic<std::size_t> g_prefill_stage_reserved_bytes{0};

std::uint64_t prefill_stage_env_mib(const char* name, std::uint64_t fallback) {
    const char* value = std::getenv(name);
    if (value == nullptr || *value == '\0') { return fallback; }
    char* end = nullptr;
    const long long parsed = std::strtoll(value, &end, 10);
    if (end == value || parsed < 0) { return fallback; }
    return static_cast<std::uint64_t>(parsed);
}

void prefill_stage_note_limits() {
    const std::uint64_t budget_mib = prefill_stage_env_mib("NINFER_PREFILL_HOST_STAGE_BUDGET_MIB", 384);
    // WDDM low band is 850 MiB by default; keep a 128 MiB margin above it after the arena is
    // allocated, so the staging arena can never be the allocation that pushes free to the low band.
    const std::uint64_t reserve_mib =
        prefill_stage_env_mib("NINFER_PREFILL_HOST_STAGE_RESERVE_MIB", 978);
    ninfer::mutate_prefill_stage_observation([&](ninfer::PrefillStageObservation& obs) {
        obs.budget_bytes = budget_mib << 20;
        obs.reserve_mib = reserve_mib;
    });
}

void prefill_stage_refuse(const char* status, const std::string& reason, const char* log_tag = nullptr) {
    ninfer::mutate_prefill_stage_observation([&](ninfer::PrefillStageObservation& obs) {
        obs.status = status;
        obs.reason = reason;
        if (std::string(status) == "refused") { ++obs.refused; }
        if (std::string(status) == "budget-denied") { ++obs.budget_denied; }
    });
    if (log_tag != nullptr) {
        std::fprintf(stderr, "[stage] prefill host staging %s: %s - staying on host alias\n",
                     log_tag, reason.c_str());
        std::fflush(stderr);
    }
}

std::size_t prefill_stage_align(std::size_t bytes) {
    return (bytes + 127U) & ~std::size_t{127U};
}

std::uint64_t prefill_stage_now_ms() {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

bool prefill_host_stage_ensure(PrefillHostStageArena& arena, std::size_t need,
                               cudaStream_t stream, bool exact_capacity = false) {
    if (arena.refused) { return false; }
    if (arena.device == nullptr || arena.capacity < need) {
        const std::uint64_t now_ms = prefill_stage_now_ms();
        // task-77: a free-VRAM budget denial is transient; retry after a bounded cooldown
        // instead of setting arena.refused for the lifetime of the worker thread. Layers whose
        // routed host set still fits the existing arena keep using it (this branch is only
        // reached when the current layer needs more than arena.capacity), so a single wide
        // layer falls back to the host alias while the arena stays warm for the rest.
        if (!ninfer::prefill_staging::retry_ready(now_ms, arena.next_retry_ms)) { return false; }
        // The first call passes the worst-case size over every host-flagged expert of every run,
        // so the arena is allocated once; the exact form adds slack (default 32 MiB) so a
        // routine worst case growth (static-seat replan moved the live need 200 -> 208 MiB) does
        // not force a reallocation at a low-free moment. The non-exact form keeps its legacy
        // 25% / 64 MiB headroom.
        const std::uint64_t budget_mib =
            prefill_stage_env_mib("NINFER_PREFILL_HOST_STAGE_BUDGET_MIB", 384);
        const std::uint64_t reserve_mib =
            prefill_stage_env_mib("NINFER_PREFILL_HOST_STAGE_RESERVE_MIB", 978);
        const std::uint64_t retry_ms = prefill_stage_env_mib(
            "NINFER_PREFILL_HOST_STAGE_RETRY_MS", ninfer::prefill_staging::kDefaultRetryMs);
        const std::uint64_t slack_mib = prefill_stage_env_mib(
            "NINFER_PREFILL_HOST_STAGE_SLACK_MIB", ninfer::prefill_staging::kDefaultSlackMiB);
        const std::uint64_t slack_pct =
            prefill_stage_env_mib("NINFER_PREFILL_HOST_STAGE_SLACK_PCT", 0);
        const std::size_t budget_bytes =
            budget_mib == 0 ? 0 : static_cast<std::size_t>(budget_mib << 20);
        const std::size_t reserve_bytes = static_cast<std::size_t>(reserve_mib << 20);
        std::size_t capacity = 0;
        if (exact_capacity) {
            const std::size_t slack =
                ninfer::prefill_staging::slack_bytes(need, slack_mib, slack_pct);
            capacity = ninfer::prefill_staging::arena_capacity(need, slack, budget_bytes);
        } else {
            const std::size_t want =
                std::max<std::size_t>(need + need / 4, std::size_t{64} << 20);
            capacity = ninfer::prefill_staging::arena_capacity(want, 0, budget_bytes);
        }
        prefill_stage_note_limits();
        if (capacity == 0) {
            arena.refused = true;
            prefill_stage_refuse(
                "budget-denied",
                "process staging budget " + std::to_string(budget_mib) + " MiB exceeded (need " +
                    std::to_string((need + 1048575) >> 20) + " MiB)",
                "budget denied");
            return false;
        }
        const std::size_t used = g_prefill_stage_reserved_bytes.load(std::memory_order_acquire);
        if (!ninfer::prefill_staging::budget_allows_replacement(used, arena.capacity, capacity,
                                                                budget_bytes)) {
            arena.refused = true;
            const std::size_t own = arena.capacity > used ? used : arena.capacity;
            prefill_stage_refuse(
                "budget-denied",
                "process staging budget " + std::to_string(budget_mib) + " MiB exceeded (used " +
                    std::to_string((used - own) >> 20) + " MiB, need " +
                    std::to_string((capacity + 1048575) >> 20) + " MiB)",
                "budget denied");
            return false;
        }
        std::size_t free_bytes = 0, total_bytes = 0;
        const cudaError_t info_status = cudaMemGetInfo(&free_bytes, &total_bytes);
        if (info_status == cudaSuccess &&
            !ninfer::prefill_staging::free_allows(free_bytes, capacity, reserve_bytes)) {
            // task-77: do not free the existing arena before the new capacity is affordable.
            // Keep it valid for layers that still fit and retry the grow after retry_ms.
            arena.next_retry_ms = ninfer::prefill_staging::next_retry_at(now_ms, retry_ms);
            const bool log_due = ninfer::prefill_staging::denied_log_due(
                now_ms, arena.last_denied_log_ms, retry_ms);
            prefill_stage_refuse(
                "budget-denied",
                "free VRAM " + std::to_string(free_bytes >> 20) + " MiB below arena " +
                    std::to_string((capacity + 1048575) >> 20) + " MiB + reserve " +
                    std::to_string(reserve_mib) + " MiB (retry in " +
                    std::to_string(retry_ms) + " ms)",
                log_due ? "budget denied" : nullptr);
            if (log_due) { arena.last_denied_log_ms = now_ms; }
            return false;
        }
        // Allocate the replacement while the old buffer is still live; swap only after the
        // allocation succeeded. A failure keeps the old arena usable and retries later.
        void* new_device = nullptr;
        if (cudaMalloc(&new_device, capacity) != cudaSuccess) {
            (void)cudaGetLastError();
            arena.next_retry_ms = ninfer::prefill_staging::next_retry_at(now_ms, retry_ms);
            const bool log_due = ninfer::prefill_staging::denied_log_due(
                now_ms, arena.last_denied_log_ms, retry_ms);
            prefill_stage_refuse(
                "refused",
                "cudaMalloc " + std::to_string((capacity + 1048575) >> 20) +
                    " MiB failed (retry in " + std::to_string(retry_ms) + " ms)",
                log_due ? "refused" : nullptr);
            if (log_due) { arena.last_denied_log_ms = now_ms; }
            return false;
        }
        if (arena.device != nullptr) {
            // A previous layer's GEMM/copies may still read the old region; growth is rare
            // (first layer or a static-seat replan), so drain the stream before replacing it.
            (void)cudaStreamSynchronize(stream);
            (void)cudaFree(arena.device);
            g_prefill_stage_reserved_bytes.fetch_sub(arena.capacity, std::memory_order_acq_rel);
        }
        arena.device = new_device;
        arena.capacity = capacity;
        arena.next_retry_ms = 0;
        arena.last_denied_log_ms = 0;
        g_prefill_stage_reserved_bytes.fetch_add(capacity, std::memory_order_acq_rel);
        ninfer::mutate_prefill_stage_observation([&](ninfer::PrefillStageObservation& obs) {
            obs.arena_bytes = capacity;
            if (obs.peak_arena_bytes < capacity) { obs.peak_arena_bytes = capacity; }
        });
        std::fprintf(stderr, "[stage] prefill host staging arena on: %.0f MiB\n",
                     static_cast<double>(capacity) / 1048576.0);
        std::fflush(stderr);
    }
    if (arena.tables_dev == nullptr) {
        if (cudaMalloc(reinterpret_cast<void**>(&arena.tables_dev),
                       kPrefillStageTableSlots * 3U * sizeof(std::uint64_t)) != cudaSuccess ||
            cudaMallocHost(reinterpret_cast<void**>(&arena.tables_host),
                           kPrefillStageTableSlots * 3U * sizeof(std::uint64_t)) != cudaSuccess) {
            (void)cudaGetLastError();
            if (arena.tables_dev != nullptr) {
                (void)cudaFree(arena.tables_dev);
                arena.tables_dev = nullptr;
            }
            if (arena.tables_host != nullptr) {
                (void)cudaFreeHost(arena.tables_host);
                arena.tables_host = nullptr;
            }
            arena.refused = true;
            prefill_stage_refuse("refused", "staging offset tables allocation failed");
            return false;
        }
        std::memset(arena.tables_host, 0,
                    kPrefillStageTableSlots * 3U * sizeof(std::uint64_t));
    }
    return true;
}

} // namespace

void ExpertStream::stage_prefill_host_layer(const std::int32_t* route_ids, std::size_t values,
                                            cudaStream_t stream) {
    static const int mode = [] {
        const char* value = std::getenv("NINFER_PREFILL_HOST_STAGE");
        if (value == nullptr || value[0] == '\0') { return 0; }
        if (std::strcmp(value, "auto") == 0) { return 2; }
        return value[0] != '0' ? 1 : 0;
    }();
    static const bool announced = [] {
        ninfer::mutate_prefill_stage_observation([&](ninfer::PrefillStageObservation& obs) {
            obs.env_mode = mode == 1 ? "on" : mode == 2 ? "auto" : "off";
            obs.enabled = mode != 0;
            obs.status = mode != 0 ? "active" : "disabled";
            obs.reason = mode == 0 ? "NINFER_PREFILL_HOST_STAGE is off" : "";
        });
        prefill_stage_note_limits();
        return true;
    }();
    static_cast<void>(announced);
    if (mode == 0 || !split_banks_ || host_ == nullptr || host_->arena_device_base() == nullptr ||
        split_.size() != 3 || count_ == 0 || count_ > kPrefillStageTableSlots) {
        return;
    }
    if (std::getenv("NINFER_PREFILL_SEGMENTED") != nullptr) { return; }
    auto& arena = prefill_host_stage_arena();
    if (arena.refused) { return; }
    if (route_ids == nullptr || values == 0) { return; }
    // Only the host-resident experts THIS layer actually routes to need a copy. The host tier
    // holds every expert of every bank (and every non-seat expert is flagged host), so staging the
    // full flagged set would copy ~114 experts per run per layer even on a prompt whose routes
    // fit the pool entirely (synthetic narrow prompts went from 0.62s to ~1.0s per chunk that
    // way). The routed set is the exact working set the GEMM will read.
    std::vector<std::uint8_t> routed_here(static_cast<std::size_t>(count_), 0);
    for (std::size_t i = 0; i < values; ++i) {
        const auto expert = static_cast<std::uint32_t>(route_ids[i]);
        if (expert < count_) { routed_here[expert] = 1; }
    }

    struct RunPlan {
        bool active            = false;
        std::size_t host_count = 0;
        std::size_t host_all   = 0;
        std::size_t stride     = 0;
        std::size_t region_off = 0;
        std::uint64_t entry_bytes = 0;
        std::uint64_t plane_off[3] = {};
        bool has_high          = false;
        bool has_scales        = false;
    };
    RunPlan plans[3];
    std::size_t total_bytes = 0;
    std::size_t worst_bytes = 0;
    const auto slot_offsets = host_->slot_offsets();
    const std::uint32_t slot_capacity = host_->slot_capacity();

    for (std::size_t i = 0; i < split_.size(); ++i) {
        auto& run  = split_[i];
        auto& view = mutable_view(i);
        if (!run.host_leg || view.host_flags == nullptr || view.host_codes == nullptr ||
            run.host_flags.size() != count_ || run.host_slots.size() != count_) {
            continue;
        }
        HostExpertResidency::SlotPlane planes[6];
        std::uint64_t entry_bytes = 0;
        if (!host_->plane_offsets(run.bank, planes, entry_bytes) || entry_bytes == 0) {
            continue;
        }
        std::size_t host_count = 0;
        std::size_t host_all = 0;
        bool valid = true;
        for (std::uint32_t e = 0; e < count_; ++e) {
            if (run.host_flags[e] == 0) { continue; }
            const std::uint32_t slot = run.host_slots[e];
            if (slot >= slot_capacity || slot >= slot_offsets.size()) {
                valid = false;
                break;
            }
            ++host_all;
            if (routed_here[e] != 0) { ++host_count; }
        }
        if (!valid) { continue; }
        if (host_all == 0) { continue; }
        const std::size_t stride = prefill_stage_align(static_cast<std::size_t>(entry_bytes));
        worst_bytes += host_all * stride;
        if (host_count == 0) { continue; }
        RunPlan& plan = plans[i];
        plan.active       = true;
        plan.host_count   = host_count;
        plan.host_all     = host_all;
        plan.entry_bytes  = entry_bytes;
        plan.stride       = stride;
        plan.region_off   = total_bytes;
        total_bytes += host_count * plan.stride;
        for (std::size_t k = 0; k < 3; ++k) { plan.plane_off[k] = planes[k].offset; }
        plan.has_high   = view.host_high != nullptr;
        plan.has_scales = view.host_scales != nullptr;
    }
    if (total_bytes == 0) { return; }
    if (!prefill_host_stage_ensure(arena, std::max(total_bytes, worst_bytes), stream,
                                   /*exact_capacity=*/true)) {
        return;
    }

    std::byte* const host_base = host_->host_arena_base();
    std::vector<std::uint64_t> table(static_cast<std::size_t>(count_), 0);
    bool ok = true;
    for (std::size_t i = 0; i < split_.size() && ok; ++i) {
        RunPlan& plan = plans[i];
        if (!plan.active) { continue; }
        auto& run = split_[i];
        std::byte* const scratch =
            static_cast<std::byte*>(arena.device) + plan.region_off;
        std::uint64_t* const table_host = arena.tables_host + i * kPrefillStageTableSlots;
        std::uint64_t* const table_dev =
            arena.tables_dev + i * kPrefillStageTableSlots;
        std::fill(table.begin(), table.end(), std::uint64_t{0});
        std::size_t k = 0;
        for (std::uint32_t e = 0; e < count_; ++e) {
            if (run.host_flags[e] == 0 || routed_here[e] == 0) { continue; }
            const std::uint32_t slot = run.host_slots[e];
            const std::uint64_t old_off = slot_offsets[slot];
            void* const dst = scratch + k * plan.stride;
            const void* const src = host_base + old_off;
            if (cudaMemcpyAsync(dst, src, static_cast<std::size_t>(plan.entry_bytes),
                                cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                (void)cudaGetLastError();
                ok = false;
                break;
            }
            table[e] = static_cast<std::uint64_t>(k) * plan.stride;
            ++k;
        }
        if (!ok) { break; }
        std::memcpy(table_host, table.data(), table.size() * sizeof(std::uint64_t));
        if (cudaMemcpyAsync(table_dev, table_host, table.size() * sizeof(std::uint64_t),
                            cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            (void)cudaGetLastError();
            ok = false;
        }
    }
    if (!ok) {
        static thread_local bool warned = false;
        if (!warned) {
            warned = true;
            std::fprintf(stderr,
                         "[stage] prefill host staging copy failed - staying on host alias\n");
            std::fflush(stderr);
        }
        return;
    }

    std::size_t experts_staged = 0;
    for (std::size_t i = 0; i < split_.size(); ++i) {
        RunPlan& plan = plans[i];
        if (!plan.active) { continue; }
        auto& view = mutable_view(i);
        std::byte* const scratch =
            static_cast<std::byte*>(arena.device) + plan.region_off;
        view.host_codes = scratch + plan.plane_off[0];
        if (plan.has_high) { view.host_high = scratch + plan.plane_off[1]; }
        if (plan.has_scales) { view.host_scales = scratch + plan.plane_off[2]; }
        view.host_offsets = arena.tables_dev + i * kPrefillStageTableSlots;
        experts_staged += plan.host_count;
    }

    static thread_local std::uint64_t calls = 0;
    static thread_local std::uint64_t bytes = 0;
    static thread_local std::uint64_t experts = 0;
    ++calls;
    bytes += total_bytes;
    experts += experts_staged;
    ninfer::mutate_prefill_stage_observation([&](ninfer::PrefillStageObservation& obs) {
        obs.enabled = true;
        obs.status = "active";
        obs.reason.clear();
        obs.staged_bytes_total += total_bytes;
        obs.staged_experts_total += experts_staged;
        obs.last_bytes = total_bytes;
        obs.last_experts = experts_staged;
        ++obs.layers;
        std::size_t runs = 0;
        for (const auto& plan : plans) { if (plan.active) { ++runs; } }
        obs.copies += experts_staged + runs; // entry copies + one offset-table copy per active run
    });
    if (calls % 40 == 0) {
        std::fprintf(stderr,
                     "[stage] prefill host staged: %.1f MiB/layer, %.1f host experts/layer\n",
                     static_cast<double>(bytes) / 40.0 / 1048576.0,
                     static_cast<double>(experts) / 40.0);
        std::fflush(stderr);
        bytes = 0;
        experts = 0;
    }
}

bool ExpertStream::ensure_split(const void* device_ids, std::int32_t top_k, std::int32_t tokens,
                                cudaStream_t stream, const std::int32_t* host_ids,
                                std::uint32_t adaptive_count_weight) {
    // task-108: fine-grained phase0 probe, enabled only by NINFER_ENSURE_SPLIT (same switch as the
    // [spl] probe). Zero default overhead: constructor/marks/destructor read no clock when off.
    // Buckets: entry setup (validation/wide flags/decode_step/legacy env) -> seat partition +
    // pivot_reset/static-set clear -> capacity/ring/window/gh1 -> host_leg/pinned/freeze paths ->
    // route ids setup/D2H-or-host_ids -> route validation + adaptive/prefill count (fused loop) ->
    // rest of ensure_split (layout/fill/install/upload/tail).
    struct Phase0Probe {
        bool on = [] {
            static const bool v = std::getenv("NINFER_ENSURE_SPLIT") != nullptr;
            return v;
        }();
        using Clock = std::chrono::steady_clock;
        Clock::time_point t0{}, tl{};
        double acc[8] = {};
        int cur = 0;
        Phase0Probe() {
            if (on) { t0 = tl = Clock::now(); }
        }
        void mark(int next) {
            if (!on) { return; }
            const auto now = Clock::now();
            acc[cur] += std::chrono::duration<double, std::milli>(now - tl).count();
            tl = now;
            cur = next;
        }
        ~Phase0Probe() {
            if (!on) { return; }
            const auto now = Clock::now();
            acc[cur] += std::chrono::duration<double, std::milli>(now - tl).count();
            const double total = std::chrono::duration<double, std::milli>(now - t0).count();
            static std::uint64_t layers = 0;
            static double s[8] = {};
            static double s_total = 0.0;
            for (int k = 0; k < 8; ++k) { s[k] += acc[k]; }
            s_total += total;
            if (++layers % 8 != 0) { return; }
            constexpr double d = 8.0;
            std::fprintf(stderr,
                         "[spl-p0] total=%.3f ms/layer | entry=%.3f seats=%.3f capacity=%.3f "
                         "paths=%.3f route=%.3f count=%.3f other=%.3f\n",
                         s_total / d, s[0] / d, s[1] / d, s[2] / d, s[3] / d, s[4] / d,
                         s[5] / d, s[6] / d);
            std::fflush(stderr);
            for (int k = 0; k < 8; ++k) { s[k] = 0.0; }
            s_total = 0.0;
        }
    } phase0_probe;
    if (top_k <= 0 || tokens <= 0) {
        throw std::invalid_argument("expert stream needs a positive route grid");
    }
    // A speculative target verify batch is a multi-column pass, not a one-token decode step, even
    // when its rectangle has only 2..8 columns. Keeping the width<=8 rectangle on the token-decode
    // form sends every expert outside the fixed host-leg core through the mapped host alias and
    // prevents the seat-window upload form: measured target verify 54..168 ms at width2..8 against
    // 35..39 ms at width9/10 for the same layers. Treat any verification rectangle wider than the
    // anchor as the wide (prefill-like) form; ordinary one-token decode and non-verify prefill keep
    // their existing width thresholds.
    const bool verification_wide = ::verification_pass() && tokens > 1;
    const bool wide_step = tokens > kSplitSetUpdateTokens || verification_wide;
    const bool model_decode_step = (tokens <= kSplitSetUpdateTokens && !verification_wide) ||
                                   verification_wide;
    const bool adaptive_enabled = ninfer::expert_route_adaptive_enabled();
    const bool adaptive_count = model_decode_step && adaptive_enabled;
    // task-70 candidate A (env NINFER_AHEAD_BARRIER): before a small step, drain host fill-ahead jobs
    // a big prefill chunk's last layer left behind (see fill_barrier_all). Cheap when none are
    // outstanding (one atomic load); default-off so the A/B is an env switch.
    static const bool ahead_barrier_env = [] {
        const char* value = std::getenv("NINFER_AHEAD_BARRIER");
        return value != nullptr && value[0] != '\0' && value[0] != '0';
    }();
    if (ahead_barrier_env && host_ != nullptr && !wide_step &&
        host_->fill_ahead_outstanding() != 0) {
        host_->fill_barrier_all();
    }
    // P4.1b: the A/B counters split prefill from decode without touching either path's behavior. The
    // warm-up prefill chunk is the only ensure() with tokens above the update threshold.
    decode_step_ = tokens <= kSplitSetUpdateTokens && !verification_wide;
    // P4.6b: a profile seat plan is an exact partition, and it only pays (and only stays
    // addressable) on the decode shape it was ranked for. A prefill chunk routes ~8x the ids per
    // token, so it keeps the ordinary dynamic window cache: the tier's reserved pages are handed
    // back to the bump pointer for the chunk and restored, with only still-valid seat mappings, at
    // the first decode step. This is what keeps prefill's own spill set (which is not the profile
    // complement) from going to the CPU half with no page to read.
    //
    // The legacy static-seat recipe (Qwen4Exp/Flash-Next: no host freeze, no host-leg prefill) has
    // no later pivot that could re-install its core. Letting a prefill chunk displace the seat
    // mappings leaves the host-leg pivot unable to find its complement at the first decode
    // (measured: "the tier holds 502 experts but the pool has 202 seats"), so the run falls back to
    // the dynamic path at ~12 tok/s. Keep those seats armed for the whole run, as the 12-09 recipe
    // did; host-freeze/host-leg runs keep the decode-only partition their pivot expects.
    // The family defaults set NINFER_QWEN4EXP_LEGACY_STATIC_SEATS only for Qwen4Exp: keying this on
    // the mere absence of the freeze/host-leg envs also caught q4native C4 (its controller recipe
    // has neither), changing its T1 outcome. Do not widen this to Qwen4-35B.
    static const bool legacy_seats_env = [] {
        const char* value = std::getenv("NINFER_QWEN4EXP_LEGACY_STATIC_SEATS");
        return value != nullptr && value[0] != '\0' && value[0] != '0';
    }();
    static const bool host_leg_prefill_env_set = std::getenv("NINFER_HOST_LEG_PREFILL") != nullptr;
    const bool legacy_static_seats =
        legacy_seats_env && !freeze_mode_ && !host_leg_prefill_env_set;
    phase0_probe.mark(1);
    if (host_ != nullptr && static_host_seats_ && host_->seat_plan_installed()) {
        host_->set_seat_partition(decode_step_ || legacy_static_seats);
    }
    // P4.2a: a prefill keeps the dynamic path and re-arms the pivot. The fixup is cheap and correct
    // for a second request: the next decode step re-installs the fixed sets in front of the tables it
    // publishes, so a prefill that moved the pool cannot leave a stale permanent partition behind.
    if (!decode_step_) {
        pivot_reset();
        // task-70: a prefill chunk leaves the pool on its own route union, and after a run of
        // device-seat graph rounds resync_split_set_from_seats() has replaced the cached
        // planned-tier set with the graph-churned seat list. The next planned-tier ensure (a
        // prefill tail step at <= 8 columns, or the first decode step) would then treat that
        // churned list as the seat-plan core; routes to pool-core experts missing from it are in
        // neither the pool nor the static host seat plan and fall to the CPU half. Drop the
        // cached set with the pivot so it is rebuilt from the installed seat plan instead.
        // Gated to the planned-tier form: the legacy static-placement set is ranking-derived and
        // is deliberately built once.
        if (static_host_seats_ && host_ != nullptr && host_->seat_plan_installed()) {
            for (auto& set : static_set_) { set.clear(); }
        }
    }
    phase0_probe.mark(2);
    // ledger 134: observation only, in the body the gate/up/down artifact actually runs. Insertions
    // only - no order, no brace, no return value is touched. NINFER_ENSURE_SPLIT=1.
    struct SplProbe {
        bool on = [] {
            static const bool v = std::getenv("NINFER_ENSURE_SPLIT") != nullptr;
            return v;
        }();
        // task-108: zero default overhead; timestamps are taken only while NINFER_ENSURE_SPLIT=1.
        std::chrono::steady_clock::time_point t0{};
        std::chrono::steady_clock::time_point tl{};
        std::chrono::steady_clock::time_point ti{};
        double acc[16] = {};
        int    cur     = 0;
        std::uint64_t n = 0, b0 = 0, b1 = 0, b2 = 0, b3 = 0, b4 = 0;
        double sum_us = 0.0, max_us = 0.0;
        SplProbe() {
            if (on) {
                t0 = tl = ti = std::chrono::steady_clock::now();
            }
        }
        void mark(int next) {
            if (!on) { return; }
            const auto now = std::chrono::steady_clock::now();
            acc[cur] += std::chrono::duration<double, std::milli>(now - tl).count();
            tl  = now;
            cur = next;
        }
        void iter() {
            if (!on) { return; }
            const auto now = std::chrono::steady_clock::now();
            const double us = std::chrono::duration<double, std::micro>(now - ti).count();
            ++n;
            sum_us += us;
            if (us > max_us) { max_us = us; }
            if (us < 1.0) { ++b0; } else if (us < 5.0) { ++b1; } else if (us < 20.0) { ++b2; }
            else if (us < 100.0) { ++b3; } else { ++b4; }
            ti = now;
        }
        ~SplProbe() {
            if (!on) { return; }
            const auto now = std::chrono::steady_clock::now();
            acc[cur] += std::chrono::duration<double, std::milli>(now - tl).count();
            const double total = std::chrono::duration<double, std::milli>(now - t0).count();
            static std::uint64_t layers = 0;
            static double s[16] = {};
            static double s_total = 0.0, s_sum = 0.0, s_max = 0.0;
            static std::uint64_t sn = 0, sb[5] = {};
            for (int k = 0; k < 16; ++k) { s[k] += acc[k]; }
            s_total += total;
            sn      += n;
            s_sum   += sum_us;
            if (max_us > s_max) { s_max = max_us; }
            sb[0] += b0; sb[1] += b1; sb[2] += b2; sb[3] += b3; sb[4] += b4;
            if (++layers % 8 != 0) { return; }
            constexpr double d = 8.0;
            std::fprintf(stderr,
                         "[spl] total=%.3f ms/layer | head=%.3f note=%.3f overlap=%.3f dump=%.3f "
                         "resid=%.3f flags=%.3f set=%.3f fill=%.3f install=%.3f required=%.3f "
                         "upload=%.3f tail=%.3f | req-keys=%.3f upload-turn=%.3f\\n",
                         s_total / d, s[0] / d, s[1] / d, s[2] / d, s[3] / d, s[4] / d, s[5] / d,
                         s[6] / d, s[7] / d, s[8] / d, s[9] / d, s[10] / d, s[11] / d,
                         s[12] / d, s[13] / d);
            std::fprintf(stderr,
                         "[spl-iter] resid per-layer n=%.0f mean=%.3f us max=%.1f us | <1us=%llu "
                         "1-5=%llu 5-20=%llu 20-100=%llu >100us=%llu\n",
                         static_cast<double>(sn) / d,
                         sn == 0 ? 0.0 : s_sum / static_cast<double>(sn), s_max,
                         (unsigned long long)sb[0], (unsigned long long)sb[1],
                         (unsigned long long)sb[2], (unsigned long long)sb[3],
                         (unsigned long long)sb[4]);
            std::fflush(stderr);
            for (int k = 0; k < 16; ++k) { s[k] = 0.0; }
            s_total = 0.0; sn = 0; s_sum = 0.0; s_max = 0.0;
            sb[0] = sb[1] = sb[2] = sb[3] = sb[4] = 0;
        }
    } probe;
    auto values = static_cast<std::size_t>(top_k) * static_cast<std::size_t>(tokens);
    static const bool split_timing_env = std::getenv("NINFER_SPLIT_TIMING") != nullptr;
    static const bool skip_placement_env = std::getenv("NINFER_SKIP_PLACEMENT") != nullptr;
    static const bool layer_window_env_on = [] {
        const char* value = std::getenv("NINFER_EXPERT_LAYER_WINDOW");
        return value == nullptr || value[0] == '\0' || value[0] != '0';
    }();
    const bool timing = split_timing_env;
    // The model's routing width, for the prefetch port (see prefetch_plan): recorded here because this
    // is the one place that is told it, and the port runs outside the layer.
    top_k_ = top_k;

    std::uint32_t capacity[3] = {};
    // Q20: the ring is a slice of each run's own pool window (expert_cache takes those seats out of
    // the free list at construction), so the hot set has to leave them alone. `hot_cap` is what the
    // set loops below may fill; admitting into the leftover seats is device_admit_ring()'s job.
    std::uint32_t ring_slots[3] = {};
    std::uint32_t hot_cap[3]    = {};
    bool fully                = true;
    std::uint32_t narrowest   = 0xffffffffu;
    for (std::size_t index = 0; index < split_.size(); ++index) {
        const auto& run = split_[index];
        if (cache_ == nullptr || !run.attached) {
            throw std::logic_error("expert stream is not attached");
        }
        capacity[index] = cache_->resident_capacity(run.bank);
        // A run with no seat cannot hold a single route, so this layer cannot run on the pool at
        // all. False hands the whole routed term to the caller's fallback, which is the honest
        // answer: two of three runs resident is not three.
        if (capacity[index] == 0) { return false; }
        ring_slots[index] = cache_->ring_slot_count(run.bank);
        hot_cap[index]    = ring_slots[index] < capacity[index]
                                ? capacity[index] - ring_slots[index]
                                : capacity[index];
        if (capacity[index] < count_) { fully = false; }
        narrowest = std::min(narrowest, capacity[index]);
    }
    // Ledger 294/295: NINFER_RING2's synchronous feed. This layer's MISSES go into ring half
    // `layer & 1` before anything this layer publishes names them. The wait is deliberate in this
    // step (the next one prefetches L+1 on the copy stream instead). A layer being captured cannot
    // take a stream sync, so it turns the leg off for that call rather than read a stale half.
    //
    // The feed itself runs further down, right after `required_` is built: its membership is "the
    // keys this layer routes that the pool does not hold", so it needs the route read-back that has
    // not happened yet at this point. What is decided here is only whether the leg is usable.
    ring_layer_active_ = ring_view_on_ && cache_ != nullptr && cache_->ring_ready();
    if (ring_layer_active_) {
        cudaStreamCaptureStatus capturing = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &capturing) != cudaSuccess ||
            capturing != cudaStreamCaptureStatusNone) {
            ring_layer_active_ = false;
        }
    }
    if (ring_layer_active_) {
        const std::uint32_t gate = split_.front().bank;
        const std::uint32_t layer = gate / 3U;
        if (!(split_.size() == 3 && gate == layer * 3U)) {
            // A bank layout that is not three runs a layer in artifact order cannot be addressed
            // by the ring's (layer, bank) geometry; leave it off rather than name another run.
            ring_layer_active_ = false;
        }
    }
    // Ledger 111: the seat window. NINFER_EXPERT_LAYER_WINDOW makes the pool seat a step from the
    // seats its other layers are not using, so the request is this layer's own set and the pool
    // answers with the seats it could place. A step that is not Device-only keeps the static share:
    // decode visits all 144 banks on every token and the equal partition is the right shape there.
    // A tier the Device can address directly (`placement_mode`) also keeps it: the alias already
    // names the routes the pool does not hold, so re-seating there only doubles the link traffic -
    // ledger 110 measured exactly that trade at 31.1 -> 29.4 tok/s on the pinned arm.
    // P4.2: form gate. The alias is published for the whole run (startup), but the host-leg FORM is
    // decode-only: prefill's upload turn needs the live ranking and the pool-only table, and taking
    // the alias form there is the 41.3 -> 27.0 tok/s regression Slice A measured. `decode_step_` is
    // the same predicate the static placement path uses for a decode step.
    const bool tier_alias = decode_step_ && host_ != nullptr &&
                            host_->arena_device_base() != nullptr && !skip_placement_env;
    // V13-AV: on by default, to match the cache's window. `NINFER_EXPERT_LAYER_WINDOW=0` turns
    // both off; the tier alias keeps the argument below (ledger 110) either way.
    const bool window_on = layer_window_env_on;
    const bool seat_window = window_on && wide_step && !tier_alias;
    if (seat_window) {
        for (std::size_t index = 0; index < split_.size(); ++index) {
            capacity[index] = count_;
            hot_cap[index]  = count_;
        }
    }
    ++gh1_calls_;
    if (!fully) {
        ++gh1_split_calls_;
    } else {
        ++gh1_no_miss_calls_;
        ++gh1_static_calls_;
    }
    phase0_probe.mark(3);
    const std::uint32_t adaptive_layer = static_cast<std::uint32_t>(
        split_.empty() ? bank_ : bank_ / static_cast<std::uint32_t>(split_.size()));
    // task-108: a host-leg/pinned early return used to skip ensure_split's count loop, while the
    // ffn caller had already noted the same routes once. With adaptive_count_weight=2 the caller
    // stops counting and these early returns apply weight 1 (the old caller-only total). Default
    // weight 0 keeps every other caller's historical behavior (no early count).
    const auto note_adaptive_early = [&](std::uint32_t weight) {
        if (weight == 0U || !adaptive_count || host_ids == nullptr) { return; }
        for (std::size_t i = 0; i < values; ++i) {
            const auto expert = host_ids[i];
            if (expert >= 0 && static_cast<std::uint32_t>(expert) < count_) {
                for (std::uint32_t w = 0; w < weight; ++w) {
                    ninfer::expert_route_adaptive_note(adaptive_layer,
                                                       static_cast<std::uint32_t>(expert));
                }
            }
        }
    };

    // P4.2a: the permanent partition. The first decode step of the process pivots every stream once -
    // install the pool sets, hold the tier complement, materialise the pool, publish one table per
    // run - and later decode steps only cross this branch. The step is fully addressable by
    // construction (the pivot refuses if it is not), so the route ids never come back to the host and
    // no table, set or page can move for the rest of the request. A refusal must never fail the
    // request: the pivot has only inspected and possibly installed sets, so the step simply falls
    // through to the ordinary split path (`host_leg_refused_` then keeps every later step there too).
    if (host_leg_decode(tokens)) {
        if (pivot_partition(stream)) {
            note_adaptive_early(ensure_split_adaptive_note_weight(true, adaptive_count_weight));
            rebase_split();
            last_cost_ = StepCost{};
            return true;
        }
        std::fprintf(stderr,
                     "[pivot] falling back to the dynamic split path for the rest of the run\n");
        std::fflush(stderr);
    }

    // port (sm_89): a pinned pool holds every expert of every run from construction, so the window
    // cannot move and the router does not have to be read back.
    if (pinned_) {
        bool resident = true;
        for (const auto& run : split_) {
            if (!cache_->window_resident(run.bank)) { resident = false; break; }
        }
        if (resident) {
            note_adaptive_early(ensure_split_adaptive_note_weight(true, adaptive_count_weight));
            rebase_split();
            last_cost_ = StepCost{};
            ++gh1_no_miss_calls_;
            ++gh1_static_calls_;
            ++gh1_capt_free_calls_;
            ++gh1_capt_ready_calls_;
            return true;
        }
        // A resize dropped one of the runs; fall through to the normal path.
    }

    // P1: the freeze clock counts ensure() calls, not branch hits - a covered layer must still
    // reach the boundary that freezes the set.
    if (freeze_mode_) {
        ++freeze_clock_;
        if (frozen_ && freeze_refresh_ != 0 && freeze_clock_ >= freeze_refresh_) {
            frozen_        = false;
            freeze_clock_  = 0;
            for (auto& set : split_frozen_) { set.clear(); }
            if (bank_ == 0) {
                std::fprintf(stderr, "[freeze] bank=0 re-select after %u calls\n", freeze_refresh_);
                std::fflush(stderr);
            }
        } else if (!frozen_ && freeze_after_ != 0 && freeze_clock_ >= freeze_after_) {
            freeze_split(stream);
        }
    }
    phase0_probe.mark(4);

    double route_ms               = 0.0;
    const std::int32_t* route_ids = host_ids;
    // port (sm_89): stage 1 of device-side routing. The placement is built from the PREVIOUS decode
    // step's ids for this bank, which are already in `devroute_prediction_`, so the layer pays neither
    // the copy nor the synchronise below. Everything further down reads `route_ids` exactly as it did
    // for a caller-supplied list - the difference is that this list is a prediction: the caller reads
    // the published masks afterwards and falls back to the exact path if any route was not covered.
    const bool devroute_pred = route_ids == nullptr && devroute_predicted_;
    if (devroute_pred) {
        route_ids = devroute_prediction_.data();
        values = devroute_prediction_.size();
        ++devroute_layers_;
    } else if (route_ids == nullptr) {
        const auto bytes = values * sizeof(std::int32_t);
        if (!route_staging_ || route_staging_->size() < bytes) {
            route_staging_ = std::make_unique<PinnedHostBuffer>(bytes);
        }
        const auto begin  = std::chrono::steady_clock::now();
        const auto status = core::copy_bytes_status(route_staging_->data(), device_ids, bytes,
                                                    core::TransferDirection::DeviceToHost, stream);
        if (status != cudaSuccess) {
            throw std::runtime_error(std::string("route copy: ") + cudaGetErrorString(status));
        }
        // P1: the prediction ring's copies are queued in the same breath, so the one synchronise below
        // covers both reads. This is the whole "no new per-layer synchronise" claim: the layer had one
        // route read-back and still has exactly one, and the ring rides it.
        pred_ring_begin_fetch(stream);
        // P2.2: the same for the fill's (expert, region) pairs - queued here, read after the sync, so
        // the Device's placement costs no wait of its own.
        prefetch_fill_begin_fetch(stream);
        const auto sync = cudaStreamSynchronize(stream);
        if (sync != cudaSuccess) {
            throw std::runtime_error(std::string("route sync: ") + cudaGetErrorString(sync));
        }
        route_ms  = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                             begin).count();
        route_ids = static_cast<const std::int32_t*>(route_staging_->data());
        prefetch_fill_apply();
    } else {
        // The caller handed the routes over already read, and this path does not synchronise at all
        // (it is the prefill/static one). Draining the ring here would need a wait this path does not
        // have, so it is left alone: the entry stays in the ring and is counted as dropped when the
        // consumer next runs. Adding a synchronise to keep a prediction would be a worse trade than
        // losing the prediction, and the count says which happened.
        //
        // P2.2: the fill's drain rides the same wait, so it is the CALLER's to issue on this path -
        // and it does: ffn's split layer queues the pair copies before fetch_host_routed() and applies
        // them after it, which is the only synchronise this layer performs. A pending selection is
        // therefore left alone here; the next launch for the same bank drops it if it is still
        // unapplied (a placement that arrives with a later layer's routes would read as a hit it never
        // earned).
    }
    phase0_probe.mark(5);
    // Count every model-decoded route, including a speculative verification rectangle. DFlash2's
    // k12 verify arrives as 13 columns (wide_step), and the old `decode_step_`-only gate excluded
    // it, so a 2048-token request contributed only ~640 samples (two non-verify token rows)
    // instead of all decoded rows. The ids are already host-visible here in both cases (host_ids
    // from the caller or route_staging_ above), so this adds no copy and no synchronise. Prefill
    // chunks remain excluded from the decode heat table.
    // R1 prompt-warm: prefill route ids are already host-visible here (ensure_split's existing
    // route loop). Count them in the separate prefill table only; no extra D2H and no decode
    // route_samples inflation. This is the single authoritative prefill route loop.
    const bool prefill_count =
        !model_decode_step && adaptive_enabled && ninfer::expert_prompt_warm_enabled() &&
        !ninfer::expert_prompt_warm_warmup_active();
    // Single authoritative adaptive/prefill count loop. ffn's split path passes weight 2 because
    // it used to note the same routes once itself plus once here; 2 notes in this one scan equal
    // the old two-scan total (heat/adaptive sample totals unchanged). Other callers keep weight 1.
    const std::uint32_t route_note_weight =
        ensure_split_adaptive_note_weight(false, adaptive_count_weight);
    for (std::size_t i = 0; i < values; ++i) {
        const auto expert = route_ids[i];
        if (expert < 0 || static_cast<std::uint32_t>(expert) >= count_) {
            throw std::out_of_range("expert stream received a route outside its bank");
        }
        if (adaptive_count) {
            for (std::uint32_t w = 0; w < route_note_weight; ++w) {
                ninfer::expert_route_adaptive_note(adaptive_layer,
                                                   static_cast<std::uint32_t>(expert));
            }
        } else if (prefill_count) {
            ninfer::expert_route_prefill_note(adaptive_layer,
                                              static_cast<std::uint32_t>(expert));
        }
    }
    phase0_probe.mark(6);
    probe.mark(1);
    // ledger 103, step one: what a chunk's expert union costs, in pairs and in bytes at each bank's own
    // stride. Accounting only - it reads the ids, prints once a chunk, and touches nothing else.
    static const bool expert_union_env = std::getenv("NINFER_EXPERT_UNION") != nullptr;
    if (expert_union_env) {
        static ChunkExpertUnion union_accounting;
        std::uint64_t stride_sum = 0;
        for (const auto& run : split_) { stride_sum += cache_->slot_stride(run.bank); }
        union_accounting.add(route_ids, static_cast<std::size_t>(tokens),
                             static_cast<std::size_t>(top_k), count_, stride_sum, bank_ == 0);
    }
    // ledger 128, step one: keep the chunk's union as a LIST of (bank, expert) pairs so the
    // non-resident set can be enqueued ahead of any router (the router decides what is USED, not what
    // must be resident). Observation only: sorts at the chunk boundary and prints once.
    static const bool union_list_env = std::getenv("NINFER_UNION_LIST") != nullptr;
    if (union_list_env) {
        static std::vector<std::pair<std::uint32_t, std::uint32_t>> union_pairs;
        if (bank_ == 0 && !union_pairs.empty()) {
            std::sort(union_pairs.begin(), union_pairs.end());
            union_pairs.erase(std::unique(union_pairs.begin(), union_pairs.end()), union_pairs.end());
            std::uint64_t union_bytes = 0;
            for (const auto& pair : union_pairs) { union_bytes += cache_->slot_stride(pair.first); }
            std::fprintf(stderr, "[union-list] pairs=%zu bytes=%llu MiB\n", union_pairs.size(),
                         static_cast<unsigned long long>(union_bytes >> 20));
            std::fflush(stderr);
            union_pairs.clear();
        }
        for (const auto& run : split_) {
            for (std::size_t i = 0; i < values; ++i) {
                const auto expert = route_ids[i];
                if (expert >= 0) { union_pairs.emplace_back(run.bank, static_cast<std::uint32_t>(expert)); }
            }
        }
    }    // P2/`prev`: record this layer's set for the NEXT step's prediction. Recorded here, where the ids
    // are already on the host, and read by the previous layer's stage_history() - which is the entry
    // that puts the fill one layer EARLY instead of one layer late. A no-op unless the signal says
    // prev, so the residual path and the default path are untouched.
    note_routes(std::span<const std::int32_t>(route_ids, values));
    // P3.7 纠偏: the gate/up/down form never learned a hot set. Only the fused form's ensure() scored
    // its routes (`!fully` branch), so every split-form ranking - freeze_split's frozen set, the CPU
    // half's choice, ensure_scored's fill order - ran on an all-zero score vector, and
    // NINFER_EXPERT_PROFILE_DUMP therefore wrote 144 all-zero rows (measured: profile.bin is 294912
    // zero bytes). A rank tiering cannot start from that. Score here, where the routes are already on
    // the host and with the fused form's exact rule (increment, then halve every hot_decay_period()
    // calls); only a decode step counts, because a prefill chunk touches most experts and would wash
    // the set out. Ranking only: no placement, no bytes, no order changes.
    //
    // Opt-in, because the ranking is an input to the placement: with live scores freeze_split re-ranks
    // its frozen set as the set decays, and the first measurement of that (unconditional) form cost
    // 33.0 -> 30.8 tok/s on this box. The switch exists to LEARN a profile offline
    // (NINFER_SPLIT_HOT_SCORE=1 with NINFER_EXPERT_PROFILE_DUMP), not to run every decode with it.
    static const bool score_split_routes = [] {
        const char* value = std::getenv("NINFER_SPLIT_HOT_SCORE");
        return value != nullptr && std::strcmp(value, "1") == 0;
    }();
    if (score_split_routes && decode_step_) {
        for (std::size_t i = 0; i < values; ++i) {
            hot_score_[static_cast<std::size_t>(route_ids[i])] += 1.0F;
        }
        const auto decay = hot_decay_period();
        if (decay != 0 && ++since_decay_ >= decay) {
            for (auto& score : hot_score_) { score *= 0.5F; }
            since_decay_ = 0;
        }
    }
    // S3-4: the prediction region's numerator, counted where the routes are - and only when EVERY run
    // holds the expert in its region, because a route one run cannot address is the CPU half's
    // whatever the other two hold. Until S3 this loop existed only on the fused path, so
    // `[pf-region] hits=0` on the gate/up/down form was a property of the counter, not of the region.
    if (cache_ != nullptr && cache_->prefetch_slots_per_bank() != 0) {
        for (std::size_t i = 0; i < values; ++i) {
            ++prefetch_route_samples_;
            const auto expert = static_cast<std::uint32_t>(route_ids[i]);
            bool all_runs    = true;
            for (const auto& run : split_) {
                const auto slot = cache_->expert_slot(run.bank, expert);
                if (!slot || !cache_->prefetch_slot(*slot)) { all_runs = false; break; }
            }
            if (all_runs) { ++prefetch_hits_; ++prefetch_hits_cumulative_; }
        }
    }
    // P1: drain the prediction ring here. The order is the measurement's correctness:
    //
    //   * after the region's hit count above, so that rate measures what the region held when the layer
    //     ARRIVED - filling first would make every route a hit and the number meaningless (the mistake
    //     GH1's `no_miss` made once already);
    //   * before the precision count below, so a drained guess is attributed to the layer that used it.
    //
    // The drain itself waits for nothing: its copies were queued in front of the layer's own route
    // synchronise, and this reads the pinned landing bytes that call already ordered.
    if (pred_ring_switched()) {
        std::vector<std::int32_t> drained;
        const auto delivered =
            pred_ring_complete(drained, static_cast<std::int32_t>(values));
        if (delivered > 0) {
            set_predicted(std::move(drained));
            // The fill, through the same host-form path a residual guess uses: predicted-and-not-
            // resident goes into the region and the copies are queued on this stream, in front of the
            // layer's own GEMMs. It is queued here, at the ensure of the layer that was predicted -
            // which is the honest place for a signal produced at the end of the layer before it.
            if (cache_ != nullptr && cache_->prefetch_slots_per_bank() != 0) {
                stage_predicted(stream);
            }
        }
    }
    // S3-4: how good the guess was, independent of whether it was placed. The region's hit rate
    // confounds two questions - "was the router predicted" and "did the fill survive to the layer that
    // reads it" - and a hit rate near zero cannot say which failed. This counts the first directly:
    // predicted id set against the routes this layer actually produced. Host form only (the Device
    // form's ids never land here by construction).
    probe.mark(2);
    if (!predicted_.empty()) {
        ++prediction_layers_checked_;
        prediction_ids_seen_ += predicted_.size();
        for (const auto expert : predicted_) {
            for (std::size_t i = 0; i < values; ++i) {
                if (route_ids[i] == expert) {
                    ++prediction_overlap_;
                    break;
                }
            }
        }
    }
    probe.mark(3);
    // port (sm_89): the three-run form has no route trace of its own, so a divergence between two
    // artifacts that carry identical weights cannot be attributed to routing at all. Same shape as
    // the fused trace: one line per (bank, token) with the experts that token routed to.
    static const char* const route_dump_env = std::getenv("NINFER_EXPERT_ROUTE_DUMP");
    if (route_dump_env != nullptr) {
        static std::FILE* trace = std::fopen(route_dump_env, "wb");
        if (trace != nullptr) {
            for (std::size_t token = 0; token < static_cast<std::size_t>(tokens); ++token) {
                for (std::size_t index = 0; index < split_.size(); ++index) {
                    std::fprintf(trace, "%u %zu", split_[index].bank, token);
                    for (std::int32_t k = 0; k < top_k; ++k) {
                        std::fprintf(
                            trace, " %d",
                            route_ids[static_cast<std::size_t>(k) * static_cast<std::size_t>(tokens) +
                                      token]);
                    }
                    std::fputc('\n', trace);
                }
            }
            std::fflush(trace);
        }
    }
    const auto layout_begin = std::chrono::steady_clock::now();
    // port (sm_89): the layout interval split into its three parts, because at a prefill width it is
    // the whole layer (72 ms of a 90 ms FFN) and "layout" alone does not say which part.
    auto layout_set_done  = layout_begin;
    auto layout_fill_done = layout_begin;
    auto layout_pub_done  = layout_begin;
    // Within the fill interval: picking the tier's complement, the tier's own ensure (a synchronous
    // artifact read on this thread), and the layer roll. They were one number, and the one that
    // turned out to be the whole layer was not the one the name suggested.
    auto fill_collect_done = layout_begin;
    auto fill_ensure_done  = layout_begin;
    std::size_t fill_targets = 0;
    double fill_ensure_us    = 0.0;
    // The upload turn, split the same way: enqueueing the copies, waiting for them to land, and
    // rebasing the views. One number cannot say whether the layer pays the link or the code around
    // it, and those two have opposite fixes.
    double upload_prepare_ms = 0.0;
    double upload_wait_ms    = 0.0;
    double upload_rebase_ms  = 0.0;

    // port (sm_89): whether the pinned tier can be addressed by the Device decides whether this
    // layer must re-derive its placement every time (it must: the tier churns under a still pool).
    // P4.2: the host leg is a decode FORM, not a property of the run - prefill publishes the
    // pool-only table exactly as today (Slice A: the alias form costs prefill 35%).
    // NINFER_PREFILL_HOST_ALIAS (default off): on a host tier that is fully resident and carries
    // a Device alias (NINFER_PREFILL_HOST_FULL + NINFER_HOST_FULL_PIN=1), let a prefill chunk also
    // publish host placements for the few experts the pool could not seat. The device pool stays
    // the route union (install is kept on below); only the overflow - a 2048-column chunk's
    // distinct set can be ~194 against a 188-slot bank - is addressed out of the mapped tier
    // instead of going to the CPU half, where one spilled expert over 2048 columns costs 5-40 ms.
    static const bool prefill_alias_env = [] {
        const char* value = std::getenv("NINFER_PREFILL_HOST_ALIAS");
        return value != nullptr && value[0] != '\0' && value[0] != '0';
    }();
    const bool prefill_alias = prefill_alias_env && !decode_step_ && wide_step;
    const bool placement_mode = (decode_step_ || prefill_alias) && host_ != nullptr &&
                                host_->arena_device_base() != nullptr && !skip_placement_env;

    // A layer needs nothing when every route already has a ready image in every run AND the pool
    // tables published for that set are current. task-108: the old rule disabled the shortcut
    // whenever placement_mode was true (prefill alias / decode), so the wide verification form
    // (decode_step_=false, NINFER_PREFILL_HOST_ALIAS=1 => prefill_alias=true) never took it even
    // when all routed experts were pool-resident and host_routes=0. With placement_mode we now
    // require each run's placement table to have been published once and its hot/step/prefetch
    // generations to match the cache: when every routed expert is pool-resident and no install
    // runs (covered shortcut), pool slots and the published pool addresses are unchanged, so a
    // skipped publish cannot stale a routed entry. Host-tier churn only affects experts that are
    // not routed this layer (all routed ones are pool-resident).
    bool covered = true;
    if (placement_mode) {
        for (const auto& run : split_) {
            if (!run.placement_published_once ||
                run.table_step != cache_->step_generation(run.bank) ||
                run.table_hot != cache_->hot_generation(run.bank) ||
                run.table_prefetch != cache_->prefetch_generation(run.bank)) {
                covered = false;
                break;
            }
        }
    }
    // A predicted ensure is fed another layer's route set. The shortcut below only asks whether
    // every route it was given is resident; with a prediction that question is about the wrong
    // set, and it can hold while the placement this bank published last describes a different
    // assignment. Taking it leaves the miss kernel and the GEMM reading a stale table: the
    // verdict sees no miss, and the layer reads another expert's row (or, when that slot is being
    // restaged, bytes that decode to NaN - measured: pass 3, layer 1, every residual word NaN).
    // A predicted ensure therefore always re-derives and publishes its placement.
    if (devroute_pred) { covered = false; }
    probe.mark(4);
    // Count residency over EVERY route against EVERY run before the shortcut above can return: the
    // loop below breaks at the first route that is not held, which is what the shortcut needs but not
    // what a rate needs.
    // NINFER_ENSURE_SKIP_RESID (opt-in, default off): with a live placement (`placement_mode`) the
    // verdict above is already "not covered": `covered` starts false and the per-route check below
    // is only the reporting rate of the `[host]` line. On the 262k prefill recipe it costs 0.41-0.47
    // ms a layer (16384 routes x 3 banks x expert_slot+offset), all of it host time on the serial
    // ensure path. Skipping the measurement changes no placement, no table and no route decision.
    static const bool skip_resid_stats = [] {
        const char* value = std::getenv("NINFER_ENSURE_SKIP_RESID");
        return value != nullptr && value[0] != '\0' && value[0] != '0';
    }();
    if (!split_.empty() && !skip_resid_stats) {
        std::uint32_t held_routes = 0;
        probe.ti = std::chrono::steady_clock::now();
        for (std::size_t i = 0; i < values; ++i) {
            probe.iter();
            const auto expert = static_cast<std::uint32_t>(route_ids[i]);
            bool held = true;
            for (const auto& run : split_) {
                if (!cache_->expert_slot(run.bank, expert) ||
                    !cache_->offset(ExpertCacheKey{run.bank, expert})) {
                    held = false;
                    break;
                }
            }
            if (held) { ++held_routes; }
        }
        residency_routes_ += values;
        residency_inside_ += held_routes;
        probe.iter();
    }
    probe.mark(5);
    static const bool covered_debug_env =
        std::getenv("NINFER_ENSURE_COVERED_DEBUG") != nullptr;
    bool covered_miss_seen = false;
    std::size_t covered_miss_run = 0, covered_miss_i = 0;
    std::uint32_t covered_miss_bank = 0, covered_miss_expert = 0;
    bool covered_miss_slot = false, covered_miss_offset = false;
    for (std::size_t index = 0; index < split_.size() && covered; ++index) {
        const auto bank = split_[index].bank;
        for (std::size_t i = 0; i < values; ++i) {
            const auto expert = static_cast<std::uint32_t>(route_ids[i]);
            const bool has_slot = cache_->expert_slot(bank, expert).has_value();
            const bool has_offset = cache_->offset(ExpertCacheKey{bank, expert}).has_value();
            if (!has_slot || !has_offset) {
                if (covered_debug_env && !covered_miss_seen) {
                    covered_miss_seen = true;
                    covered_miss_run = index;
                    covered_miss_i = i;
                    covered_miss_bank = bank;
                    covered_miss_expert = expert;
                    covered_miss_slot = has_slot;
                    covered_miss_offset = has_offset;
                }
                covered = false;
                break;
            }
        }
    }
    if (covered_debug_env) {
        static std::uint64_t covered_debug_calls = 0;
        const auto call = ++covered_debug_calls;
        if (call <= 12 || call % 40 == 0) {
            bool published_current = !split_.empty();
            for (const auto& run : split_) {
                published_current =
                    published_current && run.placement_published_once &&
                    run.table_step == cache_->step_generation(run.bank) &&
                    run.table_hot == cache_->hot_generation(run.bank) &&
                    run.table_prefetch == cache_->prefetch_generation(run.bank);
            }
            std::size_t ready_runs[3] = {0, 0, 0};
            for (std::size_t r = 0; r < split_.size() && r < 3; ++r) {
                for (std::size_t i = 0; i < values; ++i) {
                    const auto expert = static_cast<std::uint32_t>(route_ids[i]);
                    if (cache_->expert_slot(split_[r].bank, expert) &&
                        cache_->offset(ExpertCacheKey{split_[r].bank, expert})) {
                        ++ready_runs[r];
                    }
                }
            }
            const bool in_prev =
                covered_miss_seen && covered_miss_run < split_prev_.size() &&
                std::find(split_prev_[covered_miss_run].begin(),
                          split_prev_[covered_miss_run].end(),
                          covered_miss_expert) != split_prev_[covered_miss_run].end();
            const bool in_static =
                covered_miss_seen && covered_miss_run < static_set_.size() &&
                std::find(static_set_[covered_miss_run].begin(),
                          static_set_[covered_miss_run].end(),
                          covered_miss_expert) != static_set_[covered_miss_run].end();
            const std::uint32_t b0 = split_.size() > 0 ? split_[0].bank : 0U;
            const std::uint32_t b1 = split_.size() > 1 ? split_[1].bank : 0U;
            const std::uint32_t b2 = split_.size() > 2 ? split_[2].bank : 0U;
            std::fprintf(stderr,
                         "[ensure-covered] call=%llu covered=%d placement_mode=%d prefill_alias=%d "
                         "decode_step=%d verification_wide=%d runs=%zu banks=%u/%u/%u "
                         "published_current=%d ready=%zu/%zu/%zu of %zu | miss_run=%zu/%zu "
                         "bank=%u i=%zu expert=%u has_slot=%d has_offset=%d in_prev=%d "
                         "in_static=%d\n",
                         static_cast<unsigned long long>(call), covered ? 1 : 0,
                         placement_mode ? 1 : 0, prefill_alias ? 1 : 0, decode_step_ ? 1 : 0,
                         verification_wide ? 1 : 0, split_.size(), b0, b1, b2,
                         published_current ? 1 : 0, ready_runs[0], ready_runs[1], ready_runs[2],
                         values, covered_miss_run, split_.size(), covered_miss_bank,
                         covered_miss_i, covered_miss_expert, covered_miss_slot ? 1 : 0,
                         covered_miss_offset ? 1 : 0, in_prev ? 1 : 0, in_static ? 1 : 0);
            std::fflush(stderr);
        }
    }
    if (covered) {
        ++gh1_static_calls_;
        ++gh1_no_miss_calls_;
        ++gh1_capt_free_calls_;
        ++gh1_capt_ready_calls_;
        coverage_.routes += values;
        coverage_.inside += values;
        last_cost_          = StepCost{};
        last_cost_.route_ms = route_ms;
        rebase_split();
        return true;
    }
    probe.mark(6);

    // Whether this layer may change the pool's resident set. A prefill on a pool that can hold most
    // of a layer would otherwise replace the decode set with experts decode never asks for; a pool
    // that cannot hold a layer gains nothing from protecting it, so the floor is the same one the
    // fused path uses.
    // port (sm_89): a decode step no longer rebuilds the set from scratch.
    //
    // `tokens <= 8` used to force refresh, so every token took "this step's 10 routes + the
    // decayed-score top 118" as the new set. Those 118 come from a score that only looks at the
    // last few steps, so the previous step's routes fell out of the set and had to be installed
    // again the step after - measured as 22 of 30 routes newly installed per layer, 1.32 GiB of
    // upload per token, and 6.8 tok/s. Holding the set and adding the routes is the path the
    // !refresh branch below already took during prefill; decode takes it too now.
    const bool refresh = !set_initialised_ || !pool_covers_layer(narrowest);
    // Ledger 110 (item A): prefill is Device-only. The CPU half is a decode lane, and the cost model
    // that decides its membership works in decode units - `gpu_layer_ms`/`upload_ms` there are the
    // decode step's copy, and its whole premise is "a route costs one entry image over the link".
    // On a multi-column step neither holds: the half's arithmetic is serial and grows with the
    // columns (4.9 ms a route, 22.6 ms a column, ledger 109), so a prefill layer that hands it
    // routes pays 730 ms of its 1056 ms wall for them, and on the pageable tier it pays that on
    // every layer because there is no Device alias to fall back on. The answer is not a better
    // ratio, it is that a prefill step has no ratio to compute: every route it sees is an upload
    // through the layer's own batched turn (ledger 104), and the pool seats what it can hold.
    //
    // NINFER_PREFILL_CPU_HALF=1 restores the policy for prefill, so the two arms stay one env apart
    // and the "before" numbers of ledger 109 are reproducible from this tree.
    static const bool prefill_cpu_half = [] {
        const char* value = std::getenv("NINFER_PREFILL_CPU_HALF");
        return value != nullptr && value[0] != '\0' && value[0] != '0';
    }();
    const bool device_only_step = !prefill_cpu_half && wide_step;
    // A decode step still has to install the routes it just saw; it just does not discard the rest.
    //
    // A Device-only prefill step installs too, when the pool is the only address there is. On the
    // pageable tier `placement_mode` is false - no Device alias exists - so a route outside this
    // bank's slot table has no address at all and the layer falls to the CPU half; the routes must
    // therefore reach the pool in the step that routes to them. On the tiered form the alias
    // already names them (measured: ledger 109 arm A addresses 98.4% of routes with the set
    // untouched), so re-seating there only re-publishes tables: 31.1 -> 29.4 tok/s when this was
    // unconditional, which is why the tiered form keeps the old rule.
    const bool install =
        refresh || tokens <= kSplitSetUpdateTokens ||
        (device_only_step && (!placement_mode || prefill_alias));

    // ---- P3: the layer's CPU share, decided here and acted on in exactly two places ------------
    //
    // The ratio is a result. One layer asks the cost model (cpu_path_policy.h decision 3) with the
    // three facts only this scope has - what a route costs over the link (three entry images), what
    // it costs the CPU half (the run geometry), and what this layer may spend on the CPU (its own
    // wall and the Device critical path) - and gets a COUNT back. Nothing in its path reads a
    // fraction from the environment.
    //
    // The experts it names are the coldest of this layer's routes, because the choice is not "may
    // this expert wait" but "which of the ten is least likely to be wanted again next step": the
    // decayed score is the same ranking the pool itself fills its remaining seats from, so a route
    // it prefers to keep is a route sent to the pool.
    //
    // The membership then does exactly two things, both applied once below: the route is left off
    // the upload list (no PCIe traffic for it), and publish_split_run keeps it out of the placement
    // word, so neither the pool nor the pinned tier offers the Device an address for it. The CPU
    // half reads the same entry images from the tier - which is why the tier must still hold them,
    // and why the fill below is unchanged: it is asked for the complement either way.
    //
    // With the switch off nothing here runs, `split_cpu_only_` stays empty, every branch that reads
    // it degenerates to "not a member", and the layer is bit for bit the pre-P3 layer.
    static const bool prefill_fast_set_env = [] {
        const char* value = std::getenv("NINFER_PREFILL_FAST_SET");
        return value != nullptr && value[0] != '\0' && value[0] != '0';
    }();
    // NINFER_PREFILL_FAST_SET_STATIC (opt-in, default off, needs NINFER_PREFILL_FAST_SET=1): let the
    // fast prefill set run on a startup-fixed (NINFER_STATIC_PLACEMENT) recipe too. A prefill chunk
    // does not take the decode static_set_ branch, so its per-run set is the same first-occurrence
    // distinct list the fast path builds - the only difference is the `hot_cap` bound the generic
    // path applies (177 of 256 seats per bank on the 262k recipe). The branch below clamps
    // `prefill_ordered` to that cap, which is exactly the generic loop's "first hot_cap distinct",
    // and only takes the fast path when every run's distinct set actually fills the cap (otherwise
    // the generic path's split_prev_/ranked top-up still applies).
    static const bool prefill_fast_set_static = [] {
        const char* value = std::getenv("NINFER_PREFILL_FAST_SET_STATIC");
        return value != nullptr && value[0] != '\0' && value[0] != '0';
    }();
    // NINFER_PREFILL_FAST_SET: one 16k-value scan with a count_-sized presence map builds the
    // first-occurrence order the generic three-run route loop would produce; `distinct` is that
    // vector sorted (<= count_ entries) instead of sorting all 16k raw values. Default path keeps
    // the original assign+sort+unique.
    // NINFER_PREFILL_ACTIVE_SET (default auto; 0/off opts out): a wide prefill chunk's pool seats
    // are capped at hot_cap, while the chunk's route union can be much wider (real agent/tool
    // prompts reach ~232-256 distinct experts against ~142 seats on the 262k recipe). The legacy
    // order is first occurrence in the chunk, so which experts stay resident is effectively
    // random and a large share of route values is served from the mapped host tier (about 10x
    // slower than the pool). This is the prompt working-set loan, separate from the persistent
    // decode profile/adaptive hot set: only when the layer's route union exceeds the seats, rank
    // the chunk's own experts by routed rows and lend the seats to the hottest hot_cap. Placement
    // only - every expert still runs the same kernel on the same bytes, so the arithmetic is
    // unchanged; host_routes in the `[split]` line shows the capture. When the union fits, the
    // legacy order is untouched.
    static const bool prefill_active_set_env = [] {
        const char* value = std::getenv("NINFER_PREFILL_ACTIVE_SET");
        if (value == nullptr || value[0] == '\0') { return true; }
        return value[0] != '0' && std::strcmp(value, "off") != 0 && std::strcmp(value, "OFF") != 0;
    }();
    std::vector<std::uint32_t> route_first_order;
    std::vector<std::uint32_t> prefill_hot_order;
    std::vector<std::uint32_t> route_counts;
    const bool want_hot_order =
        prefill_active_set_env && !decode_step_ && !verification_wide && wide_step &&
        count_ <= 4096;
    if ((prefill_fast_set_env || want_hot_order) && count_ <= 4096) {
        std::vector<std::uint8_t> seen(count_, 0);
        route_first_order.reserve(std::min<std::size_t>(values, count_));
        if (want_hot_order) { route_counts.assign(count_, 0); }
        for (std::size_t i = 0; i < values; ++i) {
            const auto expert = static_cast<std::uint32_t>(route_ids[i]);
            if (expert >= seen.size()) { continue; }
            if (!route_counts.empty()) { ++route_counts[expert]; }
            if (seen[expert]) { continue; }
            seen[expert] = 1;
            route_first_order.push_back(expert);
        }
        if (!route_counts.empty()) {
            prefill_hot_order = route_first_order;
            std::stable_sort(prefill_hot_order.begin(), prefill_hot_order.end(),
                             [&route_counts](std::uint32_t a, std::uint32_t b) {
                                 return route_counts[a] > route_counts[b];
                             });
        }
    }
    std::vector<std::int32_t> distinct; // this layer's routes, deduplicated and sorted
    if (host_ != nullptr || cpu_path_switch() == CpuPathSwitch::On) {
        if (!route_first_order.empty()) {
            distinct.assign(route_first_order.begin(), route_first_order.end());
            std::sort(distinct.begin(), distinct.end());
            distinct.erase(std::unique(distinct.begin(), distinct.end()), distinct.end());
        } else {
            distinct.assign(route_ids, route_ids + values);
            std::sort(distinct.begin(), distinct.end());
            distinct.erase(std::unique(distinct.begin(), distinct.end()), distinct.end());
        }
    }
    // Ledger 111: on a prefill step the seats to ask for are this step's own routes. The static share
    // (and `count_`) is a decode hint - top-k plus the history the score keeps - and on a prefill it
    // only spends VRAM and link bytes on experts the step never routes to: 512 seats carried 103
    // experts a bank beyond the 409 the layer asked for, and each of those was uploaded too.
    if (seat_window && !distinct.empty()) {
        for (std::size_t index = 0; index < split_.size(); ++index) {
            hot_cap[index] = std::min<std::uint32_t>(
                hot_cap[index], static_cast<std::uint32_t>(distinct.size()));
        }
    }
    // One layer's wall, measured the way the [ctl] decode estimator measures it: the interval
    // between this call and this stream's previous one. Nothing else in this path stamps a whole
    // layer, and both queue-depth trims are ratios against exactly this interval.
    static thread_local std::chrono::steady_clock::time_point last_ensure_at{};
    double layer_wall_ms = 0.0;
    {
        const auto now = std::chrono::steady_clock::now();
        if (last_ensure_at.time_since_epoch().count() != 0) {
            layer_wall_ms =
                std::chrono::duration<double, std::milli>(now - last_ensure_at).count();
        }
        last_ensure_at = now;
    }
    int cpu_routes_this_layer = 0;
    for (auto& set : split_cpu_only_) { set.clear(); }
    // Ledger 110 (item A): a Device-only step runs no policy at all, so `split_cpu_only_` stays empty
    // and every branch that reads it - the upload list, the pool set, the placement word - degenerates
    // to "not a member". Nothing else in the block below is bypassed for any other step.
    if (!devroute_pred && cpu_path_switch() == CpuPathSwitch::On && host_ != nullptr &&
        !distinct.empty() &&
        !device_only_step) {
        auto& control = policy_controller();
        if (!(control.link_gbps > 0.0)) {
            // One 32 MiB mapped copy, best of three: the link this decision divides by. Probed here
            // because the split form is its own call path and the controller's probe otherwise
            // lives in the fused one.
            control.probe_link(static_cast<std::uint64_t>(2U << 20));
        }
        CpuLayerQuery query;
        query.routes = static_cast<int>(distinct.size());
        for (const auto& run : split_) {
            query.bytes_per_expert += static_cast<double>(run.entry.entry_bytes);
        }
        // The half's arithmetic for one route: gate + up + down, two FLOPs per MAC (the same
        // convention the benchmark's 778 GFLOPS is quoted in), times the columns this layer runs.
        // The column factor is not optional: a prefill tile is 64-128 rows per route, so a cost that
        // ignored it would price a prefill route at a decode route's price and buy a 128x mistake.
        double macs = 0.0;
        for (const auto& run : split_) { macs += static_cast<double>(run.expert.elements); }
        query.flops_per_expert    = 2.0 * macs * static_cast<double>(tokens);
        // Decision 4's shape term: the columns this layer verifies. A decode layer passes 1; a verify
        // pass passes its T, which is what makes the read amortise and the arithmetic not.
        query.tokens              = tokens;
        query.link_gbps           = control.link_gbps;
        query.upload_us_per_entry = control.signals.upload_us_per_expert;
        query.cold_read_us        = control.signals.cold_read_us_per_expert;
        // The critical path this layer's CPU half has to fit under. On this form the copy IS the
        // critical path - the layer waits on the pool's fill - so the measured copy time is the
        // number the Device path needs anyway, and the CPU half may take as long as it does.
        query.gpu_layer_ms        = last_cost_.upload_ms;
        query.upload_ms           = last_cost_.upload_ms;
        query.cpu_ms              = cpu_path_ledger().last_layer_cpu_ms;
        query.wall_ms             = layer_wall_ms;
        query.lanes               = static_cast<int>(std::max<std::uint32_t>(1U, control.signals.lanes_busy));
        // How much of the tier the CPU half would find warm: the residency's own fill counters,
        // differenced per layer. Unknown on the first layer, which the model reads as "cold".
        {
            const auto& stats = host_->stats();
            static thread_local std::uint64_t seen_hits = 0, seen_misses = 0;
            const std::uint64_t hits   = stats.hits - seen_hits;
            const std::uint64_t misses = stats.misses - seen_misses;
            seen_hits   = stats.hits;
            seen_misses = stats.misses;
            if (hits + misses > 0) {
                query.tier_warm = static_cast<double>(hits) /
                                  static_cast<double>(hits + misses);
            }
        }
        const auto budget = decide_cpu_layer_budget(query);
        cpu_path_ledger().note_budget(budget.cost_gpu_us, budget.cost_cpu_us, budget.budget_us);
        cpu_path_ledger().note_layer_routes(static_cast<int>(distinct.size()));
        cpu_path_ledger().last_flops_per_expert = query.flops_per_expert;
        // Does the tier already hold this expert on every run the CPU half will read? A route it
        // holds costs a memcpy out of the arena; one it does not costs a physical read, measured at
        // 4.5 ms an entry on this box against the pool's 42 us when the pages are already warm. The
        // ratio is after one saving either way - the upload the Device is spared - so among routes
        // equally cold to the pool the resident ones are free and the others are not.
        const auto tier_holds = [this](std::int32_t expert) {
            if (split_.empty()) { return false; }
            const auto id = static_cast<std::uint32_t>(expert);
            for (const auto& run : split_) {
                if (!host_->holds(run.bank, id)) { return false; }
            }
            return true;
        };
        if (budget.count > 0) {
            std::vector<std::int32_t> picked = distinct;
            std::stable_sort(picked.begin(), picked.end(), [&](std::int32_t a, std::int32_t b) {
                const bool held_a = tier_holds(a);
                const bool held_b = tier_holds(b);
                if (held_a != held_b) { return held_a; }
                const auto sa = hot_score_[static_cast<std::size_t>(a)];
                const auto sb = hot_score_[static_cast<std::size_t>(b)];
                if (sa != sb) { return sa < sb; }
                return a < b;
            });
            picked.resize(std::min<std::size_t>(static_cast<std::size_t>(budget.count),
                                                picked.size()));
            for (auto& set : split_cpu_only_) { set.assign(count_, 0); }
            for (const auto expert : picked) {
                for (auto& set : split_cpu_only_) {
                    set[static_cast<std::size_t>(expert)] = 1;
                }
            }
            cpu_routes_this_layer = static_cast<int>(picked.size());
        }
        // ---- decision 2's actuator: the misses, uploaded or answered on the half ------------------
        //
        // Until this line existed, decision 2 was a shadow: ffn.cpp priced it AFTER the fetch, when
        // the bytes had already moved, so its "cpu-half" answer could never change anything and the
        // seam's only witness was a printed verdict. Asked here it has a leg, and the leg is the
        // mechanism decision 3 already owns - membership of split_cpu_only_: a route that is not a
        // member is left off the upload list and out of the placement word, so it keeps no pool seat
        // and host_routed_ffn computes it against the pinned tier.
        //
        // The two decisions are complementary by construction, which is why they share one mask:
        // decision 3 names routes the tier ALREADY holds (their half costs no read, their copy costs
        // the transfer), decision 2 names the ones that would have to be fetched (their half costs a
        // read and saves the transfer). The second set is the only one whose copy bill starts with
        // m * transfer, so it is the only one where the layer form's read-back term can be paid off.
        //
        // Nothing runs with the policy off: the verdict is PoolCopy by the switch, misses are
        // collected and priced but never masked, and the layer is bit for bit the pre-decision-2 one.
        layer_leg_acted_ = false;
        const char* leg_name = "off";
        int         leg_miss = 0;
        double      leg_cross = -1.0;
        // A/B switch for the actuator alone, so its contribution can be measured apart from decision
        // 3's (which shares the mask). DEFAULT OFF, because it measured a loss: three arms of the same
        // command (-pg 64,32, decode 32) gave 6.38 tok/s with the policy off, 5.75 with the policy on
        // and this actuator off, and 2.48 with it on - 1389 of ~1550 layers answered "half". The
        // reason is in the rates it reads, not in the mask: `span_us_per_expert` is the BEST observed
        // span (57.8 us here) while `compute_us_per_expert` is an EWMA that had climbed to 1401 us, so
        // the crossing m* = readback/(span - copy) lands at 12 misses and every 8-10 miss layer is
        // judged "half cheaper" by a span that never applies at that size. Turning it on is a
        // measurement (NINFER_CPU_LEG_ACT=on), not a policy.
        static const bool leg_act = [] {
            const char* v = std::getenv("NINFER_CPU_LEG_ACT");
            return v != nullptr && std::strcmp(v, "on") == 0;
        }();
        if (cpu_path_switch() == CpuPathSwitch::On && leg_act) {
            std::vector<std::uint32_t> misses;
            for (const auto expert : distinct) {
                const auto id = static_cast<std::uint32_t>(expert);
                bool would_move = false;
                for (const auto& run : split_) {
                    if (!cache_->offset(ExpertCacheKey{run.bank, id}).has_value()) {
                        would_move = true;
                        break;
                    }
                }
                if (would_move) { misses.push_back(id); }
            }
            if (!misses.empty()) {
                CpuLayerLegQuery leg;
                leg.misses  = static_cast<int>(misses.size());
                leg.copy_us = control.signals.upload_us_per_expert;
                // P3.1: the same size-scoped rate the budget's divisor uses. The crossing this feeds
                // is readback/(cpu - copy), so a span measured at another size moves m* by that ratio
                // alone - which is how a 12-miss threshold landed on layers that only ever had 8.
                leg.cpu_us  = cpu_route_us_estimate(leg.misses);
                const auto verdict = decide_cpu_layer_leg(leg);
                cpu_path_ledger().note_layer_leg(verdict, leg.misses);
                leg_miss  = leg.misses;
                leg_cross = verdict.threshold;
                leg_name  = verdict.leg == CpuExpertLeg::CpuHalf   ? "half"
                            : verdict.leg == CpuExpertLeg::PoolCopy ? "copy"
                                                                    : "nodata";
                if (verdict.leg == CpuExpertLeg::CpuHalf && !budget.link_idle) {
                    // Two refusals, both measured rather than argued:
                    //   * an idle link makes the copy free, so there is nothing to save (the first
                    //     run of this actuator took all ten routes on `why=link idle` and bought
                    //     1.5 tok/s against 2.0 before it);
                    //   * the layer's CPU time is one budget, not two - whatever decision 3 already
                    //     spent comes off the same wall, so the misses only take the room that is
                    //     left (`budget_us / span` routes, decision 3's own divisor).
                    const double span_us = cpu_half_rate().span_us_per_expert;
                    std::size_t  extra   = misses.size();
                    if (budget.budget_us > 0.0 && span_us > 0.0) {
                        const auto fits = static_cast<long>(budget.budget_us / span_us) -
                                          static_cast<long>(budget.count);
                        extra = std::min<std::size_t>(extra, static_cast<std::size_t>(std::max<long>(0, fits)));
                    }
                    if (extra != 0) {
                        // The coldest first: the same ranking the pool fills its spare seats from, so
                        // the experts left to the half are the ones least likely to be wanted again.
                        std::stable_sort(misses.begin(), misses.end(),
                                         [&](std::uint32_t a, std::uint32_t b) {
                                             return hot_score_[a] < hot_score_[b];
                                         });
                        for (auto& set : split_cpu_only_) {
                            // Decision 3 may have left the mask unallocated; a mask with no bits set
                            // reads as "no member" everywhere, so allocating it here changes nothing
                            // by itself - the misses below are what it is for.
                            if (set.empty()) { set.assign(count_, 0); }
                            for (std::size_t i = 0; i < extra; ++i) {
                                set[static_cast<std::size_t>(misses[i])] = 1;
                            }
                        }
                        cpu_routes_this_layer += static_cast<int>(extra);
                        cpu_path_ledger().note_layer_leg_acted(static_cast<int>(extra));
                        layer_leg_acted_ = true;
                    }
                }
            }
        }
        // Per layer, as the ratio is taken: what the model charged on each side, the cap it was cut
        // to, why, and the two rates the count was divided by (span = tier fill + arithmetic,
        // compute = the arithmetic alone). `held` is the residency the CPU half would have found:
        // the read the model prices at `cold_read_us` is only paid for the routes outside it, so the
        // ratio cannot reach its own steady state until this number is high - a ratio priced on a
        // tier that holds nothing is priced on a physical read per route.
        std::size_t held_candidates = 0;
        for (const auto expert : distinct) {
            if (tier_holds(expert)) { ++held_candidates; }
        }
        std::fprintf(stderr,
                     "[cpu-path] layer=%llu routes=%zu cpu=%d (%.0f%%) held=%zu/%zu | est "
                     "copy=%.0fus cpu=%.0fus "
                     "cap=%.0fus why=%s | leg=%s(m=%d m*=%.1f) | link=%.1fGB/s span=%.1fus "
                     "compute=%.1fus per exp "
                     "(%.0f GFLOPS)\n",
                     static_cast<unsigned long long>(control.layers + 1), distinct.size(),
                     cpu_routes_this_layer,
                     distinct.empty() ? 0.0
                                      : 100.0 * cpu_routes_this_layer /
                                            static_cast<double>(distinct.size()),
                     held_candidates, distinct.size(),
                     budget.cost_gpu_us, budget.cost_cpu_us, budget.budget_us, budget.why,
                     leg_name, leg_miss, leg_cross,
                     control.link_gbps,
                     cpu_half_rate().span_us_per_expert < 0.0
                         ? 0.0
                         : cpu_half_rate().span_us_per_expert,
                     cpu_half_rate().compute_us_per_expert < 0.0
                         ? 0.0
                         : cpu_half_rate().compute_us_per_expert,
                     cpu_half_rate().cpu_gflops);
        std::fflush(stderr);
    }
    // port (sm_89): a MEASUREMENT switch, not a policy. The cost model refuses to hand routes over
    // (`why=copy already cheaper`), which is right but leaves the CPU half's rate unmeasurable at
    // decode width: every observation so far comes from a prefill chunk, where the wide team runs 55
    // columns and the per-route figure is amortised. This forces exactly N distinct routes onto the
    // half so `NINFER_CPU_SMALL_TEAM` can be swept against a fixed load. It never fires unless the
    // variable is set, so no schedule changes.
    if (cpu_path_switch() == CpuPathSwitch::On && !device_only_step) {
        if (const char* value = std::getenv("NINFER_CPU_FORCE_ROUTES"); value != nullptr && *value != '\0') {
            const auto wanted_routes = static_cast<std::size_t>(std::strtoul(value, nullptr, 10));
            // One bank, not every layer. Forcing the first N routes of every layer was measured to
            // turn the tier over on each one, and the wall then follows the artifact rather than the
            // arithmetic - four routes gave 0.9 tok/s identically at one lane and at sixteen. Pinned
            // to a single bank the same experts stay in the tier after the first token, so what the
            // sweep measures is the compute. `NINFER_CPU_FORCE_BANK` picks it (default 0, the first
            // role of the first layer under either bank-numbering convention).
            const char* bank_env = std::getenv("NINFER_CPU_FORCE_BANK");
            const auto bank_gate =
                bank_env != nullptr && *bank_env != '\0'
                    ? static_cast<std::uint32_t>(std::strtoul(bank_env, nullptr, 10))
                    : 0U;
            // A bank is not a layer: the gate bank's id is the same on every layer, so FORCE_BANK can
            // never aim at one layer's format. NINFER_CPU_FORCE_LAYER can - and the artifact's gate/up
            // format changes with the layer (iq2_xs on ten, iq3_s on thirteen, iq2_s on ten, iq2_xxs on
            // nine, iq3_xxs on six), so a single bank's rows exercise exactly one of the five A8
            // kernels end to end. That switch is what turns "unit-checked" into "the golden sequence
            // still comes out".
            const char* layer_env  = std::getenv("NINFER_CPU_FORCE_LAYER");
            const bool by_layer    = layer_env != nullptr && *layer_env != '\0';
            const auto want_layer =
                by_layer ? static_cast<std::uint64_t>(std::strtoull(layer_env, nullptr, 10)) : 0ull;
            const bool fires =
                by_layer ? (policy_controller().layers == want_layer)
                         : (static_cast<std::uint32_t>(split_[0].bank) == bank_gate);
            if (fires) {
                std::size_t taken = 0;
                for (const auto expert : distinct) {
                    if (taken >= wanted_routes) { break; }
                    const auto id = static_cast<std::uint32_t>(expert);
                    bool moved    = false;
                    for (const auto& set : split_cpu_only_) {
                        if (!set.empty() && set[static_cast<std::size_t>(id)] != 0) {
                            moved = true;
                            break;
                        }
                    }
                    if (moved) { continue; }
                    for (auto& set : split_cpu_only_) {
                        if (set.empty()) { set.assign(count_, 0); }
                        set[static_cast<std::size_t>(id)] = 1;
                    }
                    ++cpu_routes_this_layer;
                    ++taken;
                }
            }
        }
    }
    // P4.6b: a profile seat plan is an exact partition (pool = profile core, tier = complement in
    // permanent seats), so the CPU half may only take a route the tier actually seats. Handing it
    // a core expert makes host->ensure() decline the page (claim returns no slot) and the CPU reads
    // offset 0. Restrict the mask to the plan's complement. A no-op when the policy is off.
    if (decode_step_ && !static_placement_ && static_host_seats_ && host_ != nullptr &&
        host_->seat_plan_installed()) {
        std::vector<std::uint8_t> hosted(static_cast<std::size_t>(count_), 0);
        for (std::size_t index = 0; index < split_.size(); ++index) {
            auto& mask = split_cpu_only_[index];
            if (mask.empty()) { continue; }
            std::fill(hosted.begin(), hosted.end(), std::uint8_t{0});
            for (const auto expert : host_->static_seat_experts(split_[index].bank)) {
                if (expert < hosted.size()) { hosted[expert] = 1; }
            }
            for (std::size_t e = 0; e < mask.size(); ++e) {
                if (mask[e] != 0 && hosted[e] == 0) { mask[e] = 0; }
            }
        }
        std::size_t counted = 0;
        if (!split_cpu_only_.empty()) {
            for (const auto bit : split_cpu_only_[0]) { counted += bit != 0 ? 1U : 0U; }
        }
        cpu_routes_this_layer = static_cast<int>(counted);
    }
    split_cpu_routes_ = static_cast<std::uint32_t>(cpu_routes_this_layer);

    // NINFER_PREFILL_FAST_SET (default off): a wide prefill chunk's set is its own route union, and
    // that union is already materialised in `distinct`. The general path rebuilds the upload key
    // list from the raw 49k route values and sorts it down to the ~540 unique (bank, expert)
    // pairs - measured ~1 ms of the layer's host `ensure` span. `distinct` x runs is exactly that
    // set (order after the sort is identical), so the fast path pushes those 540 keys directly.
    // The placement order in `wanted` is the generic first-occurrence order (built once from the
    // same route scan); a first experiment that replaced it with a *sorted* distinct changed which
    // routes were addressable once a chunk's distinct set exceeded a bank's capacity and altered
    // routing - the ordered vector below is checked against the generic distinct sequence.
    bool prefill_cpu_mask_empty = true;
    for (const auto& mask : split_cpu_only_) {
        if (!mask.empty()) { prefill_cpu_mask_empty = false; break; }
    }
    bool prefill_ring_empty = true;
    for (const auto slot : ring_slots) {
        if (slot != 0) { prefill_ring_empty = false; break; }
    }
    bool fast_set_static_ok = prefill_fast_set_static && static_placement_ && seat_window;
    for (std::size_t index = 0; index < split_.size() && fast_set_static_ok; ++index) {
        if (distinct.size() < hot_cap[index]) { fast_set_static_ok = false; }
    }
    const bool prefill_fast_set = prefill_fast_set_env && seat_window && !devroute_pred && !frozen_ &&
                                  (!static_placement_ || fast_set_static_ok) &&
                                  prefill_cpu_mask_empty && prefill_ring_empty &&
                                  wide_step && distinct.size() <= count_;

    std::array<std::vector<std::uint32_t>, 3> wanted;
    std::vector<std::uint32_t> ranked; // built once: the ranking is per expert, not per run
    std::vector<bool> chosen(count_, false);
    std::uint32_t inside_gate = 0;
    // When prefill_fast_set holds, every run's generic set is exactly "distinct in order of first
    // occurrence" (hot_cap == distinct.size(), CPU mask empty): the route scan fills the whole set
    // and the split_prev_/ranked top-ups never run. Build that order once here instead of running
    // the same 16k-value scan three times, and hand the same vector to all runs.
    std::vector<std::uint32_t> prefill_ordered;
    if (prefill_fast_set) {
        if (!route_first_order.empty()) {
            prefill_ordered = route_first_order;
        } else {
            prefill_ordered.reserve(distinct.size());
            std::fill(chosen.begin(), chosen.end(), false);
            for (std::size_t i = 0; i < values; ++i) {
                const auto expert = static_cast<std::uint32_t>(route_ids[i]);
                if (expert >= chosen.size() || chosen[expert]) { continue; }
                chosen[expert] = true;
                prefill_ordered.push_back(expert);
            }
        }
    }
    for (std::size_t index = 0; index < split_.size(); ++index) {
        auto& set = wanted[index];
        set.reserve(capacity[index]);
        if (prefill_fast_set) {
            const bool hot_order =
                want_hot_order && distinct.size() > hot_cap[index] &&
                !prefill_hot_order.empty();
            set = hot_order ? prefill_hot_order : prefill_ordered;
            if (static_placement_) {
                // The static recipe keeps the generic path's cap: first `hot_cap` distinct in route
                // order. Same vector, same order, same size as the loop the generic path would run.
                if (set.size() > hot_cap[index]) { set.resize(hot_cap[index]); }
                split_prev_[index] = set;
                std::fill(chosen.begin(), chosen.end(), false);
                for (const auto expert : set) { chosen[expert] = true; }
                if (index == 0) {
                    for (std::size_t i = 0; i < values; ++i) {
                        if (chosen[static_cast<std::size_t>(route_ids[i])]) { ++inside_gate; }
                    }
                }
            } else {
                split_prev_[index] = set;
                if (index == 0) { inside_gate = static_cast<std::uint32_t>(values); }
            }
            continue;
        }
        // P4.1b: startup-fixed pool placement. A fixed set only pays if it stays exact, because the
        // placement table is published once and nothing may move it afterwards; handing a route to
        // the CPU half would change the merge form's rounding (f88fcf054) and is what makes the
        // plain freeze arm unusable here. So each run keeps the same profile-ranked core for the
        // whole run and ADMITS a route outside it by swapping out the coldest member this step does
        // not route. Only the runs an admission touched change their table, which is exactly what
        // the 2 KiB publish in publish_split_run() sees.
        //
        // Decode only: a prefill chunk routes ~8x the ids per token and would churn the fixed core
        // every chunk, so token counts above kSplitSetUpdateTokens keep today's path untouched.
        // P4.2: a seat plan replaces the id-prefix partition, so with one installed the fixed set may
        // follow the same profile ranking even though the tier is in static-seat mode: the pool's
        // profile core and the tier's profile complement are then disjoint and together cover every
        // expert id, which is what keeps every route off the CPU half.
        const bool planned_tier = static_host_seats_ && host_ != nullptr && host_->seat_plan_installed();
        // P4.6b: decode on a profile seat plan. The tier's permanent pages are the profile complement,
        // so the pool's set must be the disjoint profile core - the id-prefix set this mode used to
        // install for decode is not the plan's complement, so any route outside the prefix had no
        // seat in EITHER half: host->ensure() declined it (claim returns no slot) and the CPU half
        // then read the gate/up/down view at offset 0, i.e. another expert's bytes. That is the
        // NaN bug. No admissions here: a seat plan is an EXACT partition, and swapping the coldest
        // core member for a route would make the swapped-out expert unaddressable the moment the
        // router wants it again. The core is built once per layer and held for the whole run.
        // Prefill is deliberately not on this branch: the seat partition is decode-only (its tier is
        // switched to the plain window cache for a prefill chunk), so a chunk keeps its own set.
        if (planned_tier && !frozen_ && decode_step_ && ring_slots[index] == 0 && !devroute_pred) {
            auto& fixed = static_set_[index];
            if (fixed.empty()) {
                if (ranked.empty()) {
                    ranked.resize(count_);
                    std::iota(ranked.begin(), ranked.end(), 0U);
                    std::stable_sort(ranked.begin(), ranked.end(),
                                     [&](std::uint32_t a, std::uint32_t b) {
                                         return precedes(a, b, hot_score_, cold_rank_);
                                     });
                }
                const std::size_t seats = std::min<std::size_t>(
                    cache_->resident_capacity(split_[index].bank),
                    static_cast<std::size_t>(count_));
                // The core is the complement of the INSTALLED seat plan, not a second ranking:
                // two rankings over equal scores (many profile rows are zero) can break a tie
                // differently, and an expert in neither half is the offset-0 bug again. Excluding
                // the plan's experts makes the partition exact by construction.
                std::vector<std::uint8_t> on_host(static_cast<std::size_t>(count_), 0);
                for (const auto expert : host_->static_seat_experts(split_[index].bank)) {
                    if (expert < on_host.size()) { on_host[expert] = 1; }
                }
                fixed.reserve(seats);
                for (const auto expert : ranked) {
                    if (fixed.size() >= seats) { break; }
                    if (on_host[expert] != 0) { continue; }
                    if (!split_cpu_only_[index].empty() &&
                        split_cpu_only_[index][static_cast<std::size_t>(expert)] != 0) {
                        continue;
                    }
                    fixed.push_back(expert);
                }
                ++static_builds_;
            }
            set = fixed;
            std::fill(chosen.begin(), chosen.end(), false);
            for (const auto expert : set) { chosen[expert] = true; }
            split_prev_[index] = set;
            if (index == 0) {
                for (std::size_t i = 0; i < values; ++i) {
                    if (chosen[static_cast<std::size_t>(route_ids[i])]) { ++inside_gate; }
                }
            }
            continue;
        }
        if (static_placement_ && !frozen_ && (!static_host_seats_ || planned_tier) &&
            ring_slots[index] == 0 && !devroute_pred && decode_step_) {
            auto& fixed = static_set_[index];
            if (fixed.empty()) {
                if (ranked.empty()) {
                    ranked.resize(count_);
                    std::iota(ranked.begin(), ranked.end(), 0U);
                    std::stable_sort(ranked.begin(), ranked.end(),
                                     [&](std::uint32_t a, std::uint32_t b) {
                                         return precedes(a, b, hot_score_, cold_rank_);
                                     });
                }
                fixed.reserve(capacity[index]);
                for (const auto expert : ranked) {
                    if (fixed.size() >= capacity[index]) { break; }
                    if (!split_cpu_only_[index].empty() &&
                        split_cpu_only_[index][static_cast<std::size_t>(expert)] != 0) {
                        continue; // P3: the CPU half's expert holds no seat
                    }
                    fixed.push_back(expert);
                }
                ++static_builds_;
            }
            set = fixed;
            std::fill(chosen.begin(), chosen.end(), false);
            for (const auto expert : set) { chosen[expert] = true; }
            bool changed         = false;
            std::uint32_t admits = 0;
            for (std::size_t i = 0; i < values; ++i) {
                const auto expert = static_cast<std::uint32_t>(route_ids[i]);
                if (chosen[expert]) { continue; }
                if (!split_cpu_only_[index].empty() && split_cpu_only_[index][expert] != 0) {
                    chosen[expert] = true; // P3: leaves no seat, but is not an admission either
                    continue;
                }
                chosen[expert] = true;
                if (set.size() < capacity[index]) {
                    set.push_back(expert);
                } else {
                    // The stored set is profile-ranked, coldest last, so the tail is the right end
                    // to take from - unless the step itself routes a tail member.
                    std::size_t victim = set.size();
                    for (std::size_t k = set.size(); k-- > 0;) {
                        const auto candidate = set[k];
                        bool routed          = false;
                        for (std::size_t j = 0; j < values; ++j) {
                            if (static_cast<std::uint32_t>(route_ids[j]) == candidate) {
                                routed = true;
                                break;
                            }
                        }
                        if (!routed) {
                            victim = k;
                            break;
                        }
                    }
                    if (victim == set.size()) { continue; } // every member is routed this step
                    chosen[set[victim]] = false;
                    set[victim]         = expert;
                }
                ++admits;
                changed = true;
            }
            if (changed) {
                fixed = set;
                static_admits_ += admits;
                ++static_changed_;
            }
            split_prev_[index] = set;
            if (index == 0) {
                for (std::size_t i = 0; i < values; ++i) {
                    if (chosen[static_cast<std::size_t>(route_ids[i])]) { ++inside_gate; }
                }
            }
            continue;
        }
        if (frozen_ && !split_frozen_[index].empty()) {
            set = split_frozen_[index];
            continue;
        }
        if (static_host_seats_ && decode_step_) {
            // P4.6a: the same partition freeze_split() holds to. The seat plan's `held` is the
            // bank's resident capacity and claim() addresses a seat as `expert - held`, so the
            // pool's set is exactly the id prefix of that length. Routes are deliberately NOT added
            // on top: a route the pool does not hold already has a permanent seat (that is what the
            // plan buys), and seating it here would evict a prefix member the plan still prices a
            // seat for - which is the hole this fixes. The prefix is also what the tier preheated,
            // so the pages and the mapping name the same expert without a copy.
            const auto seats = std::min<std::size_t>(
                cache_->resident_capacity(split_[index].bank), static_cast<std::size_t>(count_));
            set.resize(seats);
            std::iota(set.begin(), set.end(), 0U);
            split_prev_[index] = wanted[index];
            if (index == 0) {
                for (std::size_t i = 0; i < values; ++i) {
                    const auto expert = static_cast<std::size_t>(route_ids[i]);
                    if (expert < seats && (split_cpu_only_[index].empty() ||
                                           split_cpu_only_[index][expert] == 0)) {
                        ++inside_gate;
                    }
                }
            }
            continue;
        }
        std::fill(chosen.begin(), chosen.end(), false);
        // Routes first, then what the pool already holds. The order is the difference between a
        // set that converges and one that thrashes: filling the held set first let 128 residents
        // take every seat, so this step's own routes did not fit and fell to the CPU half
        // (host_routes 7 of 10). Routes first keeps them addressable and still retains the rest.
        //
        // Q20: with the Device ring armed the routes are left to it, exactly as on the fused path
        // (ensure()'s `if (!ring_device_admit)` guard): the kernel admits the ones the tier holds
        // into the ring seats and names their slots, so letting the hot set take them first would
        // make every admission a no-op.
        //
        // Only on a decode step. A prefill chunk routes 550+ values through 8 seats a bank, so the
        // ring cannot serve it - keeping the routes out of the set there hands almost all of them
        // to the host leg for nothing (measured: the set was built from cold experts alone and the
        // chunk died in layer 1 with std::bad_alloc, which is the host leg's own workspace bill).
        const bool ring_takes_routes = ring_slots[index] != 0 && decode_step_;
        const bool hot_order =
            want_hot_order && distinct.size() > hot_cap[index] &&
            !prefill_hot_order.empty() && set.empty();
        const auto scan_count = hot_order ? prefill_hot_order.size() : values;
        for (std::size_t i = 0; i < scan_count && !ring_takes_routes &&
                               set.size() < hot_cap[index];
             ++i) {
            const auto expert = hot_order ? prefill_hot_order[i]
                                          : static_cast<std::uint32_t>(route_ids[i]);
            if (chosen[expert]) { continue; }
            chosen[expert] = true;
            // P3: a route the CPU half owns keeps no pool seat. It is marked chosen so neither the
            // held set below nor the ranking hands it a seat back; the next-best expert takes the
            // seat instead, and nothing is staged for it (only the routes above are uploaded), so
            // the seat costs no traffic - it is a placement, not a copy.
            if (!split_cpu_only_[index].empty() && split_cpu_only_[index][expert] != 0) {
                continue;
            }
            set.push_back(expert);
        }
        if (ranked.empty() && refresh) {
            ranked.resize(count_);
            std::iota(ranked.begin(), ranked.end(), 0U);
            std::stable_sort(ranked.begin(), ranked.end(), [&](std::uint32_t a, std::uint32_t b) {
                return precedes(a, b, hot_score_, cold_rank_);
            });
        }
        if (!refresh) {
            // port (sm_89): last layer's set, in place. Rescanning the cache's 512 slots and
            // re-sorting the score every layer was what was left in the layout window after the
            // upload fell to 0.4 ms; a decode step only changes by the routes that arrived.
            for (const auto expert : split_prev_[index]) {
                if (set.size() >= hot_cap[index]) { break; }
                if (expert >= chosen.size() || chosen[expert]) { continue; }
                chosen[expert] = true;
                if (!split_cpu_only_[index].empty() &&
                    split_cpu_only_[index][static_cast<std::size_t>(expert)] != 0) {
                    continue; // P3: the CPU half's expert holds no seat, see the routes loop
                }
                set.push_back(expert);
            }
        }
        if (set.size() < hot_cap[index]) {
            if (ranked.empty()) {
                ranked.resize(count_);
                std::iota(ranked.begin(), ranked.end(), 0U);
                std::stable_sort(ranked.begin(), ranked.end(), [&](std::uint32_t a, std::uint32_t b) {
                    return precedes(a, b, hot_score_, cold_rank_);
                });
            }
            for (const auto expert : ranked) {
                if (set.size() >= hot_cap[index]) { break; }
                if (chosen[expert]) { continue; }
                chosen[expert] = true;
                if (!split_cpu_only_[index].empty() && split_cpu_only_[index][expert] != 0) {
                    continue; // P3: the CPU half's expert holds no seat, see the routes loop
                }
                set.push_back(expert);
            }
        }
        split_prev_[index] = wanted[index];
        if (index == 0) {
            for (std::size_t i = 0; i < values; ++i) {
                const auto expert = static_cast<std::size_t>(route_ids[i]);
                // P3: a route the CPU half owns is not "inside" anything the pool covers, so it is
                // not counted towards the coverage the panel reports.
                if (!split_cpu_only_[index].empty() && split_cpu_only_[index][expert] != 0) {
                    continue;
                }
                if (chosen[expert]) { ++inside_gate; }
            }
        }
    }

    // Q20 second leg, filled BEFORE the tables are built: a slot claimed after them still holds the
    // previous expert. Per run: each run's pool set is different, so its complement is too.
    layout_set_done = std::chrono::steady_clock::now();
    probe.mark(7);
    // Ledger 112: the fill's own switch. A prefill step is the only place it is armed - it is the one
    // step whose three runs are installed together and then read by one upload turn, so a fill that
    // lands off the layer thread is a real overlap there and nowhere else today. `=0` is the rollback
    // to the serial shape of ledger 111 without a rebuild.
    static const char* fill_async_env = std::getenv("NINFER_HOST_FILL_ASYNC");
    const bool async_fill = seat_window && host_ != nullptr && wide_step &&
                            !(fill_async_env != nullptr && std::strcmp(fill_async_env, "0") == 0);
    if (seat_window && host_ != nullptr) {
        // Ledger 112: the seats this step's three runs install are not evictable by each other. The
        // Device pool has had this since ledger 111 (cache_->begin_step below); the host tier's
        // dynamic range is shared by stride class, so without it the up run could take the gate run's
        // seats before the uploader ever read them.
        std::vector<std::uint32_t> runs;
        runs.reserve(split_.size());
        for (const auto& run : split_) { runs.push_back(run.bank); }
        host_->begin_step(runs);
    }
    // Ledger 136: the tier is a PREFILL leg. A decode step's routes turn over every token, so filling
    // them buys a copy nobody re-reads and costs the tier its seats (ledger 130: decode 13.0-14.4
    // tok/s with the fill off against 10.6-12.2 with it on). A chunk's routes are one wide set read
    // once by the uploader, which is the only shape where SSD -> RAM -> VRAM can overlap the layer.
    // `NINFER_HOST_FILL_DECODE=1` restores the old always-on shape for an A/B on one binary.
    static const bool fill_decode = std::getenv("NINFER_HOST_FILL_DECODE") != nullptr;
    const bool fill_this_step = wide_step || fill_decode;
    // Audit 249 (Flash-Next 4K prefill, frozen final2 + [op] split): the wide prefill chunk's
    // host-tier fill is a net loss. Its reads (artifact -> RAM tier) run on the producer thread
    // while this step's upload_one loop asks arena_image() per key; both take the tier's mutex_,
    // so the 64-key pick loop measured 6.67 us/key with the fill on against 1.26 us/key with
    // `NINFER_SKIP_HOST_FILL=1` (same binary, same 58k ops), and prefill went 2070/2120 ->
    // 2630/2610 tok/s (interleaved A/B, +25%). The tier is a cache: skipping the fill leaves the
    // static seats as they are and the uploader falls back to its artifact-read path for the
    // misses (it already did for ~95% of the bytes - `[upload-src] ssd=`), so the same bytes reach
    // the same slots with the same set/order. `NINFER_SKIP_HOST_FILL=1` skips it globally;
    // NINFER_PREFILL_SKIP_HOST_FILL (this gate) skips it for prefill chunks only, leaving every
    // decode step exactly as before. Both stay opt-out-able; defaults live in the Qwen4Exp family
    // block (model_instance.cpp).
    static const bool prefill_skip_host_fill = [] {
        const char* value = std::getenv("NINFER_PREFILL_SKIP_HOST_FILL");
        return value != nullptr && value[0] != '\0' && value[0] != '0';
    }();
    static const bool skip_host_fill_env = std::getenv("NINFER_SKIP_HOST_FILL") != nullptr;
    const bool skip_host_fill = skip_host_fill_env || (prefill_skip_host_fill && wide_step);
    if (host_ != nullptr && fill_this_step && !skip_host_fill) {
        static thread_local std::vector<std::uint8_t> in_wanted;
        // Ledger 113: the targets are the union of this step's routes and the set the pool installs.
        // The pool's set can name experts the routes do not (the ranking and the previous set fill
        // the cap once the routes have taken their seats), and every member of it is uploaded - so
        // the RAM leg has to hold those too, or the upload reads the artifact for bytes the tier
        // could hold. That leg measured 81 uploads / 46.5 MB on the 452-token prompt, 3 per layer,
        // each of them `[arena-miss] ... why=no slot`: not the arena refusing, the fill never asked.
        static thread_local std::vector<std::int32_t> candidates;
        if (in_wanted.size() != count_) { in_wanted.assign(count_, 0); }
        for (std::size_t index = 0; index < split_.size(); ++index) {
            auto& targets = split_host_targets_[index];
            targets.clear();
            std::fill(in_wanted.begin(), in_wanted.end(), std::uint8_t{0});
            for (const auto expert : wanted[index]) {
                if (expert < in_wanted.size()) { in_wanted[expert] = 1; }
            }
            candidates.assign(distinct.begin(), distinct.end());
            // Ledger 113: on a seat-window step the pool also seats `wanted` members the routes do
            // not name (the ranking and the previous set fill the cap once the routes have taken
            // their seats), and those are uploaded all the same. Without them the tier answered
            // "no slot" for 3 experts a layer - 81 uploads / 46.5 MB on the 452-token prompt - and
            // the upload read the artifact. The union is taken only here: a decode step's `wanted`
            // is the held set, so filling it would turn the tier over on every token (measured:
            // decode 4.0 -> 1.6 tok/s) for bytes the pool already holds.
            if (wide_step) {
                candidates.insert(candidates.end(), wanted[index].begin(), wanted[index].end());
            }
            std::sort(candidates.begin(), candidates.end());
            candidates.erase(std::unique(candidates.begin(), candidates.end()), candidates.end());
            for (const auto expert : candidates) {
                const auto id = static_cast<std::uint32_t>(expert);
                // port (sm_89): the question is "will the pool SEAT this route", not "does the pool
                // hold it now". The set this answer belongs to is installed a few hundred lines
                // below (`set_resident_experts(wanted[index])`), so asking the current slot table
                // answers something that is about to be stale in one direction and costs a lock in
                // the other: measured on this artifact, 30 `expert_slot` calls a layer (three runs,
                // ten routes) came to 0.29 ms of the 0.49 ms this block spent, and the tier fill they
                // drove then read 2.8-4.8 experts a layer off the artifact (0.14-0.25 ms) for bytes
                // the pool was about to take itself. `[split-form]` reported 10 of 10 routes
                // addressable on every layer throughout, so none of it could be read by the CPU half.
                //
                // Asking `wanted` makes the target set exactly "the routes the pool will not seat",
                // which is what the CPU half will read, and nothing otherwise. That keeps the tier's
                // purpose: a route that lands on the half - because the pool's set is full, or because
                // decision 3 handed it over (those never enter `wanted`) - is still filled before the
                // tables are built, which is the ordering Q20 needs.
                //
                // `install` is what makes `wanted` the answer at all: it is the flag that says this
                // layer's set reaches the pool. When it is false - a prefill chunk whose set is
                // already wide enough - the pool keeps the previous set, and the only true answer is
                // the slot table, so that branch is left exactly as it was. The change therefore
                // reaches the decode case only, which is where it was measured.
                //
                // Skipping this block entirely (`NINFER_SKIP_HOST_FILL=1`) measured decode at
                // 13.0/14.0/14.4 tok/s against 10.6/10.9/12.2 with it, golden identical in all six
                // runs; this change reaches the same bytes-through-the-tier result without turning the
                // tier off, so a layer that does have host routes keeps its pinned source.
                const bool pool_serves =
                    install ? (id < in_wanted.size() && in_wanted[id] != 0)
                            : cache_->expert_slot(split_[index].bank, id).has_value();
                // Ledger 111: the tier is the RAM leg of "SSD -> RAM -> VRAM", so it holds a copy of
                // the routes whether or not the pool seats them. Filling only the pool's complement
                // inverted the model: with the window seated that complement is empty, the tier went
                // cold, and every upload fell through to a per-upload artifact read (`[arena-trace]
                // ... refused=no slot`, `[upload-src] ssd=` the whole turn). The exception is the
                // second-chance leg of a decode step, whose target set is the routes the pool is
                // about to take itself - that one is left exactly as it was.
                // Ledger 113: a prefill step uploads every member of the pool's set, so the tier must
                // answer for those too; a decode step's `wanted` is the held set it already has, and
                // filling all of it would turn the tier over on every token (measured: 4.0 -> 1.6
                // tok/s). What a decode step does upload is the members with no pool slot yet - the
                // same predicate the upload byte count uses - so the tier takes exactly those.
                const bool pool_seat =
                    wide_step && id < in_wanted.size() && in_wanted[id] != 0;
                const bool uploading =
                    cache_ != nullptr &&
                    !cache_->offset(ExpertCacheKey{split_[index].bank, id}).has_value();
                const bool ram_tier = seat_window ? true : (!pool_serves || pool_seat || uploading);
                if (ram_tier) { targets.push_back(expert); }
            }
            // A run's complement can be wider than the tier's dynamic range: three runs price their
            // experts differently, so one quota cannot cover all three complements (that is why the
            // static stripe stays on the fused form). Asking the tier for more than it holds is
            // refused inside the fill, and a refused fill would abort the layer; the documented
            // answer is that the tier keeps what fits and the CPU half serves the rest, so the
            // target set is cut to the range, hottest first, and the rest stays a CPU route.
            //
            // Ledger 111: the range is the bank's own stripe, not the whole tier. `routed_capacity()`
            // is the tier's total over every bank, and a target list longer than one bank's stripe
            // makes the fill evict the slots it placed earlier in the same call (409 wanted, 350
            // seats). Cut to the stripe instead: that is the number of experts this bank can hold at
            // once, and the rest is read from the artifact once rather than twice.
            // Ledger 112: `routed_slots_per_bank()` is the whole routed range divided by the bank
            // count, which mixes a 1 MiB down slot with three 0.5 MiB gate/up slots and capped every
            // prefill run at 349 seats while the class run it fills holds ~20k. `routed_slots_for_bank`
            // answers with the bank's own class, so a layer that routes 466 experts in one bank keeps
            // all of them in RAM - and the upload stops falling back to the artifact for the 117 it
            // could not place (the `src_ssd` this item exists to remove). `NINFER_HOST_FILL_STRIPE=1`
            // is the A/B rollback to the equal share.
            static const bool fill_stripe = std::getenv("NINFER_HOST_FILL_STRIPE") != nullptr;
            const auto room = seat_window ? (fill_stripe ? host_->routed_slots_per_bank()
                                                         : host_->routed_slots_for_bank(
                                                               split_[index].bank))
                                          : host_->routed_capacity();
            if (targets.size() > room) {
                std::stable_sort(targets.begin(), targets.end(),
                                 [&](std::int32_t a, std::int32_t b) {
                                     // V10-14: the same seat order the pool uses, prior included.
                                     return precedes(static_cast<std::uint32_t>(a),
                                                     static_cast<std::uint32_t>(b), hot_score_,
                                                     cold_rank_);
                                 });
                targets.resize(room);
                std::sort(targets.begin(), targets.end());
            }
            if (!targets.empty()) {
                fill_targets += targets.size();
                if (async_fill) {
                    // Ledger 112: handed to the SSD -> RAM producer. The layer thread keeps the pool's
                    // install, its publish and the upload list, and waits once in fill_barrier().
                    host_->submit_fill(ExpertBankId{split_[index].bank},
                                       std::span<const std::int32_t>(targets));
                    continue;
                }
                const auto ensure_begin = std::chrono::steady_clock::now();
                host_->ensure(ExpertBankId{split_[index].bank},
                              std::span<const std::int32_t>(targets), nullptr);
                fill_ensure_us = std::chrono::duration<double, std::micro>(
                                     std::chrono::steady_clock::now() - ensure_begin)
                                     .count();
            }
        }
        // Ledger 117: the read leg's second job - one step ahead. `layout` was 112.5-119 ms a layer at
        // 3039 columns and ~83 ms of it was the reads of THIS step's three runs (589 MiB at 7.4 GB/s,
        // `[fill]`), which cannot be hidden inside one layer: the DMA leg has no bytes to drain until
        // the reads produce them, and the producer's queue empties at every step boundary, so run 0's
        // read latency landed on the layer every time (83 ms of read + ~27 ms of run-0 latency is the
        // 108-113 ms `front`). The tier's keys are (bank, expert) and a bank IS one layer's run, so the
        // next layer's three banks are free address space: their reads can be queued here, behind this
        // step's own jobs, and drained by the producer while this layer computes and uploads.
        {
            // Ledger 117: `NINFER_HOST_FILL_AHEAD=0` off, `=all` the next layer's whole run, unset
            // `prev` (the ids this step routed). Measured at 3039 columns with the shipped tier
            // (ledger 117 table): the whole run covers every route of the next layer but reads 2x the
            // bytes and evicted this step's own seats (`src_ssd` 182 MB came back, 309 tok/s); the
            // previous step's ids read what the fill reads anyway and covered 72% of the next layer's
            // bytes four layers in a row (own fill left with 167 of 587 MiB a layer), 322-334 tok/s.
            static const std::string ahead_mode = [] {
                const char* v = std::getenv("NINFER_HOST_FILL_AHEAD");
                return std::string(v == nullptr ? "prev" : v);
            }();
            static thread_local std::vector<std::int32_t> ahead_all;
            static thread_local std::vector<std::int32_t> ahead_prev;
            const bool prefill_step = wide_step;
            if (ahead_all.size() != count_) {
                ahead_all.resize(count_);
                for (std::size_t i = 0; i < ahead_all.size(); ++i) {
                    ahead_all[i] = static_cast<std::int32_t>(i);
                }
            }
            // P2 v2 (ledger 149): the chunk-level plan table, behind NINFER_CHUNK_PLAN. The plan is
            // submitted ONCE at the chunk boundary - the previous chunk's union for this chunk's
            // banks - so the producer stays busy through the whole chunk instead of starving at
            // every layer boundary (ledger 117's diagnosis). The boundary is the bank wrap: a
            // chunk's layers walk banks 0..143 and the next chunk restarts at 0. Each layer still
            // accumulates its distinct into the union; the per-layer submit is off under the plan.
            static const bool chunk_plan = std::getenv("NINFER_CHUNK_PLAN") != nullptr;
            static thread_local std::vector<std::int32_t> chunk_union;
            static thread_local std::uint32_t plan_last_bank = 0;
            static thread_local bool plan_was_prefill = false;
            if (chunk_plan && async_fill && host_ != nullptr && !split_.empty() && prefill_step &&
                ahead_mode != "0" && distinct.size() * 6 >= count_) {
                if (chunk_union.empty()) {
                    chunk_union.assign(count_, -1);
                }
                for (const auto expert : distinct) {
                    if (expert >= 0 && expert < static_cast<std::int32_t>(chunk_union.size())) {
                        chunk_union[static_cast<std::size_t>(expert)] =
                            static_cast<std::int32_t>(expert);
                    }
                }
                const auto first_bank = split_.front().bank;
                if (plan_was_prefill && first_bank < plan_last_bank) {
                    // Chunk boundary: submit the previous chunk's union for THIS chunk's banks.
                    for (const auto& run : split_) {
                        const auto take =
                            std::min<std::size_t>(chunk_union.size(), host_->routed_slots_for_bank(run.bank));
                        if (take == 0) { continue; }
                        std::vector<std::int32_t> plan;
                        plan.reserve(take);
                        for (std::size_t i = 0; i < take; ++i) { plan.push_back(chunk_union[i]); }
                        host_->submit_fill(ExpertBankId{run.bank},
                                           std::span<const std::int32_t>(plan.data(), plan.size()),
                                           /*ahead=*/true);
                    }
                    chunk_union.assign(count_, -1);
                }
                plan_last_bank   = first_bank;
                plan_was_prefill = true;
            } else if (chunk_plan && prefill_step) {
                plan_was_prefill = false;
            }
            // P3y: the ahead fill's byte cap. Left unset this block is ledger 162's shape exactly:
            // every distinct id of this layer, submitted for every next-layer bank. With
            // NINFER_HOST_FILL_AHEAD_CAP=N the submission is the top N ids of this layer's route
            // VOTE ranking - the experts the 4050 tokens actually routed to most are the ones the
            // next layer is likeliest to route again, so the read leg's bytes follow the reuse
            // instead of covering a flat 35% of them. The ranking re-sorts ascending before the
            // submit so the span the tier sees is still a sorted set.
            // NINFER_HOST_FILL_AHEAD_PICK=id is the negative control: same byte count, plain
            // ascending ids, no vote information.
            // NINFER_HOST_FILL_AHEAD_TRACE prints one line a layer with what was submitted.
            static const std::size_t ahead_cap = [] {
                const char* v = std::getenv("NINFER_HOST_FILL_AHEAD_CAP");
                if (v == nullptr || *v == '\0') { return std::size_t{0}; }
                return static_cast<std::size_t>(std::strtoull(v, nullptr, 10));
            }();
            static const bool ahead_pick_id = [] {
                const char* v = std::getenv("NINFER_HOST_FILL_AHEAD_PICK");
                return v != nullptr && std::strcmp(v, "id") == 0;
            }();
            static const bool ahead_trace = std::getenv("NINFER_HOST_FILL_AHEAD_TRACE") != nullptr;
            static thread_local std::vector<std::uint32_t> ahead_votes;
            static thread_local std::vector<std::int32_t> ahead_plan;
            if (async_fill && host_ != nullptr && !split_.empty() && prefill_step &&
                distinct.size() * 6 >= count_ && ahead_mode != "0") {
                const auto step_banks = static_cast<std::uint32_t>(split_.size());
                const std::int32_t* plan_ids = distinct.data();
                std::size_t plan_size = distinct.size();
                if (ahead_cap != 0 && distinct.size() > ahead_cap) {
                    ahead_plan = distinct;
                    if (!ahead_pick_id) {
                        ahead_votes.assign(count_, 0);
                        for (std::size_t i = 0; i < static_cast<std::size_t>(values); ++i) {
                            const auto id = static_cast<std::uint32_t>(route_ids[i]);
                            if (id < ahead_votes.size()) { ++ahead_votes[id]; }
                        }
                        const auto& votes = ahead_votes;
                        std::stable_sort(ahead_plan.begin(), ahead_plan.end(),
                                         [&votes](std::int32_t a, std::int32_t b) {
                                             return votes[static_cast<std::uint32_t>(a)] >
                                                    votes[static_cast<std::uint32_t>(b)];
                                         });
                    }
                    ahead_plan.resize(ahead_cap);
                    std::sort(ahead_plan.begin(), ahead_plan.end());
                    plan_ids  = ahead_plan.data();
                    plan_size = ahead_plan.size();
                }
                // task-70 candidate B (env NINFER_SKIP_DRAFT_AHEAD): the last bank group is the MTP
                // draft block, which is not part of a prefill chunk. An ahead fill of those banks
                // with this text layer's routes is speculative work the chunk never consumes, and it
                // can evict host slots the draft-block AR step names at the prefill tail. The
                // production form should name the draft banks explicitly; this probe recognizes
                // them as the trailing `step_banks` of the host tier.
                static const bool skip_draft_ahead = [] {
                    const char* value = std::getenv("NINFER_SKIP_DRAFT_AHEAD");
                    return value != nullptr && value[0] != '\0' && value[0] != '0';
                }();
                for (const auto& run : split_) {
                    const auto next = run.bank + step_banks;
                    if (next >= host_->bank_count()) { continue; }
                    if (skip_draft_ahead && next + step_banks >= host_->bank_count()) { continue; }
                    const auto take =
                        std::min<std::size_t>(plan_size, host_->routed_slots_for_bank(next));
                    if (take == 0) { continue; }
                    host_->submit_fill(ExpertBankId{next},
                                       std::span<const std::int32_t>(plan_ids, take),
                                       /*ahead=*/true);
                }
                if (ahead_trace) {
                    std::fprintf(stderr,
                                 "[ahead-trace] bank=%u tokens=%d values=%zu distinct=%zu plan=%zu "
                                 "cap=%zu pick=%s\n",
                                 split_.front().bank, tokens, static_cast<std::size_t>(values),
                                 distinct.size(), plan_size, ahead_cap,
                                 ahead_pick_id ? "id" : "vote");
                    std::fflush(stderr);
                }
            }
        }
        fill_collect_done = std::chrono::steady_clock::now();
        // Ledger 112: with the fill on the producer the holds must not rotate under it - claim() reads
        // them - so begin_layer() moves to the hand-off, after fill_barrier().
        if (!async_fill) { host_->begin_layer(); }
        fill_ensure_done = std::chrono::steady_clock::now();
    } else {
        fill_collect_done = std::chrono::steady_clock::now();
        fill_ensure_done  = fill_collect_done;
        for (auto& targets : split_host_targets_) { targets.clear(); }
    }

    // Q20: per-run Device admission - one call per run, which is the shape the fused path has with
    // its single bank. Each run owns its ring window, its pool stride and its own candidate table,
    // and the table must be this run's: a slot this run's fill did not place is either absent or
    // holds an earlier expert, and copying from it would put another expert's bytes under this
    // expert's name. The snapshot is taken here, after the fill and before the tables are built,
    // for the same reason the fill lives here.
    //
    // Nothing runs unless the cache reserved ring seats (it does that only when
    // NINFER_RING_DEVICE_ADMIT names a non-zero value), so the default path pays no snapshot at all.
    // NINFER_SKIP_RING keeps the seats but skips the admissions: the rollback for this step, and the
    // way to tell "the reserved seats cost this" apart from "the admitted copies cost this".
    //
    // Decode only, for the reason the set loop above gives: 8 seats a bank cannot serve a prefill
    // chunk's routes, so the snapshot and the three launches there would buy nothing.
    static const bool skip_ring_env = std::getenv("NINFER_SKIP_RING") != nullptr;
    if (host_ != nullptr && device_ids != nullptr && placement_mode && decode_step_ &&
        !skip_ring_env) {
        for (std::size_t index = 0; index < split_.size(); ++index) {
            if (ring_slots[index] == 0) { continue; }
            auto& run        = split_[index];
            auto& candidates = split_ring_candidates_[index];
            if (candidates.size() != count_) {
                candidates.assign(count_, HostExpertResidency::kAbsentSlot);
            }
            host_->snapshot_slots(run.bank, candidates);
            std::vector<bool> ring_chosen(count_, false);
            for (const auto expert : wanted[index]) {
                if (expert < ring_chosen.size()) { ring_chosen[expert] = true; }
            }
            (void)device_admit_ring(device_ids, static_cast<std::int32_t>(values), run.bank,
                                    /*ring_base=*/0, ring_slots[index], stream, wanted[index],
                                    ring_chosen, &candidates);
        }
    }

    // One upload turn for all three runs: the routed keys of each run, deduplicated per bank.
    //
    // P3: a route the CPU half owns is left off this list, and that is the whole bandwidth saving -
    // the link no longer carries an entry image the CPU is about to compute over. The CPU reads the
    // same image from the pinned tier instead (one read, no DMA), which is what the compute side of
    // the cost model prices.
    //
    // Ledger 295: this block lives BEFORE the publish below, not after it. The ring's feed takes
    // exactly this list (its membership is "routed and not already addressable in the pool"), and
    // the per-expert ring table publish_split_run writes must name the rows that feed just wrote -
    // so the list has to exist first. Nothing between here and its old position read it.
    required_.clear();
    required_.reserve(values * split_.size());
    if (prefill_fast_set) {
        required_.reserve(distinct.size() * split_.size());
        for (const auto& run : split_) {
            for (const auto expert : distinct) {
                required_.push_back(ExpertCacheKey{run.bank, static_cast<std::uint32_t>(expert)});
            }
        }
    } else for (std::size_t index = 0; index < split_.size(); ++index) {
        const auto& run = split_[index];
        if (devroute_pred) {
            // port (sm_89): a prediction has to be uploaded, not just seated. A seat whose image has
            // not arrived is a table row the GEMM can read, and the verdict word cannot see it - so
            // the list the uploader takes is the held set, and prepare() drops the ones already in.
            for (const auto expert : wanted[index]) {
                if (!split_cpu_only_[index].empty() &&
                    split_cpu_only_[index][static_cast<std::size_t>(expert)] != 0) {
                    continue;
                }
                required_.push_back(ExpertCacheKey{run.bank, static_cast<std::uint32_t>(expert)});
            }
            continue;
        }
        for (std::size_t i = 0; i < values; ++i) {
            const auto expert = static_cast<std::uint32_t>(route_ids[i]);
            if (!split_cpu_only_[index].empty() && split_cpu_only_[index][expert] != 0) {
                continue;
            }
            required_.push_back(ExpertCacheKey{run.bank, expert});
        }
    }
    std::sort(required_.begin(), required_.end(), [](const ExpertCacheKey& a, const ExpertCacheKey& b) {
        return a.bank != b.bank ? a.bank < b.bank : a.expert < b.expert;
    });
    required_.erase(std::unique(required_.begin(), required_.end(),
                                [](const ExpertCacheKey& a, const ExpertCacheKey& b) {
                                    return a.bank == b.bank && a.expert == b.expert;
                                }),
                    required_.end());
    // Ledger 294/295: the ring feed moved BELOW the install, deliberately. Its miss criterion asks
    // "does the pool already hold this route", and until set_resident_experts has seated this
    // layer's set the answer is the PREVIOUS layer's: the feed then copied routes a second time
    // (both into the ring and through the pool's own upload). After the install, a route that just
    // got a seat is a pool row the uploader will materialise, so the feed carries only the true
    // complement - all three runs, because one call walks every key in `required_`.
    //
    // Install each run's set, then feed, then publish: the publication names exactly the rows the
    // feed wrote, so the feed has to precede it.
    layout_fill_done = std::chrono::steady_clock::now();
    probe.mark(8);
    demoted_.clear();
    // Ledger 111: the three runs of THIS step are the ones the pool may not evict while it seats
    // them - a window growth takes ids from class-mates, and the gate and up runs share a stride
    // class, so without this the second install could take the first one's seats.
    if (seat_window && install && cache_ != nullptr) {
        std::vector<std::uint32_t> runs;
        runs.reserve(split_.size());
        for (const auto& run : split_) { runs.push_back(run.bank); }
        cache_->begin_step(runs);
    }
    // V13 P0.6b (NINFER_EXPERT_RESIDENCY=hot|lru): a decode token visits all 144 banks, so the
    // equal share is one home run a bank and the window must not move. A prefill grows windows into
    // class-mates (one layer needs twice the share), and those moves survive into decode as a
    // rotating eviction: measured 4,010 window moves over 200 tokens with ~13 experts resident per
    // bank against 109-218 seats. Settle every window back onto its home run once, at the top of
    // the first decode step, and tell the cache to keep it there while the step runs.
    if (cache_ != nullptr) {
        const bool decode_step = install && decode_step_;
        cache_->set_decode_residency(decode_step);
        if (decode_step) { (void)cache_->settle_home_windows(); }
    }
    for (std::size_t index = 0; index < split_.size() && install; ++index) {
        (void)cache_->set_resident_experts(split_[index].bank,
                                           std::span<const std::uint32_t>(wanted[index]),
                                           static_cast<std::uint32_t>(wanted[index].size()));
    }
    // V13 P3q probe: did the seat survive this layer's own install? `moved` keys are the ones whose
    // address changed between the plan and the demand - an early copy for them landed at the old
    // address, and the only thing that can save the layer is a demand re-upload. `gone` keys were
    // evicted by the install (the demand front has to fetch them). `unseated` counts the wanted keys
    // the prediction did not name at all.
    static const bool plan_chk_env = std::getenv("NINFER_PLAN_CHK") != nullptr;
    if (plan_chk_env && !plan_frozen_keys_.empty()) {
        std::size_t moved = 0, gone = 0, unready = 0, landed = 0;
        std::array<std::vector<std::uint8_t>, 3> predicted;
        for (std::size_t index = 0; index < split_.size(); ++index) {
            predicted[index].assign(static_cast<std::size_t>(count_), 0);
        }
        for (const auto& key : plan_frozen_keys_) {
            for (std::size_t index = 0; index < split_.size(); ++index) {
                if (split_[index].bank == key.bank && key.expert < count_) {
                    predicted[index][key.expert] = 1;
                }
            }
        }
        std::size_t wanted_seated = 0, wanted_total = 0;
        for (std::size_t index = 0; index < split_.size() && install; ++index) {
            for (const auto expert : wanted[index]) {
                ++wanted_total;
                if (expert < count_ && predicted[index][expert] != 0) { ++wanted_seated; }
            }
        }
        // P3q: how much of THIS layer's actual routed set the L-1-tail prediction named. `wanted` also
        // carries the previous set's fill, so the routed overlap is the number the plan is worth.
        std::size_t route_total = 0, route_hit = 0;
        for (std::size_t index = 0; index < split_.size(); ++index) {
            std::vector<std::uint8_t> seen(static_cast<std::size_t>(count_), 0);
            for (std::size_t i = 0; i < values; ++i) {
                if (route_ids[i] < 0) { continue; }
                const auto expert = static_cast<std::uint32_t>(route_ids[i]);
                if (expert >= count_ || seen[expert] != 0) { continue; }
                seen[expert] = 1;
                ++route_total;
                if (predicted[index][expert] != 0) { ++route_hit; }
            }
        }
        for (std::size_t k = 0; k < plan_frozen_keys_.size(); ++k) {
            const auto& key = plan_frozen_keys_[k];
            const auto now  = cache_->expert_slot(key.bank, key.expert);
            if (!now.has_value()) {
                ++gone;
                continue;
            }
            if (*now != plan_frozen_slots_[k]) { ++moved; }
            if (cache_->offset(key).has_value()) { ++landed; }
            if (!cache_->offset(key).has_value()) { ++unready; }
        }
        std::fprintf(stderr,
                     "[planchk] layer=%u frozen=%zu moved=%zu gone=%zu landed=%zu unready=%zu "
                     "wanted=%zu predicted=%zu route=%zu/%zu seat=%u/%u cap=%u/%u\n",
                     plan_layer_, plan_frozen_keys_.size(), moved, gone, landed, unready,
                     wanted_total, wanted_seated, route_hit, route_total,
                     cache_->seat_count(split_[0].bank),
                     cache_->seat_count(split_[1].bank), cache_->resident_capacity(split_[0].bank),
                     cache_->resident_capacity(split_[1].bank));
        std::fflush(stderr);
    }
    // Feed after every run's install (the split form's three runs all see the settled pool), and
    // before the publish that names the rows. It is called even when `required_` is empty so the
    // layer's validity bitmap is cleared - a stale bitmap would name the previous layer's rows.
    // V13 P3: with the complement feed on, layer L's bytes were already fed ahead by L-1 (Strata's
    // one-shot L+1 shape), so the synchronous feed only runs when that did not happen (L=0, decode,
    // or a layer the ahead path skipped).
    const std::uint32_t ring_layer = split_.front().bank / 3U;
    // A/B knob for the 4K arm: the routed-only feed is 254 MB/layer, the complement feed is 774 MB -
    // the same three-to-one the production uploader and the ring's whole-expert jobs disagree on.
    // Named so one binary can run both shapes; absent keeps the token threshold.
    static const int complement_override = [] {
        const char* value = std::getenv("NINFER_RING_COMPLEMENT");
        return value == nullptr ? -1 : std::atoi(value);
    }();
    const bool ring_complement = complement_override >= 0 ? complement_override != 0
                                                          : tokens > kRingComplementMinTokens;
    static const bool ring_debug_env = std::getenv("NINFER_RING_DEBUG") != nullptr;
    if (ring_layer_active_) {
        const bool fed = cache_->ring_layer_fed(ring_layer);
        if (ring_debug_env) {
            std::fprintf(stderr, "[ring-dbg] ensure layer=%u fed=%d layers=%u bank=%u\n",
                         ring_layer, fed ? 1 : 0,
                         static_cast<unsigned>(cache_->ring_layers()), split_.front().bank);
        }
        if (!fed) {
            cache_->ring_feed_layer(ring_layer, required_, stream, ring_complement);
            cache_->mark_ring_layer_fed(ring_layer);
        }
    }
    std::uint32_t host_routes_gate = 0;
    for (std::size_t index = 0; index < split_.size(); ++index) {
        publish_split_run(index, stream, placement_mode);
        std::uint32_t host_hits = 0;
        for (std::size_t i = 0; i < values; ++i) {
            const auto expert = static_cast<std::size_t>(route_ids[i]);
            if (expert < split_[index].host_flags.size() &&
                split_[index].host_flags[expert] != 0) {
                ++host_hits;
            }
        }
        split_[index].host_routes = host_hits;
        if (index == 0) { host_routes_gate = host_hits; }
    }
    if (ring_layer_active_) {
        // One event wait for the whole layer: feed bytes and all three 4 KiB tables are ordered
        // before the compute stream's first batch. No cudaStreamSynchronize, no host publish block.
        cache_->ring_wait_ready(ring_layer, stream);
        // V13 P3: start the next layer's complement now - the pump queues its DMAs and the copies
        // stream runs them under THIS layer's GEMM; L+1's own wait then finds them in flight.
        if (ring_complement && ring_layer + 1U < cache_->ring_layers() &&
            !cache_->ring_layer_fed(ring_layer + 1U)) {
            cache_->ring_feed_layer_async(ring_layer + 1U, stream);
            cache_->mark_ring_layer_fed(ring_layer + 1U);
            if (ring_debug_env) {
                std::fprintf(stderr, "[ring-dbg] ahead issued layer=%u\n", ring_layer + 1U);
            }
        } else if (ring_debug_env) {
            std::fprintf(stderr, "[ring-dbg] ahead skipped layer=%u comp=%d next=%u\n",
                         ring_layer, ring_complement ? 1 : 0, ring_layer + 1U);
        }
    }
    layout_pub_done = std::chrono::steady_clock::now();
    probe.mark(9);
    // Ledger 110: observation only, one line per call, so "which route lost its address and to what"
    // is read off the panel instead of inferred. `addr` is the same intersection ffn.cpp takes (a
    // route has an address only if every run names it), `cap` is the bank's slot count and `wanted`
    // is what this call asked the pool to seat. Nothing reads these back, so the switch never changes
    // a number.
    static const bool split_layer_trace_env =
        std::getenv("NINFER_SPLIT_LAYER_TRACE") != nullptr;
    if (split_layer_trace_env) {
        std::uint64_t addr = 0;
        for (std::size_t i = 0; i < values; ++i) {
            const auto expert = static_cast<std::size_t>(route_ids[i]);
            bool named        = expert < split_[0].mask.size();
            for (const auto& run : split_) {
                if (expert >= run.mask.size() || run.mask[expert] == 0) { named = false; break; }
            }
            if (named) { ++addr; }
        }
        std::fprintf(stderr,
                     "[ensure-layer] bank=%u tokens=%d values=%zu distinct=%zu refresh=%d install=%d "
                     "cap=%u/%u/%u hot=%u/%u/%u wanted=%zu/%zu/%zu seats=%u/%u/%u host=%u "
                     "addr=%llu/%zu cpu=%d\n",
                     split_[0].bank, tokens, values, distinct.size(), refresh ? 1 : 0,
                     install ? 1 : 0, capacity[0], capacity[1], capacity[2], hot_cap[0], hot_cap[1],
                     hot_cap[2], wanted[0].size(), wanted[1].size(), wanted[2].size(),
                     seat_window ? cache_->seat_count(split_[0].bank) : capacity[0],
                     seat_window ? cache_->seat_count(split_[1].bank) : capacity[1],
                     seat_window ? cache_->seat_count(split_[2].bank) : capacity[2],
                     host_routes_gate, static_cast<unsigned long long>(addr), values,
                     cpu_routes_this_layer);
        std::fflush(stderr);
    }
    // ledger 105: the publish leg is exposed for the [ffn] `route.table` timer, because that is the
    // only place a layer's host round trip is summarised. Observation only: one duration computation
    // per layer, and nothing in this path reads it back.
    last_cost_.publish_ms = std::chrono::duration<double, std::milli>(
                                layout_pub_done - layout_fill_done)
                                .count();

    // Ledger 295: `required_` was built above, before the publish it feeds. The marks below keep
    // their old positions so the [spl] probe segments still name the same work.
    probe.mark(12);
    {
        // Ledger 178: NINFER_LAYER_PROBE reports how much of each layer the pool already holds. It is
        // the measurement that settles "should the pool keep several layers": on a 4K prefill the first
        // layer needs all 244 of its experts staged, the second 214, and from the third on only 10 - the
        // pool does keep earlier layers and they are reused. (Same-id experts of DIFFERENT layers are
        // different matrices; what is shared is the slot pool, not the bytes.)
        static const bool layer_probe = std::getenv("NINFER_LAYER_PROBE") != nullptr;
        static int layer_n = 0;
        if (layer_probe && layer_n < 16) {
            std::fprintf(stderr, "[layer-up] #%d required=%zu experts=%zu\n", layer_n++,
                         required_.size(), required_.size() / (split_.empty() ? 1 : split_.size()));
            std::fflush(stderr);
        }
    }
    // Ledger 276 probe: how much of this layer's MISSING set also missed on the previous layer. If
    // the overlap is high, the previous layer's required list is a usable prefetch source for the
    // next one; if it is low, no prediction from the previous routes can hide the wait.
    {
        static const bool overlap_probe = std::getenv("NINFER_LAYER_OVERLAP") != nullptr;
        if (overlap_probe) {
            static std::vector<ExpertCacheKey> prev_keys;
            static std::uint64_t inter_hits = 0, inter_total = 0;
            static int overlap_layers = 0;
            const auto less = [](const ExpertCacheKey& a, const ExpertCacheKey& b) {
                return a.bank != b.bank ? a.bank < b.bank : a.expert < b.expert;
            };
            std::size_t hit = 0;
            for (const auto& key : required_) {
                if (std::binary_search(prev_keys.begin(), prev_keys.end(), key, less)) { ++hit; }
            }
            inter_hits += hit;
            inter_total += required_.size();
            if (++overlap_layers % 8 == 0) {
                std::fprintf(stderr, "[layer-overlap] n=%d inter/req=%.1f%% (%llu/%llu)\n",
                             overlap_layers,
                             inter_total == 0 ? 0.0
                                              : 100.0 * double(inter_hits) / double(inter_total),
                             static_cast<unsigned long long>(inter_hits),
                             static_cast<unsigned long long>(inter_total));
                std::fflush(stderr);
            }
            prev_keys = required_;
        }
    }
    // P2.2: the region's placements are part of the same upload turn. The adoption above only recorded
    // WHICH expert the Device put in WHICH region slot; the pool's tables stay host-authoritative, so
    // the bytes still move here - through the one uploader, on the layer's own stream, ordered before
    // the GEMM that reads them. A placement whose expert the resident set dropped in the meantime has
    // no slot any more and is refused by the uploader, which is why merging is safe unconditionally.
    if (!fill_upload_keys_.empty()) {
        required_.insert(required_.end(), fill_upload_keys_.begin(), fill_upload_keys_.end());
        fill_upload_keys_.clear();
        std::sort(required_.begin(), required_.end(),
                  [](const ExpertCacheKey& a, const ExpertCacheKey& b) {
                      return a.bank != b.bank ? a.bank < b.bank : a.expert < b.expert;
                  });
        required_.erase(std::unique(required_.begin(), required_.end(),
                                    [](const ExpertCacheKey& a, const ExpertCacheKey& b) {
                                        return a.bank == b.bank && a.expert == b.expert;
                                    }),
                        required_.end());
    }
    // The bytes this layer will actually put on the link: an entry only moves when its image is not
    // already ready. Counted in both arms - a counter that only runs when the policy is on cannot
    // say what the policy saved, which is the one comparison it exists for.
    std::uint64_t upload_bytes = 0;
    const auto bytes_loop_begin = std::chrono::steady_clock::now();
    for (const auto& key : required_) {
        if (cache_->offset(key)) { continue; }
        for (const auto& run : split_) {
            if (run.bank != key.bank) { continue; }
            upload_bytes += run.entry.entry_bytes;
            break;
        }
    }
    const double bytes_loop_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                  bytes_loop_begin)
            .count();
    probe.mark(13);

    // What this layer will actually put on the link: an entry only moves when its image is not
    // already ready. Counted before the copy, priced with each run's own entry image.
    //
    // Ledger 116: the two legs are pumped run by run instead of barrier-then-upload. `required_` is
    // sorted by bank, so one run's keys are one contiguous segment, and the fill producer takes the
    // runs in the same order it was handed them - so waiting for the FRONT of its queue (not its tail)
    // is enough to start that run's RAM -> VRAM turn while the other two are still being read. The
    // measured shape this replaces was 83 ms of fill followed by 78 ms of upload, strictly serial,
    // although neither needs the other's whole result.
    static const bool front_gate = std::getenv("NINFER_HOST_FILL_FRONT") == nullptr;
    double fill_front_ms        = 0.0;
    std::uint64_t uploaded_this_layer = 0;
    // P2 x ring: whether the per-run branch fired the hook this layer (the front-gate branch
    // leaves the whole layer to ffn's one-shot call).
    bool ring_fired = false;
    if (async_fill) {
        const auto front_begin = std::chrono::steady_clock::now();
        bool pumped            = false;
        // Ledger 135: NINFER_UPLOAD_HOST_WAIT=1 restores the per-run barrier chain below, so the two
        // arms can be compared on one binary. The default is ONE drain for the whole layer, because
        // the ring is deeper (NINFER_UPLOAD_TURNS slabs) than one run's keys: three barriers expose
        // each run's tail twice for nothing when the pinned tier has no fill targets of its own.
        static const bool host_wait_arm = std::getenv("NINFER_UPLOAD_HOST_WAIT") != nullptr;
        bool no_host_targets = true;
        for (const auto& targets : split_host_targets_) {
            if (!targets.empty()) { no_host_targets = false; }
        }
        if (front_gate && !host_wait_arm && no_host_targets && cache_ != nullptr &&
            !required_.empty()) {
            const auto seg_prepare  = std::chrono::steady_clock::now();
            cache_->prepare(required_, upload_stream());
            const auto seg_prepared = std::chrono::steady_clock::now();
            try {
                cache_->wait_for_progress(stream);
            } catch (const std::exception& error) {
                throw std::runtime_error(std::string("pool: ") + error.what());
            }
            const auto seg_waited = std::chrono::steady_clock::now();
            upload_prepare_ms +=
                std::chrono::duration<double, std::milli>(seg_prepared - seg_prepare).count();
            upload_wait_ms +=
                std::chrono::duration<double, std::milli>(seg_waited - seg_prepared).count();
            uploaded_this_layer += cache_->last_uploaded();
            pumped = true;
        } else if (front_gate && cache_ != nullptr && !required_.empty()) {
            std::size_t at = 0;
            for (std::size_t index = 0; index < split_.size(); ++index) {
                if (!split_host_targets_[index].empty()) { host_->fill_barrier_front(); }
                std::size_t end = at;
                while (end < required_.size() && required_[end].bank == split_[index].bank) { ++end; }
                if (end == at) { continue; }
                const auto seg_prepare = std::chrono::steady_clock::now();
                cache_->prepare(std::span<const ExpertCacheKey>(required_.data() + at, end - at),
                                upload_stream());
                const auto seg_prepared = std::chrono::steady_clock::now();
                try {
                    cache_->wait_for_progress(stream);
                } catch (const std::exception& error) {
                    throw std::runtime_error(std::string("pool: ") + error.what());
                }
                // Ledger 116: the leg's accounting stays per layer even though it now runs in three
                // calls (one per run); `uploaded` is otherwise what the LAST call staged, a third.
                const auto seg_waited = std::chrono::steady_clock::now();
                upload_prepare_ms += std::chrono::duration<double, std::milli>(seg_prepared - seg_prepare).count();
                upload_wait_ms += std::chrono::duration<double, std::milli>(seg_waited - seg_prepared).count();
                uploaded_this_layer += cache_->last_uploaded();
                // P1-C: this segment landed - refresh the views, publish its ready bits and let the
                // layer's GEMM issue these experts while the other runs still upload.
                rebase_split();
                std::vector<std::int32_t> segment;
                segment.reserve(end - at);
                for (std::size_t i = at; i < end; ++i) { segment.push_back(required_[i].expert); }
                    ring_publish(stream, std::span<const std::int32_t>(segment));
                    if (issue_hook_) {
                    ring_fired = true;
                    issue_hook_(std::span<const std::int32_t>(segment));
                }
                at     = end;
                pumped = true;
            }
            (void)pumped;
        }
        // The hand-off still happens here: nothing below may see a half-filled tier. With the front
        // gate on it is a no-op (every queued job was already consumed above); with it off this is the
        // ledger 112 shape.
        host_->fill_barrier();
        host_->begin_layer();
        fill_front_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - front_begin)
                            .count();
    }
    probe.mark(10);
    const auto upload_begin = std::chrono::steady_clock::now();
    if (!(async_fill && front_gate && !required_.empty())) { cache_->prepare(required_, upload_stream()); }
    const auto upload_prepared = std::chrono::steady_clock::now();
    // port (sm_89): the wait below is measured, not assumed. It is 0.21-0.54 ms a layer here, and
    // `[split] upload ... uploaded=N` says it is NOT proportional to the bytes this layer stages:
    // `wait_for_progress`'s first act (expert_cache.cpp:1916) is `cudaEventSynchronize` on the
    // PREVIOUS turn's staging copy, and that is paid before the `staged == 0` early-out.
    //
    // Gating the call on "this layer has nothing to stage" was tried and withdrawn: the obvious
    // predicate, `upload_bytes == 0` (every `cache_->offset(key)` non-null), disagrees with what
    // `progress()` picks - `[split] upload` showed `uploaded=4` and `uploaded=9` while `bytes=0`, so
    // `offset()` non-null does not mean the entry is `ready`. Skipping on that would have skipped a
    // key that still had to move. The fix belongs in the staging slab's lifetime (a ring, so a turn
    // does not wait for the turn before it), not in the caller's decision.
    if (!(async_fill && front_gate && !required_.empty())) {
        try {
            cache_->wait_for_progress(stream);
        } catch (const std::exception& error) {
            throw std::runtime_error(std::string("pool: ") + error.what());
        }
        uploaded_this_layer += cache_->last_uploaded();
    }
    const auto upload_waited = std::chrono::steady_clock::now();
    rebase_split();
    if (issue_hook_ && ring_fired) {
        // P2 x ring: experts pre-staged by the chunk plan (or already resident) never crossed the
        // upload leg, so their ready bits are still 0 and the ring would skip them - fire the
        // complement once so the layer-end reduce covers every routed expert. The front-gate
        // branch (ring_fired false) leaves the whole layer to ffn's one-shot call.
        std::vector<std::int32_t> complement;
        complement.reserve(required_.size());
        for (const auto& key : required_) {
            const auto e = static_cast<std::size_t>(key.expert);
            if (e < ring_bitmap_.size() && ring_bitmap_[e] == 0) { complement.push_back(key.expert); }
        }
        if (!complement.empty()) {
            ring_publish(stream, std::span<const std::int32_t>(complement));
            issue_hook_(std::span<const std::int32_t>(complement));
        }
    }
    if (!(async_fill && front_gate && !required_.empty())) {
        upload_prepare_ms =
            std::chrono::duration<double, std::milli>(upload_prepared - upload_begin).count();
        upload_wait_ms =
            std::chrono::duration<double, std::milli>(upload_waited - upload_prepared).count();
    }
    upload_rebase_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - upload_waited)
            .count();
    probe.mark(11);

    last_cost_.route_ms = route_ms;
    last_cost_.layout_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - layout_begin)
            .count();
    // The leg's own duration, from whichever path pumped it: with the per-run gate the three calls
    // already measured themselves, so the window below the loop would be empty.
    last_cost_.upload_ms = upload_prepare_ms + upload_wait_ms;
    // Ledger 125: hand the exposed staging wait to the partition table. Read-only accounting; the
    // wait itself was already measured above for the [split] line.
    if (partition_detail::enabled_from_env()) {
        partition_detail::upload_wait_ms() += upload_wait_ms;
    }
    last_cost_.uploaded  = uploaded_this_layer;
    last_cost_.upload_bytes = upload_bytes;

    // P3: the split form is its own call path, so it feeds the controller nodes the cost model reads
    // (the fused path feeds them from streamed_ffn). Gated on the switch: with the policy down none
    // of this runs, no probe is taken, and the panel is exactly what it was.
    if (cpu_path_switch() == CpuPathSwitch::On) {
        auto& control = policy_controller();
        control.observe_upload(last_cost_.upload_ms * 1000.0, last_cost_.uploaded);
        control.observe_misses(last_cost_.uploaded);
        // The Device critical path is not measured separately on this path; passing the current
        // EWMA back into observe_layer leaves it untouched and still records the layer's wall.
        control.observe_layer(last_cost_.route_ms + last_cost_.layout_ms + last_cost_.upload_ms,
                              control.signals.gpu_ms, layer_wall_ms);
        control.observe_prefill(tokens > 8);
        const auto sources = cache_->upload_sources();
        if (sources.file_experts > 0) {
            const double cold = sources.read_us / static_cast<double>(sources.file_experts);
            control.signals.cold_read_us_per_expert +=
                (cold - control.signals.cold_read_us_per_expert) / 16.0;
        }
        if (const auto total = sources.arena_experts + sources.file_experts; total > 0) {
            const double ratio =
                static_cast<double>(sources.arena_experts) / static_cast<double>(total);
            control.signals.mirror_hit_ratio +=
                (ratio - control.signals.mirror_hit_ratio) / 16.0;
        }
    }

    // A3b per run: the tables the kernels are about to read must be the ones this run's set now is.
    for (const auto& run : split_) {
        if (run.table_step != cache_->step_generation(run.bank) ||
            run.table_hot != cache_->hot_generation(run.bank) ||
            run.table_prefetch != cache_->prefetch_generation(run.bank)) {
            throw std::runtime_error(
                "expert table is stale (bank " + std::to_string(run.bank) +
                " of the gate/up/down form): device holds hot/step/pred " +
                std::to_string(run.table_hot) + "/" + std::to_string(run.table_step) + "/" +
                std::to_string(run.table_prefetch) + ", cache is on " +
                std::to_string(cache_->hot_generation(run.bank)) + "/" +
                std::to_string(cache_->step_generation(run.bank)) + "/" +
                std::to_string(cache_->prefetch_generation(run.bank)));
        }
    }

    // Coverage: the router's own run is the one the ranking is about, so the reported number is the
    // gate run's. Summing three runs would count every route three times.
    coverage_.routes += values;
    coverage_.inside += inside_gate;
    if (last_cost_.uploaded == 0) { ++gh1_no_miss_calls_; }
    // "Every route has an address" is a per-run question here: a route the down run cannot hold has
    // no address for the down GEMM, so the layer is not capturable even if gate and up are.
    bool all_addressable = true;
    for (const auto& run : split_) {
        for (std::size_t i = 0; i < values && all_addressable; ++i) {
            const auto expert = static_cast<std::uint32_t>(route_ids[i]);
            if (expert >= run.mask.size() || run.mask[expert] == 0) { all_addressable = false; }
        }
    }
    const bool host_bound = last_cost_.uploaded != 0;
    if (!host_bound && all_addressable) {
        ++gh1_capt_free_calls_;
        ++gh1_capt_ready_calls_;
    } else {
        if (!all_addressable) { ++gh1_captfail_unaddressable_; }
        if (last_cost_.uploaded != 0) { ++gh1_captfail_upload_; }
    }
    last_host_routes_    = host_routes_gate;
    split_host_routes_   = host_routes_gate;
    split_route_values_  = static_cast<std::uint32_t>(values);
    set_initialised_     = true;
    gh1_report(stream);
    // S2-5: the tables this layer is about to read were just staged into the Device mirror, so this is
    // the one place where "the ids of this layer, resolved against the tables of the same generation"
    // is answerable without a second staging pass. No-op unless NINFER_SLOT_LOOKUP is set.
    lookup_routed_slots(device_ids, static_cast<std::int32_t>(values), stream,
                        ops::RouteTableKind::Placement);
    // V13-01: one line a layer, only when asked for. `peak_ratio` is the number that decides
    // whether the stream can prepare one more segment ahead (V13-03) or whether the host arena has
    // to grow first (V13-05). It is read from the fill side because 242's refusal ("every slot is in
    // flight") is that side's budget, not the staging ring's depth.
    static const bool slot_budget_env = std::getenv("NINFER_SLOT_BUDGET") != nullptr;
    if (host_ != nullptr && slot_budget_env) {
        static std::uint64_t budget_layers = 0;
        const auto budget = host_->slot_budget();
        const double cap  = static_cast<double>(budget.routed_capacity);
        std::fprintf(stderr,
                     "[slot-budget] layer=%llu turns=%llu keys=%zu inflight_now=%llu "
                     "peak_inflight=%llu occupied=%llu routed_cap=%llu static_cap=%llu "
                     "peak_ratio=%.3f occupied_ratio=%.3f\n",
                     static_cast<unsigned long long>(++budget_layers),
                     static_cast<unsigned long long>(budget.turns),
                     required_.size(),
                     static_cast<unsigned long long>(budget.in_flight),
                     static_cast<unsigned long long>(budget.peak_in_flight),
                     static_cast<unsigned long long>(budget.occupied),
                     static_cast<unsigned long long>(budget.routed_capacity),
                     static_cast<unsigned long long>(budget.static_capacity),
                     cap > 0.0 ? static_cast<double>(budget.peak_in_flight) / cap : 0.0,
                     cap > 0.0 ? static_cast<double>(budget.occupied) / cap : 0.0);
        std::fflush(stderr);
        host_->reset_slot_budget_peak();
    }
    if (timing) {
        static std::uint64_t calls = 0;
        static double route_total = 0.0, layout_total = 0.0;
        static double set_total = 0.0, fill_total = 0.0, pub_total = 0.0, bytes_total = 0.0;
        static double collect_total = 0.0, ensure_total = 0.0, roll_total = 0.0;
        static double targets_total = 0.0;
        static double ensure_us_total = 0.0;
        static double prep_total = 0.0, wait_total = 0.0, rebase_total = 0.0, front_total = 0.0;
        const auto ms = [](auto from, auto to) {
            return std::chrono::duration<double, std::milli>(to - from).count();
        };
        route_total += route_ms;
        layout_total += last_cost_.layout_ms;
        set_total += ms(layout_begin, layout_set_done);
        fill_total += ms(layout_set_done, layout_fill_done);
        pub_total += ms(layout_fill_done, layout_pub_done);
        bytes_total += bytes_loop_ms;
        collect_total += ms(layout_set_done, fill_collect_done);
        ensure_total += ms(fill_collect_done, fill_ensure_done);
        roll_total += ms(fill_ensure_done, layout_fill_done);
        targets_total += static_cast<double>(fill_targets);
        ensure_us_total += fill_ensure_us;
        prep_total += upload_prepare_ms;
        wait_total += upload_wait_ms;
        rebase_total += upload_rebase_ms;
        front_total += fill_front_ms;
        static double uploaded_window = 0.0, upload_bytes_window = 0.0;
        uploaded_window += static_cast<double>(last_cost_.uploaded);
        upload_bytes_window += static_cast<double>(last_cost_.upload_bytes);
        if (++calls % 40 == 0) {
            std::fprintf(stderr,
                         "[split] gate/up/down per-layer route=%.3fms layout=%.3fms "
                         "(set %.3f | fill %.3f [collect %.3f | ensure %.3f | ring+roll %.3f | "
                         "targets %.1f | ensure_us %.0f] | publish %.3f | bytes %.3f) host_routes=%.2f "
                         "of %zu (of 40 layers) [refresh=%d runs=%zu count=%d hotcap=%u distinct=%zu "
                         "room=%u]\n",                         route_total / 40.0, layout_total / 40.0, set_total / 40.0,
                         fill_total / 40.0, collect_total / 40.0, ensure_total / 40.0,
                         roll_total / 40.0, targets_total / 40.0, ensure_us_total / 40.0,
                         pub_total / 40.0, bytes_total / 40.0,
                         static_cast<double>(split_host_routes_), values, refresh ? 1 : 0,
                         split_.size(), static_cast<int>(count_),
                         hot_cap[0],
                         distinct.size(),
                         host_ != nullptr ? host_->routed_capacity() : 0U);
            route_total = layout_total = set_total = fill_total = pub_total = bytes_total = 0.0;
            collect_total = ensure_total = roll_total = targets_total = 0.0;
            ensure_us_total = 0.0;
            std::fprintf(stderr,
                         "[split] upload per-layer prepare=%.3fms wait=%.3fms rebase=%.3fms "
                         "front=%.3fms keys=%zu uploaded=%llu bytes=%llu src_ram=%.1fMB "
                         "src_ssd=%.1fMB ondemand=%llu ahead=%llu | window-up/layer=%.2f "
                         "window-bytes/layer=%.0f\n",
                         prep_total / 40.0, wait_total / 40.0, rebase_total / 40.0,
                         front_total / 40.0,
                         required_.size(),
                         static_cast<unsigned long long>(last_cost_.uploaded),
                         static_cast<unsigned long long>(last_cost_.upload_bytes),
                         static_cast<double>(cache_->upload_sources().ram_bytes) / (1024.0 * 1024.0),
                         static_cast<double>(cache_->upload_sources().ssd_bytes) / (1024.0 * 1024.0),
                         static_cast<unsigned long long>(cache_->upload_sources().ondemand),
                         static_cast<unsigned long long>(
                             host_ != nullptr ? host_->fill_ahead_outstanding() : 0),
                         uploaded_window / 40.0, upload_bytes_window / 40.0);
            uploaded_window = 0.0;
            upload_bytes_window = 0.0;
            prep_total = wait_total = rebase_total = front_total = 0.0;
        }
    }
    if (wide_step && !decode_step_ && !verification_wide) {
        stage_prefill_host_layer(route_ids, values, stream);
    }
    if (decode_step_) {
        prev_routes_.assign(route_ids, route_ids + values);
        std::sort(prev_routes_.begin(), prev_routes_.end());
        prev_routes_.erase(std::unique(prev_routes_.begin(), prev_routes_.end()), prev_routes_.end());
        // devroute: this call's ids are this bank's next prediction, and only a decode step has the
        // same grid as the next one. A predicted call keeps the list it was given (it is the same
        // list), so nothing here depends on the verdict.
        if (!devroute_pred) {
            // Optional history union: predict this step's placement from the previous token's
            // route list too. The actual miss kernel still verifies only this step's real routes;
            // the extra candidates just spend seats from the same bank pool and raise coverage.
            std::vector<std::int32_t> prediction(route_ids, route_ids + values);
            static const char* const union_n_env = std::getenv("NINFER_DEVROUTE_UNION_N");
            static const bool devroute_union_env =
                std::getenv("NINFER_DEVROUTE_UNION") != nullptr;
            if (union_n_env != nullptr && *union_n_env != '\0') {
                const int union_n = std::max(1, std::atoi(union_n_env));
                devroute_history_.emplace_back(route_ids, route_ids + values);
                while (static_cast<int>(devroute_history_.size()) > union_n) {
                    devroute_history_.erase(devroute_history_.begin());
                }
                for (const auto& old : devroute_history_) {
                    if (&old == &devroute_history_.back()) { continue; }
                    prediction.insert(prediction.end(), old.begin(), old.end());
                }
                std::sort(prediction.begin(), prediction.end());
                prediction.erase(std::unique(prediction.begin(), prediction.end()),
                                 prediction.end());
            } else if (devroute_union_env && !devroute_previous_.empty()) {
                prediction.insert(prediction.end(), devroute_previous_.begin(),
                                  devroute_previous_.end());
                std::sort(prediction.begin(), prediction.end());
                prediction.erase(std::unique(prediction.begin(), prediction.end()),
                                 prediction.end());
            }
            devroute_previous_.assign(route_ids, route_ids + values);
            devroute_prediction_ = std::move(prediction);
            devroute_ready_ = true;
        }
    }
    // The profile's write side on this form. The fused path dumps from its own ensure(); without this
    // trigger the gate/up/down form never wrote a snapshot at all, so NINFER_EXPERT_PROFILE_DUMP was
    // silent on the only form that needs a fixed set to be capture-ready. Same cadence and the same
    // gate as there: every eighth layer, only when asked for.
    static const bool profile_dump_env =
        std::getenv("NINFER_EXPERT_PROFILE_DUMP") != nullptr;
    if (profile_dump_env && ++coverage_dumps_ % 8 == 0) {
        dump_profiles();
    }
    return true;
}

bool ExpertStream::ensure(const void* device_ids, std::int32_t top_k, std::int32_t tokens,
                          cudaStream_t stream, const std::int32_t* host_ids, bool assume_covered,
                          std::uint32_t adaptive_count_weight) {
    if (cache_ == nullptr) { throw std::logic_error("expert stream is not attached"); }
    // ledger 134: observation only. One guard for the whole call and one clock per phase, all
    // insertions - no order, no brace and no return value is touched. NINFER_ENSURE_SPLIT=1.
    struct EnsureProbe {
        bool on = [] {
            static const bool v = std::getenv("NINFER_ENSURE_SPLIT") != nullptr;
            return v;
        }();
        // task-108: zero default overhead. When NINFER_ENSURE_SPLIT is unset, no clock is read:
        // mark()/iter()/the destructor return immediately and the constructor leaves the stamps
        // default-initialized. Only the enabled probe pays for steady_clock::now().
        std::chrono::steady_clock::time_point t0{};
        std::chrono::steady_clock::time_point tl{};
        std::chrono::steady_clock::time_point ti{};
        double acc[12] = {};
        int    cur     = 0;
        std::uint64_t n = 0, b0 = 0, b1 = 0, b2 = 0, b3 = 0, b4 = 0;
        double sum_us = 0.0, max_us = 0.0;
        EnsureProbe() {
            if (on) {
                t0 = tl = ti = std::chrono::steady_clock::now();
            }
        }
        void mark(int next) {
            if (!on) { return; }
            const auto now = std::chrono::steady_clock::now();
            acc[cur] += std::chrono::duration<double, std::milli>(now - tl).count();
            tl  = now;
            cur = next;
        }
        void iter() {
            if (!on) { return; }
            const auto now = std::chrono::steady_clock::now();
            const double us = std::chrono::duration<double, std::micro>(now - ti).count();
            ++n;
            sum_us += us;
            if (us > max_us) { max_us = us; }
            if (us < 1.0) { ++b0; } else if (us < 5.0) { ++b1; } else if (us < 20.0) { ++b2; }
            else if (us < 100.0) { ++b3; } else { ++b4; }
            ti = now;
        }
        ~EnsureProbe() {
            if (!on) { return; }
            const auto now = std::chrono::steady_clock::now();
            acc[cur] += std::chrono::duration<double, std::milli>(now - tl).count();
            const double total = std::chrono::duration<double, std::milli>(now - t0).count();
            static std::uint64_t layers = 0;
            static double s[12] = {};
            static double s_total = 0.0, s_sum = 0.0, s_max = 0.0;
            static std::uint64_t sn = 0, sb[5] = {};
            for (int k = 0; k < 12; ++k) { s[k] += acc[k]; }
            s_total += total;
            sn      += n;
            s_sum   += sum_us;
            if (max_us > s_max) { s_max = max_us; }
            sb[0] += b0; sb[1] += b1; sb[2] += b2; sb[3] += b3; sb[4] += b4;
            if (++layers % 8 != 0) { return; }
            constexpr double d = 8.0;
            std::fprintf(stderr,
                         "[ensure] total=%.3f ms/layer | fetch=%.3f validate=%.3f needs=%.3f "
                         "place=%.3f tally=%.3f resident=%.3f publish=%.3f required=%.3f "
                         "upload=%.3f tail=%.3f\n",
                         s_total / d, s[0] / d, s[1] / d, s[2] / d, s[3] / d, s[4] / d, s[5] / d,
                         s[6] / d, s[7] / d, s[8] / d, s[9] / d);
            std::fprintf(stderr,
                         "[ensure-iter] per-layer n=%.0f mean=%.3f us max=%.1f us | <1us=%llu "
                         "1-5=%llu 5-20=%llu 20-100=%llu >100us=%llu\n",
                         static_cast<double>(sn) / d,
                         sn == 0 ? 0.0 : s_sum / static_cast<double>(sn), s_max,
                         (unsigned long long)sb[0], (unsigned long long)sb[1],
                         (unsigned long long)sb[2], (unsigned long long)sb[3],
                         (unsigned long long)sb[4]);
            std::fflush(stderr);
            for (int k = 0; k < 12; ++k) { s[k] = 0.0; }
            s_total = 0.0; sn = 0; s_sum = 0.0; s_max = 0.0;
            sb[0] = sb[1] = sb[2] = sb[3] = sb[4] = 0;
        }
    } probe;
    // The model's routing width, for the prefetch port: the fused path never enters ensure_split(),
    // so it has to record it here or the port would price the region at zero width.
    if (top_k > 0) { top_k_ = top_k; }
    // port (sm_89): the gate/up/down form is a different placement problem (three runs, three
    // tables, three masks), so it has its own body. The fused path below is not touched by it: a
    // fused stream never enters ensure_split() and the three-run stream never falls through here.
    //
    // `assume_covered` (O1's arm) is NOT honoured on the three-run path: it says "every route of
    // THIS bank is resident", and a layer here has three sets whose answers can differ, so the claim
    // would have to be made per run. The routes are therefore always taken there; the arm only ever
    // removed a read-back, so ignoring it costs time, never correctness.
    if (split_banks_) {
        return ensure_split(device_ids, top_k, tokens, stream, host_ids, adaptive_count_weight);
    }
    // port (sm_89): Q20's measurement. Three separate booleans rather than one "did the host do
    // anything": when capt_free stays at zero the fix depends on WHICH of the three fired - a route
    // read-back is removed by device-side coverage, a publication by a static table, an upload by a
    // second addressing leg. One boolean would say "not capturable" and name none of them.
    bool host_fetch = false, host_publish = false, host_upload = false;
    // Q20: the second addressing leg. Read once so the fill site and the tier-fill site cannot
    // disagree about whether the layer is meant to run without an upload. The freeze mode implies
    // both: its placement only exists if the tier is filled before the tables and the Device can
    // address it, so a run that sets only NINFER_HOST_FREEZE is not a half-configured streaming run.
    static const bool host_direct = std::getenv("NINFER_HOST_DIRECT") != nullptr ||
                                    std::getenv("NINFER_HOST_FREEZE") != nullptr;
    // Declared here as well as used at the fill site, because Q20's second leg needs the tier filled
    // BEFORE the Device tables are built - the tables name slots, and a slot filled afterwards names
    // the previous layer's expert.
    static const bool host_tier = std::getenv("NINFER_HOST_TIER") != nullptr ||
                                  std::getenv("NINFER_HOST_FREEZE") != nullptr;
    // P0/A: the epoch clock. Everything below the covered fast return can be skipped when the Device
    // pool already holds the layer, and that is exactly the state a high-coverage run is in - so the
    // refresh installed the static set once and never again (measured: asked=1 over 192 tokens,
    // static_present=0 afterwards). Count every call here, one per bank per token, so the epoch
    // arrives regardless of coverage. The probe-only arm measures how long a refreshed set survives;
    // the S/D split (NINFER_WARM_STATIC_RESERVE) keeps this same clock because a refresh that only
    // touches the static stripe cannot cost the layer its working set.
    static const bool static_reserve = std::getenv("NINFER_WARM_STATIC_RESERVE") != nullptr;
    if (static_warm_ && epoch_steps_ > 0 &&
        (static_reserve || std::getenv("NINFER_STATIC_PROBE") != nullptr)) {
        if (++static_refresh_clock_ >= epoch_steps_) {
            static_refresh_clock_ = 0;
            refresh_static_candidates();
        }
    }
    if (host_direct && bank_ == 0 && std::getenv("NINFER_HOST_PROBE") != nullptr) {
        static bool announced = false;
        if (!announced) {
            announced = true;
            std::fprintf(stderr, "[hostd] enabled bank=%u host=%p\n", bank_,
                         static_cast<const void*>(host_));
            std::fflush(stderr);
        }
    }
    // port (sm_89): measurement switch. Claiming the layer cannot be held makes the caller take the
    // host tier for the whole routed term, which is the CPU reference the device kernels are scored
    // against. Nothing else changes: same fetch, same FP32 fold, same shared expert.
    if (std::getenv("NINFER_MOE_HOST_ONLY")) { return false; }
    // port (sm_89): every layer is resident, so the window cannot move and the routers do not need
    // to be read back. Rebasing is the whole per-layer work, and it happens during capture so the
    // frozen kernel arguments already point at the right window.
    if (pinned_) {
        if (cache_->window_resident(bank_)) {
            rebase_window();
            // A pinned layer pays none of the bookkeeping below, so its cost is zero everywhere.
            last_cost_ = StepCost{};
            // GH1 on the fully resident path. This early return skips every counter below, which is
            // why the panel reported nothing at all once the pool held all 10,240 slots: the healthy
            // configuration was the one it could not describe. A pinned layer is by definition
            // capturable, its table does not move and it cannot miss.
            ++gh1_calls_;
            ++gh1_no_miss_calls_;
            ++gh1_static_calls_;
            // A pinned layer re-points host-side pointers and nothing else: no read-back, no table,
            // no copy. It is the one path where both rates are honest 100%.
            ++gh1_capt_free_calls_;
            ++gh1_capt_ready_calls_;
            gh1_report(stream);
            return true;
        }
        // A resize dropped this window; fall through so the normal path allocates a new one.
    }
    // One window holds a whole layer when the pool is large enough; otherwise the window shrinks to
    // the pool and the caller splits the layer between the Device pool and the host tier.
    // The window belongs to this bank alone, so it is sized from this bank's seats.
    const auto capacity = cache_->resident_capacity(bank_);
    // With only a couple of slots per bank the split path costs more than it saves: it still pays
    // the routing read-back, the per-expert mask and the merge, while almost every expert lands on
    // the host anyway. Below this floor the whole layer goes to the host tier instead - measured
    // 14.4 tok/s on the split path against a host-only layer at the same pool size.
    if (capacity < 4) { return false; }
    const bool fully = capacity >= count_;
    // P1: the per-layer freeze clock. It advances on every call, not on one policy branch: the old
    // `steps_` lived inside the streaming branch, so a layer whose routes were all resident returned
    // before it ever reached the freeze and the set was installed on the first token, from an empty
    // ranking, and never corrected.
    if (freeze_mode_) {
        ++freeze_clock_;
        if (frozen_ && freeze_refresh_ != 0 && freeze_clock_ >= freeze_refresh_) {
            // Re-select. The set was chosen from the traffic up to the freeze boundary; once the
            // request has moved on (prefill into decode) that set is a profile of the wrong phase.
            // Following the router again for `freeze_after_` calls and then re-freezing replaces it
            // with one measured on the current traffic. Capture is off by definition here: the
            // table moves during the re-warm.
            frozen_        = false;
            static_frozen_ = false;
            if (host_ != nullptr) { host_->set_static_frozen(bank_, false); }
            freeze_clock_ = 0;
            if (bank_ == 0) {
                std::fprintf(stderr, "[freeze] bank=0 re-select after %u calls\n", freeze_refresh_);
                std::fflush(stderr);
            }
        } else if (!frozen_ && freeze_after_ != 0 && freeze_clock_ >= freeze_after_) {
            freeze_now(tokens, stream);
        }
    }
    // Q10 probe (see static_probe): why this layer was not static. Filled in the split branch, printed
    // at its end where the upload count is known. Zero cost when the switch is off.
    std::uint32_t probe_absent = 0, probe_unready = 0;
    std::uint64_t probe_moved = 0, probe_ins = 0;
    // GH1: the three coverage numbers the plan gates on, all with ONE denominator - the number of
    // ensure() calls, i.e. layers. Counted here rather than only inside the split branch, because on
    // a fully resident build the split branch never runs and the panel would report 0% for
    // everything, which is the opposite of the truth.
    //
    //   static     : the R1 table did not move for this layer
    //   no_miss    : every route this layer published was already resident
    //   capturable : the whole expert set fitted the pool, so a router -> GEMM capture needs no
    //                host intervention (this is GH2/G2's precondition, not a promise that a graph
    //                exists yet)
    ++gh1_calls_;
    if (!fully) {
        ++gh1_split_calls_;
    } else {
        // A resident layer cannot miss and its table cannot move.
        ++gh1_no_miss_calls_;
        ++gh1_static_calls_;
    }
    gh1_report(stream);
    // Q11/Q12: the window the freeze rule reads. Counted here so a layer that returns through the
    // covered fast path is still part of the window - that is exactly the layer the rule is looking
    // for, and counting only the split path would make "32 clean layers" unreachable by construction.
    const bool freeze_watch = !freeze_mode_ && freeze_rule_enabled();
    if (freeze_watch) { ++freeze_window_layers_; }
    // port (sm_89): O1's arm (see the declaration). Taken before anything needs the ids, because
    // needing the ids is exactly what it removes: the branch below copies 32 bytes back and waits on
    // the stream for them, and that wait - not the copy - is 0.06 ms of every layer.
    //
    // What it also skips is this layer's placement, and at 12 GiB that is the part that matters: the
    // pool holds 47 of a bank's 256 experts and its set moves every step, so the mask the step runs
    // under stops covering the routes within a layer or two. Measured: every armed step came back
    // dirty (3-44 routes), every token was replayed, and decode went from 6.4/7.5 to 12.0/11.6 ms a
    // token. Nothing here is silent about it - the step gate counts the routes this skips - but the
    // numbers say the claim is false, not that the detection is weak.
    // Note: the ~0.5 ms fetch is NOT in this function - ffn reads the ids to pack the split and
    // decide all_resident. This branch only removes ensure's own work; it is taken when the caller
    // already knows coverage (O1's device verdict) or when the frozen table covers the whole bank.
    if ((assume_covered ||
         (std::getenv("NINFER_STATIC_FAST_OFF") == nullptr &&
          std::getenv("NINFER_STATIC_FAST_PARTIAL") == nullptr && static_covered())) &&
        !fully) {
        ++gh1_static_calls_;
        ++gh1_no_miss_calls_;
        // Same reason as the pinned path: coverage was established on the Device and this call only
        // rebases host pointers. Counting it is what makes capt_free a rate rather than a restatement
        // of the pool size.
        ++gh1_capt_free_calls_;
        ++gh1_capt_ready_calls_;
        last_cost_ = StepCost{};
        // Re-assert the frozen pool set. It is idempotent when nothing moved, and it is the one part
        // of the skipped path that can differ: an expert that could not get a pool slot at the
        // freeze is not in S either, so it would be uncovered for every later layer.
        if (cache_ != nullptr && !frozen_wanted_.empty()) {
            (void)cache_->set_resident_experts(bank_, frozen_wanted_,
                                               static_cast<std::uint32_t>(frozen_wanted_.size()));
        }
        // Settle the stream the way the full path does. The copy pool publishes and settles in one
        // place; a layer that returns without it can leave the uploader's staging ownership open.
        if (cache_ != nullptr) { cache_->wait_for_progress(stream); }
        // The pool upload runs on the cache's own stream. A stream-local sync cannot order it
        // against this layer's kernel; a device-wide one can. The read-back the full path pays for
        // ends in cudaStreamSynchronize, so nobody ever noticed which of the two it was covering.
        if (std::getenv("NINFER_STATIC_FAST_DEV_SYNC") != nullptr) { (void)cudaDeviceSynchronize(); }
        // Timing probe: the full path synchronises the stream because it reads the routes back. The
        // fast path removes that barrier; if anything wrote the tier asynchronously just before this
        // layer, the kernel could read it before it lands. One sync tells the difference.
        if (std::getenv("NINFER_STATIC_FAST_SYNC") != nullptr) {
            (void)cudaStreamSynchronize(stream);
        }
        rebase_window();
        // The layer skipped its placement pass, so the holds that pass would rotate must still
        // happen once per layer - otherwise a later re-freeze (which refuses to reset held slots)
        // could never proceed.
        if (host_ != nullptr) { host_->begin_layer(); }
        probe_tables("fast");
        if (std::getenv("NINFER_READY_PROBE") != nullptr && bank_ == 0) {
            static std::uint32_t shown = 0;
            if (shown++ < 48) {
                const auto unready = cache_ == nullptr ? 0U : cache_->unready_count(bank_, frozen_wanted_);
                std::fprintf(stderr, "[ready] seq=%u where=fast mapped=%zu unready=%u\n",
                             shown - 1, frozen_wanted_.size(), unready);
                std::fflush(stderr);
            }
        }
        probe_device_tables("fast", device_ids,
                            static_cast<std::size_t>(top_k) * static_cast<std::size_t>(tokens));
        return true;
    }
    const auto values = static_cast<std::size_t>(top_k) * static_cast<std::size_t>(tokens);
    const auto bytes  = values * sizeof(std::int32_t);
    // port (sm_89): the host must know the routed experts before it can publish them, so one
    // pinned staging buffer carries the route IDs back and the caller then waits on the stream.
    // port (sm_89): the caller may already have the routes on the host - the split path reads back
    // the layer's inputs in one batch, and the 32 route ids are part of it. Taking them from there
    // drops one full stream synchronise and one duplicate copy per layer, which was 40 x ~0.3 ms of
    // the split token.
    if (host_ids == nullptr && (!route_staging_ || route_staging_->size() < bytes)) {
        route_staging_ = std::make_unique<PinnedHostBuffer>(bytes);
    }
    // port (sm_89): NINFER_SPLIT_TIMING separates the per-layer cost into the routing read-back,
    // the layout update (resident set + mask/offset tables) and the upload, because the split
    // path's fixed cost is what decides whether holding experts at all pays.
    const bool timing = std::getenv("NINFER_SPLIT_TIMING") != nullptr;
    double route_ms   = 0.0;
    const std::int32_t* route_ids = host_ids;
    if (route_ids == nullptr) {
        const auto stage_begin = std::chrono::steady_clock::now();
        const auto status     = core::copy_bytes_status(route_staging_->data(), device_ids, bytes,
                                                        core::TransferDirection::DeviceToHost,
                                                        stream);
        if (status != cudaSuccess) {
            throw std::runtime_error(std::string("route copy: ") + cudaGetErrorString(status));
        }
        const auto sync = cudaStreamSynchronize(stream);
        if (sync != cudaSuccess) {
            throw std::runtime_error(std::string("route sync: ") + cudaGetErrorString(sync));
        }
        route_ms  = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                             stage_begin).count();
        route_ids = static_cast<const std::int32_t*>(route_staging_->data());
    }
    probe.mark(1);
    const auto layout_begin = std::chrono::steady_clock::now();

    // Port (sm_89): every routed expert must be resident before the consumer runs, so the
    // required set is deduplicated and published in one batch.
    const bool adaptive_fused =
        (decode_step_ || (::verification_pass() && tokens > 1)) &&
        ninfer::expert_route_adaptive_enabled();
    const std::uint32_t adaptive_fused_layer = static_cast<std::uint32_t>(
        split_.empty() ? bank_ : bank_ / static_cast<std::uint32_t>(split_.size()));
    for (std::size_t i = 0; i < values; ++i) {
        const auto expert = route_ids[i];
        if (expert < 0 || static_cast<std::uint32_t>(expert) >= count_) {
            throw std::out_of_range("expert stream received a route outside its bank");
        }
        if (adaptive_fused) {
            ninfer::expert_route_adaptive_note(adaptive_fused_layer,
                                               static_cast<std::uint32_t>(expert));
        }
    }
    probe.mark(2);
    // Q30/P6: how much of this layer the prediction region actually served. A placement is work; this
    // is the only number that says whether the region is worth its slots. The denominator is the same
    // population as the numerator (S3-4: it used to be the warm tier's ask count, so the printed rate
    // was 0/0 on every run without NINFER_PREFETCH).
    if (cache_ != nullptr && cache_->prefetch_slots_per_bank() != 0) {
        for (std::size_t i = 0; i < values; ++i) {
            ++prefetch_route_samples_;
            const auto slot = cache_->expert_slot(bank_, static_cast<std::uint32_t>(route_ids[i]));
            if (slot && cache_->prefetch_slot(*slot)) { ++prefetch_hits_; ++prefetch_hits_cumulative_; }
        }
    }
    // port (sm_89): a pool that cannot hold a whole layer keeps a hot set per bank. This step's
    // routes are placed first - they must run on the Device - and the remaining slots go to the
    // experts with the highest decayed score, so the next step has a chance to hit. The cache only
    // uploads the experts that actually changed, and experts that stay keep their slot.
    if (!fully) {
        // (the split branch itself is counted at the top of ensure)
        if (tokens <= kHotSetUpdateTokens) {
            for (std::size_t i = 0; i < values; ++i) {
                hot_score_[static_cast<std::size_t>(route_ids[i])] += 1.0F;
            }
            const auto decay = hot_decay_period();
            if (decay != 0 && ++since_decay_ >= decay) {
                for (auto& score : hot_score_) { score *= 0.5F; }
                since_decay_ = 0;
            }
        }
        // port (sm_89): a step whose routes are all already in the pool has nothing to publish.
        //
        // The set is a means to an end, and the policies below re-rank the fill every step: at 16 GiB
        // that moves 1.77 experts a layer even though 91% of layers miss nothing, which costs a table
        // publish per layer (static 0%) and is what keeps a whole-layer graph uncapturable. Asking the
        // cache whether each route is resident *and ready* is the honest test - the mask cannot answer
        // it, because the mask is written from the placement that this skip avoids making.
        bool covered = true;
        // port (sm_89): Q10 asks why a third of the layers move the table when the mask says every
        // route is resident. The answer has to separate the two ways `offset()` says no - the expert
        // has no slot at all, or it has one whose image has not landed yet - because they call for
        // different fixes (placement policy vs upload pacing). Counted here, printed by [st].
        std::uint32_t absent = 0, unready = 0;
        probe.ti = std::chrono::steady_clock::now();
        for (std::size_t i = 0; i < values; ++i) {
            probe.iter();
            const auto expert = static_cast<std::size_t>(route_ids[i]);
            if (expert >= keys_.size() || !cache_->expert_slot(bank_, expert)) {
                ++absent;
                covered = false;
                continue;
            }
            if (!cache_->offset(keys_[expert])) {
                ++unready;
                covered = false;
            }
        }
        probe.iter();
        probe_absent  = absent;
        probe_unready = unready;
        if (last_covered_) { ++predict_trials_; if (covered) { ++predict_hits_; } }
        last_covered_ = covered;
        probe.mark(3);
        if (covered) {
            ++gh1_static_calls_;
            ++gh1_no_miss_calls_;
            last_cost_          = StepCost{};
            last_cost_.route_ms = route_ms;
            rebase_window();
            // Nothing is published or uploaded on a covered layer - this return is above both. The
            // only thing that could make it host-bound is a read-back, and a covered layer does not
            // need one to compute: every route already has a pool address. Under Q20's definition
            // that is a host-free layer, which is what the rate is supposed to count.
            ++gh1_capt_free_calls_;
            ++gh1_capt_ready_calls_;
            if (freeze_watch) { ++freeze_window_clean_; }
            last_host_routes_ = 0;
            split_route_values_ = 0;
            static_probe(bank_, tokens, true, probe_absent, probe_unready, 0, 0, 0, true);
            return true;
        }
        // port (sm_89): two policies, because they disagree on what the set is for.
        //
        // Streaming (default): this step's routes are placed first, so the Device computes them
        // and the host only sees the experts that did not fit. The set follows the router, which
        // keeps hits high while the pool can hold a useful fraction of a layer.
        //
        // Static (NINFER_EXPERT_STATIC=1): the set is the top-N of the decayed route score alone,
        // which is what Strata's profile does (h = 0.6447 over 4,105 of 24,576 slots against 0.4864
        // for compulsory fill). It never chases a single step, so the layout changes rarely, but it
        // only pays when the pool holds enough slots for the popular experts to cover most routes.
        // port (sm_89): the set is rebuilt once per generation and held in between. 0 restores the
        // old per-step behaviour.
        static const std::int32_t generation_steps = [] {
            const char* value = std::getenv("NINFER_EXPERT_GEN_STEPS");
            // Measured worse at both 8 and 12 GiB: rebuilding from a 64-step window churns half the
            // set per generation and lands at 49% coverage against 78.5% for a converged profile, so
            // the per-step streaming policy stays the default until the histogram is converged by
            // other means. Set it to a step count to experiment.
            return value != nullptr && *value != '\0' ? std::atoi(value) : 0;
        }();
        const bool generation_mode = generation_steps > 0;
        static const bool static_set = std::getenv("NINFER_EXPERT_STATIC") != nullptr;
        if (generation_mode) {
            if (steps_in_gen_ >= static_cast<std::uint32_t>(generation_steps)) {
                if (generation_ > 0) {
                    std::fprintf(stderr, "[gen] n=%u set=%zu churn=%zu\n", generation_,
                                 previous_wanted_.size(),
                                 static_cast<std::size_t>(std::count_if(
                                     frozen_wanted_.begin(), frozen_wanted_.end(),
                                     [&](std::uint32_t expert) {
                                         return std::find(previous_wanted_.begin(),
                                                          previous_wanted_.end(),
                                                          expert) == previous_wanted_.end();
                                     })));
                }
                previous_wanted_ = frozen_wanted_;
                frozen_          = false;
                steps_in_gen_    = 0;
                ++generation_;
            }
            ++steps_in_gen_;
        }
        // port (sm_89): a static set only pays once it stops moving. Ranking by decayed score on
        // every step keeps reshuffling the tail while the scores are still being learned, so the
        // set is frozen after a warm-up window: the first N tokens decide it and the rest of the
        // request keeps it, sending a miss to the host tier instead of triggering an upload.
        // This is the fused form's half of freeze_after_for_form(): the split form's default is a
        // window, the fused form's is none, and NINFER_EXPERT_FREEZE=0 keeps the always-rerank
        // behaviour here.
        static const int freeze_after =
            static_cast<int>(freeze_after_for_form(/*split=*/false));
        std::vector<std::uint32_t> wanted;
        std::vector<bool> chosen(count_, false);
        wanted.reserve(capacity);
        if (!frozen_) {
            // A profile names the set before the first token, so a run can be repeatable: the same
            // pool gives the same experts in the same slots instead of whatever the first prompt
            // happened to route to.
            auto profiled = profile_top_experts(bank_, count_, capacity);
            if (!profiled.empty()) {
                frozen_wanted_ = std::move(profiled);
                frozen_        = true;
            }
        }
        // The pool is two regions, and they never trade places. The hot region keeps the experts
        // worth holding across steps; the spill region is a small ring that only ever holds the
        // experts the current step misses, so a hot decision can never push a spill entry out and a
        // miss can never shrink the hot set. Measured: eight spill slots turn four concurrent lanes
        // from 32-35 tok/s into 82-86 at twelve gigabytes (plan section forty-one).
        // The ring has to hold one step, not one token: eight lanes miss eight times as many
        // experts at once, and a ring sized for a single lane sends the rest to the host tier -
        // measured 5.2 tok/s at eight lanes against 50 for the same structure with the lanes
        // counted. It is sized from the widest step seen so far, so it does not resize per step
        // (a region that changes size republishes the table, see section forty-one).
        // port (sm_89): only a decode-sized step is a lane count. A 512-token prefill is one lane
        // with 512 rows; counting it here latched lanes_seen_ at 512 for the rest of the run, which
        // put the pool on the pure-SLRU branch (`slru_active`) and let the prefill's 512 experts
        // evict the decode hot set - the 1440 experts a token needs all live in a 18528-seat pool,
        // yet decode measured 3.6 tok/s. The widest step still sizes the spill ring, so it keeps
        // being tracked, but only from steps that can actually be concurrent lanes.
        constexpr std::int32_t kLaneSampleTokens = 8;
        if (tokens > 0 && tokens <= kLaneSampleTokens) {
            lanes_seen_ = std::max<std::uint32_t>(lanes_seen_, static_cast<std::uint32_t>(tokens));
        }
        // Width-based policy: from six lanes up the whole-pool 50/50 SLRU measured 52 tok/s at
        // twelve gigabytes against 36 for the route-first default, and below that the default wins
        // (105/86 at one/four lanes). The switch is therefore made on the widest step seen.
        const bool slru_active = slru_policy_ || (auto_slru_ && lanes_seen_ >= 6);
        if (bank_ == 0 && std::getenv("NINFER_LANES_DEBUG") != nullptr) {
            static int shown = 0;
            if (shown++ < 6) { std::fprintf(stderr, "[lanes] tokens=%d seen=%u auto=%d slru=%d\n", tokens, lanes_seen_, (int)auto_slru_, (int)slru_active); }
        }
        // A pure SLRU run owns the whole pool: the ring, the seeding and the promotion below are
        // for the region split, and mixing them into the same path is what left it half converted.
        const bool pure_slru = slru_active && !regions_ && epoch_steps_ == 0;
        const auto spill_cap = [&]() -> std::size_t {
            // P1: a frozen placement has no ring. A ring member is a slot that moves every step,
            // which is exactly what a table that a captured layer replays cannot contain.
            if (freeze_mode_ && frozen_) { return 0; }
            if (slru_active) { return 0; }
            if (!regions_) {
                // default policy: the eight fixed slots the report measured
                if (const char* value = std::getenv("NINFER_EXPERT_SPILL_PCT")) {
                    return static_cast<std::size_t>(capacity) *
                           std::min<std::uint64_t>(std::strtoul(value, nullptr, 10), 90) / 100;
                }
                if (const char* value = std::getenv("NINFER_EXPERT_SPILL_SLOTS")) {
                    return std::min<std::size_t>(std::strtoul(value, nullptr, 10),
                                                 static_cast<std::size_t>(capacity) / 2);
                }
                return std::min<std::size_t>(spill_slots(capacity),
                                             static_cast<std::size_t>(capacity) / 2);
            }
            if (const char* value = std::getenv("NINFER_EXPERT_SPILL_PCT")) {
                return static_cast<std::size_t>(capacity) *
                       std::min<std::uint64_t>(std::strtoul(value, nullptr, 10), 90) / 100;
            }
            if (const char* value = std::getenv("NINFER_EXPERT_SPILL_SLOTS")) {
                return std::min<std::size_t>(std::strtoul(value, nullptr, 10),
                                             static_cast<std::size_t>(capacity) / 2);
            }
            const auto wanted_slots = std::min<std::size_t>(
                static_cast<std::size_t>(8) * std::max<std::uint32_t>(1U, lanes_seen_),
                static_cast<std::size_t>(capacity) / 3);
            return std::min<std::size_t>(std::max<std::size_t>(spill_slots(capacity), wanted_slots),
                                         static_cast<std::size_t>(capacity) / 3);
        }();
        const auto hot_cap = static_cast<std::size_t>(capacity) - spill_cap;
        // Kept for the attribution pass at the tail of ensure(), which runs outside this scope and has
        // to know where the hot set ends inside `resident_order_`.
        hot_cap_ = hot_cap;

        if (frozen_) {
            // P1: the placement is the set. No route is appended and no slot is borrowed for this
            // step's demand: the Device table, the host static table and the offset tables are all
            // functions of `frozen_wanted_` alone, which is what lets a layer be captured.
            //
            // The old branch held 15% of the pool back for outside routes and appended them here,
            // because a full set sent every outsider to the CPU at 0.5 ms. That trade is now made on
            // the host side: the complement lives in the pinned tier, and a route outside the Device
            // set is a host hit rather than a CPU miss. With a host tier smaller than the complement
            // the old behaviour is still available by not freezing.
            const auto keep = std::min<std::size_t>(capacity, frozen_wanted_.size());
            wanted.assign(frozen_wanted_.begin(), frozen_wanted_.begin() + keep);
            for (const auto expert : wanted) { chosen[expert] = true; }
            hot_cap_ = keep;
        } else if (slru_active) {
            // llama.cpp's 50/50 SLRU (src/llama-moe-cache.cpp:16-121), over slot ids so a slot that
            // keeps its expert keeps its number: hits are promoted to the protected half, misses
            // take the probation head while skipping the experts this step needs, and a full set
            // that holds them all sends the rest to the host tier. The scoring fill below is not
            // consulted - that is the point of the comparison.
            constexpr std::uint32_t kEmpty = 0xFFFFFFFFU;
            // SLRU owns the hot region only: the spill ring below is not its to evict.
            const auto n_slots = pure_slru ? static_cast<std::size_t>(capacity) : hot_cap;
            if (slru_expert_.size() != n_slots) {
                slru_expert_.assign(n_slots, kEmpty);
                slru_of_expert_.assign(count_, -1);
                slru_prev_.assign(n_slots, -1);
                slru_next_.assign(n_slots, -1);
                slru_protected_.assign(n_slots, 0);
                slru_head_[0] = slru_head_[1] = 0;
                slru_tail_[0] = static_cast<std::int32_t>(n_slots) - 1;
                for (std::size_t s = 0; s < n_slots; ++s) {
                    slru_prev_[s] = static_cast<std::int32_t>(s) - 1;
                    slru_next_[s] = (s + 1 < n_slots) ? static_cast<std::int32_t>(s + 1) : -1;
                }
                slru_head_[1] = slru_tail_[1] = -1;
                slru_n_protected_ = 0;
            }
            const auto unlink = [&](std::int32_t s) {
                const auto seg = slru_protected_[s] ? 1 : 0;
                if (slru_prev_[s] >= 0) { slru_next_[slru_prev_[s]] = slru_next_[s]; }
                else { slru_head_[seg] = slru_next_[s]; }
                if (slru_next_[s] >= 0) { slru_prev_[slru_next_[s]] = slru_prev_[s]; }
                else { slru_tail_[seg] = slru_prev_[s]; }
            };
            const auto push_back = [&](std::int32_t s, bool protect) {
                const auto seg = protect ? 1 : 0;
                slru_protected_[s] = protect ? 1 : 0;
                slru_prev_[s] = slru_tail_[seg];
                slru_next_[s] = -1;
                if (slru_tail_[seg] >= 0) { slru_next_[slru_tail_[seg]] = s; }
                else { slru_head_[seg] = s; }
                slru_tail_[seg] = s;
            };
            const auto touch = [&](std::int32_t s) {
                const bool was = slru_protected_[s] != 0;
                unlink(s);
                push_back(s, true);
                if (!was) { ++slru_n_protected_; }
                if (slru_n_protected_ > n_slots / 2) {
                    const auto demote = slru_head_[1];
                    if (demote >= 0) {
                        unlink(demote);
                        push_back(demote, false);
                        --slru_n_protected_;
                    }
                }
            };
            // this step's distinct experts, in route order
            std::vector<std::uint32_t> need;
            need.reserve(values);
            std::vector<bool> in_need(count_, false);
            for (std::size_t i = 0; i < values; ++i) {
                const auto expert = static_cast<std::uint32_t>(route_ids[i]);
                if (in_need[expert]) { continue; }
                in_need[expert] = true;
                need.push_back(expert);
            }
            for (const auto expert : need) {
                const auto slot = slru_of_expert_[expert];
                if (slot >= 0) { touch(slot); }
            }
            // Demotion order: the hot entry with the lowest decayed score goes first, not the one
            // that was touched longest ago. A score that decays is what makes "hot to warm" a
            // decision about the workload rather than about the clock, and it is the same number
            // the RAM tier's journal uses to decide what to keep.
            const auto coldest = [&](bool protect_need) -> std::int32_t {
                std::int32_t victim = -1;
                float best = 0.0F;
                for (std::size_t s = 0; s < n_slots; ++s) {
                    const auto held = slru_expert_[s];
                    if (held != kEmpty && protect_need && in_need[held]) { continue; }
                    const auto score = held == kEmpty ? -1.0F : hot_score_[held];
                    if (victim < 0 || score < best) { victim = static_cast<std::int32_t>(s); best = score; }
                }
                return victim;
            };
            const auto install = [&](std::int32_t slot, std::uint32_t expert, bool protect) {
                const auto held = slru_expert_[slot];
                if (held != kEmpty) {
                    slru_of_expert_[held] = -1;
                    warm_journal_.push_back(held);
                    if (warm_journal_.size() > 512) { warm_journal_.erase(warm_journal_.begin()); }
                }
                const bool was = slru_protected_[slot] != 0;
                unlink(slot);
                if (was) { --slru_n_protected_; }
                slru_expert_[slot] = expert;
                slru_of_expert_[expert] = slot;
                push_back(slot, protect);
            };
            // Demand is an EWMA of "this expert was needed", so an expert that is needed in three
            // steps out of ten reads the same as one needed twice in a row - which is the point:
            // what matters is the probability it is needed again, not the streak.
            if (demand_.size() != count_) { demand_.assign(count_, 0.0F); }
            for (auto& value : demand_) { value *= 0.9F; }
            for (const auto expert : need) { demand_[expert] += 1.0F; }
            if (!pure_slru && !hot_seeded_) {
                // Seed from the first step's routes: the hot region then starts where the routing
                // is, instead of where an un-converged score says it should be.
                for (const auto expert : need) {
                    if (slru_filled_ >= hot_cap) { break; }
                    // an empty slot first: every slot starts at score zero, so picking by score
                    // here would keep overwriting the expert just installed
                    std::int32_t slot = -1;
                    for (std::size_t s = 0; s < n_slots; ++s) {
                        if (slru_expert_[s] == kEmpty) { slot = static_cast<std::int32_t>(s); break; }
                    }
                    if (slot < 0) { slot = coldest(false); }
                    if (slot < 0) { break; }
                    install(slot, expert, true);
                    ++slru_filled_;
                }
                hot_seeded_ = slru_filled_ >= hot_cap;
                hot_seeded_ = hot_seeded_ || slru_filled_ >= hot_cap;
            }
            // Promotion: expected demand above the cheap threshold, and above the coldest hot entry
            // by a margin - a swap that does not beat what it displaces is churn.
            //
            // port (sm_89): the two install sites below are counted apart, because "upload costs
            // 1.5-2.5 ms per token while nothing misses" only says something once you know whether
            // the copies come from this preparatory admission or from a route that was genuinely
            // absent. The answer decides whether O1's next lever is the ranking or the transfer.
            std::uint64_t promoted = 0, absent = 0;
            // port (sm_89): the pool already serving every expert this step needs is the signal that
            // the ranking has nothing left to buy. measured at 12 GiB, 512 tokens: promoted 0.88-1.05
            // experts per layer against absent 0.40-0.53, and 1.3-1.5 experts a layer is what the
            // 1.5-2.5 ms of upload per token is. NINFER_LAZY_PROMOTE stops the preparatory half when
            // the step is fully served; the fallback loop below still installs anything genuinely
            // absent, so a real miss can never be swallowed.
            static const bool lazy_promote = std::getenv("NINFER_LAZY_PROMOTE") != nullptr;
            bool all_served                 = true;
            if (lazy_promote) {
                for (const auto expert : need) {
                    if (slru_of_expert_[expert] < 0) {
                        all_served = false;
                        break;
                    }
                }
            }
            for (const auto expert : need) {
                if (all_served) { break; }
                if (slru_of_expert_[expert] >= 0) { continue; }
                const auto slot = coldest(true);
                if (slot < 0) { break; }
                const auto held = slru_expert_[slot];
                const auto incoming = demand_[expert];
                const auto displaced = held == kEmpty ? 0.0F : demand_[held];
                if (incoming < 0.25F || incoming < displaced + 0.1F) { continue; }
                install(slot, expert, false);
                ++promoted;
            }
            for (const auto expert : need) {
                if (slru_of_expert_[expert] >= 0) { continue; }
                const auto slot = coldest(true);
                if (slot < 0) { break; }
                install(slot, expert, false);
                ++absent;
            }
            if (std::getenv("NINFER_UPLOAD_TIMING") != nullptr) {
                static std::uint64_t layers = 0, promoted_total = 0, absent_total = 0;
                promoted_total += promoted;
                absent_total += absent;
                if (++layers % 40 == 0) {
                    std::fprintf(stderr, "[install] per layer: promoted=%.2f absent=%.2f\n",
                                 static_cast<double>(promoted_total) / 40.0,
                                 static_cast<double>(absent_total) / 40.0);
                    std::fflush(stderr);
                    promoted_total = 0;
                    absent_total = 0;
                }
            }
            wanted.clear();
            wanted.reserve(capacity);
            for (std::size_t s = 0; s < n_slots; ++s) {
                if (slru_expert_[s] == kEmpty) { break; }   // dense: never a hole
                wanted.push_back(slru_expert_[s]);
                chosen[slru_expert_[s]] = true;
            }
            // the spill ring: this step's misses, appended after the hot region so they take the
            // slots the hot set does not own and cannot displace it
            for (std::size_t i = 0; i < values && wanted.size() < capacity; ++i) {
                const auto expert = static_cast<std::uint32_t>(route_ids[i]);
                if (chosen[expert]) { continue; }
                chosen[expert] = true;
                wanted.push_back(expert);
            }

        } else if (!regions_) {
            // Until the region split is measured against it, the proven streaming policy stays the
            // default: this step's routes take slots first, the decayed score fills the rest. That
            // is what every number in the report was taken with.
            for (std::size_t i = 0; i < values && wanted.size() < capacity; ++i) {
                const auto expert = static_cast<std::uint32_t>(route_ids[i]);
                if (chosen[expert]) { continue; }
                chosen[expert] = true;
                wanted.push_back(expert);
            }
            if (wanted.size() < capacity) {
                std::vector<std::uint32_t> ranked(count_);
                std::iota(ranked.begin(), ranked.end(), 0U);
                std::stable_sort(ranked.begin(), ranked.end(),
                                 [&](std::uint32_t a, std::uint32_t b) {
                                     return precedes(a, b, hot_score_, cold_rank_);
                                 });
                for (const auto expert : ranked) {
                    if (wanted.size() >= capacity) { break; }
                    if (chosen[expert]) { continue; }
                    chosen[expert] = true;
                    wanted.push_back(expert);
                }
            }
            if (generation_mode) { frozen_ = true; frozen_wanted_ = wanted; }
            if (static_set && freeze_after > 0 && ++steps_ >= static_cast<std::uint64_t>(freeze_after)) {
                frozen_ = true; frozen_wanted_ = wanted;
            }
        } else if (epoch_steps_ > 0) {
            // Epoch-static hot region. The hot list is rebuilt only at an epoch boundary from the
            // load window, so within an epoch the hot rows of the table never move; the spill ring
            // absorbs whatever the epoch misses. Routing every step, placement every N steps, and
            // nothing in between - the arrangement vLLM (eplb_state.py:647-693) and DeepInfer
            // (eplb/__init__.py:146-165) both use.
            if (load_window_.size() != count_) { load_window_.assign(count_, 0.0F); }
            if (hot_list_.empty()) {
                std::vector<bool> seen(count_, false);
                for (std::size_t i = 0; i < values && hot_list_.size() < hot_cap; ++i) {
                    const auto expert = static_cast<std::uint32_t>(route_ids[i]);
                    if (seen[expert]) { continue; }
                    seen[expert] = true;
                    hot_list_.push_back(expert);
                }
                if (static_warm_) { refresh_static_candidates(); }
            }
            for (std::size_t i = 0; i < values; ++i) {
                load_window_[static_cast<std::size_t>(route_ids[i])] += 1.0F;
            }
            if (++step_in_epoch_ >= epoch_steps_) {
                std::vector<std::uint32_t> ranked(count_);
                std::iota(ranked.begin(), ranked.end(), 0U);
                std::stable_sort(ranked.begin(), ranked.end(), [&](std::uint32_t a, std::uint32_t b) {
                    return load_window_[a] > load_window_[b];
                });
                hot_list_.assign(ranked.begin(), ranked.begin() + std::min<std::size_t>(hot_cap, ranked.size()));
                std::fill(load_window_.begin(), load_window_.end(), 0.0F);
                step_in_epoch_ = 0;
                ++epochs_;
                if (static_warm_) { refresh_static_candidates(); }
            }
            wanted.assign(hot_list_.begin(), hot_list_.end());
            for (const auto expert : wanted) { chosen[expert] = true; }
            for (std::size_t i = 0; i < values && wanted.size() < capacity; ++i) {
                const auto expert = static_cast<std::uint32_t>(route_ids[i]);
                if (chosen[expert]) { continue; }
                chosen[expert] = true;
                wanted.push_back(expert);
            }
        } else {
            // Region split (NINFER_EXPERT_REGIONS=1): the hot region is the top of the decayed
            // score, the spill ring is this step's misses, and the two never trade places.
            // is this step's misses. The routes no longer choose the hot set - that was the
            // streaming policy, and it made the hot region a per-step artefact with no slot that
            // survived a change of routing.
            if (!static_set && !generation_mode) {
                if (wanted.size() < hot_cap) {
                    std::vector<std::uint32_t> ranked(count_);
                    std::iota(ranked.begin(), ranked.end(), 0U);
                    std::stable_sort(ranked.begin(), ranked.end(),
                                     [&](std::uint32_t a, std::uint32_t b) {
                                         return precedes(a, b, hot_score_, cold_rank_);
                                     });
                    for (const auto expert : ranked) {
                        if (wanted.size() >= hot_cap) { break; }
                        if (chosen[expert]) { continue; }
                        chosen[expert] = true;
                        wanted.push_back(expert);
                    }
                }
                for (std::size_t i = 0; i < values && wanted.size() < capacity; ++i) {
                    const auto expert = static_cast<std::uint32_t>(route_ids[i]);
                    if (chosen[expert]) { continue; }
                    chosen[expert] = true;
                    wanted.push_back(expert);
                }
            }
            if (generation_mode) {
                // Hold it for the generation: a set that changes per step cannot back a graph and
                // makes every layer republish its offset table.
                frozen_        = true;
                frozen_wanted_ = wanted;
            }
            if (static_set && freeze_after > 0 &&
                ++steps_ >= static_cast<std::uint64_t>(freeze_after)) {
                frozen_        = true;
                frozen_wanted_ = wanted;
            }
        }
        probe.mark(4);
        // port (sm_89): Q11/Q12 - the freeze rule as a measurement, not as a switch.
        //
        // The old rule read "no_miss >= 99%" for the whole run, which is a percentage nobody could
        // satisfy on a pool that holds part of a layer, and it said nothing about whether freezing
        // helped. The two questions are separate:
        //
        //   freeze  when the last 32 layers were all clean. Every route was already resident, so
        //           following the router cannot buy anything; holding the set still is free.
        //   keep    only if the following 32 layers show the freeze raised the static rate or did
        //           not lower throughput. If neither, the freeze bought nothing and is undone.
        //
        // `wanted` is the set the freeze is about, so the decision lives here rather than at the top
        // of ensure(). The window above counts every layer, including the covered fast returns.
        if (freeze_watch) {
            if (frozen_ && freeze_by_rule_) {
                ++frozen_layers_;
                if (frozen_layers_ >= kFreezeWindowCalls) {
                    const double static_now = policy_controller().signals.static_pct;
                    const double tps_now    = policy_controller().signals.decode_tps;
                    const bool static_up =
                        freeze_static_baseline_ >= 0.0 && static_now >= 0.0 &&
                        static_now > freeze_static_baseline_;
                    const bool tps_ok =
                        freeze_tps_baseline_ <= 0.0 || tps_now <= 0.0 ||
                        tps_now >= freeze_tps_baseline_ * 0.97;
                    if (static_up || tps_ok) {
                        if (bank_ == 0) {
                            std::fprintf(stderr,
                                         "[freeze] kept: static %.1f%% (was %.1f%%), tps %.1f "
                                         "(was %.1f)\n",
                                         static_now, freeze_static_baseline_, tps_now,
                                         freeze_tps_baseline_);
                            std::fflush(stderr);
                        }
                    } else {
                        frozen_         = false;
                        freeze_by_rule_ = false;
                        if (bank_ == 0) {
                            std::fprintf(stderr,
                                         "[freeze] thawed: static %.1f%% (was %.1f%%) and tps %.1f "
                                         "(was %.1f) - the freeze bought nothing\n",
                                         static_now, freeze_static_baseline_, tps_now,
                                         freeze_tps_baseline_);
                            std::fflush(stderr);
                        }
                    }
                    frozen_layers_          = 0;
                    freeze_static_baseline_ = static_now;
                    freeze_tps_baseline_    = tps_now;
                }
            } else if (!frozen_ && freeze_window_layers_ >= kFreezeWindowCalls &&
                       freeze_window_clean_ >= freeze_window_layers_) {
                frozen_                 = true;
                freeze_by_rule_         = true;
                frozen_wanted_          = wanted;
                frozen_layers_          = 0;
                freeze_static_baseline_ = policy_controller().signals.static_pct;
                freeze_tps_baseline_    = policy_controller().signals.decode_tps;
                freeze_window_layers_   = 0;
                freeze_window_clean_    = 0;
                if (bank_ == 0) {
                    std::fprintf(stderr,
                                 "[freeze] frozen: %u clean layers, static=%.1f%% tps=%.1f\n",
                                 kFreezeWindowCalls, freeze_static_baseline_,
                                 freeze_tps_baseline_);
                    std::fflush(stderr);
                }
            }
            if (freeze_window_layers_ >= kFreezeWindowCalls) {
                freeze_window_layers_ = 0;
                freeze_window_clean_  = 0;
            }
        }
        // port (sm_89): the router does not repeat a step, so the set is refreshed every step. A
        // periodic refresh looked cheaper on paper (two device copies saved) but measured 11.1
        // against 24.3 tok/s: a stale set sends far more experts down the host tier than the two
        // copies ever cost.
        // Coverage of the fixed set: how many of this step's routes the pool already holds. A
        // captured decode graph is only correct when this is 100%, so it is the number the graph
        // work has to reach before the gate may open.
        {
            // The tally is per stream and readable from outside: a set decision, a prefetch target
            // and (once a table is baked into a capture) a capture gate all need this number, and
            // computing it here is free - the routes are already on the host.
            std::uint64_t inside = 0;
            for (std::size_t i = 0; i < values; ++i) {
                if (chosen[static_cast<std::size_t>(route_ids[i])]) { ++inside; }
            }
            // The profile is written from here rather than at exit: the streams are already gone by
            // the time an atexit handler runs, and a snapshot every few steps is enough to rank a
            // bank. 40 banks x 256 floats is 40 KiB.
            if (std::getenv("NINFER_EXPERT_PROFILE_DUMP") != nullptr && ++coverage_dumps_ % 8 == 0) {
                dump_profiles();
            }
            // port (sm_89): route trace for offline analysis (NINFER_EXPERT_ROUTE_DUMP=<path>). One
            // line per (layer, token): the experts that token routed to. Nothing reads it at run
            // time; it exists because every cache decision - layer-to-layer reuse, step-to-step
            // reuse, how far a prediction is worth trusting - is a claim about this data, and the
            // numbers quoted for those claims have to come from a run rather than an estimate.
            if (const char* dump = std::getenv("NINFER_EXPERT_ROUTE_DUMP")) {
                static std::FILE* trace = std::fopen(dump, "wb");
                if (trace != nullptr) {
                    const auto top = static_cast<std::size_t>(top_k <= 0 ? 1 : top_k);
                    for (std::size_t token = 0; token < static_cast<std::size_t>(tokens); ++token) {
                        std::fprintf(trace, "%u %zu", bank_, token);
                        for (std::size_t k = 0; k < top; ++k) {
                            std::fprintf(trace, " %d", route_ids[k * static_cast<std::size_t>(tokens) + token]);
                        }
                        std::fputc('\n', trace);
                    }
                    std::fflush(trace);
                }
            }
            // One sample per decode token: the spill region has to hold what a token misses, so
            // the tail of this distribution - not its mean - is the number of slots it needs.
            if (tokens <= 8 && capacity < count_) {
                if (miss_last_owner_.size() != count_) { miss_last_owner_.assign(count_, 0); }
                // Distinct routes the previous set did not hold. `chosen` cannot answer this: it
                // already contains every route of this step by construction, which is exactly why the
                // histogram read zero for the whole run before.
                std::uint32_t miss = 0;
                for (std::size_t i = 0; i < values; ++i) {
                    const auto expert = static_cast<std::size_t>(route_ids[i]);
                    if (miss_last_owner_[expert] != 0) { continue; }
                    miss_last_owner_[expert] = 1;
                    ++miss;
                }
                miss_hist_[std::min<std::uint32_t>(miss, 32)] += 1;
                refresh_spill_measure(capacity);
                // This step's set becomes the reference for the next one.
                std::fill(miss_last_owner_.begin(), miss_last_owner_.end(), std::uint8_t{0});
                for (const auto expert : wanted) {
                    if (expert < miss_last_owner_.size()) { miss_last_owner_[expert] = 1; }
                }
                if (++miss_samples_ >= 256) {
                    for (auto& bucket : miss_hist_) { bucket /= 2; }
                    miss_samples_ = 0;
                }
            }
            // "no miss" is not `inside == values`: `chosen` is this step's own placement, so that
            // comparison is true by construction. The honest count is taken at the tail of ensure,
            // from what actually had to be moved into the pool.
            coverage_.routes += values;
            coverage_.inside += inside;
            // Q50: the live point. The split is decided once at startup from a baked curve; this is
            // how the run's own measurement replaces that prior, so the next decision (the runtime
            // re-split, which is the controller's) reads this machine's numbers and not a comment.
            // Bank 0 only: every bank sees the same pool size, and forty copies of one observation
            // would just be forty writes to the same 512 MiB bucket.
            static const bool route_all = std::getenv("NINFER_ROUTE_ALL") != nullptr;
            const bool curve_tick = (bank_ == 0 || route_all) && ++coverage_calls_ % 40 == 0;
            if (curve_tick) {
                const auto routes = static_cast<double>(coverage_.routes == 0 ? 1 : coverage_.routes);
                const auto misses_per_token =
                    top_k == 0 ? 0.0
                               : static_cast<double>(coverage_.routes - coverage_.inside) *
                                     static_cast<double>(top_k) / routes;
                ninfer::core::observe_pool_value(
                    cache_->capacity_bytes(), misses_per_token,
                    policy_controller().signals.decode_tps);
            }
            if (curve_tick && (std::getenv("NINFER_SPLIT_TIMING") != nullptr ||
                 std::getenv("NINFER_EXPERT_TIMING") != nullptr)) {
                const auto routes = static_cast<double>(coverage_.routes == 0 ? 1 : coverage_.routes);
                const auto covered = 100.0 * static_cast<double>(coverage_.inside) / routes;
                // One token publishes top_k entries per layer, so the miss rate scales back to a
                // per-token count without knowing how many layers this stream has seen.
                const auto misses_per_token =
                    top_k == 0 ? 0.0
                               : static_cast<double>(coverage_.routes - coverage_.inside) *
                                     static_cast<double>(top_k) / routes;
                const auto bytes_per_step =
                    publish_calls_ == 0 ? 0.0
                                        : static_cast<double>(publish_bytes_) /
                                              static_cast<double>(publish_calls_);
                std::fprintf(stderr,
                             "[set] bank=%u coverage=%llu/%llu (%.1f%%) misses/token=%.2f slots=%u "
                             "publish=%.0fB/call max=%lluB step_max=%lluB (A1 128B/step: %s)\n",
                             bank_, static_cast<unsigned long long>(coverage_.inside),
                             static_cast<unsigned long long>(coverage_.routes), covered,
                             misses_per_token, capacity, bytes_per_step,
                             (unsigned long long)publish_bytes_max_,
                             (unsigned long long)publish_bytes_step_max_,
                             publish_bytes_step_max_ <= 128 ? "step part fits"
                                                            : "step part over");
                // P6/step 5: where the routes actually came from. Percentages because the absolute
                // counts differ per bank and the question is "which structure is carrying this layer".
                const auto total = static_cast<double>(route_hot_ + route_ring_ + route_prefetch_ +
                                                       route_host_ + route_cpu_);
                const auto pct = [&](std::uint64_t part) {
                    return total == 0 ? 0.0 : 100.0 * static_cast<double>(part) / total;
                };
                std::fprintf(stderr,
                             "[route] bank=%u hot=%.1f%% ring=%.1f%% pred=%.1f%% host=%.1f%% "
                             "cpu=%.1f%% (n=%llu)\n",
                             bank_, pct(route_hot_), pct(route_ring_), pct(route_prefetch_),
                             pct(route_host_), pct(route_cpu_),
                             (unsigned long long)(route_hot_ + route_ring_ + route_prefetch_ +
                                                  route_host_ + route_cpu_));
                const auto entered_per_step = entered_steps_ == 0
                    ? 0.0
                    : static_cast<double>(entered_) / static_cast<double>(entered_steps_);
                if (bank_ == 0) {
                    std::fprintf(stderr, "[set] bank=0 entered=%.2f/step\n", entered_per_step);
                    if (host_ != nullptr) {
                        const auto& warm = host_->stats();
                        std::fprintf(stderr,
                                     "[warm] second-chance: admitted=%llu declined=%llu hits=%llu "
                                     "promoted=%llu used=%u | warm hits=%llu misses=%llu "
                                     "evictions=%llu\n",
                                     (unsigned long long)warm.second_chance_admissions,
                                     (unsigned long long)warm.second_chance_declines,
                                     (unsigned long long)warm.second_chance_hits,
                                     (unsigned long long)warm.second_chance_promotions,
                                     host_->second_chance_used(),
                                     (unsigned long long)warm.hits,
                                     (unsigned long long)warm.misses,
                                     (unsigned long long)warm.evictions);
                        if (static_warm_) {
                            std::fprintf(stderr,
                                         "[warm-static] table refreshes=%llu candidates=%u "
                                         "set=%zu/bank\n",
                                         (unsigned long long)static_table_refreshes_,
                                         static_candidates_count_, hot_cap_);
                        }
                    }
                }
            }
        }
        probe.mark(5);
        // port (sm_26): a prefill routes (nearly) every expert of a layer, so letting it choose the
        // resident set evicts exactly the hot set decode needs. llama.cpp's MoE cache draws the same
        // line for the same reason - large batches only read the cache, never fill it. Above the
        // decode batch size the set stays as decode left it, and routes outside it take the host
        // tier, which prefill would pay to read either way.
        //
        // The first call still builds the set: with nothing resident every route would fall to the
        // host tier and a cold prefill would never establish one.
        //
        // A pool that cannot hold a layer's prefill routes gains nothing from protecting the set:
        // the prefill fills what little there is with experts decode will not ask for, and decode
        // then pays a host read for the one or two it misses. Measured at a 512 MiB pool: 32.1 ->
        // 24.3 tok/s and prefill 3.4 -> 5.0 s. Above roughly a hundred slots a layer the prefill
        // set is broad enough to be a good decode set, and the same change measured 59-62 -> 72.5
        // at 12 GiB.
        constexpr std::int32_t kSetUpdateTokens = 8;
        // port (sm_89): Q20a - the pool keeps a stable hot set, and this layer's misses become the
        // overflow's job.
        //
        // The streaming policy below places the step's own routes first, which is why the pool evicts
        // every layer and the offset table moves every layer. That is fine when the host tier is a
        // CPU fallback, and fatal for a captured layer: a table that moves cannot be baked, and a
        // route that is force-placed never needs the second leg - measured as miss=0 with the leg
        // wired, so the overflow was unreachable by construction.
        //
        // Under NINFER_HOST_DIRECT the set is chosen by demand only. A route outside it is served
        // from the pinned tier if it is there, and by the CPU half if it is not, which is the split
        // Q20 is about.
        // Q20: device-side admission uses these even when it finds nothing; zero means the ring is
        // host-filled (the measured default).
        std::uint32_t device_ring_slots = device_ring_slots_;
        if (host_direct && !frozen_) {
            std::vector<std::uint32_t> ranked(count_);
            std::iota(ranked.begin(), ranked.end(), 0U);
            std::stable_sort(ranked.begin(), ranked.end(), [&](std::uint32_t a, std::uint32_t b) {
                return precedes(a, b, hot_score_, cold_rank_);
            });
            // Q20: the fixed S ring, finally active on the path that has a device-side second leg.
            //
            // Under host-direct the set used to be the top `capacity` experts by score, so the ring
            // was overwritten here and `[route] ring` read 0.0% even with an epoch set: every route
            // outside the hot set went to the pinned tier. That is safe but it is not the structure
            // GC2 needs - R2 has to be a fixed-S region whose members change without the grid
            // changing. S is taken from the same place the split policy takes it (a fixed few slots,
            // one token's routing), so a layer that misses k <= S experts serves them from the pool
            // and only the rest fall to the host leg.
            std::uint32_t ring = device_ring_slots != 0 ? device_ring_slots : 0;
            if (ring == 0 && std::getenv("NINFER_EXPERT_RING_SLOTS") != nullptr) {
                const char* value = std::getenv("NINFER_EXPERT_RING_SLOTS");
                ring = static_cast<std::uint32_t>(std::strtoul(value, nullptr, 10));
            } else if (ring == 0 && regions_) {
                ring = spill_slots(capacity);
            }
            ring = std::min<std::uint32_t>(ring, static_cast<std::uint32_t>(capacity / 2));
            const auto keep = static_cast<std::size_t>(capacity - ring);
            wanted.assign(ranked.begin(),
                          ranked.begin() + static_cast<std::ptrdiff_t>(
                                               std::min<std::size_t>(keep, ranked.size())));
            std::fill(chosen.begin(), chosen.end(), false);
            for (const auto expert : wanted) { chosen[expert] = true; }
            // Q20: when the Device owns admission, the host stops naming this step's ring members.
            // Leaving the slots empty is deliberate - the kernel below fills them from the pinned
            // candidate set, and only the experts it names are copied.
            static const bool ring_device_admit = [] {
                const char* value = std::getenv("NINFER_RING_DEVICE_ADMIT");
                return value != nullptr && *value != '\0' && std::strtol(value, nullptr, 10) != 0;
            }();
            if (!ring_device_admit) {
                for (std::size_t i = 0; i < values && wanted.size() < capacity; ++i) {
                    const auto expert = static_cast<std::uint32_t>(route_ids[i]);
                    if (chosen[expert]) { continue; }
                    chosen[expert] = true;
                    wanted.push_back(expert);
                }
            }
            // The attribution pass and set_resident() both read this: everything before `keep` is the
            // hot regime, everything after it is the ring.
            hot_cap_ = keep;
        }
        // port (sm_89): Q20 second leg, filled BEFORE the Device tables are built.
        //
        // The tables name slots, so a slot claimed after they are built still holds the previous
        // expert: measured as host_experts=5.0 route_hits=0.0, a leg that looked wired and served
        // nothing. This is the same fill the tier always wanted; only its position changed.
        // Whether this layer is allowed to change the pool's resident set. Computed here because
        // the host fill has to know which pool it is complementing: a fill against `wanted` is right
        // only if `wanted` is about to be installed, and a fill against the current residency is
        // right only if the set is held. Getting this backwards leaves routes with no address on
        // either leg (measured: ~190 routes a layer on a prefill).
        const bool refresh = !set_initialised_ || tokens <= kSetUpdateTokens ||
                             !pool_covers_layer(static_cast<std::uint32_t>(capacity));
        if (host_tier && host_ != nullptr && route_ids != nullptr &&
            std::getenv("NINFER_SKIP_HOST_FILL") == nullptr) {
            static thread_local std::vector<std::int32_t> host_distinct;
            host_distinct.assign(route_ids, route_ids + values);
            std::sort(host_distinct.begin(), host_distinct.end());
            host_distinct.erase(std::unique(host_distinct.begin(), host_distinct.end()),
                                host_distinct.end());
            // P0: the tier serves the routes the pool will NOT hold this layer. Asking the current
            // residency is one layer stale: `set_resident_experts` runs after this fill and installs
            // `wanted`, so an expert that is resident now but not in `wanted` would be skipped here
            // and then dropped from the pool - no address on either leg, and the CPU half computes
            // it. That gap was ~13.5 routes a layer on the streaming path.
            static thread_local std::vector<std::int32_t> host_targets;
            host_targets.clear();
            host_targets.reserve(host_distinct.size());
            {
                static thread_local std::vector<std::uint8_t> in_wanted;
                if (in_wanted.size() != count_) { in_wanted.assign(count_, 0); }
                std::fill(in_wanted.begin(), in_wanted.end(), std::uint8_t{0});
                for (const auto expert : wanted) {
                    if (expert < in_wanted.size()) { in_wanted[expert] = 1; }
                }
                for (const auto expert : host_distinct) {
                    const auto id = static_cast<std::uint32_t>(expert);
                    const bool pool_serves =
                        refresh ? (id < in_wanted.size() && in_wanted[id] != 0)
                                : cache_->expert_slot(bank_, id).has_value();
                    if (!pool_serves) { host_targets.push_back(expert); }
                }
            }
            // P0: the tier's own hit counter cannot answer "did the static set survive" - the static
            // path asks only for the experts that are missing, so a perfect static set still reports
            // hits=0. Count per expert against the membership list instead, and count what the layer's
            // own routes found, which is the coverage the arrangement actually buys.
            static const bool static_probe = std::getenv("NINFER_STATIC_PROBE") != nullptr;
            if (static_probe && static_warm_) {
                if (static_probe_slots_.size() != count_) {
                    static_probe_slots_.assign(count_, HostExpertResidency::kAbsentSlot);
                }
                host_->snapshot_slots(bank_, static_probe_slots_);
                std::uint32_t static_present = 0, dyn_present = 0;
                for (std::uint32_t expert = 0; expert < count_; ++expert) {
                    if (static_probe_slots_[expert] == HostExpertResidency::kAbsentSlot) { continue; }
                    const bool member = expert < static_member_.size() && static_member_[expert] != 0;
                    if (member) { ++static_present; } else { ++dyn_present; }
                }
                std::uint32_t route_static = 0, route_dyn = 0, route_absent = 0;
                for (const auto expert : host_distinct) {
                    const auto id = static_cast<std::uint32_t>(expert);
                    if (id >= count_) { continue; }
                    if (static_probe_slots_[id] == HostExpertResidency::kAbsentSlot) {
                        ++route_absent;
                    } else if (id < static_member_.size() && static_member_[id] != 0) {
                        ++route_static;
                    } else {
                        ++route_dyn;
                    }
                }
                static_probe_static_present_ += static_present;
                static_probe_dyn_present_ += dyn_present;
                static_probe_route_static_ += route_static;
                static_probe_route_dyn_ += route_dyn;
                static_probe_route_absent_ += route_absent;
                if (bank_ == 0 && ++static_probe_layers_ % 1 == 0) {
                    constexpr double kWindow = 1.0;
                    std::fprintf(stderr,
                                 "[static-probe] bank=0 static_present=%.1f dyn_present=%.1f "
                                 "route_static=%.2f route_dyn=%.2f route_absent=%.2f q=%u\n",
                                 static_cast<double>(static_probe_static_present_) / kWindow,
                                 static_cast<double>(static_probe_dyn_present_) / kWindow,
                                 static_cast<double>(static_probe_route_static_) / kWindow,
                                 static_cast<double>(static_probe_route_dyn_) / kWindow,
                                 static_cast<double>(static_probe_route_absent_) / kWindow,
                                 static_cast<std::uint32_t>(static_member_.size() == 0
                                                                ? 0
                                                                : std::count(static_member_.begin(),
                                                                             static_member_.end(),
                                                                             std::uint8_t{1})));
                    std::fflush(stderr);
                    static_probe_static_present_ = 0;
                    static_probe_dyn_present_    = 0;
                    static_probe_route_static_   = 0;
                    static_probe_route_dyn_      = 0;
                    static_probe_route_absent_   = 0;
                }
            }
            if (freeze_mode_ && !static_frozen_) {
                // P1 warm-up. Before the set is chosen the static stripe is an ordinary working set:
                // every route is filled there (overflowing into the dynamic stripe), so the layer
                // runs with cpu=0 while the scores are still being learned. The freeze replaces the
                // contents wholesale, so churn here costs nothing that survives.
                if (freeze_trace()) {
                    std::fprintf(stderr,
                                 "[freeze] bank=%u warm targets=%zu s=%u d=%u used=%u clock=%llu\n",
                                 bank_, host_targets.size(), host_->static_slots_per_bank(),
                                 host_->dynamic_slots_per_bank(), 0U,
                                 static_cast<unsigned long long>(freeze_clock_));
                    std::fflush(stderr);
                }
                host_->ensure_scored(ExpertBankId{bank_},
                                     std::span<const std::int32_t>(host_targets),
                                     hot_score_.data(), /*static_fill=*/true);
                if (freeze_trace()) {
                    std::fprintf(stderr, "[freeze] bank=%u warm fill done\n", bank_);
                    std::fflush(stderr);
                }
                publish_static_table();
                if (freeze_trace()) {
                    std::fprintf(stderr, "[freeze] bank=%u warm publish done\n", bank_);
                    std::fflush(stderr);
                }
            } else if (static_warm_ && static_candidates_ready_) {
                // Fill the whole target set, not only the ones absent from the last snapshot. The
                // snapshot says what was present BEFORE this fill, and the fill itself can evict a
                // D entry that is one of this layer's targets - which then has no address and falls
                // to the CPU half. Filling every target is a hash lookup for the resident ones and
                // makes the fill's own protection cover the layer.
                if (host_->bank_slot_generation(bank_) != static_table_generation_) {
                    publish_static_table();
                }
                if (!host_targets.empty()) {
                    host_->ensure_scored(ExpertBankId{bank_},
                                         std::span<const std::int32_t>(host_targets),
                                         hot_score_.data());
                    if (host_->bank_slot_generation(bank_) != static_table_generation_) {
    publish_static_table();
    // Upload the whole frozen pool set now. `set_resident_experts` only names the slots; the images
    // arrive lazily through prepare() on the layer that routes to them. A later layer that skips
    // ensure() would otherwise read another expert's bytes for any member whose image never landed -
    // measured as a wrong hash with the fast path on and correct with the full path.
    if (cache_ != nullptr && !frozen_wanted_.empty()) {
        std::vector<ExpertCacheKey> preload;
        preload.reserve(frozen_wanted_.size());
        for (const auto expert : frozen_wanted_) {
            if (expert < keys_.size()) { preload.push_back(keys_[expert]); }
        }
        cache_->prepare(std::span<const ExpertCacheKey>(preload), stream);
        cache_->wait_for_progress(stream);
        // Did the preload actually land? `offset()` answers only for a ready image, so this is the
        // difference between "the set is named" and "the set is on the Device".
        std::uint32_t unready = 0;
        for (const auto expert : frozen_wanted_) {
            if (!cache_->offset(keys_[expert])) { ++unready; }
        }
        if (unready != 0) {
            std::fprintf(stderr, "[freeze] bank=%u preload unready=%u of %zu\n", bank_, unready,
                         frozen_wanted_.size());
            std::fflush(stderr);
        }
    }
                    }
                }
            } else if (!ring_view_on_) {
                // V13-AP: with the VRAM ring on, the tier holds the whole complement and is filled
                // once at load. Refilling it with this layer's route targets is what evicted 38-90
                // complement rows a layer (and, once the tier was full, what threw "every slot is in
                // flight" at layer 1). Every route is already reachable: below resident_capacity the
                // pool holds it, above it the ring does.
                host_->ensure_scored(ExpertBankId{bank_},
                                     std::span<const std::int32_t>(host_targets), hot_score_.data());
            }
        }
        if (freeze_mode_) {
            // The freeze installs and fills the set itself; there is nothing to refresh, and
            // refreshing before the freeze would install the first token's routing as "the set".
        } else if (static_warm_ && !static_candidates_ready_) {
            refresh_static_candidates();
        }
        if (host_direct && device_ring_slots != 0 && host_ != nullptr && device_ids != nullptr) {
            const auto admitted =
                device_admit_ring(device_ids, static_cast<std::int32_t>(values), bank_, 0,
                                  device_ring_slots, stream, wanted, chosen);
            if (admitted != 0 && bank_ == 0 && std::getenv("NINFER_RING_PROBE") != nullptr) {
                static int shown = 0;
                if (shown++ < 8) {
                    std::fprintf(stderr, "[ring] device admitted %zu expert(s)/layer (S=%u)\n",
                                 admitted, device_ring_slots);
                    std::fflush(stderr);
                }
            }
        }
        if (host_ != nullptr) { host_->begin_layer(); }
        if (freeze_trace()) {
            std::fprintf(stderr, "[freeze] bank=%u begin_layer done wanted=%zu\n", bank_,
                         wanted.size());
            std::fflush(stderr);
        }
        // Q20: rotate the Device-hold generations once per layer, whether or not the table moved.
        // Skipping it on an unchanged layer would leave a slot pinned for a layer that never reads
        // it, which is a leak the tier cannot see.
        // Q30/P6: the prediction is placed by stage_predicted(), at the end of the layer that made it.
        // Placing it here was tried first and is structurally useless: by the time ensure() runs, this
        // layer's routes are known, so "predicted and not resident" is no longer a prediction - it is
        // the demand set, and the demand path fills it anyway.
        // A prediction is a placement, so the table has to be rebuilt even when the resident set did
        // not move - otherwise the rows the region just took never reach the Device.
        const bool set_moved =
            refresh && cache_->set_resident_experts(bank_, wanted, static_cast<std::uint32_t>(hot_cap));
        if (freeze_trace()) {
            std::fprintf(stderr, "[freeze] bank=%u resident done moved=%d\n", bank_, int(set_moved));
            std::fflush(stderr);
        }
        probe.mark(6);
        // A section's publish is needed when either the residency changed or a segment moved since the
        // last publication. The second half matters now that the prediction region is staged at the
        // end of the previous layer's ffn: that placement happens outside ensure(), so `set_moved`
        // does not see it and the rows would otherwise never reach the Device.
        const auto hot_gen      = cache_->hot_generation(bank_);
        const auto step_gen     = cache_->step_generation(bank_);
        const auto prefetch_gen = cache_->prefetch_generation(bank_);
        const bool need_publish = !published_once_ || pub_hot_ != hot_gen || pub_step_ != step_gen ||
                                 pub_prefetch_ != prefetch_gen;
        // port (sm_89): GH3 - the Device derives its own tables from one placement word per expert.
        //
        // This is where the NaN under NINFER_HOST_DIRECT came from, and it is worth naming because the
        // shape of the fix is the answer to it. The tier holds each expert for a while and then drops
        // it; a Device table that names a slot is only true while that slot still holds that expert.
        // The old publisher tied the tier's table to the POOL's generations - so on the layers where
        // the pool happened not to move (which is most of them once the hot set is static), the tier
        // table went stale while the arena kept churning underneath it: the hold it had taken expired
        // after two layers, the slot was reused for another expert, and the GEMM addressed it. That is
        // reading another expert's bytes, and half a bf16 stream of another expert overflows to inf
        // within a few layers - the router's coefficients came back NaN and the CPU half refused them.
        //
        // The invariant that removes it: the tier's contribution to the Device tables is re-derived
        // EVERY layer, from one snapshot, and exactly the slots it names are held for that layer. The
        // placement word is that contribution, so `placement_mode` also has to rebuild the block below
        // even when nothing in the pool moved.
        const bool placement_mode =
            host_direct && host_ != nullptr && host_->arena_device_base() != nullptr &&
            std::getenv("NINFER_SKIP_PLACEMENT") == nullptr;
        if (set_moved || need_publish || placement_mode) {
            set_initialised_ = true;
            if (freeze_trace()) {
                std::fprintf(stderr, "[fz] bank=%u block moved=%d publish=%d\n", bank_, int(set_moved),
                             int(need_publish));
                std::fflush(stderr);
            }
            // One pass over the pool. The slot each expert owns was read twice here (once for the
            // offset table, once for the diff) and GH3 needs the same answer a third time for the
            // placement word, so it is taken once and shared.
            if (pool_slot_.size() != count_) { pool_slot_.assign(count_, -1); }
            for (std::uint32_t expert = 0; expert < count_; ++expert) {
                const auto slot    = cache_->expert_slot(bank_, expert);
                pool_slot_[expert] = slot ? static_cast<std::int32_t>(*slot) : -1;
            }
            if (offsets_.size() != count_) { offsets_.assign(count_, 0); }
            std::fill(offsets_.begin(), offsets_.end(), 0);
            mask_host_.assign(count_, 0);
            for (std::uint32_t expert = 0; expert < count_; ++expert) {
                if (pool_slot_[expert] < 0) { continue; }
                offsets_[expert]   = cache_->slot_offset(
                    static_cast<std::uint32_t>(pool_slot_[expert]));
                mask_host_[expert] = 1;
            }
            resident_order_ = wanted;
            const auto table_bytes = offsets_.size() * sizeof(std::uint64_t);
            const auto mask_bytes  = mask_host_.size() * sizeof(std::int32_t);
            // Only the rows that moved are copied. A step usually changes a handful of experts
            // (one lane misses well under one expert a layer at 163 slots), while the full table is
            // 2 KiB of offsets plus 1 KiB of mask copied forty times a token, every step, whether
            // anything changed or not. The full copy stays as the fallback when most rows move.
            if (prev_slot_.size() != count_) { prev_slot_.assign(count_, -1); }
            std::uint32_t entered_this_step = 0;
            demoted_.clear();
            std::vector<std::uint32_t> moved;
            moved.reserve(count_);
            for (std::uint32_t expert = 0; expert < count_; ++expert) {
                const auto now = pool_slot_[expert];
                if (now != prev_slot_[expert]) {
                    moved.push_back(expert);
                    // Leaving the Device pool is the one signal that says "this expert was hot and is
                    // not hot enough any more" - the warm tier's admission criterion (1y.7 step 3b).
                    if (prev_slot_[expert] >= 0 && now < 0) {
                        demoted_.push_back(static_cast<std::int32_t>(expert));
                    }
                    // An expert that was not resident at all is a row that has to be uploaded, not
                    // just a table entry that moved: that is the number the transfer cost follows.
                    if (prev_slot_[expert] < 0 && now >= 0) { ++entered_this_step; }
                }
            }
            // port (sm_89): Q20's second leg, and GH3's placement word.
            //
            // Only experts ALREADY in the pinned tier qualify. Filling a cold one here would be a
            // synchronous artifact read inside the layer, which is exactly the host round trip this
            // removes - a cold expert stays absent and is served by the CPU half as before.
            //
            // The tier's side of the table is rebuilt here on EVERY layer, not only when the pool
            // moved. That is the fix discussed above: the arena keeps churning while the pool sits
            // still, so "the pool did not move" says nothing about whether this table is still true.
            bool placement_changed = false;
            // Which region a changed row came from. A rate says the table moved; this says whose
            // lifetime did, which is the difference between "S is not frozen" and "D churned".
            std::uint32_t moved_pool = 0, moved_s = 0, moved_d = 0, moved_c = 0, moved_p = 0,
                          moved_absent = 0;
            if (placement_mode) {
                HostExpertResidency::SlotPlane planes[6];
                std::uint64_t entry_bytes = 0;
                const auto* host_base = host_->arena_device_base();
                if (placement_.size() != count_) {
                    placement_.assign(count_, ops::kExpertPlacementAbsent);
                    placement_published_.assign(count_, ops::kExpertPlacementAbsent);
                    host_slots_.assign(count_, HostExpertResidency::kAbsentSlot);
                    host_flags_.assign(count_, 0);
                }
                if (host_base != nullptr &&
                    host_->plane_offsets(bank_, planes, entry_bytes)) {
                    for (std::size_t k = 0; k < 3; ++k) {
                        host_gate_up_plane_[k] = planes[k].offset;
                        host_down_plane_[k]    = planes[k + 3].offset;
                    }
                    // One consistent answer for all 256 experts, under the tier's own lock.
                    host_->snapshot_slots(bank_, host_slots_);
                    placed_slots_.clear();
                    for (std::uint32_t expert = 0; expert < count_; ++expert) {
                        // The pool wins a tie: an expert resident in both is addressed in video memory,
                        // which is the copy the Device reads faster and the one the ring orders.
                        std::uint32_t placement = ops::kExpertPlacementAbsent;
                        if (pool_slot_[expert] >= 0) {
                            placement = static_cast<std::uint32_t>(pool_slot_[expert]);
                        } else if (host_slots_[expert] != HostExpertResidency::kAbsentSlot) {
                            placement = ops::kExpertPlacementHost | host_slots_[expert];
                        }
                        if (placement != placement_published_[expert]) {
                            placement_changed = true;
                            if (placement == ops::kExpertPlacementAbsent) {
                                ++moved_absent;
                            } else if ((placement & ops::kExpertPlacementHost) == 0) {
                                ++moved_pool;
                            } else {
                                switch (host_->slot_region(placement & ~ops::kExpertPlacementHost)) {
                                    case HostExpertResidency::SlotRegion::Static: ++moved_s; break;
                                    case HostExpertResidency::SlotRegion::SecondChance: ++moved_c; break;
                                    case HostExpertResidency::SlotRegion::Prefetch: ++moved_p; break;
                                    default: ++moved_d; break;
                                }
                            }
                        }
                        placement_[expert]  = placement;
                        const bool absent   = placement == ops::kExpertPlacementAbsent;
                        const bool on_host  = !absent && (placement & ops::kExpertPlacementHost) != 0;
                        host_flags_[expert] = on_host ? 1 : 0;
                        // The mask is the same rule the CPU half's complement uses: an expert has an
                        // address or it does not, whichever leg it lives on.
                        mask_host_[expert]  = absent ? 0 : 1;
                        if (on_host) {
                            placed_slots_.push_back(placement & ~ops::kExpertPlacementHost);
                        }
                    }
                    // The first layer has to publish even if the word happens to match the empty table
                    // the bank was attached with: "nothing has been published" is not "nothing moved".
                    if (!published_once_) { placement_changed = true; }
                    // Held for exactly as long as the table names them. This used to run only when a
                    // publication happened, which is precisely why a run of unchanged-pool layers
                    // could drop a slot the Device still addressed.
                    host_->hold_slots(placed_slots_);
                    probe_tables("full");
                    probe_device_tables("full", device_ids, values);
                    if (std::getenv("NINFER_READY_PROBE") != nullptr && bank_ == 0) {
                        static std::uint32_t shown = 0;
                        if (shown++ < 48) {
                            const auto unready =
                                cache_ == nullptr ? 0U : cache_->unready_count(bank_, frozen_wanted_);
                            std::fprintf(stderr, "[ready] seq=%u where=full mapped=%zu unready=%u\n",
                                         shown - 1, frozen_wanted_.size(), unready);
                            std::fflush(stderr);
                        }
                    }
                    if (std::getenv("NINFER_PUBLISH_PROBE") != nullptr &&
                        (moved_pool + moved_s + moved_d + moved_c + moved_p + moved_absent) != 0) {
                        static std::uint32_t shown = 0;
                        if (shown++ < 200) {
                            std::fprintf(stderr,
                                         "[publish] bank=%u pool=%u s=%u d=%u c=%u p=%u absent=%u\n",
                                         bank_, moved_pool, moved_s, moved_d, moved_c, moved_p,
                                         moved_absent);
                            std::fflush(stderr);
                        }
                    }
                    if (freeze_trace()) {
                        std::fprintf(stderr, "[fz] bank=%u held=%zu changed=%d\n", bank_,
                                     placed_slots_.size(), int(placement_changed));
                        std::fflush(stderr);
                    }
                    if (std::getenv("NINFER_STATIC_PROBE") != nullptr) {                         if (host_check_.size() != count_) { host_check_.assign(count_, HostExpertResidency::kAbsentSlot); }                         host_->snapshot_slots(bank_, host_check_);                         std::uint32_t moved = 0;                         for (std::uint32_t e = 0; e < count_; ++e) {                             if (host_slots_[e] != host_check_[e]) { ++moved; }                         }                         if (moved != 0) {                             static std::uint32_t reported = 0;                             if (bank_ == 0 && reported++ < 8) {                                 std::fprintf(stderr, "[static-probe] mapping moved after publish: bank=%u experts=%u\n", bank_, moved);                                 std::fflush(stderr);                             }                         }                     }
                    // The kernel reads these bases and the two tables, so they are handed to the view
                    // here rather than at rebase time - rebase only re-points the pool planes.
                    auto& gu = experts_.bank.gate_up;
                    auto& dn = experts_.bank.down;
                    gu.host_codes  = host_base + host_gate_up_plane_[0];
                    gu.host_high   = planes[1].bytes != 0 ? host_base + host_gate_up_plane_[1] : nullptr;
                    gu.host_scales =
                        planes[2].bytes != 0 ? host_base + host_gate_up_plane_[2] : nullptr;
                    dn.host_codes  = host_base + host_down_plane_[0];
                    dn.host_high   = planes[4].bytes != 0 ? host_base + host_down_plane_[1] : nullptr;
                    dn.host_scales =
                        planes[5].bytes != 0 ? host_base + host_down_plane_[2] : nullptr;
                    if (host_offsets_device_ == nullptr) {
                        host_offsets_device_ =
                            std::make_unique<DeviceBuffer>(count_ * sizeof(std::uint64_t));
                        host_flags_device_ =
                            std::make_unique<DeviceBuffer>(count_ * sizeof(std::int32_t));
                        placement_device_ =
                            std::make_unique<DeviceBuffer>(count_ * sizeof(std::uint32_t));
                        placement_stage_[0] =
                            std::make_unique<PinnedHostBuffer>(count_ * sizeof(std::uint32_t));
                        placement_stage_[1] =
                            std::make_unique<PinnedHostBuffer>(count_ * sizeof(std::uint32_t));
                    }
                    gu.host_offsets = static_cast<const std::uint64_t*>(host_offsets_device_->p);
                    dn.host_offsets = gu.host_offsets;
                    gu.host_flags   = static_cast<const std::int32_t*>(host_flags_device_->p);
                    dn.host_flags   = gu.host_flags;
                    if (placement_changed) {
                        // The one word per expert is the whole publication: 4 bytes per expert that
                        // moved, and the Device derives the three tables the GEMM reads.
                        //
                        // The batch reads from a pinned copy, and it alternates between two of them:
                        // the sources are consumed in stream order, so the copy this layer hands over
                        // must not be the one the layer before it already handed over.
                        auto& stage = placement_stage_[placement_stage_next_];
                        placement_stage_next_ ^= 1;
                        std::memcpy(stage->data(), placement_.data(), count_ * sizeof(std::uint32_t));
                        std::vector<void*>       dsts;
                        std::vector<const void*> srcs;
                        std::vector<std::size_t> sizes;
                        dsts.reserve(count_);
                        srcs.reserve(count_);
                        sizes.reserve(count_);
                        for (std::uint32_t expert = 0; expert < count_; ++expert) {
                            if (placement_[expert] == placement_published_[expert]) { continue; }
                            dsts.push_back(static_cast<char*>(placement_device_->p) +
                                           static_cast<std::size_t>(expert) * sizeof(std::uint32_t));
                            srcs.push_back(static_cast<const char*>(stage->data()) +
                                           static_cast<std::size_t>(expert) * sizeof(std::uint32_t));
                            sizes.push_back(sizeof(std::uint32_t));
                        }
                        cudaMemcpyAttributes attributes{};
                        attributes.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
                        attributes.flags          = 0;
                        std::size_t attribute_index = 0;
                        if (freeze_trace()) {
                            std::fprintf(stderr, "[fz] bank=%u batch n=%zu\n", bank_, sizes.size());
                            std::fflush(stderr);
                        }
                        const auto submitted        = cudaMemcpyBatchAsync(
                            dsts.data(), srcs.data(), sizes.data(), sizes.size(), &attributes,
                            &attribute_index, 1, stream);
                        if (freeze_trace()) {
                            std::fprintf(stderr, "[fz] bank=%u batch done status=%d\n", bank_,
                                         int(submitted));
                            std::fflush(stderr);
                        }
                        publish_bytes_ += sizes.size() * sizeof(std::uint32_t);
                        publish_bytes_max_ =
                            std::max(publish_bytes_max_, sizes.size() * sizeof(std::uint32_t));
                        // A1's step judgement, on the same rule the pool's publication uses: a step
                        // that moves a handful of rows is the one a captured layer has to absorb. A
                        // tier that turned over half its table in one layer is a budget event, not the
                        // steady state, and averaging the two would hide both.
                        if (sizes.size() <= 4) {
                            publish_bytes_step_max_ = std::max<std::uint64_t>(
                                publish_bytes_step_max_, sizes.size() * sizeof(std::uint32_t));
                        }
                        if (submitted != cudaSuccess) {
                            // A driver that rejects the batch still has to get the word across, or the
                            // layer would run on the previous placement - the exact failure this
                            // rewrite exists to make impossible. The full copy is 1 KiB.
                            (void)core::try_copy_bytes(placement_device_->p, stage->data(),
                                                       count_ * sizeof(std::uint32_t),
                                                       core::TransferDirection::HostToDevice,
                                                       stream);
                        }
                        ops::moe_expand_expert_placements(
                            static_cast<const std::uint32_t*>(placement_device_->p),
                            static_cast<int>(count_), cache_->slot_stride(bank_),
                            cache_->slot_bias(bank_), host_->stride_of_bank(bank_),
                            host_slot_offset_table(),
                            static_cast<std::uint64_t*>(offsets_device_->p),
                            static_cast<std::int32_t*>(mask_device_->p),
                            static_cast<std::uint64_t*>(host_offsets_device_->p),
                            static_cast<std::int32_t*>(host_flags_device_->p), stream);
                        if (freeze_trace()) {
                            std::fprintf(stderr, "[fz] bank=%u expand done\n", bank_);
                            std::fflush(stderr);
                        }
                        placement_published_ = placement_;
                        if (frozen_ && static_frozen_) { freeze_table_published_ = true; }
                        placement_dirty_     = false;
                        ++publish_calls_;
                    }
                    if (bank_ == 0 && std::getenv("NINFER_EXPERT_TIMING")) {
                        static std::uint64_t layers = 0, placed_total = 0, route_total = 0;
                        std::uint32_t host_hits = 0;
                        for (std::size_t i = 0; i < values; ++i) {
                            const auto expert = static_cast<std::uint32_t>(route_ids[i]);
                            if (expert < host_flags_.size() && host_flags_[expert] != 0) { ++host_hits; }
                        }
                        placed_total += placed_slots_.size();
                        route_total += host_hits;
                        if (++layers % 8 == 0) {
                            std::fprintf(stderr,
                                         "[hostd] per layer: host_experts=%.2f route_hits=%.2f "
                                         "of %llu\n",
                                         static_cast<double>(placed_total) / 8.0,
                                         static_cast<double>(route_total) / 8.0,
                                         static_cast<unsigned long long>(values));
                            std::fflush(stderr);
                            placed_total = 0;
                            route_total  = 0;
                        }
                    }
                } else {
                    // The tier cannot be addressed, so nothing it holds is offerable: every route the
                    // pool does not hold goes to the CPU half. Drop the addresses rather than leaving
                    // last layer's in place, and leave `placement_dirty_` set so the A3b check below
                    // reports it instead of computing with them.
                    placement_dirty_ = true;
                    std::fill(host_flags_.begin(), host_flags_.end(), 0);
                    experts_.bank.gate_up.host_flags   = nullptr;
                    experts_.bank.down.host_flags      = nullptr;
                    experts_.bank.gate_up.host_offsets = nullptr;
                    experts_.bank.down.host_offsets    = nullptr;
                }
            } else if (!host_flags_.empty()) {
                // Switching it off must leave nothing behind: a stale flags table would keep
                // addressing the tier for a route the pool expects to own.
                host_flags_.clear();
                experts_.bank.gate_up.host_flags   = nullptr;
                experts_.bank.down.host_flags      = nullptr;
                experts_.bank.gate_up.host_offsets = nullptr;
                experts_.bank.down.host_offsets    = nullptr;
            }
            const auto delta_bytes = moved.size() * (sizeof(std::uint64_t) + sizeof(std::int32_t));            static const bool delta_enabled = [] {
                const char* value = std::getenv("NINFER_PUBLISH_DELTA");
                return value == nullptr || value[0] != '0';
            }();
            // 13.5 (step 5): the delta path assumes the Device tables still hold the rows this
            // publisher last wrote. A resize breaks that baseline from outside - the cache moved
            // slots this stream never published, and the generation bump that follows is exactly
            // what `need_publish` reports. Measured on the e2 artifact: after a pool shrink the
            // first republish of the cleared banks submitted its moved rows through the batch
            // copy, the call returned success, and the Device table still held the pre-shrink
            // high offsets - the grouped kernel then read a released VMM segment and the layer
            // died as cudaErrorIllegalAddress. A publication that follows a generation change
            // therefore carries the whole table: the fallback path writes both buffers in one
            // submission and was verified to land (bank 0-3 of the same batch, moved=0, stayed
            // correct while every delta bank stayed stale).
            const bool delta = delta_enabled && !moved.empty() && !need_publish &&
                               delta_bytes * 2 < table_bytes + mask_bytes;
            // Async on the consumer stream: the kernels that read these tables are queued behind
            // them there, while a blocking copy would stall the host twice per layer.
            // port (sm_89): both tables change together and neither is ordered against the other,
            // so one batch submission replaces two. At 2 KiB and 1 KiB the copies are entirely
            // submission-bound (a 4-slice batch of this size measured 2.1x the loop form), and a
            // layer pays for them forty times a token. The sources are host vectors rewritten on
            // the next layer, so they keep stream ordering: the driver must not read them later.
            // The mask must be the member buffer, not a local: an async copy out of a local vector
            // outlives the scope that owns it, which is a use-after-free that only shows up as a
            // resident set that is occasionally one layer stale.
            // A layer whose set did not move has nothing to publish: the Device tables already say
            // what this layer needs. Skipping the submission is worth more than making it cheaper -
            // at 16 GiB most layers move nothing, and the layer's cost is a chain of submissions that
            // are not overlapped (1x.4s), not one expensive call.
            // "The table did not move" is a claim about the cache, so the cache has to confirm it: any
            // set_resident() that changed a bank bumps its generation, and a generation the publisher
            // has not seen yet forces the publication even when this step's `moved` is empty. That is
            // A3's check, applied where it now matters - the skip below would otherwise hide a stale
            // table behind a correct-looking diff.
            // A1: three segments, three lifetimes, so three generations on each side. The hot segment
            // may only move at an epoch boundary (so its generation does not change inside one), the
            // step segment moves with the ring, and the prediction region moves on its own placements.
            //
            // These are PER INSTANCE, not `static thread_local`: a thread-local counter here is shared
            // by all forty banks, so one bank's publish marked every other bank as up to date and the
            // next bank skipped its own - which the A3b check then caught as "device holds 23, cache
            // is on 24". The old single counter had the same shape; it only survived because every
            // bank happened to publish every layer.
            const bool stale = pub_hot_ != hot_gen || pub_step_ != step_gen ||
                              pub_prefetch_ != prefetch_gen;
            const bool unchanged = moved.empty() && published_once_ && !stale;
            if (placement_mode) {
                // GH3: the tables this layer reads were written by the Device from this layer's own
                // placement, so there is nothing to copy and no row to push. Only the bookkeeping has
                // to say they are current - A3b below compares those numbers, and skipping them would
                // make a correct table look stale.
                published_once_ = true;
                pub_hot_        = hot_gen;
                pub_step_       = step_gen;
                pub_prefetch_   = prefetch_gen;
                table_hot_      = hot_gen;
                table_step_     = step_gen;
                table_prefetch_ = prefetch_gen;
                // A layer whose placement moved did touch the host, so it is not host-free: the
                // question `capt_free` asks is whether a captured layer could replay the tables it
                // was captured with, and a row that changed answers that with "no". What got smaller
                // is the price of the answer (4 bytes a row, not 12), not the answer.
                if (placement_changed) { host_publish = true; }
            } else if (!unchanged && table_bytes != 0 && mask_bytes != 0) {
                host_publish    = true;
                published_once_ = true;
                pub_hot_        = hot_gen;
                pub_step_       = step_gen;
                pub_prefetch_   = prefetch_gen;
                cudaMemcpyAttributes attributes{};
                attributes.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
                attributes.flags          = 0;
                std::size_t attribute_index = 0;
                cudaError_t submitted       = cudaErrorInvalidValue;
                if (delta) {
                    // Two slices per moved expert: its offset row and its mask word.
                    std::vector<void*>       dsts;
                    std::vector<const void*> srcs;
                    std::vector<std::size_t> sizes;
                    dsts.reserve(moved.size() * 2);
                    srcs.reserve(moved.size() * 2);
                    sizes.reserve(moved.size() * 2);
                    for (const auto expert : moved) {
                        dsts.push_back(static_cast<char*>(offsets_device_->p) +
                                       static_cast<std::size_t>(expert) * sizeof(std::uint64_t));
                        srcs.push_back(offsets_.data() + expert);
                        sizes.push_back(sizeof(std::uint64_t));
                        dsts.push_back(static_cast<char*>(mask_device_->p) +
                                       static_cast<std::size_t>(expert) * sizeof(std::int32_t));
                        srcs.push_back(mask_host_.data() + expert);
                        sizes.push_back(sizeof(std::int32_t));
                    }
                    submitted = cudaMemcpyBatchAsync(dsts.data(), srcs.data(), sizes.data(),
                                                     sizes.size(), &attributes, &attribute_index, 1,
                                                     stream);
                    if (submitted == cudaSuccess) {
                        publish_bytes_ += delta_bytes;
                        publish_bytes_max_ = std::max(publish_bytes_max_, delta_bytes);
                        if (moved.size() <= 4) {
                            publish_bytes_step_max_ =
                                std::max(publish_bytes_step_max_, delta_bytes);
                        }
                    }
                }
                if (!delta || submitted != cudaSuccess) {
                    void* const       destinations[2] = {offsets_device_->p, mask_device_->p};
                    const void* const sources[2]      = {offsets_.data(), mask_host_.data()};
                    const std::size_t sizes[2]        = {table_bytes, mask_bytes};
                    submitted = cudaMemcpyBatchAsync(
                        destinations, sources, sizes, 2, &attributes, &attribute_index, 1, stream);
                    // A driver that rejects the batch still has to get the tables across: fall back
                    // to the two copies rather than leaving the layer with a stale resident set.
                    if (submitted != cudaSuccess) {
                        (void)core::try_copy_bytes(offsets_device_->p, offsets_.data(), table_bytes,
                                                   core::TransferDirection::HostToDevice, stream);
                        (void)core::try_copy_bytes(mask_device_->p, mask_host_.data(), mask_bytes,
                                                   core::TransferDirection::HostToDevice, stream);
                    }
                    publish_bytes_ += static_cast<std::uint64_t>(table_bytes + mask_bytes);
                    publish_bytes_max_ = std::max(publish_bytes_max_,
                                                  static_cast<std::uint64_t>(table_bytes + mask_bytes));
                    if (moved.size() <= 4) {
                        publish_bytes_step_max_ = std::max(
                            publish_bytes_step_max_,
                            static_cast<std::uint64_t>(table_bytes + mask_bytes));
                    }
                }
                // A3b: what this bank's Device tables now hold, as generations that can be compared.
                // Only a submission the driver accepted counts - "we tried to publish" is exactly the
                // state that used to look fine and compute with the previous layer's addresses.
                if (submitted == cudaSuccess) {
                    table_step_     = step_gen;
                    table_hot_      = hot_gen;
                    table_prefetch_ = prefetch_gen;
                } else {
                    table_step_ = table_hot_ = table_prefetch_ = kTableUnknown;
                }
                ++publish_calls_;
            }
            if (moved.empty()) { ++gh1_static_calls_; }
            probe_moved = moved.size();
            probe_ins   = entered_this_step;
            entered_ += entered_this_step;
            ++entered_steps_;
            for (const auto expert : moved) {
                const auto slot = cache_->expert_slot(bank_, expert);
                prev_slot_[expert] = slot ? static_cast<std::int32_t>(*slot) : -1;
            }
        }
    }
    probe.mark(7);
    const auto layout_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - layout_begin).count();
    required_.clear();
    for (std::size_t i = 0; i < values; ++i) {
        const auto expert = route_ids[i];
        required_.push_back(keys_[static_cast<std::size_t>(expert)]);
    }
    std::sort(required_.begin(), required_.end(), [](const ExpertCacheKey& a, const ExpertCacheKey& b) {
        return a.expert < b.expert;
    });
    required_.erase(std::unique(required_.begin(), required_.end(),
                                [](const ExpertCacheKey& a, const ExpertCacheKey& b) {
                                    return a.expert == b.expert;
                                }),
                    required_.end());
    // port (sm_89): fill the host tier before the Device asks for these experts.
    //
    // The warm tier existed and nothing filled it. HostExpertResidency::ensure() has been able to read
    // a slot image out of the artifact since it was written, but only the whole-layer CPU fallback ever
    // called it - so in the split path the arena stayed empty and every Device upload read the pageable
    // artifact mapping instead of a pinned slot. That is the "arena = 0.0 experts per layer" the plan
    // measured (1x.6 O5, root cause 2). This is the consumer, not an optimisation: without it the tier
    // is unreachable from the path that needs it.
    //
    // Off by default, per v6's rule for a new mechanism, so the current behaviour stays the reference
    // this switch is measured against.
    // port (sm_89): 2026-10-31 - NINFER_HOST_TIER is verified on the prefill/scoring path (PPL
    // 7.785666 bit-identical, arena hit 19.9%) and NOT on decode: a decode request with the switch on
    // fails to return (no exception in the log, the connection is reset). The tier is therefore
    // reachable only from the path that was measured; turning it on for serving needs that fixed
    // first, and nothing else in the tree depends on it.
    // port (sm_89): Q20 second leg needs this fill to have happened: the Device can only read what
    // is already in the tier, and `host_direct` deliberately never fills on demand inside a layer.
    if (host_tier && host_ != nullptr) {
        // port (sm_89): D4's numerator. An expert that was served from a slot the read-ahead filled
        // is the only thing that makes a prefetch "useful", and the tier is the only place that
        // knows it: it marks the slots it fills and reports the hits here. Reported in bytes so the
        // gate compares against what the queue asked for.
        if (const auto hits = host_->take_prefetch_hits(); hits != 0) {
            ExpertPrefetchQueue::instance().note_used(static_cast<std::size_t>(hits) *
                                                      host_->slot_bytes());
        }
        // Q69: a warmed expert that a routed fill later loaded is the same evidence as a filled
        // slot that was routed to - it is the read-ahead having paid. Reported in bytes so the gate
        // compares like with like.
        if (const auto warm_hits = host_->take_warm_hits(); warm_hits != 0) {
            ExpertPrefetchQueue::instance().note_used(static_cast<std::size_t>(warm_hits) *
                                                      host_->slot_bytes());
        }
        if (timing) {
            static std::uint64_t shown = 0;
            const auto& filled = host_->stats();
            if (++shown % 40 == 0) {
                const auto total = filled.hits + filled.misses;
                std::fprintf(stderr, "[host] arena hits=%llu misses=%llu evict=%llu hit=%.1f%%\n",
                             static_cast<unsigned long long>(filled.hits),
                             static_cast<unsigned long long>(filled.misses),
                             static_cast<unsigned long long>(filled.evictions),
                             total != 0 ? 100.0 * static_cast<double>(filled.hits) /
                                              static_cast<double>(total)
                                        : 0.0);
                std::fflush(stderr);
            }
        }
    }
    probe.mark(8);
    const auto upload_begin = std::chrono::steady_clock::now();
    cache_->prepare(required_, stream);
    if (freeze_trace()) {
        std::fprintf(stderr, "[fz] bank=%u prepared\n", bank_);
        std::fflush(stderr);
    }
    try {
        cache_->wait_for_progress(stream);
    } catch (const std::exception& error) {
        throw std::runtime_error(std::string("pool: ") + error.what());
    }
    if (freeze_trace()) {
        std::fprintf(stderr, "[fz] bank=%u uploaded\n", bank_);
        std::fflush(stderr);
    }
    if (timing) {
        static std::uint64_t calls = 0;
        static double route_total = 0.0, layout_total = 0.0;
        route_total += route_ms;
        layout_total += layout_ms;
        if (++calls % 40 == 0) {
            std::fprintf(stderr,
                         "[split] per-layer route=%.3fms layout=%.3fms (of 40 layers)\n",
                         route_total / 40.0, layout_total / 40.0);
            route_total = 0.0;
            layout_total = 0.0;
        }
        // How many distinct experts this bank has ever routed to: the number a pool has to hold
        // before a whole step can run on the Device with no host tier at all.
        std::size_t touched = 0;
        for (const auto score : hot_score_) {
            if (score > 0.0F) { ++touched; }
        }
        static std::size_t touched_max = 0;
        if (touched > touched_max) {
            touched_max = touched;
            std::fprintf(stderr, "[reach] bank=%u distinct=%zu of %u\n", bank_, touched, count_);
        }
    }
    if (std::getenv("NINFER_EXPERT_TIMING")) {
        static std::uint64_t calls = 0;
        static double seconds = 0.0;
        seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - upload_begin).count();
        if (++calls % 40 == 0) {
            std::fprintf(stderr, "[experts] calls=%llu upload=%.3fs avg=%.2fms hits=%llu\n",
                         (unsigned long long)calls, seconds, seconds * 1000.0 / 40.0,
                         (unsigned long long)cache_->hits());
            // V10-85: what the fill actually costs, from the counters the plan's price reads
            // (core/expert_stage_stats.h): the whole FFN wall of a layer that staged a copy, then the
            // two legs inside it. A resident layer stages nothing and never enters the divisor, which
            // is why that count is printed beside the averages.
            const auto& stage = ninfer::core::expert_stage_stats();
            std::fprintf(stderr,
                         "[experts] fill=%.3fms/layer (layer wall; read=%.3f copy=%.3f) layers=%llu "
                         "reads=%llu\n",
                         stage.ms_per_layer(), stage.read_ms_per_layer(), stage.copy_ms_per_layer(),
                         (unsigned long long)stage.layers, (unsigned long long)stage.read_calls);
            std::fflush(stderr);
            seconds = 0.0;
        }
    }
    probe.mark(9);
    // port (sm_89): the bank's window can move between layers, so the plane bases are
    // rebased onto the window that is resident now. A fixed base would address window 0.
    rebase_window();
    last_cost_.route_ms  = route_ms;
    last_cost_.layout_ms = layout_ms;
    last_cost_.upload_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - upload_begin)
            .count();
    // The honest miss count for the path controller: the mask cannot answer this question, because
    // it is written from the same decision that places the step's routes.
    last_cost_.uploaded = cache_->last_uploaded();
    // An upload only counts as host intervention when bytes actually moved. `prepare()` is called on
    // every split layer, but a layer whose required experts are already resident submits nothing -
    // counting the call instead of the transfer would report the split path as host-bound even when
    // it was not, which is the same mistake F3 made in the other direction.
    host_upload = last_cost_.uploaded != 0;
    // port (sm_89): Q20 - a route the second leg resolves is not a host-bound route.
    //
    // `capt_free` used to fail a layer whenever the ids had been read back, and the ids are read
    // back on nearly every split layer just to maintain the tables. That made the rate track the
    // bookkeeping rather than the data path: a layer whose every expert came from the pool or the
    // pinned tier still counted as host-bound, even though nothing was moved and nothing waited.
    //
    // The read-back only counts against the layer when it is there to find a route the Device
    // cannot address. If every route already has an address, the bookkeeping copy is not a data
    // dependency - and the number this rate exists to describe is whether the layer needed the host
    // to compute.
    std::uint32_t host_resolved = 0, pool_resolved = 0;
    for (std::size_t i = 0; i < values; ++i) {
        const auto expert = static_cast<std::uint32_t>(route_ids[i]);
        if (expert < host_flags_.size() && host_flags_[expert] != 0) {
            ++host_resolved;
        } else if (cache_->expert_slot(bank_, expert).has_value()) {
            ++pool_resolved;
        }
    }
    last_host_routes_ = host_resolved;
    // C5/D4: the read-ahead's numerator on the SPLIT path. The tier is the only place that knows a
    // route was served from a slot the read-ahead filled, and until now only the fused path asked it -
    // so on a gate/up/down artifact the queue could fetch bytes nobody ever reported using, which
    // reads as a mechanism that does not pay when it is really a counter that was never read.
    if (host_ != nullptr) {
        if (const auto hits = host_->take_prefetch_hits(); hits != 0) {
            ExpertPrefetchQueue::instance().note_used(static_cast<std::size_t>(hits) *
                                                       host_->slot_bytes());
        }
        if (const auto warm_hits = host_->take_warm_hits(); warm_hits != 0) {
            ExpertPrefetchQueue::instance().note_used(static_cast<std::size_t>(warm_hits) *
                                                       host_->slot_bytes());
        }
    }
    const bool all_addressable = host_resolved + pool_resolved >= values;
    const bool host_bound = host_upload || host_publish || (host_fetch && !all_addressable);
    if (!host_bound) { ++gh1_capt_free_calls_; }
    // GC2's precondition is the same question plus coverage: every route has an address AND none
    // is outside the two tiers. A layer that satisfies both would replay a table it was captured
    // with.
    if (!host_bound && all_addressable) { ++gh1_capt_ready_calls_; }
    // The attribution of the other case, counted at the decision so a rate never has to be read
    // as a cause (F3's mistake, in the other direction). One layer can fire several reasons, which
    // is exactly the point: "not ready" is not one problem.
    if (host_bound || !all_addressable) {
        if (!all_addressable) { ++gh1_captfail_unaddressable_; }
        if (host_publish) { ++gh1_captfail_publish_; }
        if (host_upload) { ++gh1_captfail_upload_; }
    }
    // P6/step 5: which structure served each route. A hit is a joint outcome of the hot region, the
    // spill ring, the prediction region and the host leg, and until this existed the panel could only
    // say "the pool served it" - which is exactly the number a controller cannot act on. Classified
    // by the slot the route resolves to, so the total always equals `values`.
    {
        // `wanted` is built hot-first, so the first `hot_cap` entries are the epoch's hot set; the
        // rest are the ring. That is the distinction the controller needs (a ring hit is cheap but
        // not repeatable, a hot hit is the set it chose), and it is not recoverable from the slot.
        const auto hot_end = std::min<std::size_t>(resident_order_.size(), hot_cap_);
        std::vector<char> is_hot(count_, 0);
        for (std::size_t i = 0; i < hot_end; ++i) {
            const auto expert = resident_order_[i];
            if (expert < count_) { is_hot[expert] = 1; }
        }
        for (std::size_t i = 0; i < values; ++i) {
            const auto expert = static_cast<std::uint32_t>(route_ids[i]);
            if (expert >= count_) { continue; }
            const auto slot = cache_->expert_slot(bank_, expert);
            if (slot && cache_->prefetch_slot(*slot)) {
                ++route_prefetch_;
            } else if (slot) {
                // Hot and ring share one slot space; the difference is whether the expert is in the
                // set the epoch chose, which is what the warm/cold decision below is about.
                if (is_hot[expert]) { ++route_hot_; } else { ++route_ring_; }
            } else if (host_ != nullptr && expert < host_flags_.size() && host_flags_[expert] != 0) {
                ++route_host_;
            } else {
                ++route_cpu_;
            }
        }
    }
    if (bank_ == 0 && host_direct && std::getenv("NINFER_EXPERT_TIMING")) {
        static std::uint64_t layers2 = 0, host_routes = 0, pool_routes = 0;
        host_routes += host_resolved;
        pool_routes += pool_resolved;
        if (++layers2 % 8 == 0) {
            std::fprintf(stderr, "[hostd] routes/layer: pool=%.2f host=%.2f of %.0f\n",
                         static_cast<double>(pool_routes) / 8.0,
                         static_cast<double>(host_routes) / 8.0, static_cast<double>(values));
            std::fflush(stderr);
            host_routes = 0;
            pool_routes = 0;
        }
    }
    static_probe(bank_, tokens, false, probe_absent, probe_unready, probe_moved, probe_ins,
                 last_cost_.uploaded, !host_bound);
    if (freeze_mode_ && bank_ == 0 && (++freeze_report_layers_ % 10) == 0) {
        const auto& host_stats = host_ != nullptr ? host_->stats() : HostExpertResidency::Stats{};
        std::fprintf(stderr,
                     "[freeze] summary layers=%llu frozen=%d members=%u present=%u moves=%llu "
                     "route_cpu=%llu static_drops=%llu evictions=%llu pool_missing=%u\n",
                     static_cast<unsigned long long>(freeze_report_layers_), int(frozen_),
                     freeze_members_, freeze_present_,
                     static_cast<unsigned long long>(freeze_membership_moves_),
                     static_cast<unsigned long long>(route_cpu_),
                     static_cast<unsigned long long>(host_stats.static_drops),
                     static_cast<unsigned long long>(host_stats.evictions),
                     freeze_pool_missing_);
        std::fflush(stderr);
    }
    // port (sm_89): D1 read-ahead, in three pieces that are now separate on purpose.
    //
    // 1. The selection (below) is unchanged: NINFER_PREFETCH_PER_LAYER (default 8) experts, taken
    //    from the top of the decayed route score among the ones the pool does not hold. Batching
    //    matters twice - a batch of pinned slices submits far cheaper per slice than the same slices
    //    one at a time, and the arena fill is a memcpy per expert either way.
    // 2. NINFER_PREFETCH_SYNC keeps the original fill on the calling thread. It is the A/B
    //    reference for the queued path and nothing else, so it is a separate switch rather than
    //    the same one wearing two meanings.
    // 3. NINFER_PREFETCH offers the same batch to the process-wide queue. The queue takes the bank
    //    and the expert list with the job and holds the residency weakly, so forty banks share one
    //    worker and a job cannot outlive the model it fills. The job body is still a placeholder:
    //    it counts itself and stages nothing (that is item 4), so turning this on today changes
    //    nothing about what is resident.
    static const bool prefetch_sync  = std::getenv("NINFER_PREFETCH_SYNC") != nullptr;
    // NINFER_PREFETCH is the STARTUP half of the switch only: it decides whether a residency
    // attaches the process-wide queue at all (model_instance.cpp retain), because the workers'
    // lifetime is bound to the residency. The RUNTIME half is the queue's gate, which the
    // controller owns through the parameter bus (the prefetch_on executor pushes set_enabled
    // down into every worker). Asking the gate here means a closed read-ahead stops the offer
    // itself - the selection and the sort below cost host time a closed gate has no use for -
    // and a run without NINFER_PREFETCH still sees users()==0, hence gate_open()==false, hence
    // the same zero offers as before (the panel's usefulness simply never starts measuring).
    const bool prefetch_queue = ExpertPrefetchQueue::instance().gate_open();
    if ((prefetch_sync || prefetch_queue) && host_ != nullptr) {
        // Q30/P6: how many experts one read-ahead asks for.
        //
        // It used to be a fixed eight, which is neither the model's top-k nor the problem's size: the
        // prediction already filters to "predicted AND not in the pool", and on this artifact that
        // delta is about one expert a layer - so seven of every eight were work the filter threw away,
        // and a job is billed by its bytes (8 x 1.92 MiB = 15.4 MiB against a 256 MiB budget). The
        // count now IS the delta, with the model's own top-k as the ceiling; NINFER_PREFETCH_PER_LAYER
        // stays as an override (0 = derive), so an A/B can still pin it.
        static const std::uint32_t per_layer_override = [] {
            const char* value = std::getenv("NINFER_PREFETCH_PER_LAYER");
            return value != nullptr && *value != '\0'
                       ? static_cast<std::uint32_t>(std::strtoul(value, nullptr, 10))
                       : 0U;
        }();
        std::uint32_t predicted_absent = 0;
        {
            std::vector<std::uint32_t> distinct;
            distinct.reserve(predicted_.size());
            for (const auto expert : predicted_) {
                if (expert < 0 || static_cast<std::uint32_t>(expert) >= count_) { continue; }
                const auto id = static_cast<std::uint32_t>(expert);
                if (cache_->expert_slot(bank_, id)) { continue; } // already resident: not a prediction
                if (std::find(distinct.begin(), distinct.end(), id) != distinct.end()) { continue; }
                distinct.push_back(id);
            }
            predicted_absent = static_cast<std::uint32_t>(distinct.size());
        }
        const std::size_t per_layer =
            per_layer_override != 0
                ? static_cast<std::size_t>(per_layer_override)
                : static_cast<std::size_t>(std::max(1U, predicted_absent));
        prefetch_target_ += predicted_absent;
        // Partial selection: recency first, then the decayed score. The score ranks experts this
        // bank has been using, which is exactly the set the pool already holds, so it can only ever
        // fill the tail; the head is what this bank routed on its previous step, which is what the
        // conversation is most likely to ask for again.
        std::vector<std::pair<float, std::int32_t>> top;
        top.reserve(per_layer);
        auto take = [&](std::int32_t expert) {
            if (expert < 0 || static_cast<std::uint32_t>(expert) >= count_) { return; }
            if (top.size() == per_layer) { return; }
            if (cache_->expert_slot(bank_, expert)) { return; }
            // P1: an expert the host tier already holds is not a prediction either. Without this the
            // read-ahead copied the static set into the read-ahead stripe, one slot at a time, and
            // evicted the previous prediction to do it.
            if (host_->holds(bank_, static_cast<std::uint32_t>(expert))) { return; }
            for (const auto& taken : top) {
                if (taken.second == expert) { return; }
            }
            top.emplace_back(hot_score_[expert], expert);
        };
        const std::size_t before = top.size();
        // Q68b: the prediction comes first now. It is what this layer's router would pick from the
        // previous layer's residual stream - measured at 74% of the real routes, 25x the chance
        // level - so it is a better target than either of the two history signals below.
        const std::size_t predicted_before = top.size();
        for (const auto expert : predicted_) { take(expert); }
        prefetch_predicted_ += top.size() - predicted_before;
        // Then the previous step of this same bank (7% of the time it survives residency), and the
        // decayed score only fills whatever is left.
        for (const auto expert : prev_routes_) { take(expert); }
        // How many of the wanted experts came from the previous step rather than from the score.
        // This is the kill-switch for the idea: if it is zero the recency signal never applies (the
        // previous step's routes are still resident) and the variant is the old one wearing a new
        // comment.
        prefetch_recent_ += top.size() - before;
        for (std::uint32_t expert = 0; expert < count_; ++expert) {
            const float score = hot_score_[expert];
            if (score <= 0.0F) { continue; }
            if (cache_->expert_slot(bank_, expert)) { continue; }
            // Already taken by recency in the head of the list.
            bool taken = false;
            for (const auto& entry : top) {
                if (entry.second == static_cast<std::int32_t>(expert)) { taken = true; break; }
            }
            if (taken) { continue; }
            if (top.size() == per_layer && score <= top.back().first) { continue; }
            const std::pair<float, std::int32_t> entry{score, static_cast<std::int32_t>(expert)};
            const auto at = std::lower_bound(top.begin(), top.end(), entry,
                                             [](const auto& l, const auto& r) { return l.first > r.first; });
            top.insert(at, entry);
            if (top.size() > per_layer) { top.pop_back(); }
        }
        if (!top.empty()) {
            std::vector<std::int32_t> wanted(top.size());
            for (std::size_t i = 0; i < top.size(); ++i) { wanted[i] = top[i].second; }
            if (prefetch_sync) {
                // Q69: the synchronous path is the A/B reference for the queued one, so it takes the
                // same target the queued path would - otherwise the two arms would differ by two
                // things instead of one.
                static const bool warm_mode = [] {
                    const char* value = std::getenv("NINFER_PREFETCH_MODE");
                    return value != nullptr && std::strcmp(value, "warm") == 0;
                }();
                if (warm_mode) {
                    host_->warm(ExpertBankId{bank_}, std::span<const std::int32_t>(wanted));
                } else {
                    // The queued path fills the read-ahead stripe (expert_prefetch.cpp calls
                    // fill_prefetch). The reference path must do the same, or the two arms differ by
                    // where the bytes land as well as by who reads them - the old loop called
                    // ensure(), which fills the dynamic stripe and evicts the working set.
                    host_->fill_prefetch(ExpertBankId{bank_},
                                         std::span<const std::int32_t>(wanted));
                }
            } else {
                // D3: the deadline is measured in layer batches, so the clock is one tick per offer
                // and it is process-wide - the forty banks are forty layers of the same step, and a
                // per-bank clock would let one bank's backlog expire against another's progress.
                // The window is NINFER_PREFETCH_WINDOW batches (default 40, one token's worth on
                // this model) and advance() is what drops the jobs that could not start inside it.
                // C5: the same clock the prediction's fill uses (prefetch_layer_tick), so the two
                // offers share one window instead of each owning half of it.
                auto& queue     = ExpertPrefetchQueue::instance();
                const auto tick = prefetch_layer_tick().fetch_add(1) + 1;
                const auto window = prefetch_window();
                if (window != 0 && (tick % window) == 0) { queue.advance(tick); }
                // One job per expert, not one job per bank. A job is a disk read and the buffered
                // reader serialises concurrent reads on one handle by design (a single file pointer),
                // so the only parallelism available is across jobs - and one bank's two experts were
                // a single job, i.e. serial by construction. Per expert, the workers split them.
                //
                // The budget is charged the same total bytes; only the granularity changed, so a job
                // that is refused now costs one expert's worth instead of the whole batch's.
                for (const auto expert : wanted) {
                    const std::int32_t one[1] = {expert};
                    (void)queue.enqueue(host_weak_, bank_, std::span<const std::int32_t>(one, 1),
                                        static_cast<std::size_t>(host_->slot_bytes()), tick + window,
                                        tick);
                }
            }
            prefetch_calls_ += wanted.size();
            if ((++prefetch_batches_ % 40) == 0) {
                const auto& st    = host_->stats();
                const auto total  = st.hits + st.misses;
                const auto queued = ExpertPrefetchQueue::instance().stats();
                std::fprintf(stderr,
                             "[pf] experts=%llu pred=%llu recent=%llu batches=%llu hit=%.1f%% evict=%llu | q enq=%llu "
                             "drop(budget=%llu off=%llu deadline=%llu backlog=%llu stopped=%llu) "
                             "ran=%llu expired=%llu pending=%llu/%llu useful=%.2f | "
                             "warm=%llu MiB memcpy_hits=%llu skip=%llu\n",
                             (unsigned long long)prefetch_calls_,
                             (unsigned long long)prefetch_predicted_,
                             (unsigned long long)prefetch_recent_,
                             (unsigned long long)prefetch_batches_,
                             total ? 100.0 * (double)st.hits / (double)total : 0.0,
                             (unsigned long long)st.evictions,
                             (unsigned long long)queued.queue.enqueued,
                             (unsigned long long)queued.queue.dropped_budget,
                             (unsigned long long)queued.queue.dropped_gate,
                             (unsigned long long)queued.queue.dropped_deadline,
                             (unsigned long long)queued.queue.dropped_backlog,
                             (unsigned long long)queued.queue.dropped_stopped,
                             (unsigned long long)queued.ran, (unsigned long long)queued.expired,
                             (unsigned long long)queued.pending,
                             (unsigned long long)queued.max_pending,
                             queued.queue.usefulness(),
                             (unsigned long long)(st.warmed_bytes >> 20),
                             (unsigned long long)st.memcpy_hits,
                             (unsigned long long)st.warm_skips);
                std::fflush(stderr);
            }
        }
    }
    // Record this step's routes for the next step's read-ahead. Small batches only: a prefill chunk
    // touches most of the bank, and a read-ahead that copied it would be copying the prefill.
    if (tokens <= kHotSetUpdateTokens) {
        prev_routes_.assign(route_ids, route_ids + values);
        std::sort(prev_routes_.begin(), prev_routes_.end());
        prev_routes_.erase(std::unique(prev_routes_.begin(), prev_routes_.end()),
                           prev_routes_.end());
        // Q68a: the same set, published for the neighbouring layer to be measured against. The
        // probe reads bank-1's copy, which was written earlier in this step because the layers run
        // in order, so it compares this layer with the layer below it on the same token.
        if (std::getenv("NINFER_LAYER_PROBE") != nullptr) {
            auto& trace = layer_trace();
            trace.sets[bank_]  = prev_routes_;
            trace.valid[bank_] = true;
            if (bank_ > 0 && trace.valid[bank_ - 1] && !prev_routes_.empty()) {
                const auto& below = trace.sets[bank_ - 1];
                std::size_t shared = 0, not_resident = 0;
                for (const auto expert : prev_routes_) {
                    if (!std::binary_search(below.begin(), below.end(), expert)) { continue; }
                    ++shared;
                    if (!cache_->expert_slot(bank_, expert)) { ++not_resident; }
                }
                static double recall_sum = 0.0, absent_sum = 0.0;
                static std::uint64_t probes = 0;
                recall_sum += static_cast<double>(shared) / static_cast<double>(prev_routes_.size());
                absent_sum += shared == 0 ? 0.0
                                          : static_cast<double>(not_resident) /
                                                static_cast<double>(shared);
                if (++probes % 40 == 0) {
                    std::fprintf(stderr, "[probe] recall=%.3f absent=%.3f layers=%llu\n",
                                 recall_sum / 40.0, absent_sum / 40.0,
                                 static_cast<unsigned long long>(probes));
                    std::fflush(stderr);
                    recall_sum = absent_sum = 0.0;
                }
            }
        }
    }
    // port (sm_89): A3b, on the per-bank generation this time. A layer is about to hand these two
    // tables to kernels that read them as addresses; if what this bank's Device tables hold is not
    // what this bank's set now is, a publish did not land and the kernels would compute with another
    // set's offsets - a silent wrong token, the one outcome the plan never accepts.
    //
    // The first version compared against layout_generation() and fired on the default path with
    // `1 vs 40`: the pool's counter had moved 39 times for other banks. That is why the number had to
    // become per-bank before the check could be one.
    if (std::getenv("NINFER_TABLE_STALE") != nullptr) {
        table_step_ = table_hot_ = table_prefetch_ = kTableUnknown;
    }
    if (table_step_ != cache_->step_generation(bank_) || table_hot_ != cache_->hot_generation(bank_) ||
        table_prefetch_ != cache_->prefetch_generation(bank_)) {
        throw std::runtime_error("expert table is stale (bank " + std::to_string(bank_) +
                                 "): device holds hot/step/pred " + std::to_string(table_hot_) + "/" +
                                 std::to_string(table_step_) + "/" +
                                 std::to_string(table_prefetch_) + ", cache is on " +
                                 std::to_string(cache_->hot_generation(bank_)) + "/" +
                                 std::to_string(cache_->step_generation(bank_)) + "/" +
                                 std::to_string(cache_->prefetch_generation(bank_)));
    }
    // GH3's half of the same check, and the one that would have caught the NINFER_HOST_DIRECT NaN on
    // the first layer it happened instead of forty layers later: if the placement this layer derived
    // did not reach the Device, the GEMM is about to address slots that no longer hold those experts.
    // Better a refusal than another expert's bytes.
    if (placement_dirty_) {
        throw std::runtime_error("host placement is stale (bank " + std::to_string(bank_) +
                                 "): the Device is running on an earlier snapshot of the tier");
    }
    // port (sm_89): D1-D4 prefetch, in the only form that is safe today.
    //
    // The queue in core/prefetch.h is shaped for a worker thread. HostExpertResidency::ensure()
    // mutates the arena's slot tables and its expert offsets, and the main thread calls it every
    // layer, so running it on a worker without a lock would be a data race - and a race in the tier is
    // silent corruption, not a slowdown. The mechanism is therefore wired here, on the calling thread,
    // with what D1 asks for: the experts the pool does NOT hold but the decayed route score says are
    // hottest get read into pinned RAM now, so that when a later step routes to one, the Device upload
    // is a pinned copy instead of a pageable artifact read.
    //
    // Budget (D2) is the slot cap; the deadline is one step (anything not used by then is dropped by
    // the goal's own wording); the usefulness gate (D4) is the arena hit rate, which [host] reports -
    // if it does not clear 10%, the switch stays off.
    // port (sm_89): D1-D4 prefetch is NOT wired here, and this is the reason.
    //
    // A first version read the hottest non-resident expert into the warm tier at the end of each
    // layer. It crashed the server with a reset connection, and the mechanism is clear enough: the
    // Device uploads are asynchronous on the stream and read their bytes out of the arena through
    // arena_image(); the tier's claim() evicts coldest-first, so a read-ahead issued after
    // wait_for_progress() can free the very slot a copy still in flight is reading. That is not a
    // slowdown, it is reading another expert's bytes.
    //
    // Wiring it therefore needs one of two things first, and neither exists yet: a staging pool the
    // uploader owns (so eviction cannot touch what is in flight), or a lock plus a completion signal
    // between the tier and the uploader. Recorded as the prerequisite for D1 rather than worked around
    // - the switch does not exist, so nothing here can be turned on by accident.

    // GH1's no_miss, defined so it can be false: the pool already held every route this step.
    if (last_cost_.uploaded == 0) { ++gh1_no_miss_calls_; }
    // The uploads were queued on the consumer stream, so the kernels that read them are already
    // ordered after the copies; only the artifact path had to wait, and it did so inside
    // progress(). A device-wide synchronise here used to cost most of the layer's time.
    return true;
}

std::uint32_t* ExpertStream::missed_routes_device() {
    if (!miss_count_checked_) {
        miss_count_checked_ = true;
        if (std::getenv("NINFER_O1_MISS_COUNT") != nullptr) {
            // One word, allocated on first use: the Device context is certainly up by the time a
            // layer asks for it, and a run that never enables the counter never pays for it.
            miss_count_      = std::make_unique<PinnedHostBuffer>(sizeof(std::uint32_t), true);
            miss_count_host_ = static_cast<std::uint32_t*>(miss_count_->data());
            *miss_count_host_ = 0;
            const cudaError_t err =
                cudaHostGetDevicePointer(reinterpret_cast<void**>(&miss_count_device_),
                                         miss_count_->data(), 0);
            if (err != cudaSuccess) {
                throw std::runtime_error(std::string("cudaHostGetDevicePointer failed: ") +
                                         cudaGetErrorString(err));
            }
            std::fprintf(stderr, "[o1] miss counter on (mapped) bank=%u\n", bank_);
            std::fflush(stderr);
        }
    }
    return miss_count_device_;
}

bool ExpertStream::miss_count_enabled() { return missed_routes_device() != nullptr; }

std::uint32_t* ExpertStream::route_coverage_device() {
    if (!coverage_word_checked_) {
        coverage_word_checked_ = true;
        // Same shape as the miss counter: one mapped word, built on first use, so a run that never
        // asks never pays for it.
        coverage_word_ = std::make_unique<PinnedHostBuffer>(sizeof(std::uint32_t), true);
        coverage_word_host_ = static_cast<std::uint32_t*>(coverage_word_->data());
        *coverage_word_host_ = 0;
        const cudaError_t err =
            cudaHostGetDevicePointer(reinterpret_cast<void**>(&coverage_word_device_),
                                     coverage_word_->data(), 0);
        if (err != cudaSuccess) {
            throw std::runtime_error(std::string("cudaHostGetDevicePointer failed: ") +
                                     cudaGetErrorString(err));
        }
        std::fprintf(stderr, "[o1v] coverage word on (mapped) bank=%u\n", bank_);
        std::fflush(stderr);
    }
    return coverage_word_device_;
}

std::uint32_t ExpertStream::route_coverage_read() {
    if (coverage_word_host_ == nullptr) { return 0; }
    return *static_cast<volatile std::uint32_t*>(coverage_word_host_);
}

std::uint32_t ExpertStream::missed_routes_total() {
    if (miss_count_host_ == nullptr) { return 0; }
    // Volatile, because the word is written on the other side of the bus: a cached read would keep
    // returning whatever the host happened to see first.
    return *static_cast<volatile std::uint32_t*>(miss_count_host_);
}

void ExpertStream::observe_missed(std::uint32_t reading, std::uint64_t host_layer, bool decode) {
    // The counter is never reset, so a reading is a running total. Its delta against the last reading
    // is the layer that produced the previous call: the read sits right after the fetch that
    // synchronised, and that fetch only covers what was enqueued before this layer's Device half.
    // Deltas rather than totals, because one divergence would otherwise offset every later reading.
    const std::uint32_t delta = reading - miss_last_reading_;
    miss_last_reading_        = reading;
    miss_tally_.device += delta;
    miss_tally_.host += host_layer;
    if (decode) {
        if (delta != miss_prev_host_) { ++miss_tally_.mismatch; }
        ++miss_tally_.compared;
    } else {
        if (delta != miss_prev_host_) { ++miss_tally_.prefill_mismatch; }
        ++miss_tally_.prefill_compared;
    }
    miss_prev_host_ = host_layer;
    if (std::getenv("NINFER_O1_DEBUG") != nullptr) {
        static std::uint64_t shown = 0;
        if (bank_ == 0 && shown++ < 400) {
            std::fprintf(stderr, "[o1d] n=%llu delta=%u host_layer=%llu prev=%llu\n",
                         static_cast<unsigned long long>(shown), delta,
                         static_cast<unsigned long long>(host_layer),
                         static_cast<unsigned long long>(miss_prev_host_));
            std::fflush(stderr);
        }
    }
}

namespace {
// O1's step verdict storage. One mapped word for the whole model, because a replay asks whether ANY
// layer of the step dropped a route, not which one - and it has to be read where the step already
// synchronises, the sampling wait in the decode batch. Built on first use and only under the switch.
struct StepGate {
    std::unique_ptr<PinnedHostBuffer> buffer;
    std::uint32_t* host   = nullptr;
    std::uint32_t* device = nullptr;
    bool enabled          = false;
    bool built            = false;
};

StepGate& step_gate() {
    static StepGate gate;
    if (!gate.built) {
        gate.built = true;
        // The verdict is not optional bookkeeping: both ways of running a step without a read-back
        // need it to notice a wrong prediction, so asking for either turns it on.
        gate.enabled = std::getenv("NINFER_O1_STEP_GATE") != nullptr ||
                       std::getenv("NINFER_O1_SKIP") != nullptr ||
                       std::getenv("NINFER_O1_DEVICE") != nullptr;
        if (gate.enabled) {
            gate.buffer = std::make_unique<PinnedHostBuffer>(sizeof(std::uint32_t), true);
            gate.host   = static_cast<std::uint32_t*>(gate.buffer->data());
            *gate.host  = 0;
            const cudaError_t err =
                cudaHostGetDevicePointer(reinterpret_cast<void**>(&gate.device), gate.buffer->data(),
                                         0);
            if (err != cudaSuccess) {
                throw std::runtime_error(std::string("cudaHostGetDevicePointer failed: ") +
                                         cudaGetErrorString(err));
            }
            std::fprintf(stderr, "[o1t] step gate on (mapped %p)\n", static_cast<void*>(gate.device));
            std::fflush(stderr);
        }
    }
    return gate;
}
} // namespace

std::uint32_t* step_miss_device() { return step_gate().device; }

std::uint32_t step_miss_read() {
    StepGate& gate = step_gate();
    if (!gate.enabled) { return 0; }
    // Volatile: the word is written from the other side of the bus.
    return *static_cast<volatile std::uint32_t*>(gate.host);
}

void step_miss_reset() {
    StepGate& gate = step_gate();
    if (!gate.enabled) { return; }
    *gate.host = 0;
}

namespace {
std::atomic<bool>& skip_armed() {
    static std::atomic<bool> flag{false};
    return flag;
}
std::atomic<bool>& force_fetch() {
    static std::atomic<bool> flag{false};
    return flag;
}
} // namespace

bool o1_skip_armed() {
    // Both switches are needed: the env var says the feature exists, the arm says decode has
    // promised to replay this step if it comes back dirty.
    return skip_armed().load(std::memory_order_relaxed) &&
           !force_fetch().load(std::memory_order_relaxed);
}

void o1_arm_skip(bool armed) { skip_armed().store(armed, std::memory_order_relaxed); }

bool o1_force_fetch() { return force_fetch().load(std::memory_order_relaxed); }

void o1_force_fetch(bool force) { force_fetch().store(force, std::memory_order_relaxed); }

bool o1_skip_requested() {
    static const bool requested = std::getenv("NINFER_O1_SKIP") != nullptr ||
                                  std::getenv("NINFER_O1_DEVICE") != nullptr;
    return requested;
}

namespace {
std::atomic<bool>& prefill_rearm() {
    static std::atomic<bool> flag{false};
    return flag;
}
} // namespace

void o1_mark_prefill_rearm() { prefill_rearm().store(true, std::memory_order_relaxed); }

bool o1_take_prefill_rearm() {
    return prefill_rearm().exchange(false, std::memory_order_relaxed);
}

// port (sm_89): stage 1 of device-side routing (NINFER_DEVROUTE). Two calls, one arm: the first
// places the layer from the prediction and takes no synchronise, the second answers whether the
// prediction covered every route the router actually produced. The verdict is a mapped word, so the
// host reads it where it already waits (an event on the stream) instead of paying a D2H for the ids.
bool ExpertStream::ensure_predicted(const void* device_ids, std::int32_t top_k, std::int32_t tokens,
                                    cudaStream_t stream) {
    if (cache_ == nullptr) { throw std::logic_error("expert stream is not attached"); }
    // Not the split form, or no prediction for this grid: the arm is simply not available, and the
    // exact path is one call away. No exception - the caller decides, not the stream.
    if (!split_banks_ || !devroute_prediction_ready(top_k * tokens)) { return false; }
    if (top_k > 0) { top_k_ = top_k; }
    devroute_predicted_ = true;
    const bool ok        = ensure_split(device_ids, top_k, tokens, stream, nullptr);
    devroute_predicted_ = false;
    return ok;
}

void ExpertStream::devroute_launch_miss(const void* device_ids, std::int32_t values,
                                        cudaStream_t stream) {
    if (!split_banks_ || device_ids == nullptr || values <= 0) { return; }
    if (!devroute_miss_word_) {
        devroute_miss_word_      = std::make_unique<PinnedHostBuffer>(sizeof(std::uint32_t), true);
        devroute_miss_word_host_ = static_cast<std::uint32_t*>(devroute_miss_word_->data());
        *devroute_miss_word_host_ = 0;
        const cudaError_t err     = cudaHostGetDevicePointer(
            reinterpret_cast<void**>(&devroute_miss_word_device_), devroute_miss_word_->data(), 0);
        if (err != cudaSuccess) {
            throw std::runtime_error(std::string("cudaHostGetDevicePointer failed: ") +
                                     cudaGetErrorString(err));
        }
        if (bank_ == 0) {
            std::fprintf(stderr, "[devroute] miss verdict word on (mapped) bank=%u\n", bank_);
            std::fflush(stderr);
        }
    }
    if (devroute_miss_capacity_ < values) {
        devroute_miss_capacity_ = values;
        devroute_miss_keys_buffer_ = std::make_unique<PinnedHostBuffer>(
            static_cast<std::size_t>(values) * sizeof(std::int32_t), true);
        devroute_miss_keys_host_ =
            static_cast<std::int32_t*>(devroute_miss_keys_buffer_->data());
        const cudaError_t err =
            cudaHostGetDevicePointer(reinterpret_cast<void**>(&devroute_miss_keys_device_),
                                     devroute_miss_keys_buffer_->data(), 0);
        if (err != cudaSuccess) {
            throw std::runtime_error(std::string("cudaHostGetDevicePointer failed: ") +
                                     cudaGetErrorString(err));
        }
    }
    if (devroute_verdict_event_ == nullptr) {
        (void)cudaEventCreateWithFlags(&devroute_verdict_event_, cudaEventDisableTiming);
    }
    // O1 step-level replay: when the step sits behind an armed skip, accumulate misses into the
    // shared step gate instead of the per-layer word; decode.cpp reads it at the step boundary and
    // replays the whole token when it is non-zero. The gate is reset at the round start, so do not
    // clear it here (that would hide earlier layers' misses).
    const bool step_level = o1_skip_armed();
    std::uint32_t* miss_word = step_level ? step_miss_device() : devroute_miss_word_device_;
    if (!step_level) { (void)cudaMemsetAsync(devroute_miss_word_device_, 0, sizeof(std::uint32_t), stream); }
    ops::moe_route_miss_keys(
        static_cast<const std::int32_t*>(device_ids), static_cast<int>(values),
        static_cast<const std::int32_t*>(split_mask_device(ExpertMatrixRole::Gate)),
        static_cast<const std::int32_t*>(split_mask_device(ExpertMatrixRole::Up)),
        static_cast<const std::int32_t*>(split_mask_device(ExpertMatrixRole::Down)),
        static_cast<int>(count_), miss_word, devroute_miss_keys_device_, devroute_miss_capacity_,
        stream);
    if (!step_level) { (void)cudaEventRecord(devroute_verdict_event_, stream); }
}

std::uint32_t ExpertStream::devroute_wait_verdict() {
    // With O1 step-level replay the verdict is not read per layer; the shared gate is read once at
    // the end of the step and a dirty step is replayed eagerly by decode.cpp. Return clean here so
    // this layer finishes its predicted GEMM without synchronising or replaying locally.
    if (o1_skip_armed()) { return 0; }
    if (devroute_verdict_event_ == nullptr || devroute_miss_word_host_ == nullptr) { return 0; }
    const cudaError_t err = cudaEventSynchronize(devroute_verdict_event_);
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("devroute verdict sync: ") + cudaGetErrorString(err));
    }
    const auto missed = *static_cast<volatile std::uint32_t*>(devroute_miss_word_host_);
    devroute_misses_ += missed;
    return missed;
}

std::span<const std::int32_t> ExpertStream::devroute_miss_keys() const noexcept {
    return std::span<const std::int32_t>(devroute_miss_keys_host_,
                                         static_cast<std::size_t>(devroute_miss_capacity_));
}

} // namespace ninfer::models::text_arch::execution
