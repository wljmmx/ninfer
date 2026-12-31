#include "models/common/text_arch/program/internal.h"
#include "ops/loop/loop_adapter.hpp"
#include "models/common/text_arch/program/program_impl.h"
#include "models/common/text_arch/program/execution_context.h"
#include "models/common/text_arch/execution/expert_path_control.h"
#include "models/common/text_arch/execution/expert_stream.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <tuple>

namespace ninfer::models::text_arch::detail {
namespace {

void validate_sampling(const ResolvedSamplingParameters& sampling) {
    if (!std::isfinite(sampling.temperature) || !std::isfinite(sampling.top_p) ||
        !std::isfinite(sampling.min_p) || !std::isfinite(sampling.presence_penalty) ||
        !std::isfinite(sampling.frequency_penalty)) {
        throw std::invalid_argument("sampling parameters must be finite");
    }
    if (sampling.top_p < 0.0F || sampling.top_p > 1.0F) {
        throw std::invalid_argument("top_p must be in [0,1]");
    }
    if (sampling.min_p < 0.0F || sampling.min_p > 1.0F) {
        throw std::invalid_argument("min_p must be in [0,1]");
    }
}

ops::SamplingConfig translate_sampling(const ResolvedSamplingParameters& source) {
    ops::SamplingConfig out;
    out.temperature       = source.temperature;
    out.top_k             = source.top_k;
    out.top_p             = source.top_p;
    out.min_p             = source.min_p;
    out.presence_penalty  = source.presence_penalty;
    out.frequency_penalty = source.frequency_penalty;
    out.seed              = source.seed;
    out.token_counts      = nullptr;
    return out;
}

} // namespace

bool RequestBasePlanImpl::accepts_capture(std::uint32_t frontier) const noexcept {
    if (frontier == 0 || frontier > summary.prompt_tokens) { return false; }
    if (vision_control_plan) {
        for (const auto& item : vision_control_plan->items) {
            if (item.token_begin < frontier && frontier < item.token_end) { return false; }
        }
    }
    return true;
}

CaptureGroup RequestBasePlanImpl::capture_group(std::uint32_t frontier) const {
    if (!capture_backing || !accepts_capture(frontier)) {
        throw std::logic_error("capture identity requires a legal prompt frontier");
    }
    return {.identity = capture_backing,
            .key      = {prefix_digests.at(frontier), frontier, prefix_identity_tag, loop_key},
            .frontier = frontier};
}

RequestBasePlan ProgramImpl::plan_request(PreparedPromptData&& prompt,
                                          const runtime::ResolvedExecutionOptions& options,
                                          bool request_boundary) {
    if (prompt.token_ids.empty()) { throw std::invalid_argument("prompt must contain tokens"); }
    if (prompt.token_ids.size() > capacity) {
        throw std::invalid_argument("prompt exceeds configured context capacity");
    }
    if (prompt.token_ids.size() > std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("prompt token count exceeds uint32");
    }
    for (const TokenId id : prompt.token_ids) {
        if (id < 0 || id >= execution::dimension(parameters.model.resources().public_token_count)) {
            throw std::invalid_argument("prompt contains token outside the public token domain");
        }
    }
    if (prompt.token_types.size() != prompt.token_ids.size() ||
        prompt.positions.size() != 3ULL * prompt.token_ids.size()) {
        throw std::invalid_argument("prepared prompt token metadata has an invalid shape");
    }
    if (prompt.has_media() != !prompt.media_payloads.empty() ||
        prompt.media_payloads.size() != prompt.vision_items.size()) {
        throw std::invalid_argument("prepared prompt media payload is incomplete");
    }
    for (std::size_t i = 0; i < prompt.media_payloads.size(); ++i) {
        if (!prompt.media_payloads[i] ||
            prompt.media_payloads[i]->patch_elements !=
                prompt.vision_items[i].patch_count * kPreparedVisionPatchFeatures) {
            throw std::invalid_argument("prepared prompt media item payload has an invalid shape");
        }
    }
    if (prompt.has_media() && !vision_enabled) {
        throw std::invalid_argument("Vision is disabled for this Engine");
    }
    validate_sampling(options.sampling);
    if (const auto& rewrite = prompt.identity.rewrite_checkpoint;
        rewrite &&
        (rewrite->recovery_frontier == 0 || rewrite->recovery_frontier > rewrite->frontier ||
         rewrite->frontier > prompt.token_ids.size())) {
        throw std::invalid_argument("input recovery is outside its typed rewrite prefix");
    }

    auto base                             = std::make_shared<RequestBasePlanImpl>();
    base->context_cache                   = prompt.context_cache;
    base->summary.prompt_tokens           = static_cast<std::uint32_t>(prompt.token_ids.size());
    base->summary.requested_output_tokens = options.requested_output_tokens;
    const std::uint32_t capacity_output =
        capacity - base->summary.prompt_tokens + static_cast<std::uint32_t>(1);
    base->summary.effective_output_tokens =
        std::min(options.requested_output_tokens, capacity_output);
    base->summary.effective_limit_reason = options.requested_output_tokens <= capacity_output
                                               ? FinishReason::OutputLimit
                                               : FinishReason::ContextCapacity;
    base->sampling                       = translate_sampling(options.sampling);
    if (options.loop_key) {
        base->loop_key = *options.loop_key;
    } else {
        // Requests that do not come through the serving loop gate (CLI, tests) derive the same
        // Strata-compatible identity from the adapter and the runtime bypass.
        const auto& adapter = ninfer::loop::loop_adapter();
        const int active_passes =
            adapter.loaded() && !ninfer::loop::loop_adapter_bypass() ? adapter.active_passes : 1;
        base->loop_key = ninfer::loop::loop_cache_key_for(
            adapter.loaded(), active_passes, adapter.cd_omega, adapter.cd_thinking,
            adapter.think_start_id, adapter.think_end_id);
    }
    // Loop A: local checkpoints carry pass>=1 KV (KVHistory-owned addresses) plus the streamed-QSA
    // rows of every active pass, and bind restores them with a cold residency map. T>=2 prefix
    // reuse is therefore the default, keyed by the Strata loop key so T1/T2 never share a record.
    // External LMCache/third-tier payloads still carry pass 0 only and refuse T>=2 (cold miss).
    base->allow_prefix_reuse = options.allow_prefix_reuse && prompt.identity.reusable;
    base->summary.publish_continuation =
        base->allow_prefix_reuse && context_cache.enabled;
    if (std::getenv("NINFER_PUBLISH_PROBE") != nullptr) {
        // Which of the three inputs decided the finish-time checkpoint. Without this, "the cache has
        // nothing to store" and "the request never produced a checkpoint" look the same from outside.
        std::fprintf(stderr,
                     "[publish] tokens=%u reuse=%d reusable=%d context_cache=%d -> publish=%d\n",
                     base->summary.prompt_tokens, options.allow_prefix_reuse ? 1 : 0,
                     prompt.identity.reusable ? 1 : 0, context_cache.enabled ? 1 : 0,
                     base->summary.publish_continuation ? 1 : 0);
        std::fflush(stderr);
    }
    if (prompt.has_media()) {
        if (!workspace_plan.vision) {
            throw std::logic_error("Vision prompt has no startup workspace plan");
        }
        auto vision = std::make_shared<text_arch::VisionControlPlan>(
            text_arch::plan_vision_control(prompt, *parameters.model.config().vision));
        std::uint32_t previous_end = 0;
        for (std::size_t index = 0; index < vision->items.size(); ++index) {
            const text_arch::VisionItemControlPlan& item = vision->items[index];
            const std::uint32_t begin =
                speculative_backend == SpeculativeBackend::Mtp && item.token_begin != 0
                    ? item.token_begin - 1
                    : item.token_begin;
            if (begin < previous_end) {
                throw std::invalid_argument("vision item consumer spans overlap");
            }
            if (item.merged_count > workspace_plan.vision->max_merged_tokens ||
                execution::VisionContext::workspace_bytes(
                    *parameters.model.config().vision, *parameters.vision,
                    prompt.vision_items[index].patch_count, item.merged_count,
                    *workspace_plan.vision) > workspace_plan.vision->encode_peak_bytes) {
                throw std::invalid_argument("vision item exceeds the Program workspace envelope");
            }
            previous_end = item.token_end;
        }
        base->vision_control_plan = std::move(vision);
    }


    base->prefix_digests.assign(prompt);
    base->prefix_identity_tag = static_cast<std::uint32_t>(speculative_backend) |
                                (static_cast<std::uint32_t>(proposal_head) << 8U) |
                                (static_cast<std::uint32_t>(kv_storage) << 16U);
    std::uint32_t previous = 0;
    for (const auto frontier : prompt.identity.rewrite_execution_frontiers) {
        if (frontier <= previous || frontier > base->summary.prompt_tokens) {
            throw std::invalid_argument(
                "rewrite execution frontiers must be ordered prompt positions");
        }
        previous = frontier;
    }
    base->prompt = std::make_shared<const PreparedPromptData>(std::move(prompt));
    if (base->summary.publish_continuation) {
        const auto& prepared = *base->prompt;
        auto backing         = std::make_shared<PreparedCaptureBacking>();
        backing->digests     = base->prefix_digests;
        backing->ledger      = prepared.token_ids;
        backing->prefix_identity.assign(prepared);
        base->capture_backing = std::move(backing);
        const auto add        = [&](std::uint32_t frontier, runtime::CheckpointRole role) {
            if (!base->accepts_capture(frontier)) { return; }
            auto it =
                std::find_if(base->capture_groups.begin(), base->capture_groups.end(),
                                    [frontier](const auto& group) { return group.frontier == frontier; });
            if (it == base->capture_groups.end()) {
                base->capture_groups.push_back(base->capture_group(frontier));
                it = std::prev(base->capture_groups.end());
            }
            if (std::find(it->roles.begin(), it->roles.end(), role) == it->roles.end()) {
                it->roles.push_back(role);
            }
        };
        const auto& rewrite = prepared.identity.rewrite_checkpoint;
        add(rewrite ? rewrite->recovery_frontier : base->summary.prompt_tokens,
            runtime::CheckpointRole::InputReplay);
        // A cache opportunity whose frontier sits a handful of tokens before the prompt end costs a
        // whole extra pass in the single-lane path, and it is exactly what merged prefill cannot
        // express: the row would have to stop mid-prompt (prefill.cpp rejects it as "mid_capture").
        // Chat templates place that point at the end of the user message - measured 135 of a
        // 142-token prompt - so every ordinary conversation carried one and no merged pass ever
        // formed. With merging enabled, fold that near-tail point into the prompt-frontier capture
        // the request already takes: the prefix differs by those few tokens, and the pass it saves
        // is the whole point of merging.
        constexpr std::uint32_t kMergeTailFoldTokens = 32;
        // Merging is decided at run time by the controller, not by the environment, so the plan has
        // to read the decision rather than the variable: with the fold gated on the env alone, a
        // promoted engine planned every conversation request with a near-tail capture and every
        // merged pass was refused as `mid_capture` (measured 9 of them, 312 more as capture_pending).
        const bool merging =
            std::getenv("NINFER_PREFILL_BATCH_EXEC") != nullptr ||
            execution::policy_controller().prefill_merge.enabled;
        for (const auto& opportunity : prepared.context_cache.opportunities) {
            if (merging && base->summary.prompt_tokens > opportunity.frontier &&
                base->summary.prompt_tokens - opportunity.frontier < kMergeTailFoldTokens) {
                continue;
            }
            add(opportunity.frontier, opportunity.kind == PromptCacheMarkerKind::PrivateLongAnchor
                                          ? runtime::CheckpointRole::LongAnchor
                                          : runtime::CheckpointRole::SharedPrefix);
        }
        std::sort(base->capture_groups.begin(), base->capture_groups.end(),
                  [](const auto& a, const auto& b) { return a.frontier < b.frontier; });
        auto capture_group_probe = [&](const char* when) {
            if (std::getenv("NINFER_CAPTURE_SKIP_PROBE") == nullptr) { return; }
            std::fprintf(stderr, "[capture-groups] %s prompt=%u merging=%d groups=%zu", when,
                         base->summary.prompt_tokens, merging ? 1 : 0,
                         base->capture_groups.size());
            for (const auto& group : base->capture_groups) {
                std::fprintf(stderr, " | f=%u r=", group.frontier);
                for (const auto role : group.roles) { std::fprintf(stderr, "%d,", int(role)); }
            }
            std::fprintf(stderr, "\n");
            std::fflush(stderr);
        };
        capture_group_probe("before-fold");

        // Whatever produced it - a cache opportunity, a rewrite recovery frontier, a semantic
        // boundary - a capture that stops within a handful of tokens of the prompt end costs a whole
        // pass and blocks every merged pass (prefill.cpp refuses a mid-prompt stop). Fold it into the
        // prompt-frontier capture the plan already has, but only when merging is enabled: without the
        // merge the point is an ordinary cache opportunity and dropping it would only cost coverage.
        // The fold is what lets a merged pass carry a request that also wants a checkpoint near the
        // prompt end; a mid-prompt capture refuses the merged pass for that chunk. Measured
        // 2026-12-20 on the C4/262k console launch: once the controller has prefill merge on, the
        // ONLY capture group is the InputReplay one at the template's recovery frontier (7 tokens
        // before the prompt end, added above as rewrite->recovery_frontier), and this erase_if
        // removes it too - the prompt is never checkpointed and an identical prompt re-runs the
        // whole cold prefill (TTFT 5.9 s -> 5.7 s, 0 cached). The same happens on C2/32768 once
        // merging is on at plan time (2.3 s -> 2.3 s, 0 cached; the earlier hit predates that).
        // The default keeps the fold (merged-prefill throughput is the measured recipe); setting
        // NINFER_PREFILL_KEEP_TAIL_CAPTURE=1 keeps the mid-prompt capture and accepts that the
        // chunk crossing it runs single-lane. C1 (merge not enabled) is unaffected.
        const bool keep_tail_capture = [] {
            const char* value = std::getenv("NINFER_PREFILL_KEEP_TAIL_CAPTURE");
            if (value != nullptr && *value != '\0') {
                return std::strcmp(value, "0") != 0;
            }
            // A loaded loop runtime needs its prompt-frontier checkpoint to survive merged
            // prefill: otherwise the near-tail capture that a multi-lane C2/C4 policy folds away
            // leaves every repeat a cold prefill, and the repeated loop state/KV allocations can
            // exhaust the runtime (27B C2 T4: "bad allocation" on the third T4 request).
            const auto& adapter = ninfer::loop::loop_adapter();
            return adapter.loaded() && !ninfer::loop::loop_adapter_bypass() &&
                   adapter.active_passes >= 2;
        }();
        if (merging && !keep_tail_capture) {
            // Folding exists to let a merged pass carry a request that ALSO wants a checkpoint near
            // the prompt end. A single-message chat prompt whose ONLY capture group is the
            // template's near-tail recovery replan (the prompt-frontier group is not added when a
            // rewrite_checkpoint exists) must keep that capture: erasing it leaves capture_groups
            // empty, so no capture record is ever published, LMCache stays empty and every
            // growing agent turn re-prefills the whole 50k-60k prompt (cache 0%, TTFT 24-27 s).
            // Only fold when another (prompt-frontier or non-near-tail) capture remains.
            const bool has_other_capture = std::any_of(
                base->capture_groups.begin(), base->capture_groups.end(), [&](const auto& group) {
                    return group.frontier >= base->summary.prompt_tokens ||
                           base->summary.prompt_tokens - group.frontier >= kMergeTailFoldTokens;
                });
            if (has_other_capture) {
                const auto before = base->capture_groups.size();
                std::erase_if(base->capture_groups, [&](const auto& group) {
                    return group.frontier < base->summary.prompt_tokens &&
                           base->summary.prompt_tokens - group.frontier < kMergeTailFoldTokens;
                });
                if (std::getenv("NINFER_PREFILL_BATCH") != nullptr) {
                    std::fprintf(stderr, "[capture-fold] prompt=%u groups %zu -> %zu\n",
                                 base->summary.prompt_tokens, before, base->capture_groups.size());
                    std::fflush(stderr);
                }
            } else if (!base->capture_groups.empty() &&
                       std::getenv("NINFER_PREFILL_BATCH") != nullptr) {
                std::fprintf(stderr,
                             "[capture-fold] prompt=%u kept sole near-tail capture f=%u\n",
                             base->summary.prompt_tokens, base->capture_groups.front().frontier);
                std::fflush(stderr);
            }
        } else if (!keep_tail_capture && std::getenv("NINFER_PREFILL_BATCH") != nullptr) {
            std::fprintf(stderr, "[capture-fold] merging OFF for prompt=%u\n",
                         base->summary.prompt_tokens);
            std::fflush(stderr);
        }
        capture_group_probe("after-fold");
    }
    // The model's request boundary: one accepted request is about to generate. This is the event the
    // freeze policy may act on (thaw_on_request, controller-owned); the call carries no decision, so
    // a deployment that never set the policy pays nothing but a mutex walk over empty state.
    if (request_boundary) { execution::note_expert_request_begin(); }
    return RequestBasePlan(std::move(base));
}

RequestBasePlan ProgramImpl::replan_request_for_loop(
    const RequestBasePlan& base, const runtime::ResolvedExecutionOptions& options) {
    if (!base.impl_ || !base.impl_->prompt) {
        throw std::logic_error("replan: the existing request plan has no prepared prompt");
    }
    PreparedPromptData prompt = *base.impl_->prompt;
    // Replanning an already admitted request for a loop-generation change is not a new client
    // request boundary. Firing the freeze policy here would thaw/park exactly the requests the
    // switch is rebasing (and reset residency progress) as a side effect of a metadata rebuild.
    return plan_request(std::move(prompt), options, false);
}

std::uint32_t ProgramImpl::initial_mtp_extent(const RequestBasePlanImpl& base) const {
    const auto prompt = base.summary.prompt_tokens;
    return speculative_backend == SpeculativeBackend::Mtp
               ? std::min({draft_window,
                           base.summary.effective_output_tokens > 1
                               ? base.summary.effective_output_tokens - 2U
                               : 0U,
                           capacity > prompt ? capacity - prompt - 1U : 0U})
               : 0U;
}

UnitDemand ProgramImpl::prefill_unit(std::uint32_t prompt, std::uint32_t cursor,
                                     std::uint32_t mtp_extent) const {
    UnitDemand demand{.kind = ExecutionUnitKind::Prefill};
    demand.main_frontier    = std::min(prompt, cursor + prefill_chunk);
    demand.backend_frontier = backend_kv_cache() ? demand.main_frontier : 0;
    if (speculative_backend == SpeculativeBackend::Mtp && demand.main_frontier == prompt &&
        mtp_extent != 0) {
        demand.backend_frontier = std::min(capacity, prompt + mtp_extent - 1U);
    }
    return demand;
}

UnitDemand ProgramImpl::next_unit(const SequenceState& sequence, const RequestControl& request,
                                  ExecutionUnitKind kind, std::uint32_t tokens) const {
    UnitDemand demand{.kind = kind, .tokens = tokens};
    const auto frontier = sequence.execution_frontier;
    switch (kind) {
    case ExecutionUnitKind::Prefill: {
        if (request.lifecycle != Lifecycle::Prefilling || !request.prefill) {
            throw std::logic_error("prefill demand requires a prefill cursor");
        }
        const auto& staged = *request.prefill;
        return prefill_unit(staged.prompt_tokens, staged.cursor, staged.initial_mtp_extent);
    }
    case ExecutionUnitKind::Replay:
        if (request.lifecycle != Lifecycle::Replaying) {
            throw std::logic_error("request is not replaying");
        }
        demand.main_frontier =
            std::min(request.replay_target, request.replay_cursor + prefill_chunk);
        demand.backend_frontier = backend_kv_cache() ? demand.main_frontier : 0;
        break;
    case ExecutionUnitKind::Decode: {
        if (request.lifecycle != Lifecycle::Active || tokens == 0 || frontier >= capacity) {
            throw std::logic_error("decode demand requires an active token and output budget");
        }
        const auto available    = std::min(tokens - 1U, capacity - frontier - 1U);
        const auto extent       = speculative_backend == SpeculativeBackend::None
                                      ? 0U
                                      : std::min({available, draft_window,
                                            speculative_backend == SpeculativeBackend::Mtp
                                                      ? sequence.mtp_draft_count
                                                      : draft_window});
        demand.main_frontier    = frontier + extent + 1U;
        demand.backend_frontier = speculative_backend == SpeculativeBackend::Mtp
                                      ? std::min(capacity, frontier + extent + draft_window)
                                  : speculative_backend == SpeculativeBackend::DFlash
                                      ? demand.main_frontier
                                      : 0U;
        break;
    }
    case ExecutionUnitKind::Control:
        if (request.lifecycle != Lifecycle::Active || tokens == 0 || tokens > capacity - frontier) {
            throw std::logic_error("control demand is outside the available context");
        }
        demand.main_frontier    = frontier + tokens;
        demand.backend_frontier = backend_kv_cache() ? demand.main_frontier : 0;
        break;
    case ExecutionUnitKind::Normalize:
        demand.main_frontier    = sequence.text_kv_valid;
        demand.backend_frontier = backend_kv_cache() ? frontier : 0;
        break;
    }
    return demand;
}

runtime::ResourceReservation ProgramImpl::reserve_units(std::span<const ExecutionUnit> units) {
    std::array<UnitDemand, kMaximumConcurrency> demands{};
    std::array<UnitDemand, kMaximumConcurrency> coverage{};
    std::array<std::uint32_t, kMaximumConcurrency> old_main{}, old_backend{};
    std::array<bool, kMaximumConcurrency> seen{};
    std::uint64_t main_needed = 0, backend_needed = 0;
    for (std::size_t index = 0; index < units.size(); ++index) {
        const auto& unit = units[index];
        if (!valid_sequence(unit.sequence)) {
            throw std::logic_error("execution unit has a stale lane");
        }
        const auto lane = ContractAccess::lane(unit.sequence).value;
        if (seen[lane]) { throw std::logic_error("duplicate lane in unit reservation"); }
        seen[lane]        = true;
        auto& request     = requests[lane];
        const auto& state = active_sequence(lane);
        demands[lane]     = next_unit(state, request, unit.kind, unit.tokens);
        coverage[lane]    = request.recovery ? request.recovery->coverage : demands[lane];
        if (demands[lane].main_frontier > coverage[lane].main_frontier ||
            demands[lane].backend_frontier > coverage[lane].backend_frontier) {
            throw std::logic_error("execution exceeds the retained recovery capacity");
        }
        if (request.permit) {
            if (request.permit->kind != unit.kind || request.permit->tokens != unit.tokens ||
                request.permit->main_frontier != demands[lane].main_frontier ||
                request.permit->backend_frontier != demands[lane].backend_frontier) {
                throw std::logic_error("an existing execution permit cannot be replaced");
            }
            continue;
        }
        // A runtime KV shrink (13.4) lowers the per-address page bound below the construction
        // geometry, so a frontier the token capacity still allows can be unmappable now. Growth
        // would throw "KV unit exceeds address capacity" out of growth_pages_for_tokens(), and that
        // throw escapes a bind straight into the worker round, where it fails EVERY lane and
        // stops the engine. Report the same fact as a capacity shortage instead: the request is
        // refused admission (or paused/replayed) like any other capacity refusal.
        if (!text_kv_addresses->fits_tokens(coverage[lane].main_frontier)) {
            return {.reserved = false,
                    .shortage = {.main_kv_pages = text_kv_addresses->pages_missing_for_tokens(
                                     coverage[lane].main_frontier),
                                 .backend_kv_pages = 0}};
        }
        if (state.kv->backend && backend_kv_addresses &&
            !backend_kv_addresses->fits_tokens(coverage[lane].backend_frontier)) {
            return {.reserved = false,
                    .shortage = {.main_kv_pages = 0,
                                 .backend_kv_pages = backend_kv_addresses->pages_missing_for_tokens(
                                     coverage[lane].backend_frontier)}};
        }
        const auto main = text_kv_addresses->growth_pages_for_tokens(state.kv->text,
                                                                     coverage[lane].main_frontier);
        old_main[lane]  = text_kv_addresses->reserved_growth_pages(state.kv->text);
        main_needed += main > old_main[lane] ? main - old_main[lane] : 0;
        if (state.kv->backend) {
            const auto backend = backend_kv_addresses->growth_pages_for_tokens(
                *state.kv->backend, coverage[lane].backend_frontier);
            old_backend[lane] = backend_kv_addresses->reserved_growth_pages(*state.kv->backend);
            backend_needed += backend > old_backend[lane] ? backend - old_backend[lane] : 0;
        }
    }
    const auto main_available = text_kv_pages->physical_pool().available_pages();
    const auto backend_available =
        backend_kv_pages ? backend_kv_pages->physical_pool().available_pages() : 0;
    if (main_needed > main_available || backend_needed > backend_available) {
        return {.reserved = false,
                .shortage = {.main_kv_pages = static_cast<std::uint32_t>(
                                 main_needed > main_available ? main_needed - main_available : 0),
                             .backend_kv_pages =
                                 static_cast<std::uint32_t>(backend_needed > backend_available
                                                                ? backend_needed - backend_available
                                                                : 0)}};
    }
    std::array<bool, kMaximumConcurrency> added{};
    std::array<std::vector<std::uint32_t>, kMaximumConcurrency> old_pass_growth{};
    try {
        for (const auto& unit : units) {
            const auto lane = ContractAccess::lane(unit.sequence).value;
            if (requests[lane].permit) { continue; }
            auto& state = active_sequence(lane);
            added[lane] = true;
            text_kv_addresses->reserve_growth(state.kv->text,
                                              text_kv_addresses->growth_pages_for_tokens(
                                                  state.kv->text, coverage[lane].main_frontier));
            std::vector<std::uint32_t> pass_old;
            for (const auto pass_handle : state.kv->loop_passes) {
                if (!text_kv_addresses->valid(pass_handle)) { continue; }
                pass_old.push_back(text_kv_addresses->reserved_growth_pages(pass_handle));
            }
            old_pass_growth[lane] = std::move(pass_old);
            for (const auto pass_handle : state.kv->loop_passes) {
                if (!text_kv_addresses->valid(pass_handle)) { continue; }
                text_kv_addresses->reserve_growth(
                    pass_handle, text_kv_addresses->growth_pages_for_tokens(
                                     pass_handle, coverage[lane].main_frontier));
            }
            if (state.kv->backend) {
                backend_kv_addresses->reserve_growth(
                    *state.kv->backend, backend_kv_addresses->growth_pages_for_tokens(
                                            *state.kv->backend, coverage[lane].backend_frontier));
            }
            requests[lane].permit = demands[lane];
        }
    } catch (...) {
        for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) {
            if (!added[lane]) { continue; }
            auto& state = active_sequence(lane);
            text_kv_addresses->reserve_growth(state.kv->text, old_main[lane]);
            std::size_t pass_index = 0;
            for (const auto pass_handle : state.kv->loop_passes) {
                if (!text_kv_addresses->valid(pass_handle)) { continue; }
                const auto restore = pass_index < old_pass_growth[lane].size()
                                         ? old_pass_growth[lane][pass_index]
                                         : 0U;
                text_kv_addresses->reserve_growth(pass_handle, restore);
                ++pass_index;
            }
            if (state.kv->backend) {
                backend_kv_addresses->reserve_growth(*state.kv->backend, old_backend[lane]);
            }
            requests[lane].permit.reset();
        }
        throw;
    }
    return {.reserved = true};
}

void ProgramImpl::release_units(std::span<const SequenceHandle> handles) noexcept {
    for (const auto handle : handles) {
        if (!valid_sequence(handle)) { continue; }
        settle_unit(ContractAccess::lane(handle).value);
    }
}

void ProgramImpl::require_unit(std::uint32_t lane, ExecutionUnitKind kind,
                               std::uint32_t tokens) const {
    if (!requests[lane].permit || requests[lane].permit->kind != kind ||
        requests[lane].permit->tokens != tokens) {
        throw std::logic_error("execution does not match its reserved unit");
    }
}

void ProgramImpl::settle_unit(std::uint32_t lane) noexcept {
    auto& state   = sequences[lane];
    auto& request = requests[lane];
    if (request.recovery && request.lifecycle != Lifecycle::Replaying &&
        request.lifecycle != Lifecycle::Pending &&
        (request.lifecycle == Lifecycle::Finishable ||
         state.execution_frontier > request.recovery->frontier ||
         state.ledger.size() > request.recovery->ledger_tokens ||
         (request.prefill && request.prefill->cursor > request.recovery->frontier))) {
        request.recovery.reset();
    }
    if (state.kv) {
        try {
            text_kv_addresses->settle_growth(
                state.kv->text, state.text_kv_valid,
                request.recovery ? request.recovery->coverage.main_frontier : 0);
            for (const auto pass_handle : state.kv->loop_passes) {
                if (!text_kv_addresses->valid(pass_handle)) { continue; }
                text_kv_addresses->settle_growth(
                    pass_handle, state.text_kv_valid,
                    request.recovery ? request.recovery->coverage.main_frontier : 0);
            }
            if (state.kv->backend) {
                backend_kv_addresses->settle_growth(
                    *state.kv->backend, backend_kv_valid(state),
                    request.recovery ? request.recovery->coverage.backend_frontier : 0);
            }
        } catch (...) { std::terminate(); }
    }
    request.permit.reset();
}
} // namespace ninfer::models::text_arch::detail
