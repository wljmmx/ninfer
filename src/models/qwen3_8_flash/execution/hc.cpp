// The four-stream residual: expand the embedding once, fold each block's normalized view to a
// single stream, mix through the rank-`lowrank` pair and inject the block's product back into the
// four streams. This is the family's own execution path - a Qwen3.5 artifact has one residual
// stream and never enters it - so it lives beside the family's identity rather than in the shared
// text engine. The declarations stay on `TextContext` because every pass publishes these roots;
// only the bodies are the family's.
#include "models/common/text_arch/execution/text.h"

#include "models/common/text_arch/execution/diagnostics.h"
#include "models/common/text_arch/execution/prefill_last_layer_prune.h"
#include "models/common/text_arch/execution/verify_probe.h"
#include "models/common/text_arch/execution/workspace.h"
#include "ninfer/ops/gated_residual.h"
#include "ninfer/ops/rmsnorm.h"
#include "ops/gated_residual/wide_pair.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace ninfer::models::text_arch::execution {

namespace {
// One env switch for the P1 experiment; the default execution is untouched.
bool hc_fused_enabled() {
    static const bool enabled = std::getenv("NINFER_HC_FUSED") != nullptr;
    return enabled;
}

// Opt-in wide BF16-TC pair (T=9..24; NG4 T=25..32). Default OFF: the policy reads its env
// switches on every call, so without NINFER_HC_BF16TC this is false and nothing changes.
bool hc_wide_eligible(std::int32_t tokens) {
    const auto& geometry = ops::detail::hc::hc_geometry();
    return ops::detail::hc::wide_policy::eligible(tokens, geometry.width, geometry.rank);
}
} // namespace

void TextContext::hc_stem(Tensor& embedding, std::int32_t tokens) {
    const auto& hc = config_.hc.value();
    // The stream width the artifact states, so a plan built from a different one is refused here
    // rather than by a silent shape mismatch three ops later.
    if (hc.count != 4 || hc.stream_width(config_.hidden_size) != 4 * config_.hidden_size) {
        throw std::invalid_argument("Qwen4Exp hyper-connection requires four residual streams of "
                                    "the hidden width");
    }
    const auto roots = workspace::text_hc_roots(work_, config_, tokens);
    hc_              = roots;
    hc_fused_pending_ = false;
    // A new pass: the dump step index restarts so every stage of this pass names its own file.
    verify_dump_step() = 0;
    // The four-stream stem is the first place the artifact's embedding meets the model, so a dump
    // here is the cheapest check of the gather (ids, dtype, row width) against the GGUF's own decode.
    verify_dump("stem-embedding", embedding, dimension(config_.hidden_size),
                static_cast<std::int32_t>(embedding.nb[1]), tokens, 0, ctx_.stream);
    const auto width = dimension(config_.hidden_size), streams = dimension(hc.count);
    Tensor weight    = parameters_.text.layers.front().input_norm.view({width, streams});
    Tensor residual  = hc_.residual.view({width, streams, tokens});
    Tensor normed    = hc_.normalized.view({width, streams, tokens});
    // The residual starts as the embedding, stream-replicated and stream-normed exactly once.
    ops::hc_expand_norm(embedding, weight, config_.rms_norm_eps, residual, normed,
                        ctx_.execution_view());
}

void TextContext::hc_mix_into(const HcParameters& weights, std::int32_t tokens) {
    // Opt-in wide BF16-TC pair: only when the pending fold was created for this same token
    // count and the caller holds the compact BF16 pair. T=1 is never wide-eligible, so the
    // existing one-column fast path below is unaffected.
    if (hc_fused_pending_ && hc_pending_tokens_ == tokens && weights.compact() &&
        hc_pending_product_.data != nullptr && hc_wide_eligible(tokens)) {
        const auto width   = dimension(config_.hidden_size);
        const auto streams = dimension(config_.hc->count);
        Tensor residual    = hc_.residual.view({width, streams, tokens});
        Tensor normed      = hc_.normalized.view({width, streams, tokens});
        Tensor norm_weight = hc_pending_norm_.view({width, streams});
        const ops::HcMixWeights mix_weights{*weights.down_fused, weights.up};
        if (ops::detail::hc::hc_fused_pair_wide(
                residual, hc_pending_product_, hc_.injection, norm_weight, config_.rms_norm_eps,
                mix_weights, work_, residual, normed, hc_.input, hc_.injection,
                ctx_.execution_view())) {
            hc_fused_pending_ = false;
            const int step = verify_dump_step()++;
            verify_dump("hc-normalized", hc_.normalized, width * streams,
                        static_cast<std::int32_t>(hc_.normalized.nb[1]), tokens, step,
                        ctx_.stream);
            verify_dump("hc-input", hc_.input, width,
                        static_cast<std::int32_t>(hc_.input.nb[1]), tokens, step, ctx_.stream);
            nan_probe_tensor("hc-mix-pre", hc_.input, 300, ctx_.stream);
            return;
        }
        // The wide pair declined (e.g. NG4 dynamic shared memory opt-in unavailable) without
        // touching any output; fall through to the pending flush + unfused hc_mix below.
    }
    if (hc_fused_enabled() && hc_fused_pending_ && tokens == 1 && weights.compact() &&
        hc_pending_product_.data != nullptr) {
        const auto width   = dimension(config_.hidden_size);
        const auto streams = dimension(config_.hc->count);
        Tensor residual    = hc_.residual.view({width, streams, tokens});
        Tensor normed      = hc_.normalized.view({width, streams, tokens});
        Tensor norm_weight = hc_pending_norm_.view({width, streams});
        const ops::HcMixWeights mix_weights{*weights.down_fused, weights.up};
        ops::hc_fused_pair(residual, hc_pending_product_, hc_.injection, norm_weight,
                           config_.rms_norm_eps, mix_weights, work_, residual, normed, hc_.input,
                           hc_.injection, ctx_.execution_view());
        hc_fused_pending_ = false;
        const int step = verify_dump_step()++;
        verify_dump("hc-normalized", hc_.normalized, width * streams,
                    static_cast<std::int32_t>(hc_.normalized.nb[1]), tokens, step, ctx_.stream);
        verify_dump("hc-input", hc_.input, width,
                    static_cast<std::int32_t>(hc_.input.nb[1]), tokens, step, ctx_.stream);
        nan_probe_tensor("hc-mix-pre", hc_.input, 300, ctx_.stream);
        return;
    }
    if (hc_fused_pending_) hc_flush_pending();
    const auto normalized = hc_.normalized.view({dimension(config_.hidden_size),
                                                 dimension(config_.hc->count), tokens});
    // Produces the block's single-stream input and the four coefficients its correction applies.
    nan_probe_tensor("hc-mix-pre", hc_.input, 300, ctx_.stream);
    nan_probe_tensor("hc-normed", hc_.normalized, 400, ctx_.stream);
    // Both dumps of this mix carry the same step, so the input below is provably the mix of the
    // normalized above rather than of some other call that happened to reuse the buffer.
    const int step = verify_dump_step()++;
    verify_dump("hc-normalized", hc_.normalized,
                dimension(config_.hidden_size) * dimension(config_.hc->count),
                static_cast<std::int32_t>(hc_.normalized.nb[1]), tokens, step, ctx_.stream);
    hc_mix(normalized, weights.block_form(), work_, hc_.input, hc_.injection,
           ctx_.execution_view());
    verify_dump("hc-input", hc_.input, dimension(config_.hidden_size),
                static_cast<std::int32_t>(hc_.input.nb[1]), tokens, step, ctx_.stream);
    nan_probe_tensor("hc-mix-out", hc_.input, 200, ctx_.stream);
}

void TextContext::hc_combine(const Tensor& product, const Tensor& norm_weight,
                             std::int32_t tokens) {
    // Opt-in wide window: defer the pair whenever the wide policy accepts this column count
    // (T=9..24, or 25..32 with NG4). It also applies to MTP verify frames (mtp_ != nullptr).
    // hc_flush_pending() views the pending rectangle with hc_pending_tokens_, so a pending that
    // never meets a compact hc_mix_into still flushes through hc_combine_norm unchanged.
    const bool wide_pending = hc_wide_eligible(tokens);
    if ((hc_fused_enabled() && mtp_ == nullptr && tokens == 1) || wide_pending) {
        if (hc_fused_pending_) hc_flush_pending();
        hc_pending_product_ = product;
        hc_pending_norm_    = norm_weight;
        hc_pending_tokens_  = tokens;
        hc_fused_pending_   = true;
        return;
    }
    if (hc_fused_pending_) hc_flush_pending();
    const auto width   = dimension(config_.hidden_size);
    const auto streams = dimension(config_.hc->count);
    Tensor residual    = hc_.residual.view({width, streams, tokens});
    Tensor normed      = hc_.normalized.view({width, streams, tokens});
    const auto weight  = norm_weight.view({width, streams});
    // residual += injection * product, then the grouped norm of the result for the next block.
    // The residual aliases itself in place, which the Op admits exactly.
    // Ledger 207: targeted dump around the failing token (31 = chunk-1 on the CH=32 arm). Prints the
    // two operands and the result at tokens 30..34 so the arms can be compared value by value.
    if (std::getenv("NINFER_HC_DUMP") != nullptr) {
        const int T = tokens;
        // Ledger 208: the layout the kernel assumes vs the one the tensor actually has. norm.cuh
        // addresses `base = row * kPairs` (row = stream*tokens + token) which only works when the
        // width is the contiguous axis; the view below carries its own nb, so print both.
        std::fprintf(stderr,
                     "[hc-layout] view ne=[%d,%d,%d] nb=[%lld,%lld,%lld] | raw ne=[%d,%d,%d] "
                     "nb=[%lld,%lld,%lld]\n",
                     residual.ne[0], residual.ne[1], residual.ne[2],
                     static_cast<long long>(residual.nb[0]),
                     static_cast<long long>(residual.nb[1]),
                     static_cast<long long>(residual.nb[2]), hc_.residual.ne[0],
                     hc_.residual.ne[1], hc_.residual.ne[2],
                     static_cast<long long>(hc_.residual.nb[0]),
                     static_cast<long long>(hc_.residual.nb[1]),
                     static_cast<long long>(hc_.residual.nb[2]));
        std::fflush(stderr);
        const std::size_t pn = std::size_t(width) * std::size_t(T);
        const std::size_t rn = std::size_t(width) * std::size_t(streams) * std::size_t(T);
        std::vector<__nv_bfloat16> hp(pn), hr(rn);
        cudaMemcpy(hp.data(), product.data, pn * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);
        cudaMemcpy(hr.data(), residual.data, rn * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);
        for (int f = 0; f < 4; ++f) {
            for (int t = 30; t <= 34 && t < T; ++t) {
                const auto prod = __bfloat162float(hp[std::size_t(t) * width + f]);
                const auto res0 =
                    __bfloat162float(hr[std::size_t(f) * streams * T + std::size_t(t)]);
                std::fprintf(stderr, "[hc-dump] f=%d t=%d prod=%.7g res_s0=%.7g\n", f, t,
                             double(prod), double(res0));
            }
        }
        // Ledger 210: scan the whole row at token 31 and report the FIRST non-finite feature of each
        // operand. layer_index is a per-process call counter (hc_combine has no layer argument), which
        // is enough to tell which stack position first carries the nan.
        {
            static int hc_call = 0;
            const int layer_index = hc_call++;
            const int t = 31 < T ? 31 : T - 1;
            int bad_prod = -1, bad_res = -1, bad_stream = -1;
            for (int f = 0; f < width; ++f) {
                if (bad_prod < 0 &&
                    !std::isfinite(__bfloat162float(hp[std::size_t(t) * width + f]))) {
                    bad_prod = f;
                }
                for (int s = 0; s < streams; ++s) {
                    if (bad_res < 0 &&
                        !std::isfinite(__bfloat162float(
                            hr[std::size_t(f) * streams * T + std::size_t(s) * T + std::size_t(t)]))) {
                        bad_res    = f;
                        bad_stream = s;
                    }
                }
            }
            std::fprintf(stderr,
                         "[hc-scan] call=%d t=%d bad_prod_feature=%d bad_res_feature=%d stream=%d\n",
                         layer_index, t, bad_prod, bad_res, bad_stream);
            std::fflush(stderr);
        }
        std::fflush(stderr);
    }
    ops::hc_combine_norm(residual, product, hc_.injection, weight, config_.rms_norm_eps, residual,
                         normed, ctx_.execution_view());
    // `normed` is the next block's input, so a per-layer dump of it walks the whole stack: the first
    // layer whose column cosine against a known-good artifact collapses is where a numeric defect
    // starts, which no single-op test can say.
    {
        const int step = verify_dump_step()++;
        verify_dump("layer-normed", normed, dimension(config_.hidden_size),
                    static_cast<std::int32_t>(normed.nb[1]), tokens, step, ctx_.stream);
    }
}

void TextContext::hc_flush_pending() {
    if (!hc_fused_pending_) return;
    hc_fused_pending_ = false;
    const auto width   = dimension(config_.hidden_size);
    const auto streams = dimension(config_.hc->count);
    Tensor residual    = hc_.residual.view({width, streams, hc_pending_tokens_});
    Tensor normed      = hc_.normalized.view({width, streams, hc_pending_tokens_});
    Tensor norm_weight = hc_pending_norm_.view({width, streams});
    ops::hc_combine_norm(residual, hc_pending_product_, hc_.injection, norm_weight,
                         config_.rms_norm_eps, residual, normed, ctx_.execution_view());
}

void TextContext::hc_tap_publish(std::size_t layer, std::int32_t tokens) {
    hc_flush_pending();
    const auto width   = dimension(config_.hidden_size);
    const auto streams = dimension(config_.hc->count);
    // Qwen4-generation DFlash2 packs tap the NEXT layer's block input (upstream core/tap_plan.hpp:
    // Style::BlockInput maps a requested layer r to the block input of layer r + 1 - the tensor the
    // next block's attention consumes, after its hyper-connection mix). At the end of layer r
    // `hc_.normalized` already holds that next block's per-stream input: hc_combine re-normalized the
    // updated residual with the next block's input norm. Folding it through the next block's own
    // rank pair reproduces the mix the next layer would compute, without waiting for it.
    const auto& draft = parameters_.model.config().draft;
    // task-29 P2: the DFlash2 sink only reads its target layers (Qwen4: 19/23/27/31/35). The old
    // path folded the other 35 of 40 layers through a rank pair into hc_.input although
    // capture_layer returns immediately for them, so the result had no reader. Keep the pending
    // combine flush above (the next hc_mix_into / final_hidden owns it) and skip the dead fold.
    if (!draft ||
        !prefill_tap_reads_layer(std::span<const std::uint32_t>(draft->target_layer_ids),
                                 static_cast<std::int32_t>(layer))) {
        return;
    }
    // A/B knob for the pack-native drafter's tap source. The Qwen4-generation DFlash2 pack is
    // documented to read the NEXT block's input (after its HC mix and per-stream norm), which is the
    // default below. NINFER_DFLASH2_TAP_STYLE=output forces the legacy output-style fold (the block's
    // completed post-FFN residual through a rank pair) so the two sources can be compared on one
    // artifact without rebuilding. "input"/"next" pick the pair the legacy fold runs through.
    const char* tap_style = std::getenv("NINFER_DFLASH2_TAP_STYLE");
    const bool force_legacy =
        tap_style != nullptr &&
        (std::strcmp(tap_style, "output") == 0 || std::strcmp(tap_style, "residual") == 0 ||
         std::strcmp(tap_style, "input") == 0 || std::strcmp(tap_style, "next") == 0);
    if (!force_legacy && draft && draft->block_input_taps && layer + 1 < parameters_.text.layers.size() &&
        std::find(draft->target_layer_ids.begin(), draft->target_layer_ids.end(), layer) !=
            draft->target_layer_ids.end()) {
        const auto& next = parameters_.text.layers[layer + 1];
        if (!next.input_hc) {
            throw std::invalid_argument(
                "a block-input tap needs the next block's hyper-connection correction");
        }
        hc_mix(hc_.normalized.view({width, streams, tokens}), next.input_hc->block_form(), work_,
               hc_.input, hc_.injection, ctx_.execution_view());
        return;
    }
    // What a one-stream target hands its drafter is the block's raw residual, not the normalized
    // view its own attention consumes, and not the same view taken before the FFN add. The
    // four-stream family has no single residual, so the fold stands in for it: a block's rank pair
    // over the post-FFN residual, unmixed with any norm. Measured on v5_e2, folding the
    // normalized view instead costs the drafter's first-token agreement 43.5 of 100 rounds against
    // this view's 69.2 (k=4), and the pre-FFN view lands at 52.3.
    //
    // Which of the block's two pairs folds is not decided by the model: the pair names which
    // branch's input the fold is for, and the tap is neither branch. NINFER_DFLASH2_TAP_PAIR picks
    // between the block's own post-attention pair (default), its attention pair, and the next
    // block's attention pair, so one artifact can A/B them.
    const auto& block = parameters_.text.layers[layer];
    const HcParameters* tap_weights = &*block.post_attention_hc;
    if (const char* pair = std::getenv("NINFER_DFLASH2_TAP_PAIR"); pair != nullptr) {
        const std::string named(pair);
        if (named == "input") {
            tap_weights = &*block.input_hc;
        } else if (named == "next" && layer + 1 < parameters_.text.layers.size()) {
            tap_weights = &*parameters_.text.layers[layer + 1].input_hc;
        }
    }
    hc_mix(hc_.residual.view({width, streams, tokens}), tap_weights->block_form(), work_,
           hc_.input, hc_.injection, ctx_.execution_view());
}

void TextContext::final_hidden(Tensor& x, Tensor& out, std::int32_t tokens) {
    if (hc_fused_pending_) hc_flush_pending();
    if (!hc_enabled()) {
        ops::rmsnorm(x, *final_norm_, config_.rms_norm_eps, true, out, ctx_.stream);
        return;
    }
    const auto& weights = *final_hc_;
    hc_mix(hc_.normalized.view({dimension(config_.hidden_size),
                                dimension(config_.hc->count), tokens}),
           weights.final_form(), work_, out, ctx_.execution_view());
    // The head's own input per rectangle column. Every mixer output on this pass measured healthy,
    // so if this fold is flat for the columns after the anchor the collapse is here, before the
    // projection, and not in any layer.
    if (tokens > 1 && tokens <= 16) {
        verify_column_probe("final-fold", out, dimension(config_.hidden_size),
                            static_cast<std::int32_t>(out.nb[1]), tokens, tokens, ctx_.stream);
    }
}

} // namespace ninfer::models::text_arch::execution
