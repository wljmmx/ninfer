#pragma once

#include "core/arena.h"
#include "models/common/ple.h"
#include "models/common/text_arch/model.h"
#include "ninfer/ops/gated_residual.h"
#include "ninfer/ops/moe.h"
#include "ninfer/ops/weight_input.h"

#include <array>
#include <functional>
#include <memory>
#include <limits>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

namespace ninfer::models::text_arch::execution {

using LinearParameters = ops::SingleProjectionWeight;

[[nodiscard]] inline std::int32_t dimension(std::uint64_t value) {
    if (value > std::uint64_t(std::numeric_limits<std::int32_t>::max())) {
        throw std::overflow_error("model dimension exceeds the Tensor integer domain");
    }
    return static_cast<std::int32_t>(value);
}

// Which matrix of a routed layer a bank names.
enum class ExpertBankRole { GateUp, Gate, Up, Down };

// The routed experts of one layer as their artifact stores them.
//
// qwen3_5 keeps gate and up adjacent inside one parent, so expert e owns rows [e*2I, (e+1)*2I) of
// that matrix (gate rows first, then up rows). Qwen4Exp keeps three independent banks, so expert e
// owns rows [e*I, (e+1)*I) of gate, the same block of up, and rows [e*H, (e+1)*H) of down.
//
// The form is read off the parents, never assumed: a bank whose rows match neither form is refused
// under its logical parameter name. `block()` is the only way to address one expert, so a caller
// can never quietly read the neighbouring expert's rows.
class ExpertBankDescription {
public:
    [[nodiscard]] static ExpertBankDescription
    from_bindings(const WeightView& gate, const WeightView& up, const WeightView& down,
                  std::uint32_t count, std::uint64_t intermediate, std::string parameter);
    [[nodiscard]] static ExpertBankDescription fused(const WeightView& gate, const WeightView& up,
                                                     const WeightView& down, std::uint32_t count,
                                                     std::uint64_t intermediate,
                                                     std::string parameter);
    [[nodiscard]] static ExpertBankDescription separate(const WeightView& gate, const WeightView& up,
                                                        const WeightView& down, std::uint32_t count,
                                                        std::uint64_t intermediate,
                                                        std::string parameter);

    [[nodiscard]] bool fused_form() const noexcept { return fused_; }
    // False when one object holds one expert: the same rows, but no bank-wide parent to view.
    [[nodiscard]] bool whole_bank() const noexcept { return whole_bank_; }
    [[nodiscard]] std::uint32_t count() const noexcept { return count_; }
    [[nodiscard]] std::uint64_t intermediate() const noexcept { return intermediate_; }
    // Per-expert rows of one bank. GateUp is the fused block width (2I), which no separate bank
    // holds; asking a separate description for that bank is refused by `bank()`.
    [[nodiscard]] std::uint64_t rows(ExpertBankRole role) const;

    // The bank-wide view, one entry per expert in expert order. A role the description does not
    // carry, or a bank whose parent does not hold every expert, is refused by parameter name.
    [[nodiscard]] const WeightBankView& bank(ExpertBankRole role) const;
    // The pointer-free layout of one bank; available even when the parent holds one expert.
    [[nodiscard]] const WeightBankLayout& layout(ExpertBankRole role) const;
    // The row block expert `expert` occupies in `role`.
    [[nodiscard]] WeightBankRegion block(ExpertBankRole role, std::uint32_t expert) const;
    [[nodiscard]] const std::string& parameter() const noexcept { return parameter_; }

private:
    bool fused_          = true;
    bool whole_bank_     = true;
    std::uint32_t count_ = 0;
    std::uint64_t intermediate_ = 0;
    std::uint64_t hidden_       = 0;
    // Where expert 0's block starts in each bank's parent, so a parent may carry a prefix.
    std::uint64_t gate_up_begin_ = 0;
    std::uint64_t gate_begin_    = 0;
    std::uint64_t up_begin_      = 0;
    std::uint64_t down_begin_    = 0;
    std::string parameter_;
    std::optional<WeightBankView> gate_up_, gate_, up_, down_;
};

struct DenseParameters {
    LinearParameters gate_up;
    LinearParameters down;
};

class ExpertStream;

// Qwen4Exp keeps the routed control rows, the shared expert and the three expert banks in their
// own parents instead of the fused matrices qwen3_5 carries. Every field is the artifact's own
// matrix, so nothing here is a re-slice of a neighbour's rows.
struct MoeSplitParameters {
    std::string parameter;               // the expert bank this layer describes, for refusals
    Weight router, shared_score;         // BF16 [E,H] and [1,H]
    LinearParameters shared_gate, shared_up, shared_down;
    ExpertBankDescription experts;
};

// port (sm_89): the bench routed-MoE view of the same artifact tensors. Experts form one affine
// bank per layer (experts/e/gate, experts/e/up interleaved), so the routed kernel reads them
// through a WeightBankView instead of one parent per expert.
struct RoutedMoeParameters {
    ops::MoeProfile profile;
    Weight control;            // BF16 [E+1,H]: router rows, then the shared logit
    ops::SwiGLUWeights shared; // fused gate_up [2I,H] plus down [H,I]
    ops::CudaSwiGLUExperts routed;
    // port (sm_89): non-null when the experts stream from the artifact instead of being resident.
    std::shared_ptr<ExpertStream> stream;
    // port (sm_89): keeps the split form's control rows alive. Qwen4Exp stores the router [E,H]
    // and the shared logit [1,H] in two parents, while the routing op reads one [E+1,H] matrix;
    // preparation copies the two into this device allocation and `control` points into it. Null on
    // the fused form, whose control rows are one contiguous region of the artifact.
    std::shared_ptr<void> control_rows;
    // Non-null when the artifact keeps those matrices apart (Qwen4Exp). The fused members above
    // then hold nothing, and a caller that needs a fused form asks the accessors below and is
    // refused by name instead of multiplying by an empty matrix.
    std::optional<MoeSplitParameters> split;

    [[nodiscard]] const Weight& fused_control() const;
    [[nodiscard]] const ops::SwiGLUWeights& fused_shared() const;
};

using FfnParameters =
    std::variant<DenseParameters, ops::SparseMoeWeights, RoutedMoeParameters>;

// Qwen4Exp's sparse indexer: two small matrices that score four-token KV blocks before the main
// softmax. The artifact keeps both apart from the mixer's fused parent, so each is its own Linear -
// `query` is [4*128,H] (four index heads), `key` is [128,H] - and both norms are unit-offset
// vectors exactly like the mixer's.
struct IndexerParameters {
    LinearParameters query, key;
    Tensor query_norm, key_norm;
};

struct AttentionParameters {
    ops::ProjectionWeights projection;
    Tensor query_norm, key_norm;
    LinearParameters output;
    // Absent on a plain attention layer; present on every indexed one.
    std::optional<IndexerParameters> indexer;
};

struct GdnParameters {
    ops::ProjectionWeights projection;
    ops::ProjectionWeights control;
    Tensor a_log, dt_bias, convolution, norm;
    LinearParameters output;
};

// Qwen4Exp's low-rank correction around one grouped stream norm. The norm itself is the block's
// input_norm / post_attention_norm (the attention correction's norm is the former, the MoE
// correction's the latter), and the final correction has no injection stream.
//
// Two storage forms exist and the artifact decides which one it carries, never the call site:
//
//  * compact: one BF16 parent holding `down` rows followed by the injection rows (`down_fused`),
//    which is the [kRank+kStreams, H*C] matrix the Op's row-tail schedule reads directly;
//  * groupwise: `down`, `inject` and `up` as q5_g64_fp16 planes in the row-split layout, each with
//    its own scale plane, addressed as separate matrices.
//
// `block_form()`/`final_form()` answer with the variant so every consumer (execution, workspace
// planning) is written once and both artifacts run through the same call.
struct HcParameters {
    Weight down, up;
    std::optional<Weight> inject;
    // Set when `down` and `inject` are two row blocks of one compact parent, in that order.
    std::optional<Weight> down_fused;

    using BlockForm = std::variant<ops::HcSeparateMixWeights, ops::HcMixWeights>;
    using FinalForm = std::variant<ops::HcFinalSeparateMixWeights, ops::HcFinalMixWeights>;

    [[nodiscard]] bool compact() const noexcept { return down_fused.has_value(); }
    [[nodiscard]] BlockForm block_form() const {
        if (down_fused) { return ops::HcMixWeights{*down_fused, up}; }
        return ops::HcSeparateMixWeights{down, *inject, up};
    }
    [[nodiscard]] FinalForm final_form() const {
        if (compact()) { return ops::HcFinalMixWeights{down, up}; }
        return ops::HcFinalSeparateMixWeights{down, up};
    }
};

// One entry point per form, so a consumer never names the storage. Defined in execution/hc_forms.cpp.
void hc_mix(const Tensor& normalized, const HcParameters::BlockForm& weights,
            WorkspaceArena& workspace, Tensor& block_input, Tensor& injection,
            DeviceExecutionView execution);
void hc_mix(const Tensor& normalized, const HcParameters::FinalForm& weights,
            WorkspaceArena& workspace, Tensor& sample_hidden, DeviceExecutionView execution);
[[nodiscard]] std::size_t hc_mix_workspace_capacity_bytes(const HcParameters::BlockForm& weights,
                                                          std::int32_t first, std::int32_t last,
                                                          DeviceExecutionView execution);
[[nodiscard]] std::size_t hc_mix_workspace_capacity_bytes(const HcParameters::FinalForm& weights,
                                                          std::int32_t first, std::int32_t last,
                                                          DeviceExecutionView execution);

// Qwen4Exp's per-block n-gram embedding ("PLE"), in the form the PLE Ops consume.
//
// The artifact keeps the four key blocks and the shared value block in one quantized parent, so
// `projection` is that whole matrix as a single Linear: rows [0,H*C) are the per-stream keys and
// rows [H*C,H*C+H) the value every stream shares. `convolution` is the artifact's [4,D] tap bank
// read as the Op's [D,4] - dimension zero fastest, i.e. channel fastest - which is the same bytes
// in the same order, so no transpose copies it.
struct PleParameters {
    LinearParameters projection;
    Tensor norm_key, norm_query, norm_conv; // BF16 [H,C], unit offset
    Tensor convolution;                     // BF16 [D,4], channel c=d+H*s fastest
};

struct BlockParameters {
    Tensor input_norm, post_attention_norm;
    std::variant<AttentionParameters, GdnParameters> mixer;
    FfnParameters ffn;
    ops::SparseMoeHints projection_prefetch;
    std::optional<HcParameters> input_hc, post_attention_hc;
    // Present on the blocks `ple_layer_ids` names; absent everywhere else, which is what keeps a
    // model without PLE byte-identical to the path before this member existed.
    std::optional<PleParameters> ple;
};

struct TextParameters {
    Weight token_embedding;
    LinearParameters output_head;
    Tensor final_norm;
    std::optional<HcParameters> final_hc;
    std::vector<BlockParameters> layers;
    // The n-gram table's reader, when one exists for this model. It is 28.8 GiB at the supported
    // NF4 encoding and 43.5 GiB at the encoding the current artifact ships, so it is never
    // resident: PleTableSource owns its own read handles and hands out encoded rows. Building one
    // needs an artifact::Reader, which only the load path has; a model whose config declares PLE
    // is refused at startup until that wiring exists rather than running without its embeddings.
    std::shared_ptr<const ple::TableSource> ple_table;
    // The token id the n-gram hash substitutes for missing history. The Program owns the
    // request's stop ids, so it states this when it supplies the table.
    std::int32_t ple_eos = -1;
};

struct MtpProjectionParameters {
    LinearParameters packed;
    // Dense MTP projects K/V and Q/gate independently in its incremental path.
    // MoE MTP uses its existing complete-parent Attention projection.
    std::optional<std::array<LinearParameters, 4>> rows;
};

struct MtpParameters {
    LinearParameters input_projection;
    // The artifact's own split stem (Qwen4Exp): x = fc_hidden(v) + fc_embedding(e). Present when the
    // checkpoint keeps the two matrices apart - and required when the fused [h,2h] geometry has no
    // registered kernel route, which is the 2560-wide case.
    std::optional<LinearParameters> fc_embedding, fc_hidden;
    Tensor embedding_norm, hidden_norm, input_norm, post_attention_norm, final_norm;
    MtpProjectionParameters projection;
    Tensor query_norm, key_norm;
    LinearParameters output;
    // Qwen4Exp's draft layer is an indexed (QSA) block in the source artifact. The loader binds
    // the four indexer matrices through the BlockWeights mixer; expose them to the MTP execution
    // path in the same form text layers use, so the QSA own-KV prototype can project its index
    // query/key without re-reading weights. Null on non-indexed draft layers.
    std::optional<IndexerParameters> indexer;
    FfnParameters ffn;
    LinearParameters output_head;
    // Qwen4Exp's four-stream MTP head. The draft block is an ordinary HC block (its two corrections)
    // and the head folds the four streams with the final correction instead of a final RMSNorm, so
    // `final_norm` above aliases `final_hc/norm` exactly as the text stack's does. Absent on the
    // Qwen3.5 single-stream form, whose fields above keep their original meaning.
    std::optional<HcParameters> input_hc, post_attention_hc, final_hc;
    // The gamma convention of every norm above: `true` = the engine's folded form, so the ops add
    // the unit offset; `false` = raw checkpoint gammas, applied directly. Comes from the artifact's
    // model version through MtpWeights::norm_unit_offset.
    bool norm_unit_offset = true;
};

struct NormParameters {
    Tensor weight, bias;
};

struct VisionBlockParameters {
    NormParameters norm1, norm2;
    LinearParameters qkv;
    Tensor qkv_bias;
    LinearParameters output, fc1, fc2;
    Tensor output_bias, fc1_bias, fc2_bias;
};

struct VisionParameters {
    LinearParameters patch_embedding;
    Tensor patch_embedding_bias, position_embedding;
    std::vector<VisionBlockParameters> layers;
    NormParameters merger_norm;
    LinearParameters merger_fc1, merger_fc2;
    Tensor merger_fc1_bias, merger_fc2_bias;
};

struct DynamicConvParameters {
    Tensor base_kernel;
    LinearParameters kernel_projection;
};

struct DraftBlockParameters {
    Tensor input_norm, post_attention_norm;
    LinearParameters query_key_value, context_key, context_value;
    Tensor query_norm, key_norm;
    LinearParameters output;
    DenseParameters mlp;
    std::optional<DynamicConvParameters> attention_conv, mlp_conv;
};

struct SelectorParameters {
    LinearParameters hidden_projection;
    Tensor predecessor_codebook, successor_codebook;
};

struct DraftParameters {
    LinearParameters feature_projection;
    Tensor context_norm, final_norm;
    std::vector<DraftBlockParameters> layers;
    std::optional<SelectorParameters> selector;
    LinearParameters output_head;
};

struct ProposalParameters {
    LinearParameters head;
    std::optional<Tensor> token_ids;
    std::uint32_t rows = 0;
};

// The PLE table the Process opened while the artifact was open. It is not a weight: the n-gram
// bank is streamed from disk by its own reader, so the Parameters carry the owner rather than a
// device pointer. `eos` is the id the hash substitutes for tokens before a sequence's start.
struct PleTableBinding {
    std::shared_ptr<const ple::TableSource> source;
    std::int32_t eos = -1;
};

// Cold native preparation for the fixed model implementation. This owner is stable before
// startup sizing, execution, or Graph capture; all weight addresses borrow the source Model.
// Shape-dependent kernel selection and scratch remain with the calling implementation and Op.
class Parameters {
public:
    explicit Parameters(const Model& source, PleTableBinding ple = {});
    Parameters(const Parameters&)            = delete;
    Parameters& operator=(const Parameters&) = delete;
    Parameters(Parameters&&)                 = delete;
    Parameters& operator=(Parameters&&)      = delete;

    // Task-58: vision weights are materialized Host-resident and promoted to a private device arena
    // when an image request first needs them. The first caller performs the upload under this
    // mutex and refreshes the vision views; concurrent first-image callers wait for that one
    // upload and then reuse the resident device weights. Text-only requests never call this.
    void ensure_vision_device(DeviceContext& device) const;

    // Task-60: engine-owned reclaim hook called exactly once by the first-image uploader, before
    // the promotion allocates device memory. It must make `need_bytes` plus its safety headroom
    // available (typically by shrinking/evicting the MoE device pool) or throw before allocation.
    using VisionUploadGuard = std::function<void(DeviceContext&, std::size_t)>;
    void set_vision_upload_guard(VisionUploadGuard guard) const;

    const Model& model;
    TextParameters text;
    std::optional<MtpParameters> mtp;
    mutable std::optional<VisionParameters> vision;
    std::optional<DraftParameters> draft;
    std::optional<ProposalParameters> proposal;

private:
    mutable std::mutex vision_device_mutex_;
    mutable bool vision_device_ready_ = false;
    mutable VisionUploadGuard vision_upload_guard_;
    // Task-75: owned mapped-pinned backing for the token-embedding table. It must outlive every
    // Weight pointer copied into `text.token_embedding` (and its MTP/DFlash aliases).
    std::vector<std::unique_ptr<PinnedHostBuffer>> token_embedding_host_buffers_;
};

} // namespace ninfer::models::text_arch::execution
