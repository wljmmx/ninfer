#pragma once

#include "models/load_options.h"
#include "models/registry.h"

#include <array>
#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>
#include <variant>
#include <vector>

namespace ninfer::artifact {
struct Directory;
}

namespace ninfer::models::text_arch {

enum class MixerKind { FullAttention, LinearAttention, IndexedAttention };
enum class DraftAttentionKind { FullAttention, SlidingAttention };
// The activation a linear attention's output gate applies. Qwen3.5 artifacts state none and run the
// rectified gate this engine has always used; a family whose artifacts name `sigmoid` states that in
// its registry identity, and the artifact's own name is checked against it.
enum class GdnGateKind { Silu, Sigmoid };

// An indexed layer is a full-attention mixer whose softmax runs over the indexer's selected KV
// blocks instead of the whole history.
[[nodiscard]] constexpr bool attention_mixer(MixerKind kind) noexcept {
    return kind != MixerKind::LinearAttention;
}

struct AttentionConfig {
    std::uint32_t num_attention_heads = 0;
    std::uint32_t num_key_value_heads = 0;
    std::uint32_t head_dim            = 0;

    [[nodiscard]] std::uint64_t query_width() const noexcept {
        return std::uint64_t(num_attention_heads) * head_dim;
    }

    [[nodiscard]] std::uint64_t key_width() const noexcept {
        return std::uint64_t(num_key_value_heads) * head_dim;
    }
};

struct RopeConfig {
    float rope_theta            = 0;
    float partial_rotary_factor = 0;
    std::array<std::uint32_t, 3> mrope_section{};
    std::uint32_t rotary_dim = 0;
    std::vector<std::uint8_t> pair_axes;
    // The pair layout above is the interleaved MRoPE convention; the artifact states it.
    bool mrope_interleaved = true;

    // YaRN frequency scaling. When yarn is false every field below is inert and the frequencies
    // are the trained theta^(-2*i/rotary_dim) ones.
    bool yarn                        = false;
    float yarn_factor                = 1.0f;
    std::uint32_t yarn_original_max_position_embeddings = 0;
    float yarn_attention_factor      = 1.0f;
    std::uint32_t yarn_pair_count    = 0;
    std::array<float, 128> yarn_inv_frequency{};

    // What the artifact itself declared, kept whether or not the scaling is applied: the choice
    // between the trained table and the extended one is made at runtime (NINFER_ROPE_SCALING), so
    // the startup report can say "the file carries yarn, this run uses the trained table".
    std::string declared_rope_type{"default"};
    bool yarn_declared                                           = false;
    float yarn_declared_factor                                   = 1.0f;
    std::uint32_t yarn_declared_original_max_position_embeddings = 0;

    [[nodiscard]] const char* applied_rope_type() const noexcept {
        return yarn ? "yarn" : "default";
    }


    // Position capacity implied by the scaling: the trained capacity times the factor.
    [[nodiscard]] std::uint64_t scaled_position_capacity(std::uint32_t trained) const noexcept {
        if (!yarn) { return trained; }
        return static_cast<std::uint64_t>(trained) *
               static_cast<std::uint64_t>(yarn_factor + 0.5f);
    }
};

/// Applies the YaRN table the artifact declares (factor / original_max) to `out`. Used when the
/// requested context runs past the trained window: the served window is a deployment choice, so it
/// selects the scaling instead of an environment variable. Throws when the artifact declares no
/// usable table or when the declared factor cannot cover the request.
void enable_yarn(RopeConfig& out);

struct GdnConfig {
    std::uint32_t linear_num_key_heads   = 0;
    std::uint32_t linear_key_head_dim    = 0;
    std::uint32_t linear_num_value_heads = 0;
    std::uint32_t linear_value_head_dim  = 0;
    std::uint32_t linear_conv_kernel_dim = 0;

    [[nodiscard]] std::uint64_t key_width() const noexcept {
        return std::uint64_t(linear_num_key_heads) * linear_key_head_dim;
    }

    [[nodiscard]] std::uint64_t value_width() const noexcept {
        return std::uint64_t(linear_num_value_heads) * linear_value_head_dim;
    }

    [[nodiscard]] std::uint64_t conv_channels() const;
};

struct DenseConfig {
    std::uint32_t intermediate_size = 0;
};

// Qwen4Exp keeps the residual as `count` streams and mixes them through a rank-`lowrank` pair.
struct HcConfig {
    std::uint32_t count   = 0;
    std::uint32_t lowrank = 0;

    [[nodiscard]] std::uint64_t stream_width(std::uint32_t hidden) const;
};

// Qwen4Exp's sparse attention: small indexer heads score KV blocks before the main softmax.
struct IndexerConfig {
    std::uint32_t num_heads      = 0;
    std::uint32_t num_kv_heads   = 0;
    std::uint32_t head_dim       = 0;
    std::uint32_t compress_ratio = 0;
    std::uint32_t budget         = 0;

    // How many pooled blocks one query may keep. Upstream requires the budget to be a multiple of
    // the block size (`top_k % kpool == 0` in qwen4exp.cpp), so the plan, the workspace and the
    // kernel stride all read this one number rather than assuming the 2048/4 of any checkpoint.
    [[nodiscard]] std::uint32_t selection_blocks() const noexcept {
        return compress_ratio ? budget / compress_ratio : 0;
    }

    [[nodiscard]] std::uint64_t query_width() const noexcept {
        return std::uint64_t(num_heads) * head_dim;
    }

    [[nodiscard]] std::uint64_t key_width() const noexcept {
        return std::uint64_t(num_kv_heads) * head_dim;
    }
};

// Per-layer n-gram embeddings: one row of the paged table per hash head.
struct PleConfig {
    std::uint32_t embed_dim        = 0;
    std::uint32_t ngram_size       = 0;
    std::uint32_t heads_per_ngram  = 0;
    std::uint32_t split_parts      = 0;
    std::uint32_t conv_kernel_size = 0;
    std::uint32_t conv_dilation    = 0;
    std::vector<std::uint32_t> layer_ids;
    std::array<std::uint64_t, 2> shard_shape{};

    [[nodiscard]] std::uint64_t table_rows() const;

    [[nodiscard]] std::uint64_t table_width() const noexcept { return shard_shape[1]; }
};

// Sentinel IDs the text tokenizer reserves for multimodal media.
struct MultimodalTokenIds {
    std::uint32_t image        = 0;
    std::uint32_t video        = 0;
    std::uint32_t vision_start = 0;
    std::uint32_t vision_end   = 0;
};

struct MoeConfig {
    std::uint32_t num_experts                     = 0;
    std::uint32_t num_experts_per_tok             = 0;
    std::uint32_t moe_intermediate_size           = 0;
    std::uint32_t shared_expert_intermediate_size = 0;
};

struct TextConfig {
    Architecture architecture             = Architecture::Qwen3_5;
    std::uint32_t hidden_size             = 0;
    std::uint32_t vocab_size              = 0;
    std::uint32_t num_hidden_layers       = 0;
    std::uint32_t max_position_embeddings = 0;
    bool tie_word_embeddings              = false;
    float rms_norm_eps                    = 0;
    std::vector<MixerKind> layer_types;
    std::vector<std::uint32_t> compact_layer_indices;
    std::uint32_t full_attention_layers    = 0;
    std::uint32_t linear_attention_layers  = 0;
    std::uint32_t indexed_attention_layers = 0;
    std::optional<AttentionConfig> attention;
    std::optional<RopeConfig> rope_parameters;
    std::optional<GdnConfig> gdn;
    std::variant<DenseConfig, MoeConfig> ffn;
    // Structure a family's artifacts may declare. Absent keeps the qwen3_5 layout these fields were
    // appended to.
    bool attention_bias = false;
    bool norm_topk_prob = false;
    GdnGateKind gdn_gate = GdnGateKind::Silu;
    std::string mamba_ssm_dtype;
    std::optional<HcConfig> hc;
    std::optional<IndexerConfig> indexer;
    std::optional<PleConfig> ple;
    std::optional<MultimodalTokenIds> multimodal_token_ids;
};

struct VisionConfig {
    std::uint32_t depth                   = 0;
    std::uint32_t hidden_size             = 0;
    std::uint32_t intermediate_size       = 0;
    std::uint32_t num_heads               = 0;
    std::uint32_t patch_size              = 0;
    std::uint32_t temporal_patch_size     = 0;
    std::uint32_t spatial_merge_size      = 0;
    std::uint32_t num_position_embeddings = 0;
    std::uint32_t position_grid_side      = 0;
    [[nodiscard]] std::uint64_t patch_width() const;
    [[nodiscard]] std::uint64_t merger_width() const;
};

struct DFlash2Config {
    std::uint32_t conv_kernel_size = 0;
    std::uint32_t conv_group_size  = 0;
    std::uint32_t selector_rank    = 0;
    std::uint32_t selector_top_k   = 0;
    // The trained block width (anchor plus its masks). The engine derives its own block from
    // --draft-tokens, so this is the reference width the startup clamp is written against.
    std::uint32_t block_size = 0;
};

struct DraftConfig {
    AttentionConfig attention;
    std::uint32_t intermediate_size       = 0;
    std::uint32_t num_hidden_layers       = 0;
    std::uint32_t max_position_embeddings = 0;
    float rms_norm_eps                    = 0;
    float rope_theta                      = 0;
    std::vector<DraftAttentionKind> layer_types;
    std::optional<std::uint32_t> sliding_window;
    std::vector<std::uint32_t> target_layer_ids;
    std::uint32_t mask_token_id = 0;
    std::optional<DFlash2Config> dflash2;
    // Where the target hidden-state tap is read. Flash-Next packs tap the tapped layer's completed
    // output (folded over the hyper-connection streams); the Qwen4-generation packs (which state
    // `is_causal` / a `dflash_config.attention_mode`) tap the NEXT layer's block input, after its
    // hyper-connection mix. The two tensors differ only on a streamed residual.
    bool block_input_taps = false;
    // Qwen4-generation blocks are causal: a block key is visible only to the block rows at or
    // after it. Flash-Next's block reads every one of its own keys.
    bool causal_block_attention = false;
    // The artifact carries the drafter as the upstream DF2P v1 pack resource instead of ninfer
    // parameters: the pack-native drafter (ops/dflash2) runs it, and no draft weights are bound.
    // Set at load time from the artifact's components, never from the config JSON.
    bool pack_native = false;

    [[nodiscard]] std::uint32_t local_layer_count() const noexcept {
        return static_cast<std::uint32_t>(std::count(layer_types.begin(), layer_types.end(),
                                                     DraftAttentionKind::SlidingAttention));
    }

    [[nodiscard]] std::uint32_t full_layer_count() const noexcept {
        return num_hidden_layers - local_layer_count();
    }

    [[nodiscard]] std::uint32_t compact_layer_index(std::uint32_t layer) const {
        const auto kind = layer_types.at(layer);
        return static_cast<std::uint32_t>(
            std::count(layer_types.begin(), layer_types.begin() + layer, kind));
    }
};

struct Config {
    TextConfig text;
    std::optional<VisionConfig> vision;
    bool mtp = false;
    std::optional<DraftConfig> draft;
};

[[nodiscard]] Config parse_config(const artifact::Directory& directory, const LoadOptions& options);

// The Qwen3.5 rows of the registry's identity table. Both architectures share the dense/GDN/MoE
// text mathematics and name their binding and activation vocabulary with one spelling.
[[nodiscard]] Identity identity(Architecture architecture) noexcept;

} // namespace ninfer::models::text_arch
