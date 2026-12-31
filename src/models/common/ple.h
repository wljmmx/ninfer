#pragma once

#include "artifact/backing.h"
#include "core/device.h"
#include "core/nf4.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "ninfer/ops/linear.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>

// The PLE (per-layer n-gram embedding) contract, stated once for every family that has one.
//
// Why this header exists: the text engine in `models/qwen3_5` drives PLE for a family that owns
// the implementation, and a name in the engine for a family's class is a coupling that no
// scheduler rewrite can survive. What the engine actually needs is the shape of the thing - a
// table it can read rows from, a stage it can open a window on - so that is what is declared here
// and the family implements it. `models/qwen3_5` therefore names only `ple::` types, and the one
// place that knows which family supplies them is `models/common/ple_stage.cpp`.
//
// The geometry is the model architecture's, not one checkpoint's: Qwen4Exp is the only family that
// declares PLE today, and its config's `ple` block fixes all of the constants below.
namespace ninfer::models::text_arch::execution {
class Parameters;
} // namespace ninfer::models::text_arch::execution

namespace ninfer::models::ple {

// One token reads `kPleHeads` rows of `kPleRowElements` BF16 words, which is exactly the hidden
// width. `kPleRowBytes` is the encoded NF4/paged-or-row-split row and `kPleQ4RowBytes` the widest
// supported encoding, so a staging buffer sized from the latter is safe for all of them.
inline constexpr std::uint32_t kPleHeads             = 16;
inline constexpr std::uint32_t kPleRowElements       = 160;
inline constexpr std::uint32_t kPleMaxRowElements    = 160;
inline constexpr std::uint32_t kPleEmbeddingElements = kPleHeads * kPleRowElements;
inline constexpr std::size_t kPleRowBytes            = kPleRowElements / 2 + kPleRowElements / 16;
inline constexpr std::size_t kPleQ4RowBytes          = 128 + 8;
inline constexpr std::size_t kPleMaxRowBytes         = kPleQ4RowBytes;
inline constexpr std::uint32_t kPleMaxRowParts       = 2;
inline constexpr std::size_t kPleEmbeddingBytes      = kPleEmbeddingElements * sizeof(std::uint16_t);

// The PLE Op contract fixes this geometry (include/ninfer/ops/ple.h): 2560 features per stream,
// four hyper-connection streams, nine convolution history columns and a four-tap kernel.
inline constexpr std::uint32_t kPleWidth          = 2560;
inline constexpr std::uint32_t kPleStreams        = 4;
inline constexpr std::uint32_t kPleChannels       = kPleWidth * kPleStreams;
inline constexpr std::uint32_t kPleHistory        = 9;
inline constexpr std::uint32_t kPleKernelTaps     = 4;
inline constexpr std::uint32_t kPleProjectionRows = kPleChannels + kPleWidth;

// The row geometry is a property of the model, not of the engine: a PLE row is one head's worth of the
// residual (`ple_embed_dim / kPleHeads`), so a 2560-wide model reads 160-word rows and a 2048-wide one
// 128-word rows. One text model resides per process, so the shape is set once - when the artifact
// declares its table - and every reader below works from it.
struct PleShape {
    std::size_t row_elements = kPleRowElements;
    std::size_t row_bytes = kPleRowBytes;
    std::size_t q4_row_bytes = kPleQ4RowBytes;
    std::size_t embedding_elements = kPleEmbeddingElements;
    std::size_t width = kPleWidth;
    std::size_t channels = kPleChannels;
    std::size_t projection_rows = kPleProjectionRows;
};

PleShape& ple_shape() noexcept;
void set_ple_shape(std::size_t row_elements);

// How a table's rows are encoded on disk. A reader serves exactly the entries below; anything else
// is refused by name at load time (`require_supported_ple_table`).
enum class PleRowEncoding : std::uint8_t {
    // NF4 codebook with one E4M3 scale per 16-wide group, rows paged 45-per-4096 bytes.
    Nf4PagedG16,
    // q4_g64_fp16 in row_split_k128_v1: signed nibbles against one binary16 scale per 64 lanes.
    Q4G64RowSplit,
    // GGML IQ4_NL blocks carried verbatim: 32-wide blocks of one binary16 scale plus sixteen
    // nibble pairs indexed into the 16-entry non-linear codebook. 160 lanes = 5 blocks = 90 bytes.
    Iq4Nl,
};

// The encodings a reader serves, so the loader's refusal and the reader cannot drift apart.
[[nodiscard]] constexpr bool supported_ple_table(QType format, QuantLayout layout,
                                                 std::uint64_t width) noexcept {
    // `width` is the row width in elements: one head of the residual. A 2560-wide model reads 160, a
    // 2048-wide one 128. Both are whole numbers of 16 (NF4 groups) and 32 (IQ4_NL blocks) lanes as
    // long as they are multiples of 32, which the reader requires anyway. A q4 row_split row is
    // padded to a whole number of 128 lanes by the artifact's own geometry (core/weight_view.cpp:
    // `aligned(k, 128)`), so it serves any width this rule admits; there is no separate lane count
    // to require of the declared width.
    if (width == 0 || width % 32 != 0 || width > kPleMaxRowElements) return false;
    return (format == QType::NF4_G16_E4M3FN && layout == QuantLayout::RowPagedG16_4K) ||
           (format == QType::Q4_G64_FP16 && layout == QuantLayout::RowSplit) ||
           (format == QType::GGML_IQ4_NL && layout == QuantLayout::GgmlBlock);
}

struct PleHashControls {
    std::array<std::int64_t, 3> multipliers;
    std::array<std::int64_t, kPleHeads> vocab_sizes;
    std::array<std::int64_t, kPleHeads> offsets;
};

// One encoded row's source: the object it lives in, the encoding, and the object-relative spans
// the parts of the row occupy (a paged NF4 row is one span; a row_split q4 row is a code-plane
// span followed by a scale-plane span). `lut` is the NF4 divisor table and is null for q4.
struct PleRowSource {
    artifact::FileObjectView object;
    PleRowEncoding encoding;
    const Nf4Bf16Lut* lut = nullptr;
    std::uint32_t parts   = 0;
    std::array<std::uint64_t, kPleMaxRowParts> part_offsets{};
    std::array<std::uint32_t, kPleMaxRowParts> part_bytes{};
    // Ledger 121: where this shard's payload starts inside the reader's image, so a resident table
    // can serve a row with two copies instead of a planned page read.
    std::uint64_t image_base = 0;

    [[nodiscard]] std::size_t encoded_bytes() const noexcept {
        std::size_t total = 0;
        for (std::uint32_t i = 0; i < parts; ++i) total += part_bytes[i];
        return total;
    }
};

// An immutable disk table in shard order, as the text engine borrows it. Owned by the load path
// (a family's loader), read by the family's stage; the engine only holds and forwards it.
class TableSource {
public:
    virtual ~TableSource() = default;
    TableSource()                                  = default;
    TableSource(TableSource&&) noexcept            = default;
    TableSource& operator=(TableSource&&) noexcept = default;
    TableSource(const TableSource&)                = delete;
    TableSource& operator=(const TableSource&)     = delete;

    [[nodiscard]] virtual PleRowSource row(std::uint32_t global_row) const = 0;
    [[nodiscard]] virtual PleRowEncoding encoding() const noexcept       = 0;
    // Bytes the encoding spends on one row, and how many object spans a row occupies.
    [[nodiscard]] virtual std::size_t row_encoded_bytes() const noexcept = 0;
    [[nodiscard]] virtual std::uint32_t row_parts() const noexcept       = 0;
    [[nodiscard]] virtual std::uint64_t rows() const noexcept            = 0;
    [[nodiscard]] virtual const PleHashControls& controls() const noexcept = 0;
    [[nodiscard]] virtual std::size_t max_row_segments() const noexcept  = 0;
    // Ledger 121: the table's whole encoded payload as one contiguous image, shard after shard.
    [[nodiscard]] virtual std::uint64_t payload_bytes() const noexcept = 0;
    virtual void read_payload(std::byte* destination, std::uint64_t bytes) const = 0;
    [[nodiscard]] virtual std::size_t file_count() const noexcept             = 0;
    [[nodiscard]] virtual const artifact::InputFile& file(std::size_t index) const     = 0;
    [[nodiscard]] virtual const artifact::FileBacking& backing() const                 = 0;
};

// What the artifact declares for one PLE layer's n-gram table. The loader states the declared facts
// here and `require_supported_ple_table` answers with the encoding's own name when it cannot be
// served. Nothing in this tree silently skips a PLE layer: an unsupported table is a construction
// failure with the shapes in it.
struct PleTableRequirement {
    QType format        = QType::BF16;
    QuantLayout layout  = QuantLayout::Contiguous;
    std::uint64_t rows  = 0;
    std::uint64_t width = 0;
    std::string parameter; // the logical binding name, so a refusal names what to fix
};

// Throws when no reader can serve this table. Logs the declared encoding either way.
void require_supported_ple_table(const PleTableRequirement& requirement);

// The layer's numerical parameters, already in their execution form. `projection` carries the
// four streams' key rows first and the shared value rows after them, so `ple/key` and `ple/value`
// are two views of one Linear; the norms are the artifact's unit-offset gains (1 + stored value).
struct PleLayerWeights {
    Weight projection;
    ops::LinearPolicy policy = ops::LinearPolicy::A16Only;
    Tensor norm_key;   // BF16 [2560,4]
    Tensor norm_query; // BF16 [2560,4]
    Tensor norm_conv;  // BF16 [2560,4]
    Tensor convolution; // BF16 [10240,4], taps fastest
    float rms_epsilon = 1e-6F;
};

// PLE n-gram history for one lane, captured with a KV checkpoint so a prefix can be resumed without
// restarting the nine-column convolution or the two-token hash tail. The bytes are the stage's
// concatenated per-layer [channels, history, slots] slot slices (BF16); tail/started are the Host
// hash state. Small (Qwen4-35B: 144 KiB + 8 B), so a checkpoint can carry it as a sidecar.
struct PleSlotSnapshot {
    std::vector<std::byte> history;
    std::array<std::int32_t, 2> tail{};
    bool started = false;
    bool valid   = false;
};

// Tree-16 verify descriptor for a PLE window (task-51, optional). The window's columns are tree
// nodes: `parents` is the per-row parent array, row-major [batch][tokens], where a live node
// u > 0 has parent[u] in [0, u), the anchor (column 0) has -1, and inert tail columns
// (u >= valid_columns[b]) have -1. With a tree window each column's n-gram hash uses the two
// tokens preceding it on its ancestor path and the convolution reads ancestor records instead of
// the contiguous column prefix; only the accepted path (Stage::commit_path) advances the
// persistent history and hash tail. The tree path is eager-only: a captured body cannot read the
// accepted path back to the Host.
struct PleTreeWindow {
    std::span<const std::int32_t> parents;
    std::int32_t columns = 0;
};

// One column window of a text pass, as the PLE stage consumes it. `ids` is token-fastest
// ([tokens*batch]) and `slots` names the history slot of every row: a row's slot must identify
// its sequence, because the nine-column convolution history and the two-token hash tail live
// there. The stage remembers each slot's tail from the window it last saw, so a caller only
// states where a sequence starts. `tree` is null for every chain window (decode, prefill, chain
// verify); a non-null descriptor opens a tree verify window (see PleTreeWindow).
struct PleStepWindow {
    std::span<const std::int32_t> ids;
    std::span<const std::int32_t> slots;
    std::span<const std::uint32_t> valid_columns;
    std::int32_t tokens = 0;
    const PleTreeWindow* tree = nullptr;
};

// One text model's PLE as the engine drives it:
//
//   begin  -> hash, read, upload one window (the table is on disk, so the Host waits here)
//   apply  -> per PLE block, residual += contribution and normalized := Norm(residual)
//   commit -> per PLE block, advance each row's nine-column history by its accepted prefix
//   end    -> retire the window once the consumer stream has passed its last reader
//
// Every buffer is sized at construction; a step wider than the capacity is refused, not
// truncated. There is no per-call allocation and no Host read of Device state.
class Stage {
public:
    virtual ~Stage() = default;
    Stage()                            = default;
    Stage(Stage&&) noexcept            = default;
    Stage& operator=(Stage&&) noexcept = default;
    Stage(const Stage&)                = delete;
    Stage& operator=(const Stage&)     = delete;

    // Opens one window. A row's `valid_columns[b]` in [0,tokens] bounds its live columns; every
    // row of a window is prepared even when it rejects all of them.
    virtual void begin(const PleStepWindow& window, CudaExecutionView execution) = 0;
    // Ledger 122: open the window without waiting for it. The preparation worker, its page
    // prefetcher and the Host-to-Device upload then run under whatever the caller does next, and
    // the first `apply` (or `end`) waits for what is left.
    virtual void begin(const PleStepWindow& window, CudaExecutionView execution,
                       bool defer_ready) = 0;
    // The graph boundary is where Strata's `ple_stage_token` sits: a captured body cannot wait for
    // the Host, so the engine finishes a deferred window's preparation (begin's seal, the prepare
    // poll, the booked upload) before it captures or launches the body. Implementations that do
    // not defer may treat this as a no-op.
    virtual void await_ready(CudaExecutionView execution) = 0;
    // Strata's fixed `emb_dev` in ninfer terms: with this on, a ready window points `embedding()`
    // at a stage-owned copy, so a replayed graph reads one stable address. The copy is Host work,
    // done inside await_ready, i.e. outside any capture.
    virtual void set_capture_embedding(bool on) = 0;
    [[nodiscard]] virtual bool capture_embedding() const noexcept = 0;
    // residual and normalized are BF16 [H,C,T,B] with this window's T and B; `next_norm` is the
    // norm of the block that consumes `normalized`.
    virtual void apply(std::uint32_t layer, Tensor& residual, Tensor& normalized,
                       const Tensor& next_norm, float epsilon, CudaExecutionView execution) = 0;
    // Advances each row's history by the window's accepted columns. The passes whose acceptance is
    // their live columns commit with no argument; a speculative verify rectangle passes the
    // accepted prefix explicitly so unaccepted columns never enter the pool.
    virtual void commit(std::uint32_t layer, CudaExecutionView execution)                            = 0;
    virtual void commit(std::uint32_t layer, const Tensor& accepted,
                        CudaExecutionView execution)                                                 = 0;
    // Tree-16 accept: commits every PLE block of an open deferred tree window along the accepted
    // path and retires the window. `path` is Device I32 [columns, batch] and `counts` Device I32
    // [batch] = licensed_count (a + 1), both as produced by df2_tree16_accept_greedy; the host
    // readback of the path/counts for the hash tail makes this eager-only (no capture).
    virtual void commit_path(const Tensor& path, const Tensor& counts,
                             CudaExecutionView execution) = 0;
    // Forgets one sequence's nine-column history and its two-token hash tail.
    virtual void reset_slot(std::int32_t slot, CudaExecutionView execution) = 0;
    // Advances each slot's two-token hash tail by the prefix the pool just advanced by. `accepted`
    // is the Host form of the per-row accepted-column counts; empty means "the live columns".
    virtual void advance_tail(std::span<const std::uint32_t> accepted) = 0;
    // Checkpoint support (2026-12-15): copy one lane's full PLE n-gram history + hash tail out and
    // back, so a restored KV prefix can continue the convolution instead of starting at zero.
    virtual PleSlotSnapshot export_slot(std::int32_t slot, CudaExecutionView execution) = 0;
    virtual void import_slot(std::int32_t slot, const PleSlotSnapshot& snapshot,
                             CudaExecutionView execution) = 0;

    [[nodiscard]] virtual std::span<const std::uint32_t> window_live() const noexcept = 0;
    [[nodiscard]] virtual std::int32_t window_batch() const noexcept                 = 0;
    virtual void end(CudaExecutionView execution)                                    = 0;

    [[nodiscard]] virtual bool has_layer(std::uint32_t layer) const noexcept  = 0;
    [[nodiscard]] virtual std::uint32_t max_tokens() const noexcept           = 0;
    [[nodiscard]] virtual std::uint32_t max_batch() const noexcept            = 0;
    [[nodiscard]] virtual std::size_t device_bytes() const noexcept           = 0;
};

// Builds the stage a model with `ple_layer_ids` needs: the n-gram table window, the Host
// preparation service and one layer runtime per block that carries PLE. Null when the config
// declares no PLE. Free function so the owner is the Program, not the pass: the nine-column
// history and each slot's two-token hash tail outlive a single TextContext.
//
// The one place that knows which family implements `Stage`: the definition is
// `models/common/ple_stage.cpp`, and it is the only file the engine's callers need not see.
[[nodiscard]] std::unique_ptr<Stage>
make_stage(const text_arch::execution::Parameters& parameters, const DeviceContext& context,
           std::uint32_t prefill_chunk);

} // namespace ninfer::models::ple
