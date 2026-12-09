#pragma once

#include "artifact/schema.h"
#include "models/common/ple.h"

#include <cstdint>
#include <memory>
#include <span>

namespace ninfer::artifact {
class Binder;
class Directory;
class Reader;
} // namespace ninfer::artifact

namespace ninfer::models {

class PleTableSource;

} // namespace ninfer::models

namespace ninfer::models::text_arch {

struct TextConfig;
struct TextWeights;

namespace loading {
struct PendingWeight;
} // namespace loading

namespace loading {

// The PLE n-gram table's disk source, built while the artifact is still open. It owns its own read
// handles, so it outlives the Reader that described it; the load plan keeps it until the Parameters
// it belongs to are built.
//
// One table serves every PLE block - the stage gathers each block's embedding from the same n-gram
// bank - so a model whose `ple_layer_ids` name blocks over different objects is refused instead of
// silently running two of them against one bank. `pending` supplies the bound object ranges, and the
// hash controls are the artifact's `text/ple_hash_controls` resource.
[[nodiscard]] std::shared_ptr<const ple::TableSource>
open_ple_table(const artifact::Reader& reader, artifact::Binder& binder,
               std::span<const PendingWeight> pending, const TextWeights& weights,
               const TextConfig& config);

// The n-gram hash substitutes this id for tokens before a sequence's start, so it is the token the
// artifact declares as end-of-sequence. -1 when the artifact does not declare one, which the text
// context refuses by name rather than hashing with a made-up id.
[[nodiscard]] std::int32_t ple_eos_token(const artifact::Directory& directory);

} // namespace loading
} // namespace ninfer::models::text_arch
