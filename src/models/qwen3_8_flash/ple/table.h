#pragma once

#include "models/common/ple.h"

#include <array>

namespace ninfer::models::qwen3_8_flash {

// The PLE contract (geometry, encodings, row source) is `models/common/ple.h`'s: the engine holds
// and forwards a `ple::TableSource` without naming this family. What stays here is the reader that
// actually serves the families' two on-disk encodings.
using ple::kPleEmbeddingBytes;
using ple::kPleEmbeddingElements;
using ple::kPleHeads;
using ple::kPleMaxRowBytes;
using ple::kPleMaxRowParts;
using ple::kPleQ4RowBytes;
using ple::kPleRowBytes;
using ple::kPleRowElements;
using ple::PleHashControls;
using ple::PleRowEncoding;
using ple::PleRowSource;
using ple::supported_ple_table;
using ple::kPleMaxRowElements;
using ple::ple_shape;
using ple::set_ple_shape;

// Decodes the concatenated parts of one row into `output`'s BF16 words. Both encodings produce
// exactly `kPleRowElements` words; the seam is the encoded row, never a wider type.
void decode_ple_row(const PleRowSource& source, std::span<const std::byte> encoded,
                    std::span<std::uint16_t> output);

// Immutable disk table in shard order. Reads only framing, divisors and controls at startup.
// A row is 90 encoded bytes / 160 BF16 values; global row IDs span all shards.
// Returned views survive owner moves and borrow it through their last I/O/CPU consumer.
class PleTableSource final : public ple::TableSource {
public:
    PleTableSource(const artifact::Reader&, std::span<const artifact::ObjectHandle> shards,
                   artifact::ObjectHandle controls);
    ~PleTableSource() override;
    PleTableSource(PleTableSource&&) noexcept;
    PleTableSource& operator=(PleTableSource&&) noexcept;
    PleTableSource(const ple::TableSource&)            = delete;
    PleTableSource& operator=(const ple::TableSource&) = delete;

    [[nodiscard]] PleRowSource row(std::uint32_t global_row) const override;
    [[nodiscard]] PleRowEncoding encoding() const noexcept override;
    // Bytes the encoding spends on one row, and how many object spans a row occupies.
    [[nodiscard]] std::size_t row_encoded_bytes() const noexcept override;
    [[nodiscard]] std::uint32_t row_parts() const noexcept override;
    [[nodiscard]] std::uint64_t rows() const noexcept override;
    [[nodiscard]] const PleHashControls& controls() const noexcept override;
    [[nodiscard]] std::size_t max_row_segments() const noexcept override;
    // Ledger 121: the table's whole encoded payload as one contiguous image, shard after shard.
    // `read_payload` fills it sequentially; `row().image_base` says where each shard landed.
    [[nodiscard]] std::uint64_t payload_bytes() const noexcept override;
    void read_payload(std::byte* destination, std::uint64_t bytes) const override;
    // port (sm_89): the backing owns one InputFile per container file; reads go through the
    // Windows NO_BUFFERING layer in artifact/file_io.cpp.
    [[nodiscard]] std::size_t file_count() const noexcept override;
    [[nodiscard]] const artifact::InputFile& file(std::size_t index) const override;
    [[nodiscard]] const artifact::FileBacking& backing() const override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer::models::qwen3_8_flash
