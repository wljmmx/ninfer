#include "models/qwen3_8_flash/ple/table.h"

#include "artifact/file_io.h"
#include "ops/linear/q4/q4_row_decode.h"

#include <algorithm>
#include <bit>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::models::qwen3_8_flash {
namespace {

std::uint64_t checked_add(std::uint64_t a, std::uint64_t b, const char* label) {
    if (b > std::numeric_limits<std::uint64_t>::max() - a)
        throw artifact::ArtifactError(std::string(label) + " overflows");
    return a + b;
}

std::uint64_t checked_mul(std::uint64_t a, std::uint64_t b, const char* label) {
    if (a && b > std::numeric_limits<std::uint64_t>::max() / a)
        throw artifact::ArtifactError(std::string(label) + " overflows");
    return a * b;
}

// RowPagedG16_4K: 4096-byte pages of rows_per_page encoded rows, then the divisor word.
std::uint64_t paged_row_offset(const WeightGeometry& geometry, std::uint64_t row) {
    const auto page = row / geometry.rows_per_page;
    return checked_add(checked_mul(page, geometry.alignment, "PLE page offset"),
                       (row % geometry.rows_per_page) * geometry.row_bytes, "PLE row offset");
}

// IEEE binary16 -> binary32, for the IQ4_NL block scale. Written out rather than included, so the
// host reference decoder stays independent of any CUDA header.
float half_to_float(std::uint16_t h) noexcept {
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16;
    const std::uint32_t exp  = (h >> 10) & 0x1Fu;
    const std::uint32_t mant = h & 0x3FFu;
    std::uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            int shift = 0;
            std::uint32_t m = mant;
            while ((m & 0x400u) == 0) { m <<= 1; ++shift; }
            bits = sign | (static_cast<std::uint32_t>(127 - 15 - shift) << 23) |
                   ((m & 0x3FFu) << 13);
        }
    } else if (exp == 0x1Fu) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    return std::bit_cast<float>(bits);
}

std::uint16_t float_to_bf16(float value) noexcept {
    const std::uint32_t u = std::bit_cast<std::uint32_t>(value);
    const std::uint64_t wide = u;
    return static_cast<std::uint16_t>((wide + 0x7FFF + ((wide >> 16) & 1)) >> 16);
}

// The encoding a shard's declared geometry names. One table is one encoding: the reader decodes
// every row of every shard the same way, so a mixed table is refused here instead of half-decoded.
PleRowEncoding row_encoding(const WeightGeometry& geometry) {
    if (geometry.format == QType::NF4_G16_E4M3FN && geometry.layout == QuantLayout::RowPagedG16_4K)
        return PleRowEncoding::Nf4PagedG16;
    if (geometry.format == QType::Q4_G64_FP16 && geometry.layout == QuantLayout::RowSplit)
        return PleRowEncoding::Q4G64RowSplit;
    if (geometry.format == QType::GGML_IQ4_NL && geometry.layout == QuantLayout::GgmlBlock)
        return PleRowEncoding::Iq4Nl;
    throw artifact::ArtifactError(
        "PLE table: the declared encoding is neither nf4_g16_e4m3fn/row_paged_g16_4k_v1, "
        "ggml_iq4_nl/ggml_block_v1, nor q4_g64_fp16/row_split_k128_v1");
}

std::size_t encoded_row_bytes(PleRowEncoding encoding) {
    return encoding == PleRowEncoding::Q4G64RowSplit ? ple_shape().q4_row_bytes : ple_shape().row_bytes;
}

} // namespace

void decode_ple_row(const PleRowSource& source, std::span<const std::byte> encoded,
                    std::span<std::uint16_t> output) {
    switch (source.encoding) {
    case PleRowEncoding::Nf4PagedG16:
        if (source.lut == nullptr) throw std::logic_error("PLE row: NF4 row has no codebook");
        decode_nf4_row(encoded, *source.lut, output);
        return;
    case PleRowEncoding::Q4G64RowSplit: {
        // The parts are concatenated in order, so the code plane is the row's first span and the
        // binary16 scale plane the second.
        const auto code_bytes = std::size_t(source.part_bytes[0]);
        if (source.parts != 2 || encoded.size() < code_bytes)
            throw std::logic_error("PLE row: q4 row is not a code plane followed by its scales");
        ops::q4::decode_q4_g64_row(encoded.first(code_bytes), encoded.subspan(code_bytes), output);
        return;
    }
    case PleRowEncoding::Iq4Nl: {
        // Upstream GGML IQ4_NL: 18-byte blocks of [binary16 d][16 bytes of nibble pairs], values
        // drawn from a fixed non-linear codebook. The low nibble of each byte is lane i and the high
        // nibble is lane i + 16, which is the order llama.cpp's dequantiser uses.
        static constexpr float kCodebook[16] = {
            -127.0f, -104.0f, -83.0f, -65.0f, -49.0f, -35.0f, -22.0f, -10.0f,
               1.0f,   13.0f,  25.0f,  38.0f,  53.0f,  69.0f,  89.0f, 113.0f};
        const std::size_t blocks = output.size() / 32;
        if (encoded.size() < blocks * 18)
            throw std::logic_error("PLE row: short IQ4_NL row");
        for (std::size_t b = 0; b < blocks; ++b) {
            const std::byte* block = encoded.data() + b * 18;
            const auto d_bits = static_cast<std::uint16_t>(std::to_integer<std::uint8_t>(block[0])) |
                                (static_cast<std::uint16_t>(
                                     std::to_integer<std::uint8_t>(block[1])) << 8);
            const float d = half_to_float(d_bits);
            for (std::size_t i = 0; i < 16; ++i) {
                const auto pair = std::to_integer<std::uint8_t>(block[2 + i]);
                output[b * 32 + i]      = float_to_bf16(d * kCodebook[pair & 0x0Fu]);
                output[b * 32 + i + 16] = float_to_bf16(d * kCodebook[pair >> 4]);
            }
        }
        return;
    }
    }
    throw std::logic_error("PLE row: unknown encoding");
}

struct PleTableSource::Impl {
    struct Shard {
        artifact::FileObjectView object;
        WeightGeometry geometry;
        Nf4Bf16Lut lut;
        std::uint64_t row_end;
        std::uint64_t row_begin;
        PleRowEncoding encoding;
        std::uint64_t image_base = 0;
    };

    artifact::FileBacking backing;
    std::vector<Shard> shards;
    PleHashControls controls;
    PleRowEncoding encoding = PleRowEncoding::Nf4PagedG16;
    std::uint64_t rows       = 0;
    std::size_t max_segments = 0;
    std::uint64_t payload    = 0;
};

PleTableSource::PleTableSource(const artifact::Reader& reader,
                               std::span<const artifact::ObjectHandle> shard_objects,
                               artifact::ObjectHandle controls)
    : impl_(std::make_unique<Impl>()) {
    using namespace artifact;
    if (shard_objects.empty()) throw ArtifactError("PLE table has no shards");
    for (const auto object : shard_objects) {
        const auto& g = reader.geometry(object);
        if (!supported_ple_table(g.format, g.layout, g.shape.size() == 2 ? g.shape[1] : 0) ||
            g.shape.size() != 2) {
            throw ArtifactError("PLE requires a supported encoding with width 160");
        }
        const auto encoding = row_encoding(g);
        if (impl_->rows == 0) {
            impl_->encoding = encoding;
        } else if (encoding != impl_->encoding) {
            throw ArtifactError("PLE table shards mix encodings");
        }
        impl_->rows = checked_add(impl_->rows, g.shape[0], "PLE rows");
    }
    if (impl_->rows > std::numeric_limits<std::uint32_t>::max())
        throw ArtifactError("PLE table logical extent is inconsistent");
    impl_->backing = prepare_file_backing(reader, shard_objects);
    impl_->shards.reserve(shard_objects.size());
    std::uint64_t row_end = 0;
    for (const auto object : shard_objects) {
        const auto& g = impl_->backing.geometry(object);
        const auto encoding = row_encoding(g);
        Nf4Bf16Lut lut{};
        if (encoding == PleRowEncoding::Nf4PagedG16) {
            std::array<std::byte, 4> word{};
            reader.read_into(checked_add(reader.directory().tensor(object).offset, g.divisor_offset,
                                         "PLE divisor offset"),
                             word);
            const auto divisor = std::bit_cast<float>(read_u32_le(word.data()));
            try {
                lut = make_nf4_bf16_lut(divisor);
            } catch (const std::invalid_argument& e) {
                throw ArtifactError(reader.directory().tensor(object).id + ": " + e.what());
            }
        } else if (encoding == PleRowEncoding::Iq4Nl) {
            // GGML blocks carry their scale inside the block, so there is no separate scale plane.
            // 16-wide nibble blocks of one binary16 scale: `row / 2` bytes per row, no separate
            // scale plane, so the stored row IS the width: 90 bytes = 160 words for a 2560 model,
            // 72 = 128 for a 2048 one. The table is the authority here - it is opened before the
            // config-derived geometry is checked, and a reader and a width that disagree would
            // silently decode the wrong stride.
            const auto row_words = static_cast<std::size_t>(g.code_bytes_per_row) * 16 / 9;
            if (g.scale_bytes_per_row != 0 ||
                row_words * 9 != static_cast<std::size_t>(g.code_bytes_per_row) * 16 ||
                row_words == 0 || row_words > kPleMaxRowElements || row_words % 32 != 0) {
                throw ArtifactError(reader.directory().tensor(object).id +
                                    ": IQ4_NL PLE rows are not whole 16-wide blocks (" +
                                    std::to_string(g.code_bytes_per_row) + " bytes)");
            }
            set_ple_shape(row_words);
        } else if (g.code_bytes_per_row != 128 || g.scale_bytes_per_row != 8 ||
                   g.group_size != 64) {
            // The decoder above is the G64/q4 row shape; anything else would silently read the
            // wrong plane offsets, so it is refused with the geometry in the message.
            throw ArtifactError(reader.directory().tensor(object).id +
                                ": q4 PLE rows are not G64 rows of 128 code + 8 scale bytes");
        }
        const auto view     = impl_->backing.object(object);
        impl_->max_segments = std::max(impl_->max_segments, view.segments.size());
        row_end += g.shape[0];
        std::uint64_t payload = 0;
        for (const auto& segment : view.segments) payload += segment.bytes;
        impl_->shards.push_back(
            {view, g, lut, row_end, row_end - g.shape[0], encoding, impl_->payload});
        impl_->payload += payload;
    }
    const auto& resource = reader.directory().object(controls);
    if (!std::holds_alternative<ResourceObject>(resource) || object_bytes(resource) != 280)
        throw ArtifactError("invalid PLE hash controls resource");
    const auto bytes = reader.read_object(controls);
    auto word        = [&](std::size_t i) {
        return std::bit_cast<std::int64_t>(read_u64_le(bytes.data() + 8 * i));
    };
    auto& c = impl_->controls;
    for (std::size_t i = 0; i < 3; ++i) c.multipliers[i] = word(i);
    for (std::size_t i = 0; i < kPleHeads; ++i) {
        c.vocab_sizes[i] = word(3 + i);
        c.offsets[i]     = word(3 + kPleHeads + i);
        if (c.vocab_sizes[i] <= 0 || c.offsets[i] < 0 ||
            std::uint64_t(c.offsets[i]) > impl_->rows ||
            std::uint64_t(c.vocab_sizes[i]) > impl_->rows - c.offsets[i])
            throw ArtifactError("PLE hash head exceeds table rows");
    }
}

PleTableSource::~PleTableSource()                                    = default;
PleTableSource::PleTableSource(PleTableSource&&) noexcept            = default;
PleTableSource& PleTableSource::operator=(PleTableSource&&) noexcept = default;

PleRowSource PleTableSource::row(std::uint32_t global_row) const {
    if (global_row >= impl_->rows) throw std::out_of_range("PLE global row exceeds table");
    const auto it = std::upper_bound(
        impl_->shards.begin(), impl_->shards.end(), global_row,
        [](std::uint32_t row, const Impl::Shard& shard) { return row < shard.row_end; });
    const auto local = global_row - it->row_begin;
    PleRowSource out{it->object, it->encoding, nullptr, 0, {}, {}};
    out.image_base = it->image_base;
    if (it->encoding == PleRowEncoding::Nf4PagedG16) {
        out.lut              = &it->lut;
        out.parts            = 1;
        out.part_offsets[0]  = paged_row_offset(it->geometry, local);
        out.part_bytes[0]    = std::uint32_t(ple_shape().row_bytes);
        return out;
    }
    // q4_g64 in row_split_k128_v1: the base-code plane then the binary16 scale plane, each row's
    // slice a contiguous run because every G64 group is 32 code bytes and 2 scale bytes.
    out.parts           = 2;
    out.part_offsets[0] = checked_mul(local, it->geometry.code_bytes_per_row, "PLE row offset");
    out.part_bytes[0]   = std::uint32_t(it->geometry.code_bytes_per_row);
    out.part_offsets[1] = checked_add(it->geometry.scale_offset,
                                      checked_mul(local, it->geometry.scale_bytes_per_row,
                                                  "PLE row scale offset"),
                                      "PLE row scale offset");
    out.part_bytes[1]   = std::uint32_t(it->geometry.scale_bytes_per_row);
    return out;
}

PleRowEncoding PleTableSource::encoding() const noexcept { return impl_->encoding; }

std::size_t PleTableSource::row_encoded_bytes() const noexcept {
    return encoded_row_bytes(impl_->encoding);
}

std::uint32_t PleTableSource::row_parts() const noexcept {
    return impl_->encoding == PleRowEncoding::Q4G64RowSplit ? 2 : 1;
}

std::uint64_t PleTableSource::rows() const noexcept { return impl_->rows; }

const PleHashControls& PleTableSource::controls() const noexcept { return impl_->controls; }

std::size_t PleTableSource::max_row_segments() const noexcept { return impl_->max_segments; }

std::uint64_t PleTableSource::payload_bytes() const noexcept { return impl_->payload; }

void PleTableSource::read_payload(std::byte* destination, std::uint64_t bytes) const {
    // Ledger 121: one sequential pass, in large reads, so a resident table costs a handful of calls
    // per shard instead of one per 4 KiB page. Shards are laid out in row order, the same order
    // `row()` reports through image_base; a prefix stops at `bytes`.
    //
    // The pass is unbuffered through a bounce buffer: these bytes are about to live in our own
    // image, and pushing 26.8 GiB through the file cache evicts the artifact pages the host tier
    // addresses through its mapping (measured: prefill 455.7 -> 278.8 tok/s at 8 GiB resident).
    constexpr std::uint64_t kChunk  = 8ull << 20;
    constexpr std::uint64_t kAligned = 4096;
    std::vector<std::byte> bounce;
    std::uint64_t filled = 0;
    for (const auto& shard : impl_->shards) {
        if (filled >= bytes) break;
        for (const auto& segment : shard.object.segments) {
            auto* target = destination + shard.image_base + segment.destination_offset;
            std::uint64_t copied = 0;
            while (copied < segment.bytes && filled < bytes) {
                const auto want = std::min({kChunk, segment.bytes - copied, bytes - filled});
                const auto at   = segment.file_offset + copied;
                const auto& file = impl_->backing.file(segment.file_index);
                const bool aligned = at % kAligned == 0 && want % kAligned == 0;
                if (aligned) {
                    if (bounce.empty()) bounce.resize(std::size_t(kChunk) + kAligned);
                    auto* buffer = reinterpret_cast<std::byte*>(
                        (reinterpret_cast<std::uintptr_t>(bounce.data()) + kAligned - 1) / kAligned *
                        kAligned);
                    file.read_direct(at, {buffer, std::size_t(want)});
                    std::memcpy(target + copied, buffer, std::size_t(want));
                } else {
                    file.read_exact(at, {target + copied, std::size_t(want)});
                }
                copied += want;
                filled += want;
            }
            if (filled >= bytes) break;
        }
    }
}

std::size_t PleTableSource::file_count() const noexcept { return impl_->backing.file_count(); }

const artifact::InputFile& PleTableSource::file(std::size_t index) const {
    return impl_->backing.file(index);
}

const artifact::FileBacking& PleTableSource::backing() const { return impl_->backing; }

} // namespace ninfer::models::qwen3_8_flash
