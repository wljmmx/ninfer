#pragma once

// Per-column magnitude of whatever a mixer produced for a verify rectangle, gated by
// NINFER_VERIFY_COLUMN_PROBE. The rectangle's columns are positions F, F+1, ... and the question
// this answers is whether a non-anchor column was computed from the state its predecessor produced:
// a column whose output norm collapses to the noise floor was not carried forward, while a column
// with an ordinary norm was - so "the state chain is broken" and "the head mishandles columns" stop
// looking the same. Diagnostic only: one host read and one line per (label, layer), never in a
// captured pass, and the whole path is off unless the variable is set.

#include "core/device.h"
#include "core/transfer.h"
#include "core/tensor.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
#include <vector>

namespace ninfer::models::text_arch::execution {

inline void verify_column_probe(const char* label, const Tensor& tensor, std::int32_t elements,
                                std::int32_t column_stride_bytes, std::int32_t width,
                                std::int32_t layer, cudaStream_t stream) {
    static const bool on = std::getenv("NINFER_VERIFY_COLUMN_PROBE") != nullptr;
    if (!on || width <= 0 || elements <= 0) { return; }
    static std::set<std::string> seen;
    if (!seen.insert(std::string(label) + ":" + std::to_string(layer)).second) { return; }
    if (tensor.data == nullptr) { return; }
    const bool bf16      = tensor.dtype == DType::BF16;
    const std::size_t w  = static_cast<std::size_t>(tensor.dtype == DType::BF16 ? 2 : 4);
    std::vector<std::uint8_t> host(static_cast<std::size_t>(elements) * w *
                                   static_cast<std::size_t>(width));
    for (std::int32_t column = 0; column < width; ++column) {
        const auto status = core::copy_bytes_status(
            host.data() + static_cast<std::size_t>(column) * elements * w,
            static_cast<const std::uint8_t*>(tensor.data) +
                static_cast<std::size_t>(column) * static_cast<std::size_t>(column_stride_bytes),
            static_cast<std::size_t>(elements) * w, core::TransferDirection::DeviceToHost,
            stream);
        if (status != cudaSuccess) { return; }
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess) { return; }
    std::fprintf(stderr, "[verify-probe] %s layer=%d:", label, layer);
    for (std::int32_t column = 0; column < width; ++column) {
        double sum = 0.0;
        for (std::int32_t i = 0; i < elements; ++i) {
            float value = 0.0F;
            const auto* bytes =
                host.data() + (static_cast<std::size_t>(column) * elements + i) * w;
            if (bf16) {
                std::uint16_t bits16 = 0;
                std::memcpy(&bits16, bytes, sizeof(bits16));
                const std::uint32_t bits = static_cast<std::uint32_t>(bits16) << 16U;
                std::memcpy(&value, &bits, sizeof(value));
            } else {
                std::memcpy(&value, bytes, sizeof(value));
            }
            sum += double(value) * double(value);
        }
        std::fprintf(stderr, " c%d=%.4f", column, std::sqrt(sum / double(elements)));
    }
    std::fputc('\n', stderr);
    std::fflush(stderr);
}

// One counter shared by every dump site inside a pass, reset by the stem. Two corrections per block
// both mix, so a per-block index alone would let block 0's attention dump and block 1's MoE dump
// land on the same file; a monotonically increasing step keeps every stage on its own name, and the
// two dumps of one mix share it, which is what makes "this normalized produced that input" checkable.
inline int& verify_dump_step() {
    static int step = 0;
    return step;
}

// Dumps one tensor's columns to <NINFER_VERIFY_DUMP>/<layer>-<label>.bin.
//
// The column probe answers "did this collapse"; this answers "is this the number it should be", which
// needs the values off the Device. Diagnostic only, and only when the variable names a directory: one
// transfer per column and one file per (layer, label), never inside a captured pass.
inline void verify_dump(const char* label, const Tensor& tensor, std::int32_t elements,
                        std::int32_t column_stride_bytes, std::int32_t width, int layer,
                        cudaStream_t stream) {
    static const char* const dir = std::getenv("NINFER_VERIFY_DUMP");
    if (dir == nullptr || *dir == '\0' || width <= 0 || elements <= 0 || tensor.data == nullptr) {
        return;
    }
    const std::size_t element_bytes = tensor.dtype == DType::BF16 ? 2 : 4;
    std::vector<std::uint8_t> host(static_cast<std::size_t>(elements) * element_bytes *
                                   static_cast<std::size_t>(width));
    for (std::int32_t column = 0; column < width; ++column) {
        const auto status = core::copy_bytes_status(
            host.data() + static_cast<std::size_t>(column) * elements * element_bytes,
            static_cast<const std::uint8_t*>(tensor.data) +
                static_cast<std::size_t>(column) * static_cast<std::size_t>(column_stride_bytes),
            static_cast<std::size_t>(elements) * element_bytes, core::TransferDirection::DeviceToHost,
            stream);
        if (status != cudaSuccess) { return; }
    }
    // The pass number and the token count are part of the name. A stem dump opens a pass, so the
    // stages of one pass carry the same `pN` and compare without having to guess which pass - or
    // which chunk width - wrote them.
    static int pass = 0;
    if (std::strcmp(label, "stem-embedding") == 0) { ++pass; }
    const std::string path = std::string(dir) + "/p" + std::to_string(pass) + "-" +
                             std::to_string(layer) + "-w" + std::to_string(width) + "-" + label +
                             ".bin";
    if (FILE* file = std::fopen(path.c_str(), "wb")) {
        std::fwrite(host.data(), 1, host.size(), file);
        std::fclose(file);
        std::fprintf(stderr, "[dump] %s elements=%d width=%d bytes=%zu\n", path.c_str(), elements,
                     width, host.size());
        std::fflush(stderr);
    }
}

} // namespace ninfer::models::text_arch::execution