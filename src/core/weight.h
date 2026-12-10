#pragma once

#include "core/dtype.h"
#include "core/memory.h"

#include <cstdint>

namespace ninfer {

enum class QType : std::uint16_t {
    Q4_G64_FP16         = 0,
    Q5_G64_FP16         = 1,
    Q6_G64_FP16         = 2,
    Q8_G32_FP16         = 3,
    BF16                = 4,
    FP32                = 5,
    INT32               = 6,
    NVFP4               = 7,
    FP8_E4M3FN_ROW_BF16 = 8,
    // port (sm_89): formats the bench expert path already encodes.
    NF4_G16_E4M3FN               = 9,
    FP8_E4M3FN_BLOCK128X128_BF16 = 10,
    // port (sm_89) T116: the 64x64 block form, appended so no existing dense numbering moves.
    FP8_E4M3FN_BLOCK64X64_BF16   = 11,
    // port (sm_89): GGML block encodings carried verbatim from GGUF artifacts. The object bytes are
    // the GGML block layout for the shape; decoding them is a per-type kernel concern. BF16/F32/INT32
    // GGML tensors map onto the existing QType values and do not need an entry here.
    GGML_F16      = 12,
    GGML_Q4_K     = 13,
    GGML_Q5_K     = 14,
    GGML_Q6_K     = 15,
    GGML_IQ4_NL   = 16,
    GGML_IQ4_XS   = 17,
    GGML_IQ3_S    = 18,
    GGML_IQ3_XXS  = 19,
    GGML_IQ2_XXS  = 20,
    GGML_IQ2_XS   = 21,
    GGML_IQ2_S    = 22,
    GGML_Q2_0     = 23,
    // port: GGML's Q8_0 (34 B / 32 values: fp16 scale + 32 int8). The MTP sidecar stores its
    // dense and expert matrices in it; decoding is d * q, so the stored bytes are the values.
    GGML_Q8_0     = 24,
};

enum class QuantLayout : std::uint16_t {
    RowSplit            = 0,
    Contiguous          = 1,
    BlockScaleK16M128x4 = 2,
    RowScale            = 3,
    // port (sm_89): bench layouts, kept appended so existing dense numbering is stable.
    RowPagedG16_4K             = 4,
    BatchedBlockScaleK16M128x4 = 5,
    BlockScaleM128K128         = 6,
    // port (sm_89) T116: one 64x64 scale tile per 64x64 block of the matrix.
    BlockScaleM64K64           = 7,
    // port (sm_89): a GGML type block stream, unchanged - the object's bytes are exactly the tensor
    // data a GGUF file holds for that type and shape, so no planes or padding are implied here.
    GgmlBlock                  = 8,
};

struct Weight {
    const void* payload            = nullptr;
    std::uint64_t payload_bytes    = 0;
    std::uint64_t high_plane_bytes = 0;
    QType qtype                    = QType::Q4_G64_FP16;
    std::uint32_t group_size       = 0;
    std::int32_t shape[4]          = {1, 1, 1, 1};
    std::int32_t padded_shape[4]   = {1, 1, 1, 1};
    std::uint32_t ndim             = 0;

    const void* qdata          = nullptr;
    const void* qhigh          = nullptr;
    const void* scales         = nullptr;
    std::int32_t n             = 0;
    std::int32_t k             = 0;
    std::int32_t group         = 0;
    QuantLayout layout         = QuantLayout::RowSplit;
    DType scale_dtype          = DType::FP32;
    std::int32_t scale_ne[4]   = {1, 1, 1, 1};
    std::int64_t scale_nb[4]   = {0, 0, 0, 0};
    float weight_scale_divisor = 0.0F;
    float input_scale_divisor  = 0.0F;
    // port (sm_89): residency tag the bench Ops validate their operands against.
    Device device;
};

} // namespace ninfer
