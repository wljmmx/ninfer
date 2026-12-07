#pragma once

#include "models/qwen3_8_flash/ple/table.h"

namespace ninfer::models::qwen3_8_flash {

// Produces 16 global rows per raw ID, in head order. Multiplication wraps modulo 2^64 and the
// mixed word is reduced unsigned, exactly as llama.cpp's qwen4exp graph does. Tail is oldest
// first. Missing history is supplied as eos. A preceding eos masks only this lookup's older ID.
// Inputs are nonnegative IDs; output has exactly 16*ids.size() words and is disjoint.
void ple_hash(std::span<const std::int32_t> ids, std::array<std::int32_t, 2> tail, std::int32_t eos,
              const PleHashControls& controls, std::span<std::uint32_t> output);

} // namespace ninfer::models::qwen3_8_flash
