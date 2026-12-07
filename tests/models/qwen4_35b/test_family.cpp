// The qwen4exp artifact schema names one GGUF architecture but describes several released models.
// The registry row is decided by the geometry the artifact stores, so this test pins both released
// shapes, the pass-through for other families, and the refusal that keeps a third shape from being
// silently served by the wrong family.

#include "models/qwen3_8_flash/family.h"
#include "models/qwen4_35b/family.h"
#include "models/registry.h"

#include <exception>
#include <iostream>
#include <string>

using namespace ninfer;
using namespace ninfer::models;

namespace {

int failures = 0;

void check(bool condition, const std::string& label) {
    if (!condition) {
        ++failures;
        std::cerr << "FAIL " << label << '\n';
    }
}

void check_throws(const Qwen4Geometry& geometry, const std::string& label) {
    try {
        (void)resolve_qwen4_family(Architecture::Qwen4Exp, geometry);
        ++failures;
        std::cerr << "FAIL " << label << " (no throw)\n";
    } catch (const std::exception&) {
    }
}

} // namespace

int main() {
    const auto flash = qwen3_8_flash::geometry();
    check(flash.hidden_size == 2560 && flash.num_hidden_layers == 48 && flash.num_experts == 512 &&
              flash.num_experts_per_tok == 10 && flash.ple_embed_dim == 2560 &&
              flash.hc_lowrank == 320,
          "Qwen3.8-Flash-Next geometry");
    check(qwen3_8_flash::claims(flash), "Flash-Next claims its own geometry");
    check(!qwen4_35b::claims(flash), "the 35B family does not claim Flash-Next");
    check(resolve_qwen4_family(Architecture::Qwen4Exp, flash) == Architecture::Qwen4Exp,
          "Flash-Next resolves to its row");

    const auto a3b = qwen4_35b::geometry();
    // 40 text layers: the 35B GGUF's block_count is 41 because the MTP draft head is fused as a
    // trailing block (`nextn_predict_layers=1`), and that block is a draft component, not text.
    check(a3b.hidden_size == 2048 && a3b.num_hidden_layers == 40 && a3b.num_experts == 256 &&
              a3b.num_experts_per_tok == 8 && a3b.ple_embed_dim == 2048 && a3b.hc_lowrank == 256,
          "Qwen4-35B-A3B geometry");
    check(qwen4_35b::claims(a3b), "35B claims its own geometry");
    check(!qwen3_8_flash::claims(a3b), "Flash-Next does not claim the 35B");
    check(resolve_qwen4_family(Architecture::Qwen4Exp, a3b) == Architecture::Qwen4_35B,
          "the 35B resolves to its own row");

    // Another family's rows are not this schema and never reach the geometry table.
    check(resolve_qwen4_family(Architecture::Qwen3_5, flash) == Architecture::Qwen3_5,
          "Qwen3.5 passes through unchanged");
    check(resolve_qwen4_family(Architecture::Qwen3_5Moe, a3b) == Architecture::Qwen3_5Moe,
          "Qwen3.5 MoE passes through unchanged");

    // A qwen4exp artifact that matches neither released shape must be refused, not served by one of
    // them: a new checkpoint is a new row, and silently borrowing a family hides that.
    auto unknown = a3b;
    unknown.hidden_size = 4096;
    check(qwen4_family(Architecture::Qwen4_35B), "the 35B row is part of the qwen4 family");
    check(qwen4_family(Architecture::Qwen4Exp), "the Flash-Next row is part of the qwen4 family");
    check(!qwen4_family(Architecture::Qwen3_5), "Qwen3.5 is not part of the qwen4 family");
    check_throws(unknown, "an unknown qwen4exp geometry is refused");

    // The persisted artifact names both shapes with one architecture string.
    check(architecture_name(Architecture::Qwen4Exp) == "Qwen4ExpForCausalLM",
          "Flash-Next artifact name");
    check(architecture_name(Architecture::Qwen4_35B) == "Qwen4ExpForCausalLM",
          "35B artifact name");

    if (failures == 0) {
        std::cout << "qwen4 family: 16 checks passed\n";
    }
    return failures == 0 ? 0 : 1;
}
