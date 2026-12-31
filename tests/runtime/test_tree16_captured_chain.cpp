// task-61: captured Tree-16 negative gate (host half). The Tree-16 verify path is eager-only:
// draft.cpp computes the readiness facts with `facts.env_on = tree16_enabled() && !capturing`, so
// a CUDA-graph capture round always evaluates the policy gate with env_on == false and must stay
// on the chain verifier. This test pins that pure decision (tree16_state.h / tree16_verify.h) on
// host: with every model-capability flag and the VRAM headroom granted, an env_on=false round (the
// captured-round shape) is never tree-active; the explicit eager fallbacks (non-greedy, grammar,
// unsupported indexed/GDN/PLE, insufficient headroom) also stay chain.
//
// It does not modify or duplicate the Tree-16 core logic (owned by dflash-tree); the live
// graph-capture check is tools/gates/tree16_captured_chain_gate.py (GPU, lead-run).
#include "models/common/text_arch/execution/tree16_state.h"

#include <cstdio>
#include <string>

namespace {

int failures = 0;

void expect(bool condition, const char* message) {
    if (condition) { return; }
    ++failures;
    std::fprintf(stderr, "FAIL: %s\n", message);
}

} // namespace

int main() {
    using namespace ninfer::models::text_arch::execution;

    // Model facts that pass every readiness gate on an eager round (35B-class pack: greedy, no
    // grammar, plan fits, QSA/indexed dense-subset tree device supported, GDN + PLE per-node
    // kernels wired, BF16 paged KV profile).
    Tree16VerifyModelFacts eager;
    eager.env_on                      = true;
    eager.all_rows_greedy             = true;
    eager.any_grammar_masked          = false;
    eager.plan_fits                   = true;
    eager.indexed_attention_present   = true;
    eager.dense_kv_bf16_supported     = true;
    eager.has_linear_attention_layers = true;
    eager.has_ple                     = true;
    eager.indexed_tree_supported      = true;
    eager.gdn_tree_supported          = true;
    eager.ple_tree_supported          = true;

    const Tree16StatePlan plan = plan_tree16_state(tree16_qwen4_35b_state_geometry(8));
    expect(plan.valid, "qwen4 35B 8-lane state plan is valid");
    expect(plan.total_scratch_bytes != 0, "state plan reserves tree scratch");
    expect(plan.stack == 3 && plan.state_copies == 4, "16 columns use 4 state copies");

    // Positive control: with env_on the same facts are tree-active, so the negative below is the
    // capture guard (env_on=false) rather than an unrelated ineligible model.
    const Tree16RoundReadiness ready = tree16_round_readiness(eager, plan, plan.total_scratch_bytes);
    expect(ready.active, "eager eligible round is tree-active");
    expect(ready.policy == Tree16VerifyGate::Ready, "eager eligible round policy is Ready");
    expect(ready.state == Tree16StateGate::Ready, "eager eligible round state gate is Ready");
    expect(ready.reason != nullptr &&
               std::string(ready.reason).find("tree verify ready") != std::string::npos,
           "eager eligible round reason is the ready text");

    // Captured round: draft.cpp:1932 sets facts.env_on = tree16_enabled() && !capturing; a
    // CUDA-graph capture round therefore evaluates with env_on == false. Required outcome: chain
    // verifier (policy EnvOff checked before any other fact is considered).
    Tree16VerifyModelFacts captured = eager;
    captured.env_on                 = false;
    const Tree16RoundReadiness chain =
        tree16_round_readiness(captured, plan, plan.total_scratch_bytes);
    expect(!chain.active, "captured round is NOT tree-active (stays chain)");
    expect(chain.policy == Tree16VerifyGate::EnvOff, "captured round policy is EnvOff");
    expect(chain.state == Tree16StateGate::PolicyBlocked,
           "captured round state gate is PolicyBlocked");
    const std::string chain_reason = chain.reason != nullptr ? chain.reason : std::string();
    expect(chain_reason == tree16_verify_gate_reason(Tree16VerifyGate::EnvOff),
           "captured round reason is the EnvOff gate reason");
    expect(chain_reason.find("NINFER_DF2_TREE16_CAL") != std::string::npos &&
               chain_reason.find("off") != std::string::npos,
           "captured round reason names the disabled switch");

    // The env gate is first: no amount of headroom and no other model capability can make a
    // captured (env_on=false) round tree-active.
    const Tree16RoundReadiness huge =
        tree16_round_readiness(captured, plan, plan.total_scratch_bytes * 1024ULL);
    expect(!huge.active && huge.policy == Tree16VerifyGate::EnvOff,
           "extra headroom cannot rescue a captured round into tree");
    expect(tree16_verify_gate(false, false, true, false) == Tree16VerifyGate::EnvOff,
           "env gate is classified before non-greedy/grammar/too-wide");
    expect(tree16_verify_gate(false, true, false, true, true, true, true, true, true, true, true) ==
               Tree16VerifyGate::EnvOff,
           "env gate is classified before every capability gate");
    expect(tree16_verify_gate(true, true, false, true, true, true, true, true, true, true, true) ==
               Tree16VerifyGate::Ready,
           "same facts with env_on are Ready");

    // Eager fallbacks that must keep staying chain (unchanged semantics; negative regression).
    expect(tree16_verify_gate(true, true, false, true, true, true, true, true, false, true, true) ==
               Tree16VerifyGate::IndexedAttention,
           "unsupported indexed/QSA tree stays chain");
    Tree16VerifyModelFacts non_greedy = eager;
    non_greedy.all_rows_greedy       = false;
    expect(!tree16_round_readiness(non_greedy, plan, plan.total_scratch_bytes).active,
           "non-greedy round stays chain");
    Tree16VerifyModelFacts grammar = eager;
    grammar.any_grammar_masked     = true;
    expect(!tree16_round_readiness(grammar, plan, plan.total_scratch_bytes).active,
           "grammar-masked round stays chain");
    Tree16VerifyModelFacts gdn_unsupported = eager;
    gdn_unsupported.gdn_tree_supported     = false;
    expect(!tree16_round_readiness(gdn_unsupported, plan, plan.total_scratch_bytes).active,
           "GDN tree unsupported stays chain");
    Tree16VerifyModelFacts ple_unsupported = eager;
    ple_unsupported.ple_tree_supported     = false;
    expect(!tree16_round_readiness(ple_unsupported, plan, plan.total_scratch_bytes).active,
           "PLE tree unsupported stays chain");
    const Tree16RoundReadiness starved =
        tree16_round_readiness(eager, plan, plan.total_scratch_bytes - 1);
    expect(!starved.active && starved.policy == Tree16VerifyGate::Ready &&
               starved.state == Tree16StateGate::BudgetBlocked,
           "insufficient headroom keeps the eager round on the chain verifier");

    // Switch semantics feeding the captured-round expression: default ON, explicit 0 off, and a
    // DFlash2 tree scratch request only when the switch is on; env_on=false (capturing) never
    // requests scratch / never becomes tree-active.
    expect(strata::spec::df2_tree16_cal_value_enabled(nullptr),
           "NINFER_DF2_TREE16_CAL defaults ON when unset");
    expect(strata::spec::df2_tree16_cal_value_enabled("1"),
           "NINFER_DF2_TREE16_CAL=1 is ON");
    expect(!strata::spec::df2_tree16_cal_value_enabled("0"),
           "NINFER_DF2_TREE16_CAL=0 is OFF");
    expect(!strata::spec::df2_tree16_scratch_requested(false, true),
           "captured/off switch does not request tree scratch on DFlash2");
    expect(strata::spec::df2_tree16_scratch_requested(true, true),
           "eager DFlash2 with switch on requests tree scratch");
    expect(!strata::spec::df2_tree16_scratch_requested(true, false),
           "MTP/no-draft never requests tree scratch");

    if (failures != 0) {
        std::fprintf(stderr, "tree16_captured_chain: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("tree16_captured_chain: ALL PASS\n");
    return 0;
}
