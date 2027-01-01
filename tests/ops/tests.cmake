set(ninfer_op_tests
  add_bias
  gelu
  silu_mul
  residual_add
  sigmoid_mul
  rmsnorm_pack_tail
  fused_rmsnorm
  l2norm
  gated_delta_net
  kimi_delta_attention
  causal_conv1d_silu
  layer_norm
  embedding
  argmax
  rope
  vision_pos_embed
  sampling
  scalar
  cast
  prepare_ragged_prefix
  scatter
  scatter_bf16_batch
  target_logprobs
  logits_topk
  position)
foreach(op IN LISTS ninfer_op_tests)
  ninfer_add_op_test(ninfer_${op}_test
    SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_${op}.cpp"
    LIBRARIES ninfer_ops)
endforeach()

ninfer_add_op_test(ninfer_linear_topk_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_linear_topk.cu"
  LIBRARIES ninfer_ops)

# Host-only: T16 task-79 log_z_tail contract (reference formula vs brute-force softmax over a
# small vocabulary; valid-row exclusion; tail==0 floor; chunked producer partials; U<16 columns;
# workspace capacity flag).
ninfer_add_op_test(ninfer_linear_topk_logz_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_linear_topk_logz.cpp"
  LIBRARIES ninfer_ops)

# Router batch-shape determinism: T=1..32 share TokenTile bitwise and the T=1 two-phase logits
# path reproduces the TokenTile score values and selection.
ninfer_add_op_test(ninfer_topk_softmax_route_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_topk_softmax_route.cpp"
  LIBRARIES ninfer_ops)

# The Device GGML block decoders against the Host reference (itself pinned to gguf-py on the same
# real blocks), so the two written-out implementations have to agree.
ninfer_add_op_test(ninfer_ggml_block_decode_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_ggml_block_decode.cu"
  LIBRARIES ninfer_ops)

# The GGML-encoded Linear itself: the kernel reads the stored blocks and must reproduce the Host
# reference's decode-and-dot for every carried encoding.
ninfer_add_op_test(ninfer_ggml_linear_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_ggml_linear.cu"
  LIBRARIES ninfer_ops)

# The GGML embedding gather: a decoded table row, checked against the Host decode of the same bytes.
ninfer_add_op_test(ninfer_ggml_embedding_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_ggml_embedding.cu"
  LIBRARIES ninfer_ops)

# The GGML routed-SwiGLU core: three-bank addressing, the BF16 SiLU product and the coefficient
# epilogue, checked against a host reference per encoding combination.
ninfer_add_op_test(ninfer_ggml_experts_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_ggml_experts.cu"
  LIBRARIES ninfer_ops)

# CPU reference for the 4-token-block QSA KV-stream residency/CLOCK planner (host-only, no CUDA).
ninfer_add_op_test(ninfer_qsa_kv_stream_plan_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_qsa_kv_stream_plan.cpp"
  LIBRARIES ninfer_ops)

# Serial GPU reference for the 4-token-block QSA KV-stream residency planner; parity against
# the CPU oracle (kv_stream_plan.h).
ninfer_add_op_test(ninfer_qsa_kv_stream_resolve_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_qsa_kv_stream_resolve.cu"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_qsa_kv_stream_qsa_resolve_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_qsa_kv_stream_qsa_resolve.cu"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_candidate_selector_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_candidate_selector.cpp"
  LIBRARIES ninfer_ops)

# P1: the prediction ring's contract - one head per write, the newest `depth` entries readable in
# sequence order, and an oversized guess refused as a whole.
ninfer_add_op_test(ninfer_pred_ring_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_pred_ring.cpp"
  LIBRARIES ninfer_ops)

# S2-4: the id->slot kernel, against a host scan of the same table.
ninfer_add_op_test(ninfer_route_slots_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_route_slots.cpp"
  LIBRARIES ninfer_ops)

# P5.2: the split layer's placement tables - the batched expansion of its three runs must be the
# single-run expansion with the launch shared, and both must follow the documented rules.
ninfer_add_op_test(ninfer_expert_placements_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_expert_placements.cpp"
  LIBRARIES ninfer_ops)


ninfer_add_op_test(ninfer_softmax_attention_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/softmax_attention/main.cpp"
          "${CMAKE_CURRENT_LIST_DIR}/softmax_attention/causal_cache.cpp"
          "${CMAKE_CURRENT_LIST_DIR}/softmax_attention/plain_and_packed.cpp"
          "${CMAKE_CURRENT_LIST_DIR}/softmax_attention/noncausal64.cpp"
          "${CMAKE_CURRENT_LIST_DIR}/softmax_attention/context.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_sliding_window_attention_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_sliding_window_attention.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_kv_cache_append_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_kv_cache_append.cpp"
  LIBRARIES ninfer_ops)

# Split ownership, mirror knife 1: the Host page record -> operator plane repack, accepted by
# decoding through the CPU partial's own read-back paths.
ninfer_add_op_test(ninfer_kv_host_partial_mirror_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_kv_host_partial_mirror.cpp"
  LIBRARIES ninfer_ops)

# port (sm_89) T116: block-scaled FP8 weight views. Host-only: it grades the geometry and the
# native Weight metadata a block-scaled parent hands to a consumer, so it needs no device.
ninfer_add_op_test(ninfer_moe_weight_views_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_moe_weight_views.cpp"
  LIBRARIES ninfer_ops)

# port (sm_89) T114: block-FP8 routed experts on Ada, plus the NVFP4 refusal that records the
# hardware verdict. The kernels are compiled into the sm_89 build; only the NVFP4 branch is dead.
ninfer_add_op_test(ninfer_moe_block_scaled_fp8_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_moe_block_scaled_fp8.cpp"
  LIBRARIES ninfer_ops)

# port (sm_89) T115: the CPU NVFP4 expert kernel. It instantiates the same AVX2 contract the
# shipped kernel uses, so it needs the same ISA flags and runs on the CPU only.
ninfer_add_op_test(ninfer_moe_cpu_nvfp4_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_moe_cpu_nvfp4.cpp"
  LIBRARIES ninfer_ops)
target_compile_options(ninfer_moe_cpu_nvfp4_test PRIVATE -mavx2 -mfma -mf16c)

ninfer_add_op_test(ninfer_rmsnorm_rope_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_rmsnorm_rope.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_rmsnorm_rope_2d_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_rmsnorm_rope_2d.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_context_kv_materialize_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_context_kv_materialize.cpp"
  LIBRARIES ninfer_ops)

# NVFP4 KV storage (E2M1 code + E4M3 scales) only exists in Blackwell (sm_120a)
# builds, so the NVFP4-only variant is registered only when the kernels exist.
if(NINFER_ENABLE_NVFP4)
  add_test(NAME ninfer_kv_cache_append_nvfp4_test
    COMMAND ninfer_kv_cache_append_test --nvfp4-only)
  set_tests_properties(ninfer_kv_cache_append_nvfp4_test PROPERTIES SKIP_RETURN_CODE 77)
endif()

add_test(NAME ninfer_kv_cache_append_k8v4_test
  COMMAND ninfer_kv_cache_append_test --k8v4-only)

set_tests_properties(ninfer_kv_cache_append_k8v4_test PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_op_test(ninfer_prepare_masked_block_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_prepare_masked_block.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_sparse_moe_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_sparse_moe.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_mtp_pack_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_mtp_pack.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_mtp_round_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_mtp_round.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_speculative_round_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_speculative_round.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_attn_input_proj_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_attn_input_proj.cpp"
  LIBRARIES ninfer_ops)

## Host-only Q8 attention-input route contract: the target decode/verify band T=1..48 must
# share the canonical split-K MMA route instead of giving T=1 a private GEMV reduction.
ninfer_add_op_test(ninfer_attn_input_plan_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_attn_input_plan.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_gdn_input_proj_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_gdn_input_proj.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_dynamic_grouped_conv_prepare_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_dynamic_grouped_conv_prepare.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_linear_dynamic_grouped_conv_add_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_linear_dynamic_grouped_conv_add.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_gdn_input_proj_conv_snapshot_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_gdn_input_proj_conv_snapshot.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_gdn_input_proj_conv_record_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_gdn_input_proj_conv_record.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_gated_delta_net_replay_record_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_gated_delta_net_replay_record.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_gdn_replay_fold_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_gdn_replay_fold.cpp"
  LIBRARIES ninfer_ops)

# task-50: Tree-16 GDN per-node verify / accepted-path fold host reference (geometry, DFS
# working/saved copies vs chain on every root-to-node path, path-gathered fold). Host-only.
ninfer_add_op_test(ninfer_tree16_gdn_host_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_tree16_gdn.cpp"
  LIBRARIES ninfer_model_runtime ninfer_ops)

include("${CMAKE_CURRENT_LIST_DIR}/linear/tests.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/linear_add/tests.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/linear_pair/tests.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/linear_swiglu/tests.cmake")

ninfer_add_op_test(ninfer_moe_int8_mma_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_moe_int8_mma.cu"
  LIBRARIES ninfer_ops)
include("${CMAKE_CURRENT_LIST_DIR}/gated_residual/tests.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/dflash2/tests.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/softmax_attention/qsa/tests.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/rmsnorm/tests.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/gdn_control/tests.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/ple/tests.cmake")
# port (sm_89): the Qwen4Exp expert row (H2560/I640/E512/K10) with the gate and up matrices in two
# objects, which is how the shipped artifact stores its q4 experts.
ninfer_add_op_test(ninfer_moe_qwen4exp_split_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_moe_qwen4exp_split.cpp"
  LIBRARIES ninfer_ops)
