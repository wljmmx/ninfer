# This target deliberately receives no src/, CUDA, artifact, kernel, or target
# include root. It proves that the public product headers stand alone.
add_executable(ninfer_public_api_test "${CMAKE_CURRENT_LIST_DIR}/../test_public_api.cpp")
target_include_directories(ninfer_public_api_test PRIVATE ${PROJECT_SOURCE_DIR}/include)
add_test(NAME ninfer_public_api_test COMMAND ninfer_public_api_test)

ninfer_add_test(ninfer_device_test       SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_device.cpp"
  LIBRARIES ninfer_core ninfer_artifact)

set_tests_properties(ninfer_device_test PROPERTIES
  ENVIRONMENT_MODIFICATION "NINFER_CUDA_SYNC=unset:")
set(sync_modes spin blocking yield auto)
set(sync_flags 1 4 2 0)
foreach(mode flags IN ZIP_LISTS sync_modes sync_flags)
  add_test(NAME ninfer_device_sync_${mode}_test COMMAND ninfer_device_test ${flags})
  # ENVIRONMENT_MODIFICATION (not ENVIRONMENT) is per test and restored afterwards.
  # The legacy ENVIRONMENT form leaves the empty value set for every following test,
  # and an empty NINFER_CUDA_SYNC is not a valid mode, so device init throws in all of
  # them; that made unrelated tests fail purely on suite order.
  set_tests_properties(ninfer_device_sync_${mode}_test PROPERTIES
    ENVIRONMENT_MODIFICATION "NINFER_CUDA_SYNC=set:${mode}" SKIP_RETURN_CODE 77)
endforeach()
foreach(mode IN ITEMS invalid empty)
  add_test(NAME ninfer_device_sync_${mode}_test COMMAND ninfer_device_test --invalid-sync)
endforeach()
set_tests_properties(ninfer_device_sync_invalid_test PROPERTIES
  ENVIRONMENT_MODIFICATION "NINFER_CUDA_SYNC=set:invalid")
set_tests_properties(ninfer_device_sync_empty_test PROPERTIES
  ENVIRONMENT_MODIFICATION "NINFER_CUDA_SYNC=set:")

ninfer_add_test(ninfer_decode_graph_test SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_decode_graph.cpp"
  LIBRARIES ninfer_core ninfer_artifact)

ninfer_add_test(ninfer_shape_class_test SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_shape_class.cpp")

# task-42: QSA host-tier long-prefill serial fallback: pure policy + simulated C8 scheduling
# passes over the real Scheduler cursor. Host-only, no device or model needed.
ninfer_add_test(ninfer_prefill_host_tier_serial_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../core/test_prefill_host_tier_serial.cpp"
  LIBRARIES ninfer_core ninfer_artifact ninfer_runtime_support)

# task-47: measured prefill-merge throughput gate (merged vs single-lane tokens/s), hysteresis
# band and timed/shape-change probe backoff. Host-only, no device or model needed.
ninfer_add_test(ninfer_prefill_merge_throughput_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../core/test_prefill_merge_throughput.cpp"
  LIBRARIES ninfer_core ninfer_artifact)

# task-52: dynamic P0-7 decode-turn quota for long single-lane prefill turns beside a ready
# decode lane. Pure host arithmetic, no device/model/worker.
ninfer_add_test(ninfer_prefill_decode_quota_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../core/test_prefill_decode_quota.cpp"
  LIBRARIES ninfer_core ninfer_artifact)

# task-58: C8 true-8 state<->EC dynamic eligibility, idle tail-shrink hysteresis/cooldown,
# released-state credit/ceiling and admission-pre grow funding. Host-only.
ninfer_add_test(ninfer_state_ec_dynamic_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../core/test_state_ec_dynamic.cpp"
  LIBRARIES ninfer_core ninfer_artifact)

# Opt-in controller-owned q4native 262k recipe (docs section 186): pure host mapping and the live
# scheduler policy, no device or model needed.
ninfer_add_test(ninfer_controller_recipe_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_controller_recipe.cpp")

# task-30: graph/pool/doorbell capabilities default on; env vars are opt-out experiments only.
ninfer_add_test(ninfer_layer_capture_defaults_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_layer_capture_defaults.cpp")

# task-20: q4native split path's SlowPoolDial hook (tick, 32-layer window, host-alias evidence)
# and the task-19 signal entry. Host-only: no device, model or worker needed.
ninfer_add_test(ninfer_controller_split_pool_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../core/test_controller_split_pool.cpp"
  LIBRARIES ninfer_core ninfer_artifact)

# Free-headroom expert-pool growth: per-mode bands, hysteresis/band convergence, pressure and
# WDDM-recovery baseline protection, and QSA floor handling. Host-only.
ninfer_add_test(ninfer_controller_headroom_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../core/test_controller_headroom.cpp"
  LIBRARIES ninfer_core ninfer_artifact)

# WDDM pressure release recovery: pre-pressure baseline save, pool/QSA restore plan and
# graph-recapture/re-enable state machine. Pure host, no device/model/worker.
ninfer_add_test(ninfer_wddm_recovery_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../core/test_wddm_recovery.cpp")

# task-39 P1 step 1: model-family-neutral slot-major StateImage descriptor + pure VMM geometry.
ninfer_add_test(ninfer_state_image_slot_layout_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../core/test_state_image_slot_layout.cpp"
  LIBRARIES ninfer_core ninfer_artifact ninfer_model_runtime)

# The GGML block decoders against gguf-py: the fixture carries real blocks from the packed Qwen4Exp
# artifact plus an independent implementation's values (tools/qwen4exp/emit_ggml_dequant_fixture.py).
ninfer_add_test(ninfer_ggml_dequant_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../core/test_ggml_dequant.cpp"
  LIBRARIES ninfer_core ninfer_artifact)

ninfer_add_test(ninfer_q8_0_transcode_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../core/test_q8_0_transcode.cpp"
  LIBRARIES ninfer_core)

ninfer_add_test(ninfer_mtp_resident_policy_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../core/test_mtp_resident_policy.cpp"
  LIBRARIES ninfer_core)

ninfer_add_test(ninfer_tensor_test       SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_tensor.cpp"
  LIBRARIES ninfer_core ninfer_artifact)

ninfer_add_test(ninfer_arena_test        SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_arena.cpp"
  LIBRARIES ninfer_core ninfer_artifact)

ninfer_add_test(ninfer_kv_cache_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_kv_cache.cpp"
  LIBRARIES ninfer_core ninfer_artifact)

ninfer_add_test(ninfer_host_context_arena_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_host_context_arena.cpp"
  LIBRARIES ninfer_core ninfer_artifact)

ninfer_add_test(ninfer_kv_spill_file_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_kv_spill_file.cpp"
  LIBRARIES ninfer_core ninfer_artifact)

ninfer_add_test(ninfer_vmm_pool_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_vmm_pool.cpp"
  LIBRARIES ninfer_core ninfer_artifact)

ninfer_add_test(ninfer_expert_pool_resize_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_expert_pool_resize.cpp"
  LIBRARIES ninfer_core ninfer_artifact)

ninfer_add_test(ninfer_state_store_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_state_store.cpp"
  LIBRARIES ninfer_core ninfer_artifact)

ninfer_add_test(ninfer_gdn_replay_records_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_gdn_replay_records.cpp"
  LIBRARIES ninfer_core ninfer_artifact)

set_tests_properties(
  ninfer_device_test
  ninfer_decode_graph_test
  ninfer_arena_test
  ninfer_kv_cache_test
  ninfer_host_context_arena_test
  ninfer_vmm_pool_test
  ninfer_expert_pool_resize_test
  ninfer_state_store_test
  PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_host_timing_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_host_timing.cpp"
  LIBRARIES ninfer_core ninfer_artifact)

ninfer_add_test(ninfer_jinja_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../text/test_jinja.cpp"
  LIBRARIES ninfer_jinja ninfer::json)

add_test(NAME ninfer_chat_templates_test
  COMMAND ${Python3_EXECUTABLE} -B ${PROJECT_SOURCE_DIR}/tests/text/test_chat_templates.py
          $<TARGET_FILE:ninfer_jinja_test>)

ninfer_add_test(ninfer_expert_cache_test SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_expert_cache.cpp" LIBRARIES ninfer_core ninfer_artifact)

# task-90/task-91: upload_one must take the validated arena snapshot (never the raw
# arena_image pointer) and keep the artifact fallback for refusal/the legacy default.
ninfer_add_test(ninfer_arena_snapshot_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_arena_snapshot.cpp"
  LIBRARIES ninfer_core ninfer_artifact)

# task-94: HostExpertResidency arena leases: claim skip while leased, probe non-leasing,
# token-scoped/idempotent release, legacy-token-only uploads_settled.
ninfer_add_test(ninfer_host_arena_lease_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_host_arena_lease.cpp"
  LIBRARIES ninfer_model_runtime ninfer_core ninfer_artifact)

# task-94: synthetic RING2 feed: sync and async/ahead feeds must take token leases and release
# them only after the recorded completion event (wait_for_progress event query) lands.
ninfer_add_test(ninfer_expert_cache_ring_lease_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_expert_cache_ring_lease.cpp"
  LIBRARIES ninfer_core ninfer_artifact)

# Per-bank slot pricing: 40 narrow banks plus one wide one, which is the 35B-A3B MTP shape. Covers the
# stride/bias arithmetic the Device placement table performs, address disjointness, and the grow /
# shrink round trip that the artifact-level resize tests cannot reach (they run a 40-bank artifact,
# which stays on the flat layout).
ninfer_add_test(ninfer_expert_cache_per_bank_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_expert_cache_per_bank.cpp"
  LIBRARIES ninfer_core ninfer_artifact)

# The KV tier protocol and the prefetch queue: both are header-only seams with no GPU dependency.
ninfer_add_test(ninfer_kv_seam_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/kv_seam_test.cpp"
  LIBRARIES ninfer_core ninfer_artifact)

# The RESP transport for the LMCache remote tier: encoding always runs, the round trip runs only
# when NINFER_RESP_PORT points at a Redis (77 = skipped otherwise). ws2_32 arrives transitively
# through ninfer_core (core/resp.h owns the Winsock dependency), so tests never spell it out.
ninfer_add_test(ninfer_resp_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/resp_test.cpp"
  LIBRARIES ninfer_core ninfer_artifact)
set_tests_properties(ninfer_resp_test PROPERTIES SKIP_RETURN_CODE 77)

# P1-b: the LMCache key format, the consecutive-prefix rule, and the Redis-backed KV tier.
ninfer_add_test(ninfer_kv_tier_redis_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/kv_tier_redis_test.cpp"
  LIBRARIES ninfer_core ninfer_artifact)
set_tests_properties(ninfer_kv_tier_redis_test PROPERTIES SKIP_RETURN_CODE 77)

# P1-b: chunk hashing (ours, chained) and the contiguous-prefix skip length.
ninfer_add_test(ninfer_kv_reuse_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/kv_reuse_test.cpp"
  LIBRARIES ninfer_core ninfer_artifact)

# P1-b-2d: the checkpoint payload (KV spans + state spans) the KV tier has to carry.
ninfer_add_test(ninfer_kv_checkpoint_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/kv_checkpoint_test.cpp"
  LIBRARIES ninfer_core ninfer_artifact)

# L7-b: the tail chunk that rides in the LMCache state object. Header-only and free of transport, so
# the encode -> decode round trip runs without a server.
ninfer_add_test(ninfer_lmcache_state_payload_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/lmcache_state_payload_test.cpp"
  LIBRARIES ninfer_core ninfer_artifact)

# task-39/LMCache v2: per-pass state shard planning/reassembly. Host-only (no server, no GPU).
ninfer_add_test(ninfer_lmcache_state_v2_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/lmcache_state_v2_test.cpp"
  LIBRARIES ninfer_core ninfer_artifact)

# P1-b-2d: checkpoint blobs through the tier, keyed by content digest.
ninfer_add_test(ninfer_checkpoint_tier_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/checkpoint_tier_test.cpp"
  LIBRARIES ninfer_core ninfer_artifact)
set_tests_properties(ninfer_checkpoint_tier_test PROPERTIES SKIP_RETURN_CODE 77)
