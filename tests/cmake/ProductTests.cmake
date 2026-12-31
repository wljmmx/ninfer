ninfer_add_test(ninfer_media_decode_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_media_decode.cpp"
  LIBRARIES ninfer_media_decode)

ninfer_add_test(ninfer_prompt_input_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_prompt_input.cpp"
  LIBRARIES ninfer_product_prompt_input)

ninfer_add_test(ninfer_pretty_logging_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_pretty_logging.cpp"
  LIBRARIES ninfer_product_logging)

ninfer_add_test(ninfer_perplexity_evaluation_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_perplexity_evaluation.cpp"
          ${PROJECT_SOURCE_DIR}/apps/perplexity/evaluation.cpp
  LIBRARIES ninfer_core ninfer_artifact)

target_include_directories(ninfer_perplexity_evaluation_test PRIVATE
  ${PROJECT_SOURCE_DIR}/apps/perplexity)

ninfer_add_test(ninfer_cli_options_test
  NEEDS_SOURCE_DIR
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_cli_options.cpp"
  LIBRARIES ninfer_product_config)

ninfer_add_test(ninfer_openai_schema_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_openai_schema.cpp"
  LIBRARIES ninfer_serve)

ninfer_add_test(ninfer_openai_responses_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_openai_responses.cpp"
  LIBRARIES ninfer_serve)

ninfer_add_test(ninfer_openai_responses_store_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_openai_responses_store.cpp"
  LIBRARIES ninfer_serve)

ninfer_add_test(ninfer_anthropic_schema_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_anthropic_schema.cpp"
  LIBRARIES ninfer_serve)

# bc70d7c8 regression: committed tool events drive every protocol encoder, incomplete calls stay
# out of history, and streamed argument bytes match the terminal aggregate exactly.
ninfer_add_test(ninfer_qwen3_5_tool_streaming_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_tool_streaming.cpp"
  LIBRARIES ninfer_serve)

ninfer_add_test(ninfer_serve_options_test
  NEEDS_SOURCE_DIR
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_serve_options.cpp"
  LIBRARIES ninfer_serve)

ninfer_add_test(ninfer_request_log_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_request_log.cpp"
  LIBRARIES ninfer_serve)

ninfer_add_test(ninfer_metrics_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_metrics.cpp"
  LIBRARIES ninfer_serve)

ninfer_add_test(ninfer_monitor_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_monitor.cpp"
  LIBRARIES ninfer_serve)

ninfer_add_test(ninfer_runtime_control_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_runtime_control.cpp"
  LIBRARIES ninfer_serve)

ninfer_add_test(ninfer_http_error_handler_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_http_error_handler.cpp"
  LIBRARIES ninfer_serve)

ninfer_add_test(ninfer_http_transport_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_http_transport.cpp"
  LIBRARIES ninfer_serve)

# task-31: /control/state.tiers JSON shape (nulls + unobserved, no fake zeros) and the schema-27
# request_done telemetry fields (speculative.draft_ms, memory.kv_in_vram_bytes, copies_declined,
# cpu_experts, tier_fallback). Pure host, links the serve library.
ninfer_add_test(ninfer_three_tier_telemetry_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_three_tier_telemetry.cpp"
  LIBRARIES ninfer_serve)

# Needs a real artifact and a Device; the script returns 77 (CTest SKIP) when
# NINFER_TEST_ARTIFACT is not set, like the other _real tests.
add_test(NAME ninfer_serve_shutdown_real_test
  COMMAND ${Python3_EXECUTABLE} -B ${PROJECT_SOURCE_DIR}/tests/test_serve_shutdown_real.py
          $<TARGET_FILE:ninfer-serve>)
set_tests_properties(ninfer_serve_shutdown_real_test PROPERTIES SKIP_RETURN_CODE 77)

# The KL estimator behind `--token-topk`: hand-computable distributions, the two truncations the
# candidate lists introduce, and the record/segment plumbing. Stdlib only, no Device, no artifact.
add_test(NAME ninfer_kl_div_test
  COMMAND ${Python3_EXECUTABLE} -B ${PROJECT_SOURCE_DIR}/tests/test_kl_div.py)
