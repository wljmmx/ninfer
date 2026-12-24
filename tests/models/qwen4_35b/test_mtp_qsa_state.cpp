#include "core/layout.h"
#include "models/common/text_arch/state/decoder_state.h"
#include "models/common/text_arch/state/qsa_own_kv_state.h"
#include "ninfer/ops/qsa.h"
#include "ops/softmax_attention/qsa/norm_gain.h"

#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace {

namespace q36 = ninfer::models::text_arch;

int failures = 0;

void expect(bool condition, std::string_view message) {
    if (condition) { return; }
    ++failures;
    std::cerr << "FAIL: " << message << '\n';
}

q36::DecoderStateSpec decoder_spec() {
    return q36::DecoderStateSpec{
        .full_attention_layers     = 2,
        .mtp_layers                = 1,
        .capacity                  = 129,
        .kv_heads                  = 2,
        .attention_head_dim        = 256,
        .kv_storage                = ninfer::KvCacheStorage::BFloat16,
        .enable_mtp                = true,
        .text_physical_page_groups = 5,
        .mtp_physical_page_groups  = 4,
    };
}

q36::QsaCacheSpec mtp_qsa_spec() {
    return q36::QsaCacheSpec{
        .indexed_layers        = 1,
        .index_head_dim        = 128,
        .index_blocks_per_page = 16,
        .tail_columns          = 3,
        .state_slots           = 4,
    };
}

void test_separate_mtp_qsa_plan() {
    q36::DecoderStateSpec spec = decoder_spec();
    spec.qsa = q36::QsaCacheSpec{
        .indexed_layers        = 2,
        .index_head_dim        = 128,
        .index_blocks_per_page = 16,
        .tail_columns          = 3,
        .state_slots           = 3,
    };
    spec.mtp_qsa = mtp_qsa_spec();
    ninfer::LayoutBuilder builder;
    const q36::DecoderStateLayout layout = q36::plan_decoder_state(builder, spec);
    (void)builder.finish(256);

    expect(layout.text_kv.qsa.has_value() && layout.mtp_kv && layout.mtp_kv->qsa.has_value(),
           "text and MTP QSA cache specs plan independently");
    const auto& text_qsa = *layout.text_kv.qsa;
    const auto& mtp_qsa  = *layout.mtp_kv->qsa;
    expect(text_qsa.spec.indexed_layers == 2 && text_qsa.spec.state_slots == 3 &&
               text_qsa.index.size() == 2,
           "text QSA keeps its own layer/state-slot space");
    expect(mtp_qsa.spec.indexed_layers == 1 && mtp_qsa.spec.state_slots == 4 &&
               mtp_qsa.index.size() == 1 && mtp_qsa.tail_keys.size() == 1 &&
               mtp_qsa.tail_rope.size() == 1,
           "MTP QSA has one indexed layer and one tail slot set");
    expect(mtp_qsa.index.front().shape == std::array<std::int32_t, 4>{128, 16, 1, 4},
           "MTP QSA index plane uses the MTP cache's own physical page count");
    expect(mtp_qsa.tail_keys.front().shape[0] == 128 &&
               mtp_qsa.tail_keys.front().shape[1] == 3 &&
               mtp_qsa.tail_keys.front().shape[2] == 4,
           "MTP QSA tail keys have index-head x tail-column x state-slot shape");
    expect(mtp_qsa.tail_rope.front().shape[0] == 3 &&
               mtp_qsa.tail_rope.front().shape[1] == 4 &&
               mtp_qsa.decode_columns.shape[0] > 0,
           "MTP QSA tail coordinates and decode columns are allocated");
    expect(!layout.mtp_kv->streamed_qsa,
           "MTP QSA first arm is device-paged, not a streamed host tier");
    expect(layout.mtp_kv->payload_bytes() ==
               layout.mtp_kv->pages.payload_bytes() + mtp_qsa.payload_bytes(),
           "MTP KV payload accounting includes its separate QSA allocation");

    // No MTP QSA requested: the existing text-only plan remains unchanged.
    spec.mtp_qsa.reset();
    ninfer::LayoutBuilder plain_builder;
    const q36::DecoderStateLayout plain = q36::plan_decoder_state(plain_builder, spec);
    (void)plain_builder.finish(256);
    expect(plain.mtp_kv && !plain.mtp_kv->qsa.has_value(),
           "absent mtp_qsa plans no MTP QSA state");
}

void test_mtp_qsa_requires_mtp() {
    q36::DecoderStateSpec spec = decoder_spec();
    spec.enable_mtp = false;
    spec.mtp_physical_page_groups = 0;
    spec.mtp_qsa = mtp_qsa_spec();
    ninfer::LayoutBuilder builder;
    bool threw = false;
    try {
        (void)q36::plan_decoder_state(builder, spec);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    expect(threw, "mtp_qsa without enabled MTP is rejected");
}

void test_mtp_qsa_not_streamed_at_large_context() {
    q36::DecoderStateSpec spec = decoder_spec();
    spec.capacity = 131072;
    spec.text_physical_page_groups = 2048;
    spec.mtp_physical_page_groups = 2048;
    spec.mtp_qsa = mtp_qsa_spec();
    ninfer::LayoutBuilder builder;
    const q36::DecoderStateLayout layout = q36::plan_decoder_state(builder, spec);
    (void)builder.finish(256);
    expect(layout.mtp_kv && layout.mtp_kv->qsa.has_value(),
           "MTP QSA plans at a QSA-stream-default context");
    expect(!layout.mtp_kv->streamed_qsa &&
               layout.mtp_kv->qsa->index.size() == 1 &&
               layout.mtp_kv->qsa->index.front().shape[3] == 2048,
           "MTP QSA keeps page-major index planes even at 131072 context");
}

void test_lane_snapshot_rollback() {
    q36::QsaOwnKvLaneState lane;
    expect(lane.visible_tokens() == 0 && lane.complete_groups() == 0 &&
               lane.tail_tokens() == 0 && lane.epoch() == 0,
           "new MTP QSA lane starts empty");
    lane.append_rows(2046);
    expect(lane.visible_tokens() == 2046 && lane.complete_groups() == 511 &&
               lane.tail_tokens() == 2,
           "prefix publishes groups and unfinished tail");
    const q36::QsaOwnKvLaneSnapshot before = lane.snapshot();
    lane.append_rows(4);
    expect(lane.visible_tokens() == 2050 && lane.complete_groups() == 512 &&
               lane.tail_tokens() == 2,
           "speculative window is visible before commit");
    lane.commit_window(before, 4, 2);
    expect(lane.visible_tokens() == 2048 && lane.complete_groups() == 512 &&
               lane.tail_tokens() == 0 && lane.epoch() == before.epoch + 2,
           "accepted prefix completes old tail and hides rejected rows");

    // A stale snapshot must not commit against the newer window.
    bool stale_threw = false;
    try {
        lane.commit_window(before, 4, 2);
    } catch (const std::invalid_argument&) {
        stale_threw = true;
    }
    expect(stale_threw, "stale QSA lane snapshot is rejected");

    // Crossing the boundary again, then accepting zero: full rollback keeps only the snapshot.
    const q36::QsaOwnKvLaneSnapshot at2048 = lane.snapshot();
    lane.append_rows(4);
    lane.commit_window(at2048, 4, 0);
    expect(lane.visible_tokens() == 2048 && lane.complete_groups() == 512 &&
               lane.tail_tokens() == 0,
           "zero accepted rows roll the visible window back completely");
    bool accepted_threw = false;
    try {
        lane.commit_window(lane.snapshot(), 1, 2);
    } catch (const std::invalid_argument&) {
        accepted_threw = true;
    }
    expect(accepted_threw, "accepted count above window is rejected");

    const q36::QsaOwnKvLaneSnapshot old = lane.snapshot();
    lane.invalidate();
    expect(lane.visible_tokens() == 0 && lane.epoch() == old.epoch + 2,
           "invalidate drops visible state and skips the next epoch");
    bool invalid_threw = false;
    try {
        lane.commit_window(old, 0, 0);
    } catch (const std::invalid_argument&) {
        invalid_threw = true;
    }
    expect(invalid_threw, "pre-invalidate snapshot is rejected");

    q36::QsaOwnKvLaneState empty_lane;
    const q36::QsaOwnKvLaneSnapshot empty_snapshot = empty_lane.snapshot();
    empty_lane.invalidate();
    bool empty_threw = false;
    try {
        empty_lane.commit_window(empty_snapshot, 0, 0);
    } catch (const std::invalid_argument&) {
        empty_threw = true;
    }
    expect(empty_threw, "invalidate rejects even a zero-visible pre-invalidate snapshot");

    lane.reset_to(262147);
    expect(lane.visible_tokens() == 262147 && lane.complete_groups() == 65536 &&
               lane.tail_tokens() == 3,
           "hydrating a lane from a resumed frontier exposes its complete groups and tail");
    const q36::QsaOwnKvLaneSnapshot before_reset = lane.snapshot();
    lane.reset_to(2052);
    expect(lane.visible_tokens() == 2052 && lane.complete_groups() == 513 &&
               lane.tail_tokens() == 0,
           "second hydration replaces visibility without appending rows");
    bool old_after_reset = false;
    try {
        lane.commit_window(before_reset, 0, 0);
    } catch (const std::invalid_argument&) {
        old_after_reset = true;
    }
    expect(old_after_reset, "reset_to invalidates snapshots taken before hydration");
}

void test_qsa_prepare_norm_conventions() {
    using ninfer::ops::detail::qsa::qsa_norm_gain;
    expect(qsa_norm_gain(0.25F, true) == 1.25F,
           "folded QSA norm convention applies gain 1 + weight");
    expect(qsa_norm_gain(0.25F, false) == 0.25F,
           "raw Qwen4 MTP norm convention applies weight directly");
    ninfer::ops::QsaPrepareParameters defaults{};
    expect(defaults.norm_unit_offset,
           "QsaPrepareParameters defaults to the existing unit-offset convention");
    const ninfer::ops::QsaPrepareParameters raw{
        .rms_epsilon = 1e-6F, .rope_theta = 1e7F, .norm_unit_offset = false};
    expect(!raw.norm_unit_offset, "QsaPrepareParameters can carry the raw MTP convention");
}

} // namespace

int main() {
    test_separate_mtp_qsa_plan();
    test_mtp_qsa_requires_mtp();
    test_mtp_qsa_not_streamed_at_large_context();
    test_lane_snapshot_rollback();
    test_qsa_prepare_norm_conventions();
    if (failures != 0) {
        std::cerr << "MTP QSA state: " << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "MTP QSA state: PASS\n";
    return 0;
}
