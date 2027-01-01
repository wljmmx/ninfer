// task-61: host test for the idle QSA host-tier resize SSD-refusal decisions. The pure helpers
// live inline in runtime/engine/engine_core.h (namespace ninfer::runtime::qsa_resize_ssd) and
// are the same ones the Engine catch / backoff / policy-fallback paths call. No Device, no CUDA
// runtime calls: including the header and calling these inline functions links on host.
#include "runtime/engine/engine_core.h"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

int failures = 0;

void expect(bool condition, const char* message) {
    if (condition) { return; }
    ++failures;
    std::fprintf(stderr, "FAIL: %s\n", message);
}

using ninfer::models::text_arch::QsaStreamResizeReport;
namespace policy = ninfer::runtime::qsa_resize_ssd;

QsaStreamResizeReport make_report(bool enabled, std::int32_t slots, std::uint64_t window_min,
                                  std::uint64_t window_max) {
    QsaStreamResizeReport report;
    report.enabled                    = enabled;
    report.slots_before               = slots;
    report.slots_after                = slots;
    report.window_blocks_before_min   = window_min;
    report.window_blocks_before_max   = window_max;
    report.window_blocks_after_min    = window_min;
    report.window_blocks_after_max    = window_max;
    report.table_rows                 = 2;
    report.n_blocks                   = 65536;
    report.block_bytes                = 1024;
    report.layers                     = 4;
    report.slot_bytes_before =
        report.slot_bytes_after =
            static_cast<std::uint64_t>(slots) * report.block_bytes * report.layers;
    return report;
}

} // namespace

int main() {
    // ---- refused_report: a refused resize keeps the old geometry and is reported as refused ----
    {
        // Program::qsa_stream_capacity() after QsaStreamRuntime::resize_capacity rolled its layers
        // back: the runtime still holds slots=16384, window=4096-4096, QSA enabled.
        const auto current = make_report(true, 16384, 4096, 4096);
        const auto refused = policy::refused_report(current);
        expect(refused.enabled, "refused report keeps enabled");
        expect(refused.refused_ssd, "enabled QSA refusal sets refused_ssd");
        expect(refused.slots_before == 16384 && refused.slots_after == 16384,
               "refused report keeps the old slot count");
        expect(refused.window_blocks_before_min == 4096 && refused.window_blocks_after_min == 4096 &&
                   refused.window_blocks_before_max == 4096 &&
                   refused.window_blocks_after_max == 4096,
               "refused report keeps the old window geometry");
        expect(refused.slot_bytes_before == refused.slot_bytes_after,
               "refused report keeps slot bytes unchanged");
        expect(refused.table_rows == current.table_rows && refused.n_blocks == current.n_blocks &&
                   refused.block_bytes == current.block_bytes && refused.layers == current.layers,
               "refused report keeps the other geometry fields");

        // Even if a caller hands in a report whose before/after pairs disagree (e.g. a future
        // Program observing a transient geometry), the helper forces every pair equal so no caller
        // can observe a half-applied resize.
        auto inconsistent          = current;
        inconsistent.slots_before  = 16384;
        inconsistent.slots_after   = 32768;
        inconsistent.window_blocks_before_min = 4096;
        inconsistent.window_blocks_after_min  = 8192;
        inconsistent.window_blocks_before_max = 4096;
        inconsistent.window_blocks_after_max  = 8192;
        inconsistent.slot_bytes_before        = 1;
        inconsistent.slot_bytes_after         = 2;
        const auto normalized                 = policy::refused_report(inconsistent);
        expect(normalized.slots_before == normalized.slots_after &&
                   normalized.window_blocks_before_min == normalized.window_blocks_after_min &&
                   normalized.window_blocks_before_max == normalized.window_blocks_after_max &&
                   normalized.slot_bytes_before == normalized.slot_bytes_after,
               "refused report forces every before/after pair equal");
        expect(normalized.slots_after == 32768 && normalized.window_blocks_after_min == 8192,
               "refused report keeps the 'after' side as the current geometry");
        expect(normalized.refused_ssd, "normalized refusal still carries refused_ssd");

        // A disabled streamed-QSA runtime reports enabled=false; the idle resize is then a no-op
        // and must not be published as an SSD refusal.
        const auto disabled         = make_report(false, 0, 0, 0);
        const auto disabled_refused = policy::refused_report(disabled);
        expect(!disabled_refused.enabled, "disabled runtime keeps enabled=false");
        expect(!disabled_refused.refused_ssd, "disabled runtime is not reported as refused_ssd");
    }

    // ---- refusal_recovery_plan: keep old geometry, no baseline update, recapture under old
    // geometry, hand failure to pending retry, never fail-all ----
    {
        const auto plan = policy::refusal_recovery_plan();
        expect(plan.keep_current_geometry, "plan keeps the current geometry");
        expect(!plan.update_settled_baseline, "plan does not move the settled baseline");
        expect(plan.recapture_decode_graphs, "plan recaptures decode graphs under old geometry");
        expect(plan.note_recapture_pending_if_released,
               "plan hands a failed recapture to the pending-recapture retry");
        expect(plan.refresh_device_free_sample,
               "plan refreshes the device-free sample after the recapture");
        expect(plan.report_as_refused, "plan reports the refusal (refused_ssd) to callers");
        expect(!plan.escalate_to_fail_all, "idle resize refusal never escalates to fail-all");
    }

    // ---- backoff: at least 5 s, or 25 WDDM sample intervals when those are longer ----
    {
        expect(policy::refusal_backoff_until_ms(1000, 0) == 6000,
               "backoff floor 5000 ms with no sample interval");
        expect(policy::refusal_backoff_until_ms(1000, 100) == 6000,
               "backoff floor wins when 25*sample < 5000");
        expect(policy::refusal_backoff_until_ms(1000, 200) == 6000,
               "backoff 25*200 == 5000 keeps the floor");
        expect(policy::refusal_backoff_until_ms(1000, 400) == 11000,
               "backoff uses 25 sample intervals when longer than 5000 ms");
        expect(policy::refusal_backoff_until_ms(123456, 5000) == 123456 + 125000,
               "backoff adds 25 sample intervals to now");
    }

    // ---- state-profile failure counter: a refusal counts as one failed attempt ----
    {
        expect(policy::next_state_profile_failures(0) == 1, "state-profile failure 0 -> 1");
        expect(policy::next_state_profile_failures(3) == 4, "state-profile failure 3 -> 4");
    }

    // ---- policy fallback token: published only after a real refusal, deduplicated ----
    {
        std::vector<std::string> tokens;
        tokens.emplace_back("graph_released_for_memory");
        policy::append_policy_fallback(tokens, 0);
        expect(tokens.size() == 1, "no qsa_resize_ssd_refused token before any refusal");
        policy::append_policy_fallback(tokens, 1);
        expect(tokens.size() == 2 && tokens.back() == "qsa_resize_ssd_refused",
               "qsa_resize_ssd_refused appended after the first refusal");
        policy::append_policy_fallback(tokens, 5);
        expect(tokens.size() == 2, "qsa_resize_ssd_refused deduplicated on later snapshots");
        expect(tokens.front() == "graph_released_for_memory",
               "existing tokens keep their order");
        std::vector<std::string> prefilled;
        prefilled.emplace_back("qsa_resize_ssd_refused");
        policy::append_policy_fallback(prefilled, 2);
        expect(prefilled.size() == 1, "pre-existing qsa_resize_ssd_refused not duplicated");
        expect(std::string(policy::kFallbackToken) == "qsa_resize_ssd_refused",
               "fallback token text is pinned");
    }

    // ---- deferred pool-graph recapture retry policy: a permanent skip stops the retry loop ----
    {
        namespace recapture = ninfer::runtime::pool_graph_recapture;
        expect(recapture::should_schedule_pending(true, false),
               "released graphs with recapture enabled schedule a deferred pending retry");
        expect(!recapture::should_schedule_pending(true, true),
               "permanently disabled recapture never schedules a pending retry");
        expect(!recapture::should_schedule_pending(false, false) &&
                   !recapture::should_schedule_pending(false, true),
               "captured graphs never schedule a pending retry");

        const auto transient = recapture::after_attempt(true, false, 1000);
        expect(transient.pending && !transient.completed &&
                   !transient.stopped_permanently_disabled &&
                   transient.retry_at_ms == 1000 + recapture::kRetryBackoffMs &&
                   recapture::kRetryBackoffMs == 5000,
               "transient recapture failure keeps pending with the 5 s backoff");

        const auto permanent = recapture::after_attempt(true, true, 1000);
        expect(!permanent.pending && permanent.retry_at_ms == 0 &&
                   permanent.stopped_permanently_disabled && !permanent.completed,
               "permanent recapture skip clears pending and the retry time");
        const auto permanent_later = recapture::after_attempt(true, true, 6000);
        expect(!permanent_later.pending && permanent_later.retry_at_ms == 0 &&
                   permanent_later.stopped_permanently_disabled,
               "permanent recapture skip never reschedules a 5 s retry");
        const auto recaptured = recapture::after_attempt(false, true, 1000);
        expect(!recaptured.pending && recaptured.retry_at_ms == 0 && recaptured.completed &&
                   !recaptured.stopped_permanently_disabled,
               "recaptured graphs clear pending as completed");

        // QSA state-profile resize gate: a pending pool-graph recapture blocks as capturing;
        // once the permanent skip clears pending, small-band QSA growth is unblocked.
        expect(recapture::qsa_state_profile_capturing(true, false, false),
               "pending deferred recapture makes QSA resize see capturing");
        expect(!recapture::qsa_state_profile_capturing(permanent.pending, false, false),
               "after permanent skip clears pending, QSA resize is no longer blocked by capturing");
        expect(recapture::qsa_state_profile_capturing(false, true, false),
               "vision recapture pending still blocks QSA resize");
        expect(recapture::qsa_state_profile_capturing(false, false, true),
               "a recorded capture decision still blocks QSA resize");
        expect(!recapture::qsa_state_profile_capturing(false, false, false),
               "QSA resize gate is clear when nothing is capturing");
    }

    if (failures != 0) {
        std::fprintf(stderr, "qsa_resize_refusal: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("qsa_resize_refusal: ALL PASS\n");
    return 0;
}
