// SSD third-tier unified policy (task-34), pure host test.
//
// Covers src/runtime/engine/ssd_tier_policy.h without a GPU, without touching the real volume and
// without writing the process environment:
//   * directory priority (legacy QSA/KV-spill env > NINFER_TIER_SSD_DIR > temp), per-engine run
//     subdirectories, legacy flat layout, path safety and refusal of invalid explicit values;
//   * name builders/parsers for ninfer-run-<pid>, ninfer_qsa_tier_<pid>_<n>.bin and the
//     ninfer-kv-spill[...].bin forms;
//   * volume quota with the shared 2 GiB headroom, multi-store same-volume competition, separate
//     volumes, explicit capacity never truncated, automatic reduction/minimum grant, unknown free;
//   * pre-growth checks (free_low / store_full / unknown free optional vs required);
//   * sparse growth policy selection and its fallbacks;
//   * startup GC classification (live keep / stale delete / owner-unknown quarantine suggestion /
//     fixed name and unrelated files never deleted);
//   * volume-key derivation and reason-code naming used by the logs and /control/state.tiers.ssd.

#include "runtime/engine/ssd_tier_policy.h"
#include "runtime/engine/ssd_tier_runtime.h"

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace ninfer::runtime;

int failures = 0;

void check(bool condition, const char* what) {
    if (condition) { return; }
    std::fprintf(stderr, "FAILED: %s\n", what);
    ++failures;
}

constexpr std::uint64_t kKiB = 1024ULL;
constexpr std::uint64_t kMiB = 1024ULL * 1024ULL;
constexpr std::uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;

// 10 layers x 2,097,152 blocks x 2176 B (C8+1M QSA backing geometry from the design doc).
constexpr std::uint64_t kQsa42GiB = 10ULL * 2097152ULL * 2176ULL; // 45,634,027,520 B

struct FakeEnv {
    std::vector<std::pair<std::string, std::string>> values;
    const char* get(const char* name) const {
        for (const auto& item : values) {
            if (item.first == name) { return item.second.c_str(); }
        }
        return nullptr;
    }
};

const char* fake_lookup(void* context, const char* name) {
    if (context == nullptr || name == nullptr) { return nullptr; }
    return static_cast<const FakeEnv*>(context)->get(name);
}

bool contains(const std::vector<std::uint32_t>& values, std::uint32_t value) {
    for (const auto v : values) {
        if (v == value) { return true; }
    }
    return false;
}

bool alive_set_lookup(void* context, std::uint32_t pid) {
    const auto* alive = static_cast<const std::vector<std::uint32_t>*>(context);
    return alive != nullptr && contains(*alive, pid);
}

// ---------------------------------------------------------------------------------------------
// 1. Directory resolution
// ---------------------------------------------------------------------------------------------

void test_directory_priority_qsa() {
    FakeEnv env;
    env.values = {{"NINFER_QSA_HOST_TIER_DIR", "R:\\qsa-backing"},
                  {"NINFER_KV_SPILL_DIR", "R:\\spill"},
                  {"NINFER_TIER_SSD_DIR", "R:\\tier"}};
    SsdDirRequest request;
    request.store = SsdStoreKind::qsa_backing;
    request.pid = 4242;
    request.temp_dir = "C:\\Temp";
    request.qsa_file_serial = 3;

    // Legacy store-specific env wins, and keeps the historical flat layout (explicit harnesses
    // find ninfer_qsa_tier_<pid>_<serial>.bin directly in that directory).
    const SsdStoreDir dir = resolve_ssd_store_dir(request, &fake_lookup, &env);
    check(dir.ok, "qsa legacy: ok");
    check(dir.source == SsdDirSource::legacy_qsa_env, "qsa legacy: source");
    check(dir.explicit_override, "qsa legacy: explicit override");
    check(!dir.use_run_subdir, "qsa legacy: flat layout");
    check(dir.root == "R:\\qsa-backing", "qsa legacy: root");
    check(dir.directory == "R:\\qsa-backing", "qsa legacy: directory is the root");
    check(dir.file_name == "ninfer_qsa_tier_4242_3.bin", "qsa legacy: file name");
    check(dir.file_path == "R:\\qsa-backing\\ninfer_qsa_tier_4242_3.bin", "qsa legacy: file path");

    // Without the legacy env, the unified root is used with per-engine run subdirectories.
    env.values = {{"NINFER_TIER_SSD_DIR", "R:\\tier"}};
    const SsdStoreDir unified = resolve_ssd_store_dir(request, &fake_lookup, &env);
    check(unified.ok, "qsa unified: ok");
    check(unified.source == SsdDirSource::unified_env, "qsa unified: source");
    check(!unified.explicit_override, "qsa unified: not explicit override");
    check(unified.use_run_subdir, "qsa unified: run subdir");
    check(unified.directory == "R:\\tier\\ninfer-run-4242\\qsa", "qsa unified: directory");
    check(unified.file_path == "R:\\tier\\ninfer-run-4242\\qsa\\ninfer_qsa_tier_4242_3.bin",
          "qsa unified: file path");

    // Empty value == unset: falls through to the unified env.
    env.values = {{"NINFER_QSA_HOST_TIER_DIR", ""}, {"NINFER_TIER_SSD_DIR", "R:\\tier"}};
    const SsdStoreDir empty_legacy = resolve_ssd_store_dir(request, &fake_lookup, &env);
    check(empty_legacy.source == SsdDirSource::unified_env, "qsa empty legacy: unset semantics");

    // No env at all: OS temp + run subdir.
    FakeEnv none;
    const SsdStoreDir temp = resolve_ssd_store_dir(request, &fake_lookup, &none);
    check(temp.ok, "qsa temp: ok");
    check(temp.source == SsdDirSource::temp, "qsa temp: source");
    check(temp.directory == "C:\\Temp\\ninfer-run-4242\\qsa", "qsa temp: directory");

    // Trailing separator on the env directory is collapsed by the join.
    env.values = {{"NINFER_QSA_HOST_TIER_DIR", "R:\\qsa-backing\\"}};
    const SsdStoreDir trailing = resolve_ssd_store_dir(request, &fake_lookup, &env);
    check(trailing.ok && trailing.directory == "R:\\qsa-backing",
          "qsa legacy: trailing separator collapsed");
    check(trailing.file_path == "R:\\qsa-backing\\ninfer_qsa_tier_4242_3.bin",
          "qsa legacy: trailing separator file path");

    // UNC directory is accepted as absolute.
    env.values = {{"NINFER_QSA_HOST_TIER_DIR", "\\\\server\\share\\cache"}};
    const SsdStoreDir unc = resolve_ssd_store_dir(request, &fake_lookup, &env);
    check(unc.ok && unc.directory == "\\\\server\\share\\cache", "qsa legacy: UNC accepted");
}

void test_directory_priority_spill() {
    FakeEnv env;
    env.values = {{"NINFER_QSA_HOST_TIER_DIR", "R:\\qsa"},
                  {"NINFER_KV_SPILL_DIR", "R:\\spill"},
                  {"NINFER_TIER_SSD_DIR", "R:\\tier"}};
    SsdDirRequest request;
    request.store = SsdStoreKind::legacy_kv_spill;
    request.pid = 4242;
    request.temp_dir = "C:\\Temp";
    request.spill_stamp = 987654321ULL;
    request.spill_sequence = 7;

    // Legacy spill env wins; auto capacity keeps no run subdir and uses the pid-attributed name.
    SsdStoreDir dir = resolve_ssd_store_dir(request, &fake_lookup, &env);
    check(dir.ok && dir.source == SsdDirSource::legacy_spill_env, "spill legacy: source");
    check(dir.explicit_override && !dir.use_run_subdir, "spill legacy: flat layout");
    check(dir.directory == "R:\\spill", "spill legacy: directory");
    check(dir.file_name == "ninfer-kv-spill-4242-987654321-7.bin", "spill legacy: auto name");
    check(dir.file_path == "R:\\spill\\ninfer-kv-spill-4242-987654321-7.bin",
          "spill legacy: auto path");

    // Explicit NINFER_KV_SPILL_MB > 0 keeps the historical fixed file name.
    request.legacy_explicit_capacity = true;
    dir = resolve_ssd_store_dir(request, &fake_lookup, &env);
    check(dir.file_name == "ninfer-kv-spill.bin", "spill legacy: explicit fixed name");
    check(dir.file_path == "R:\\spill\\ninfer-kv-spill.bin", "spill legacy: explicit fixed path");
    request.legacy_explicit_capacity = false;

    // Unified root: run subdir, legacy-spill child, same naming.
    env.values = {{"NINFER_TIER_SSD_DIR", "R:\\tier"}};
    dir = resolve_ssd_store_dir(request, &fake_lookup, &env);
    check(dir.ok && dir.source == SsdDirSource::unified_env, "spill unified: source");
    check(dir.directory == "R:\\tier\\ninfer-run-4242\\legacy-spill", "spill unified: directory");
    check(dir.file_path ==
              "R:\\tier\\ninfer-run-4242\\legacy-spill\\ninfer-kv-spill-4242-987654321-7.bin",
          "spill unified: file path");
    request.legacy_explicit_capacity = true;
    dir = resolve_ssd_store_dir(request, &fake_lookup, &env);
    check(dir.file_name == "ninfer-kv-spill.bin", "spill unified: fixed name inside run dir");
    request.legacy_explicit_capacity = false;

    // Only the QSA legacy env is set: the spill store falls through to temp, not to the QSA dir.
    env.values = {{"NINFER_QSA_HOST_TIER_DIR", "R:\\qsa"}};
    dir = resolve_ssd_store_dir(request, &fake_lookup, &env);
    check(dir.source == SsdDirSource::temp, "spill: qsa legacy env does not leak");
    check(dir.directory == "C:\\Temp\\ninfer-run-4242\\legacy-spill", "spill temp: directory");
}

void test_directory_invalid_explicit_never_falls_back() {
    SsdDirRequest request;
    request.store = SsdStoreKind::qsa_backing;
    request.pid = 4242;
    request.temp_dir = "C:\\Temp";

    FakeEnv env;
    env.values = {{"NINFER_QSA_HOST_TIER_DIR", "relative\\qsa"},
                  {"NINFER_TIER_SSD_DIR", "R:\\tier"}};
    SsdStoreDir dir = resolve_ssd_store_dir(request, &fake_lookup, &env);
    check(!dir.ok, "invalid legacy qsa env: refused");
    check(dir.source == SsdDirSource::legacy_qsa_env, "invalid legacy qsa env: source retained");
    check(dir.reason == SsdReason::unsafe_path, "invalid legacy qsa env: unsafe_path");
    check(dir.path_safety == SsdPathSafety::relative, "invalid legacy qsa env: relative");
    check(dir.detail.find("NINFER_QSA_HOST_TIER_DIR") != std::string::npos,
          "invalid legacy qsa env: names the env");
    check(dir.directory.empty(), "invalid legacy qsa env: no silent fallback directory");

    env.values = {{"NINFER_QSA_HOST_TIER_DIR", "R:\\qsa\\..\\other"}};
    dir = resolve_ssd_store_dir(request, &fake_lookup, &env);
    check(!dir.ok && dir.reason == SsdReason::unsafe_path &&
              dir.path_safety == SsdPathSafety::dot_component,
          "invalid legacy qsa env: .. component refused");

    env.values = {{"NINFER_TIER_SSD_DIR", "not-absolute"}};
    dir = resolve_ssd_store_dir(request, &fake_lookup, &env);
    check(!dir.ok && dir.source == SsdDirSource::unified_env &&
              dir.reason == SsdReason::unsafe_path,
          "invalid unified env: refused without temp fallback");

    // Invalid spill env is refused too, even when the unified env is valid.
    request.store = SsdStoreKind::legacy_kv_spill;
    env.values = {{"NINFER_KV_SPILL_DIR", "C:relative"}, {"NINFER_TIER_SSD_DIR", "R:\\tier"}};
    dir = resolve_ssd_store_dir(request, &fake_lookup, &env);
    check(!dir.ok && dir.source == SsdDirSource::legacy_spill_env &&
              dir.reason == SsdReason::unsafe_path,
          "invalid legacy spill env: refused");

    // Temp facts are validated as well.
    request.store = SsdStoreKind::qsa_backing;
    FakeEnv none;
    request.temp_dir = "";
    dir = resolve_ssd_store_dir(request, &fake_lookup, &none);
    check(!dir.ok && dir.reason == SsdReason::invalid_directory,
          "empty temp dir: invalid_directory");
    request.temp_dir = "Temp\\relative";
    dir = resolve_ssd_store_dir(request, &fake_lookup, &none);
    check(!dir.ok && dir.reason == SsdReason::unsafe_path && dir.source == SsdDirSource::temp,
          "relative temp dir: unsafe_path");

    // A zero PID is a caller error, not a directory fallback.
    request.pid = 0;
    request.temp_dir = "C:\\Temp";
    dir = resolve_ssd_store_dir(request, &fake_lookup, &none);
    check(!dir.ok && dir.reason == SsdReason::invalid_argument, "pid 0: invalid_argument");
}

void test_path_safety() {
    check(ssd_check_dir_path("C:\\Users\\x\\AppData\\Local\\Temp") == SsdPathSafety::ok,
          "path: drive backslash ok");
    check(ssd_check_dir_path("R:/cache/tier") == SsdPathSafety::ok, "path: drive slash ok");
    check(ssd_check_dir_path("/mnt/cache") == SsdPathSafety::ok, "path: posix absolute ok");
    check(ssd_check_dir_path("\\\\server\\share\\dir") == SsdPathSafety::ok, "path: UNC ok");
    check(ssd_check_dir_path("C:\\") == SsdPathSafety::ok, "path: drive root ok");
    check(ssd_check_dir_path("R:\\console\\data") == SsdPathSafety::ok,
          "path: console is not the reserved con name");

    check(ssd_check_dir_path("") == SsdPathSafety::empty, "path: empty");
    check(ssd_check_dir_path("relative\\dir") == SsdPathSafety::relative, "path: relative");
    check(ssd_check_dir_path("C:relative") == SsdPathSafety::relative, "path: drive-relative");
    check(ssd_check_dir_path("R:\\a\\..\\b") == SsdPathSafety::dot_component,
          "path: parent component");
    check(ssd_check_dir_path("R:\\.\\b") == SsdPathSafety::dot_component,
          "path: dot component");
    check(ssd_check_dir_path("R:\\a\tb") == SsdPathSafety::control_character,
          "path: control character");
    check(ssd_check_dir_path("R:\\a<b") == SsdPathSafety::invalid_character,
          "path: invalid component character");
    check(ssd_check_dir_path("R:\\dir\\file:stream") == SsdPathSafety::invalid_character,
          "path: alternate data stream");
    check(ssd_check_dir_path("R:\\CON\\x") == SsdPathSafety::reserved_device_name,
          "path: reserved device name");
    check(ssd_check_dir_path("R:\\temp\\nul.txt") == SsdPathSafety::reserved_device_name,
          "path: reserved device name with extension");
    check(ssd_check_dir_path("R:\\temp\\COM1") == SsdPathSafety::reserved_device_name,
          "path: reserved COM1");
}

void test_volume_key() {
    check(ssd_volume_key_from_dir("R:\\tier\\qsa") == "R:", "volume: drive key");
    check(ssd_volume_key_from_dir("r:/tier/qsa") == "R:", "volume: drive key upper-cased");
    check(ssd_volume_key_from_dir("\\\\Server\\Share\\cache") == "//server/share",
          "volume: UNC key");
    check(ssd_volume_key_from_dir("/mnt/cache") == "/", "volume: posix key");
    check(ssd_volume_key_from_dir("relative") == "/", "volume: fallback key");
}

// ---------------------------------------------------------------------------------------------
// Names
// ---------------------------------------------------------------------------------------------

void test_names() {
    check(ssd_run_dir_name(4242) == "ninfer-run-4242", "run dir name");
    check(ssd_qsa_backing_file_name(4242, 3) == "ninfer_qsa_tier_4242_3.bin", "qsa name builder");
    check(ssd_kv_spill_auto_file_name(4242, 987654321ULL, 7) ==
              "ninfer-kv-spill-4242-987654321-7.bin",
          "kv spill auto name builder");

    const auto run = parse_ssd_run_dir_name("ninfer-run-4242");
    check(run.has_value() && run->pid == 4242, "run dir parse");
    check(!parse_ssd_run_dir_name("ninfer-run-0").has_value(), "run dir parse: pid 0 rejected");
    check(!parse_ssd_run_dir_name("ninfer-run-").has_value(), "run dir parse: empty pid");
    check(!parse_ssd_run_dir_name("ninfer-run-12a").has_value(), "run dir parse: non digit");
    check(!parse_ssd_run_dir_name("ninfer-run-4294967296").has_value(),
          "run dir parse: pid overflow");
    check(!parse_ssd_run_dir_name("other-12").has_value(), "run dir parse: wrong prefix");

    const auto qsa = parse_ssd_qsa_backing_name("ninfer_qsa_tier_4242_3.bin");
    check(qsa.has_value() && qsa->pid == 4242 && qsa->serial == 3, "qsa name parse");
    check(!parse_ssd_qsa_backing_name("ninfer_qsa_tier_0_3.bin").has_value(),
          "qsa parse: pid 0 rejected");
    check(!parse_ssd_qsa_backing_name("ninfer_qsa_tier_42_3_1.bin").has_value(),
          "qsa parse: extra field rejected");
    check(!parse_ssd_qsa_backing_name("ninfer_qsa_tier_42.bin").has_value(),
          "qsa parse: missing serial rejected");
    check(!parse_ssd_qsa_backing_name("ninfer_qsa_tier_42_x.bin").has_value(),
          "qsa parse: non-numeric serial rejected");
    check(!parse_ssd_qsa_backing_name("ninfer_qsa_tier_42_3.tmp").has_value(),
          "qsa parse: wrong suffix rejected");

    const auto fixed = parse_ssd_kv_spill_name("ninfer-kv-spill.bin");
    check(fixed.has_value() && fixed->fixed, "spill parse: fixed name");
    const auto legacy_auto = parse_ssd_kv_spill_name("ninfer-kv-spill-987654321-7.bin");
    check(legacy_auto.has_value() && !legacy_auto->fixed && !legacy_auto->pid_known &&
              legacy_auto->stamp == 987654321ULL && legacy_auto->sequence == 7,
          "spill parse: legacy 2-field auto (owner unknown)");
    const auto tagged = parse_ssd_kv_spill_name("ninfer-kv-spill-4242-987654321-7.bin");
    check(tagged.has_value() && !tagged->fixed && tagged->pid_known && tagged->pid == 4242 &&
              tagged->stamp == 987654321ULL && tagged->sequence == 7,
          "spill parse: pid-tagged 3-field auto");
    check(!parse_ssd_kv_spill_name("ninfer-kv-spill-0-1-2.bin").has_value(),
          "spill parse: pid 0 rejected");
    check(!parse_ssd_kv_spill_name("ninfer-kv-spill-1.bin").has_value(),
          "spill parse: one field rejected");
    check(!parse_ssd_kv_spill_name("ninfer-kv-spill-1-2-3-4.bin").has_value(),
          "spill parse: four fields rejected");
    check(!parse_ssd_kv_spill_name("ninfer-kv-spill-x-2.bin").has_value(),
          "spill parse: non digit rejected");
    check(!parse_ssd_kv_spill_name("ninfer-kv-spill-1-2.bin.tmp").has_value(),
          "spill parse: wrong suffix rejected");
}

// ---------------------------------------------------------------------------------------------
// 2. Quota / headroom
// ---------------------------------------------------------------------------------------------

SsdTierStoreRequest qsa_request(std::uint64_t bytes) {
    SsdTierStoreRequest request;
    request.store = SsdStoreKind::qsa_backing;
    request.policy = SsdStorePolicy::required;
    request.requested_bytes = bytes;
    return request;
}

SsdTierStoreRequest spill_auto_request(std::uint64_t bytes, std::uint64_t minimum) {
    SsdTierStoreRequest request;
    request.store = SsdStoreKind::legacy_kv_spill;
    request.policy = SsdStorePolicy::automatic;
    request.requested_bytes = bytes;
    request.minimum_grant_bytes = minimum;
    return request;
}

SsdTierStoreRequest spill_explicit_request(std::uint64_t bytes) {
    SsdTierStoreRequest request;
    request.store = SsdStoreKind::legacy_kv_spill;
    request.policy = SsdStorePolicy::explicit_capacity;
    request.requested_bytes = bytes;
    return request;
}

void test_quota_single_required_headroom_boundary() {
    // free == requested + 2 GiB: exactly enough, granted in full.
    {
        SsdVolumeFacts volume;
        volume.free_known = true;
        volume.free_bytes = kQsa42GiB + kSsdTierHeadroomBytes;
        const SsdTierQuotaPlan plan = plan_ssd_volume_quota(volume, {qsa_request(kQsa42GiB)});
        check(plan.volumes.size() == 1 && plan.stores.size() == 1, "quota boundary: shapes");
        check(plan.volumes[0].usable_bytes == kQsa42GiB, "quota boundary: usable");
        const SsdStoreGrant& grant = plan.stores[0];
        check(grant.enabled && grant.granted_bytes == kQsa42GiB,
              "quota boundary: full grant at exact boundary");
        check(grant.reason == SsdReason::none && !grant.reduced, "quota boundary: reason none");
        check(plan.volumes[0].committed_bytes == kQsa42GiB &&
                  plan.volumes[0].remaining_bytes == 0,
              "quota boundary: committed/remaining");
    }
    // One byte less free: the required store is refused (never truncated), shortfall 1 byte.
    {
        SsdVolumeFacts volume;
        volume.free_known = true;
        volume.free_bytes = kQsa42GiB + kSsdTierHeadroomBytes - 1;
        const SsdTierQuotaPlan plan = plan_ssd_volume_quota(volume, {qsa_request(kQsa42GiB)});
        const SsdStoreGrant& grant = plan.stores[0];
        check(!grant.enabled && grant.granted_bytes == 0, "quota boundary: refused below boundary");
        check(grant.reason == SsdReason::free_low, "quota boundary: free_low");
        check(grant.available_bytes == kQsa42GiB - 1, "quota boundary: available reported");
        check(grant.shortfall_bytes == 1, "quota boundary: shortfall is one byte");
        check(plan.volumes[0].committed_bytes == 0 && plan.volumes[0].remaining_bytes == kQsa42GiB - 1,
              "quota boundary: refusal commits nothing");
    }
    // free <= headroom: usable 0.
    {
        SsdVolumeFacts volume;
        volume.free_known = true;
        volume.free_bytes = kSsdTierHeadroomBytes;
        const SsdTierQuotaPlan plan = plan_ssd_volume_quota(volume, {qsa_request(kQsa42GiB)});
        check(plan.volumes[0].usable_bytes == 0, "quota headroom: usable zero at headroom");
        check(!plan.stores[0].enabled && plan.stores[0].reason == SsdReason::free_low,
              "quota headroom: refused free_low");
        check(plan.stores[0].shortfall_bytes == kQsa42GiB, "quota headroom: full shortfall");
    }
    // Custom headroom is honoured.
    {
        SsdVolumeFacts volume;
        volume.free_known = true;
        volume.free_bytes = 3 * kGiB;
        volume.headroom_bytes = 1 * kGiB;
        const SsdTierQuotaPlan plan = plan_ssd_volume_quota(volume, {qsa_request(2 * kGiB)});
        check(plan.volumes[0].usable_bytes == 2 * kGiB && plan.stores[0].enabled &&
                  plan.stores[0].granted_bytes == 2 * kGiB,
              "quota headroom: custom headroom respected");
    }
    // Zero request is disabled, not an error.
    {
        SsdVolumeFacts volume;
        volume.free_known = true;
        volume.free_bytes = 8 * kGiB;
        const SsdTierQuotaPlan plan = plan_ssd_volume_quota(volume, {spill_auto_request(0, 0)});
        check(!plan.stores[0].enabled && plan.stores[0].reason == SsdReason::disabled,
              "quota: zero request disabled");
        check(plan.volumes[0].committed_bytes == 0, "quota: zero request commits nothing");
    }
}

void test_quota_multiple_stores_share_volume() {
    // QSA required 42.5 GiB + auto spill request 8 GiB on a 50 GiB-free volume (usable 48 GiB):
    // QSA gets 42.5, the auto spill is reduced to the remaining 5.5 GiB.
    SsdVolumeFacts volume;
    volume.free_known = true;
    volume.free_bytes = 50 * kGiB;
    const std::uint64_t spill_request = 8 * kGiB;
    const std::vector<SsdTierStoreRequest> stores = {spill_auto_request(spill_request, 79 * kMiB),
                                                     qsa_request(kQsa42GiB)};
    const SsdTierQuotaPlan plan = plan_ssd_volume_quota(volume, stores);
    // Results stay in input order even though allocation order is deterministic by priority.
    const SsdStoreGrant& spill = plan.stores[0];
    const SsdStoreGrant& qsa = plan.stores[1];
    check(qsa.enabled && qsa.granted_bytes == kQsa42GiB,
          "quota multi: required QSA granted first despite input order");
    check(spill.enabled && spill.reduced, "quota multi: auto spill reduced");
    check(spill.granted_bytes == 48 * kGiB - kQsa42GiB, "quota multi: auto spill gets the remainder");
    check(spill.shortfall_bytes == spill_request - spill.granted_bytes,
          "quota multi: auto spill shortfall");
    check(spill.reason == SsdReason::automatic_reduced, "quota multi: reduced reason");
    check(plan.volumes[0].committed_bytes == 48 * kGiB, "quota multi: total equals usable");
    check(plan.volumes[0].remaining_bytes == 0, "quota multi: nothing left");
    check(plan.volumes[0].committed_bytes <=
              plan.volumes[0].free_bytes - kSsdTierHeadroomBytes,
          "quota multi: stores never exceed free - headroom");

    // A third auto store on the same volume gets nothing (free_low).
    {
        std::vector<SsdTierStoreRequest> three = stores;
        three.push_back(spill_auto_request(1 * kGiB, 79 * kMiB));
        const SsdTierQuotaPlan full = plan_ssd_volume_quota(volume, three);
        check(full.stores[2].reason == SsdReason::free_low && !full.stores[2].enabled,
              "quota multi: third store free_low");
    }

    // 54.5 GiB free (usable 52.5): QSA 42.5 + explicit spill 10 both fit exactly; auto gets nothing.
    {
        SsdVolumeFacts roomy;
        roomy.free_known = true;
        roomy.free_bytes = kQsa42GiB + 10 * kGiB + kSsdTierHeadroomBytes;
        const std::vector<SsdTierStoreRequest> requests = {
            spill_auto_request(1 * kGiB, 79 * kMiB), spill_explicit_request(10 * kGiB),
            qsa_request(kQsa42GiB)};
        const SsdTierQuotaPlan out = plan_ssd_volume_quota(roomy, requests);
        check(out.stores[2].enabled && out.stores[2].granted_bytes == kQsa42GiB,
              "quota multi: QSA full");
        check(out.stores[1].enabled && out.stores[1].granted_bytes == 10 * kGiB,
              "quota multi: explicit spill full");
        check(out.stores[0].reason == SsdReason::free_low && !out.stores[0].enabled,
              "quota multi: auto spill refused when volume is fully planned");
        check(out.volumes[0].committed_bytes == out.volumes[0].usable_bytes,
              "quota multi: committed equals usable");
    }
}

void test_quota_explicit_is_never_truncated() {
    // 8 GiB usable: explicit spill wants 10 GiB, QSA wants 4 GiB, auto wants 4 GiB.
    // Explicit is considered first and refused in full (never truncated), then QSA and auto fit.
    SsdVolumeFacts volume;
    volume.free_known = true;
    volume.free_bytes = 10 * kGiB; // usable 8 GiB
    const std::vector<SsdTierStoreRequest> requests = {qsa_request(4 * kGiB),
                                                       spill_auto_request(4 * kGiB, 79 * kMiB),
                                                       spill_explicit_request(10 * kGiB)};
    const SsdTierQuotaPlan plan = plan_ssd_volume_quota(volume, requests);
    const SsdStoreGrant& qsa = plan.stores[0];
    const SsdStoreGrant& auto_spill = plan.stores[1];
    const SsdStoreGrant& explicit_spill = plan.stores[2];
    check(!explicit_spill.enabled && explicit_spill.granted_bytes == 0,
          "quota explicit: refused, not truncated");
    check(explicit_spill.reason == SsdReason::explicit_capacity_refused,
          "quota explicit: explicit_capacity_refused");
    check(explicit_spill.shortfall_bytes == 2 * kGiB, "quota explicit: shortfall 2 GiB");
    check(explicit_spill.available_bytes == 8 * kGiB, "quota explicit: available reported");
    check(qsa.enabled && qsa.granted_bytes == 4 * kGiB, "quota explicit: QSA still granted");
    check(auto_spill.enabled && auto_spill.granted_bytes == 4 * kGiB,
          "quota explicit: auto spill gets the rest after refusal");
    check(plan.volumes[0].committed_bytes == 8 * kGiB, "quota explicit: committed");

    // Explicit fits: it is granted before required/auto regardless of input order.
    {
        SsdVolumeFacts small;
        small.free_known = true;
        small.free_bytes = 12 * kGiB; // usable 10 GiB
        const std::vector<SsdTierStoreRequest> competing = {qsa_request(8 * kGiB),
                                                            spill_explicit_request(6 * kGiB)};
        const SsdTierQuotaPlan out = plan_ssd_volume_quota(small, competing);
        check(out.stores[1].enabled && out.stores[1].granted_bytes == 6 * kGiB,
              "quota explicit: explicit honored first");
        check(!out.stores[0].enabled && out.stores[0].reason == SsdReason::free_low &&
                  out.stores[0].shortfall_bytes == 4 * kGiB,
              "quota explicit: required QSA refused with the remaining shortfall");
        check(out.volumes[0].committed_bytes == 6 * kGiB, "quota explicit: only explicit committed");
    }
}

void test_quota_automatic_reduced_and_minimum() {
    // 5 GiB usable, auto asks 8 GiB with a 79 MiB minimum -> reduced to 5 GiB.
    {
        SsdVolumeFacts volume;
        volume.free_known = true;
        volume.free_bytes = 7 * kGiB;
        const SsdTierQuotaPlan plan =
            plan_ssd_volume_quota(volume, {spill_auto_request(8 * kGiB, 79 * kMiB)});
        const SsdStoreGrant& grant = plan.stores[0];
        check(grant.enabled && grant.reduced && grant.granted_bytes == 5 * kGiB,
              "quota auto: reduced to usable");
        check(grant.shortfall_bytes == 3 * kGiB, "quota auto: reduced shortfall");
        check(grant.reason == SsdReason::automatic_reduced, "quota auto: reduced reason");
    }
    // 1 MiB usable but the minimum usable grant is 4 MiB -> disabled, nothing committed.
    {
        SsdVolumeFacts volume;
        volume.free_known = true;
        volume.free_bytes = kSsdTierHeadroomBytes + kMiB;
        const SsdTierQuotaPlan plan =
            plan_ssd_volume_quota(volume, {spill_auto_request(8 * kGiB, 4 * kMiB)});
        const SsdStoreGrant& grant = plan.stores[0];
        check(!grant.enabled && grant.granted_bytes == 0, "quota auto: below minimum disabled");
        check(grant.reason == SsdReason::minimum_grant_not_met, "quota auto: minimum reason");
        check(grant.shortfall_bytes == 8 * kGiB - kMiB, "quota auto: minimum shortfall");
        check(plan.volumes[0].committed_bytes == 0 && plan.volumes[0].remaining_bytes == kMiB,
              "quota auto: minimum refusal commits nothing");
    }
    // A minimum of zero accepts any positive remainder.
    {
        SsdVolumeFacts volume;
        volume.free_known = true;
        volume.free_bytes = kSsdTierHeadroomBytes + 1;
        const SsdTierQuotaPlan plan =
            plan_ssd_volume_quota(volume, {spill_auto_request(1 * kGiB, 0)});
        check(plan.stores[0].enabled && plan.stores[0].granted_bytes == 1,
              "quota auto: zero minimum accepts one byte");
    }
}

void test_quota_separate_volumes_independent() {
    SsdTierQuotaInput input;
    input.volumes.resize(2);
    input.volumes[0].free_known = true;
    input.volumes[0].free_bytes = kQsa42GiB + kSsdTierHeadroomBytes; // R:
    input.volumes[1].free_known = true;
    input.volumes[1].free_bytes = 10 * kGiB + kSsdTierHeadroomBytes; // C:
    SsdTierStoreRequest qsa = qsa_request(kQsa42GiB);
    qsa.volume_index = 0;
    SsdTierStoreRequest spill = spill_explicit_request(10 * kGiB);
    spill.volume_index = 1;
    input.stores = {qsa, spill};
    const SsdTierQuotaPlan plan = plan_ssd_tier_quota(input);
    check(plan.stores[0].enabled && plan.stores[0].granted_bytes == kQsa42GiB,
          "quota volumes: QSA on volume 0");
    check(plan.stores[1].enabled && plan.stores[1].granted_bytes == 10 * kGiB,
          "quota volumes: spill on volume 1");
    check(plan.volumes[0].committed_bytes == kQsa42GiB &&
              plan.volumes[1].committed_bytes == 10 * kGiB,
          "quota volumes: each volume accounts only its own stores");
    check(plan.volumes[0].remaining_bytes == 0 && plan.volumes[1].remaining_bytes == 0,
          "quota volumes: independent remainders");

    // Two volumes of 5 GiB usable each both admit a 5 GiB request (they do not share a pool).
    SsdTierQuotaInput two;
    two.volumes.resize(2);
    for (auto& volume : two.volumes) {
        volume.free_known = true;
        volume.free_bytes = 5 * kGiB + kSsdTierHeadroomBytes;
    }
    SsdTierStoreRequest first = qsa_request(5 * kGiB);
    first.volume_index = 0;
    SsdTierStoreRequest second = spill_explicit_request(5 * kGiB);
    second.volume_index = 1;
    two.stores = {first, second};
    const SsdTierQuotaPlan split = plan_ssd_tier_quota(two);
    check(split.stores[0].enabled && split.stores[1].enabled,
          "quota volumes: separate pools do not compete");

    // Out-of-range volume index is a caller error, not a silent grant.
    SsdTierStoreRequest bad = qsa_request(1 * kGiB);
    bad.volume_index = 9;
    two.stores = {bad};
    const SsdTierQuotaPlan invalid = plan_ssd_tier_quota(two);
    check(!invalid.stores[0].enabled && invalid.stores[0].reason == SsdReason::invalid_argument,
          "quota volumes: bad volume index invalid_argument");
}

void test_quota_free_unknown() {
    SsdVolumeFacts unknown;
    unknown.free_known = false;
    const std::vector<SsdTierStoreRequest> requests = {qsa_request(kQsa42GiB),
                                                       spill_auto_request(8 * kGiB, 79 * kMiB)};
    // Default: free_unknown is a refusal for every store.
    const SsdTierQuotaPlan refused = plan_ssd_volume_quota(unknown, requests);
    check(!refused.stores[0].enabled && refused.stores[0].reason == SsdReason::free_unknown,
          "quota unknown: QSA refused");
    check(!refused.stores[1].enabled && refused.stores[1].reason == SsdReason::free_unknown,
          "quota unknown: spill refused");
    check(refused.stores[0].shortfall_bytes == kQsa42GiB, "quota unknown: shortfall reported");
    check(refused.volumes[0].usable_bytes == 0 && refused.volumes[0].committed_bytes == 0,
          "quota unknown: nothing usable");

    // Compatibility switch: grant with warning reason, never count it as a hard refusal reason.
    const SsdTierQuotaPlan allowed = plan_ssd_volume_quota(unknown, requests, true);
    check(allowed.stores[0].enabled && allowed.stores[0].granted_bytes == kQsa42GiB,
          "quota unknown allowed: QSA granted");
    check(allowed.stores[1].enabled && allowed.stores[1].granted_bytes == 8 * kGiB,
          "quota unknown allowed: spill granted");
    check(allowed.stores[0].reason == SsdReason::free_unknown_allowed,
          "quota unknown allowed: warning reason");
    check(!ssd_reason_is_refusal(SsdReason::free_unknown_allowed),
          "quota unknown allowed: not a refusal");
    check(allowed.volumes[0].committed_bytes == kQsa42GiB + 8 * kGiB,
          "quota unknown allowed: committed tracked");
}

// ---------------------------------------------------------------------------------------------
// 3. Growth checks
// ---------------------------------------------------------------------------------------------

void test_growth_check_boundaries() {
    SsdGrowthRequest request;
    request.free_known = true;
    request.free_bytes = 5 * kGiB;
    request.headroom_bytes = kSsdTierHeadroomBytes;
    request.store_logical_capacity_bytes = 10 * kGiB;
    request.store_allocated_bytes = 0;
    request.additional_bytes = 3 * kGiB;
    request.required = true;
    SsdGrowthDecision decision = check_ssd_growth(request);
    check(decision.allowed && decision.reason == SsdReason::none, "growth: allowed within usable");
    check(decision.free_after_bytes == 2 * kGiB, "growth: free_after leaves exactly headroom");
    check(decision.store_allocated_after_bytes == 3 * kGiB, "growth: allocated_after");
    check(decision.shortfall_bytes == 0, "growth: no shortfall");

    // One byte more than free - headroom is refused, even for a required write.
    request.additional_bytes = 3 * kGiB + 1;
    decision = check_ssd_growth(request);
    check(!decision.allowed && decision.reason == SsdReason::free_low,
          "growth: free_low one byte past the boundary");
    check(decision.shortfall_bytes == 1, "growth: free_low shortfall one byte");
    check(decision.free_after_bytes == 2 * kGiB - 1, "growth: free_after below headroom reported");

    // Growth beyond the store's logical capacity is store_full even with plenty of free space.
    request.free_bytes = 64 * kGiB;
    request.store_allocated_bytes = 9 * kGiB;
    request.additional_bytes = 1 * kGiB + 1;
    decision = check_ssd_growth(request);
    check(!decision.allowed && decision.reason == SsdReason::store_full,
          "growth: store_full beyond logical capacity");
    check(decision.shortfall_bytes == 1, "growth: store_full shortfall one byte");
    check(decision.store_allocated_after_bytes == 9 * kGiB,
          "growth: store_full keeps the prior allocation on refusal");

    // Exactly up to the logical capacity is allowed.
    request.additional_bytes = 1 * kGiB;
    decision = check_ssd_growth(request);
    check(decision.allowed && decision.store_allocated_after_bytes == 10 * kGiB,
          "growth: exact logical capacity allowed");

    // Zero additional bytes is always a no-op success (even at capacity).
    request.additional_bytes = 0;
    decision = check_ssd_growth(request);
    check(decision.allowed && decision.reason == SsdReason::none, "growth: zero addition allowed");

    // Free space below headroom: usable zero, any growth refused.
    request.store_allocated_bytes = 0;
    request.additional_bytes = 1;
    request.free_bytes = kSsdTierHeadroomBytes - 1;
    decision = check_ssd_growth(request);
    check(!decision.allowed && decision.reason == SsdReason::free_low,
          "growth: free below headroom refused");
    check(decision.shortfall_bytes == 1, "growth: below headroom shortfall");
}

void test_growth_sparse_sequence() {
    // Sparse backing simulation: logical 20 MiB, free 12 MiB, 2 MiB headroom. Ten 1 MiB flushes fit
    // (free drops to the 2 MiB headroom exactly); the eleventh is refused free_low, not store_full,
    // because the logical capacity still has room.
    SsdGrowthRequest request;
    request.free_known = true;
    request.free_bytes = 12 * kMiB;
    request.headroom_bytes = 2 * kMiB;
    request.store_logical_capacity_bytes = 20 * kMiB;
    request.store_allocated_bytes = 0;
    request.additional_bytes = 1 * kMiB;
    request.required = true;
    bool all_ok = true;
    for (int i = 0; i < 10; ++i) {
        const SsdGrowthDecision step = check_ssd_growth(request);
        if (!step.allowed) {
            all_ok = false;
            break;
        }
        request.store_allocated_bytes = step.store_allocated_after_bytes;
        request.free_bytes = step.free_after_bytes;
    }
    check(all_ok, "growth sparse: first ten 1 MiB flushes allowed");
    check(request.free_bytes == 2 * kMiB, "growth sparse: free reaches the headroom exactly");
    check(request.store_allocated_bytes == 10 * kMiB, "growth sparse: allocated tracks writes");
    const SsdGrowthDecision refused = check_ssd_growth(request);
    check(!refused.allowed && refused.reason == SsdReason::free_low,
          "growth sparse: eleventh flush refused free_low");
    check(refused.shortfall_bytes == 1 * kMiB, "growth sparse: refusal shortfall");
    check(refused.store_allocated_after_bytes == 10 * kMiB,
          "growth sparse: refusal does not grow the allocation");
}

void test_growth_free_unknown_optional_vs_required() {
    SsdGrowthRequest request;
    request.free_known = false;
    request.store_logical_capacity_bytes = 10 * kGiB;
    request.additional_bytes = 1 * kGiB;
    request.required = false;
    SsdGrowthDecision decision = check_ssd_growth(request);
    check(!decision.allowed && decision.reason == SsdReason::free_unknown,
          "growth unknown: optional spill refused");

    request.required = true;
    decision = check_ssd_growth(request);
    check(decision.allowed && decision.warning && decision.reason == SsdReason::free_unknown_allowed,
          "growth unknown: required flush allowed with warning");
    check(decision.store_allocated_after_bytes == 1 * kGiB,
          "growth unknown: required flush tracks allocation");

    // The logical capacity limit still applies when free is unknown.
    request.store_allocated_bytes = decision.store_allocated_after_bytes;
    request.store_logical_capacity_bytes = 1 * kGiB;
    decision = check_ssd_growth(request);
    check(!decision.allowed && decision.reason == SsdReason::store_full,
          "growth unknown: store_full still enforced");
}

// ---------------------------------------------------------------------------------------------
// 4. Sparse policy
// ---------------------------------------------------------------------------------------------

void test_sparse_policy() {
    const SsdQsaGrowthPolicy sparse =
        choose_qsa_backing_growth_policy(kQsa42GiB, true, true);
    check(sparse.mode == SsdGrowthMode::sparse_file, "sparse: supported+enabled -> sparse");
    check(sparse.committed_on_create_bytes == 0, "sparse: nothing committed at create");
    check(sparse.reason == SsdReason::none, "sparse: no fallback reason");

    const SsdQsaGrowthPolicy unsupported =
        choose_qsa_backing_growth_policy(kQsa42GiB, false, true);
    check(unsupported.mode == SsdGrowthMode::fixed_on_create,
          "sparse: unsupported -> fixed fallback");
    check(unsupported.committed_on_create_bytes == kQsa42GiB,
          "sparse: fixed fallback commits full length");
    check(unsupported.reason == SsdReason::sparse_unsupported, "sparse: unsupported reason");

    const SsdQsaGrowthPolicy disabled =
        choose_qsa_backing_growth_policy(kQsa42GiB, true, false);
    check(disabled.mode == SsdGrowthMode::fixed_on_create, "sparse: env off -> fixed");
    check(disabled.committed_on_create_bytes == kQsa42GiB,
          "sparse: env off commits full length");
    check(disabled.reason == SsdReason::sparse_disabled, "sparse: disabled reason");

    FakeEnv unset;
    check(!ssd_qsa_sparse_enabled(&fake_lookup, &unset),
          "sparse env: unset is OFF (opt-in)");
    FakeEnv off;
    off.values = {{"NINFER_QSA_HOST_TIER_SPARSE", "0"}};
    check(!ssd_qsa_sparse_enabled(&fake_lookup, &off), "sparse env: 0 disables");
    FakeEnv on;
    on.values = {{"NINFER_QSA_HOST_TIER_SPARSE", "1"}};
    check(ssd_qsa_sparse_enabled(&fake_lookup, &on), "sparse env: 1 enables");
    FakeEnv other;
    other.values = {{"NINFER_QSA_HOST_TIER_SPARSE", "yes"}};
    check(!ssd_qsa_sparse_enabled(&fake_lookup, &other),
          "sparse env: only the exact value 1 enables");
    FakeEnv two;
    two.values = {{"NINFER_QSA_HOST_TIER_SPARSE", "10"}};
    check(!ssd_qsa_sparse_enabled(&fake_lookup, &two),
          "sparse env: 10 is not the opt-in value");

    check(std::string(ssd_growth_mode_name(SsdGrowthMode::sparse_file)) == "sparse",
          "growth mode name: sparse");
    check(std::string(ssd_growth_mode_name(SsdGrowthMode::lazy_fixed)) == "lazy_fixed",
          "growth mode name: lazy_fixed");
    check(std::string(ssd_growth_mode_name(SsdGrowthMode::fixed_on_create)) == "fixed",
          "growth mode name: fixed");
}

// ---------------------------------------------------------------------------------------------
// 5. Startup GC
// ---------------------------------------------------------------------------------------------

void test_unallocated_reservation_deduction() {
    check(ssd_unallocated_reservation_bytes(100, 0) == 100,
          "reservation: sparse store has its whole logical capacity unallocated");
    check(ssd_unallocated_reservation_bytes(100, 40) == 60,
          "reservation: partially written sparse store reserves the rest");
    check(ssd_unallocated_reservation_bytes(100, 100) == 0,
          "reservation: fixed-length store has nothing unallocated");
    check(ssd_unallocated_reservation_bytes(100, 200) == 0,
          "reservation: allocated beyond logical saturates at zero");

    // QSA required 42.5 GiB + explicit spill 10 GiB on a volume with 50 GiB usable. The explicit
    // capacity is allocated first (policy order explicit > required), so QSA only sees 40 GiB and
    // is refused with a 2.5 GiB shortfall; the explicit store is never truncated.
    SsdVolumeFacts volume;
    volume.free_known = true;
    volume.free_bytes = 50 * kGiB + kSsdTierHeadroomBytes;
    const std::vector<SsdTierStoreRequest> requests = {qsa_request(kQsa42GiB),
                                                       spill_explicit_request(10 * kGiB)};
    const SsdTierQuotaPlan plan = plan_ssd_volume_quota(volume, requests);
    check(plan.stores[1].enabled && plan.stores[1].granted_bytes == 10 * kGiB,
          "reservation: explicit spill keeps its full capacity");
    check(!plan.stores[0].enabled && plan.stores[0].reason == SsdReason::free_low,
          "reservation: QSA required is refused when the explicit reservation leaves too little");
    check(plan.stores[0].shortfall_bytes == kQsa42GiB - 40 * kGiB,
          "reservation: QSA shortfall is the 2.5 GiB difference");
    check(plan.volumes[0].committed_bytes == 10 * kGiB,
          "reservation: only the granted explicit capacity is committed");
}

void test_gc_executor() {
    namespace fs = std::filesystem;
    const auto base = fs::temp_directory_path() /
                      ("ninfer-ssd-gc-test-" + std::to_string(ssd_current_pid()));
    std::error_code ec;
    fs::remove_all(base, ec);
    ec.clear();
    fs::create_directories(base, ec);
    check(!ec, "gc executor: scratch root created");
    const std::uint32_t current = ssd_current_pid();
    const std::uint32_t dead = 999999999u; // declared dead by the injected liveness callback
    const std::uint32_t dead_two = 999999998u;
    auto write_file = [&](const fs::path& path, std::size_t bytes) {
        std::error_code dir_error;
        fs::create_directories(path.parent_path(), dir_error);
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        const std::string data(bytes, 'x');
        out.write(data.data(), static_cast<std::streamsize>(data.size()));
    };
    const fs::path run_live = base / ("ninfer-run-" + std::to_string(current)) / "qsa";
    const fs::path run_dead = base / ("ninfer-run-" + std::to_string(dead));
    const fs::path run_dead_empty = base / ("ninfer-run-" + std::to_string(dead_two));
    write_file(run_live / ("ninfer_qsa_tier_" + std::to_string(current) + "_0.bin"), 512);
    write_file(run_dead / "qsa" / ("ninfer_qsa_tier_" + std::to_string(dead) + "_0.bin"), 700);
    write_file(run_dead / "legacy-spill" /
                   ("ninfer-kv-spill-" + std::to_string(dead) + "-1-2.bin"),
               300);
    write_file(run_dead / "qsa" / "notes.txt", 10);
    write_file(run_dead_empty / "qsa" /
                   ("ninfer_qsa_tier_" + std::to_string(dead_two) + "_0.bin"),
               50);
    write_file(base / ("ninfer_qsa_tier_" + std::to_string(dead) + "_3.bin"), 200);
    write_file(base / ("ninfer_qsa_tier_" + std::to_string(current) + "_3.bin"), 220);
    write_file(base / "ninfer-kv-spill-123-4.bin", 100);
    write_file(base / "ninfer-kv-spill.bin", 110);
    write_file(base / "README.txt", 10);

    SsdTierGcRequest request;
    request.current_pid = current;
    request.verbose = false;
    request.roots.push_back(
        SsdTierGcRoot{SsdGcRootKind::unified, ssd_rt_detail::u8_text(base)});
    const SsdTierGcSummary summary = execute_ssd_tier_gc(
        request, [](void*, std::uint32_t pid) { return pid != 999999999u && pid != 999999998u; });
    check(summary.executed && summary.roots == 1, "gc executor: root scanned");
    check(fs::exists(run_live / ("ninfer_qsa_tier_" + std::to_string(current) + "_0.bin")),
          "gc executor: live run qsa file kept");
    check(fs::exists(base / ("ninfer_qsa_tier_" + std::to_string(current) + "_3.bin")),
          "gc executor: live flat qsa file kept");
    check(!fs::exists(base / ("ninfer_qsa_tier_" + std::to_string(dead) + "_3.bin")),
          "gc executor: dead flat qsa file deleted");
    check(!fs::exists(run_dead / "qsa" / ("ninfer_qsa_tier_" + std::to_string(dead) + "_0.bin")),
          "gc executor: dead run qsa file deleted");
    check(!fs::exists(run_dead / "legacy-spill" /
                      ("ninfer-kv-spill-" + std::to_string(dead) + "-1-2.bin")),
          "gc executor: dead run spill file deleted");
    check(fs::exists(run_dead / "qsa" / "notes.txt"),
          "gc executor: unrelated file in dead run dir kept");
    check(fs::exists(run_dead),
          "gc executor: non-empty dead run dir is kept");
    check(!fs::exists(run_dead_empty),
          "gc executor: empty dead run dir removed");
    check(fs::exists(base / "ninfer-kv-spill-123-4.bin"),
          "gc executor: owner-unknown legacy spill is never auto-deleted");
    check(fs::exists(base / "ninfer-kv-spill.bin"),
          "gc executor: fixed spill name is never auto-deleted");
    check(fs::exists(base / "README.txt"), "gc executor: unrelated root file kept");
    check(summary.stale_files == 4 && summary.removed_files == 4,
          "gc executor: four stale tool-owned files removed");
    check(summary.owner_unknown_files == 1, "gc executor: one owner-unknown suggestion");
    check(summary.fixed_name_files == 1, "gc executor: one fixed name kept");
    check(summary.unrelated_files == 2, "gc executor: two unrelated files kept");
    check(summary.live_files == 2, "gc executor: two live files kept");
    check(summary.stale_bytes >= 700 + 300 + 50 + 200,
          "gc executor: stale bytes at least the logical sizes");

    // Quarantine mode: stale and owner-unknown files are moved under ninfer-quarantine/.
    const fs::path qbase = base / "quarantine-root";
    write_file(qbase / ("ninfer_qsa_tier_" + std::to_string(dead) + "_0.bin"), 64);
    write_file(qbase / "ninfer-kv-spill-55-6.bin", 64);
    write_file(qbase / "keep.txt", 4);
    SsdTierGcRequest qrequest;
    qrequest.current_pid = current;
    qrequest.verbose = false;
    qrequest.quarantine_enabled = true;
    qrequest.roots.push_back(
        SsdTierGcRoot{SsdGcRootKind::unified, ssd_rt_detail::u8_text(qbase)});
    const SsdTierGcSummary qsummary = execute_ssd_tier_gc(
        qrequest, [](void*, std::uint32_t pid) { return pid != 999999999u && pid != 999999998u; });
    check(qsummary.quarantined_files == 2 && qsummary.removed_files == 0,
          "gc executor quarantine: two files moved, none deleted");
    check(!fs::exists(qbase / ("ninfer_qsa_tier_" + std::to_string(dead) + "_0.bin")),
          "gc executor quarantine: stale file moved away");
    check(fs::exists(qbase / "ninfer-quarantine" /
                     ("ninfer_qsa_tier_" + std::to_string(dead) + "_0.bin")),
          "gc executor quarantine: stale file under ninfer-quarantine");
    check(fs::exists(qbase / "ninfer-quarantine" / "ninfer-kv-spill-55-6.bin"),
          "gc executor quarantine: owner-unknown file moved under ninfer-quarantine");
    check(fs::exists(qbase / "keep.txt"), "gc executor quarantine: unrelated file kept");

    fs::remove_all(base, ec);
}

SsdGcFileEntry file_entry(const char* path, std::uint64_t size) {
    SsdGcFileEntry entry;
    entry.relative_path = path;
    entry.size_bytes = size;
    return entry;
}

SsdGcFileEntry sparse_entry(const char* path, std::uint64_t logical, std::uint64_t allocation) {
    SsdGcFileEntry entry;
    entry.relative_path = path;
    entry.size_bytes = logical;
    entry.allocation_known = true;
    entry.allocation_bytes = allocation;
    return entry;
}

const SsdGcDecision* find_decision(const SsdGcPlan& plan, std::string_view path,
                                   std::size_t root_index) {
    for (const auto& decision : plan.decisions) {
        if (decision.relative_path == path && decision.root_index == root_index) {
            return &decision;
        }
    }
    return nullptr;
}

void test_gc_unified_root() {
    constexpr std::uint32_t kCurrentPid = 5000;
    constexpr std::uint32_t kAlivePid = 6000;
    constexpr std::uint32_t kDeadPid = 7000;

    SsdGcInput input;
    input.current_pid = kCurrentPid;
    SsdGcRootInput root;
    root.kind = SsdGcRootKind::unified;
    root.root = "R:\\tier";
    root.files = {
        // live run directories (current PID and another live PID)
        file_entry("ninfer-run-5000/qsa/ninfer_qsa_tier_5000_0.bin", 4096),
        file_entry("ninfer-run-6000/qsa/ninfer_qsa_tier_6000_0.bin", 4096),
        file_entry("ninfer-run-6000/legacy-spill/ninfer-kv-spill-6000-12-1.bin", 4096),
        // dead run directory: strictly owned files are stale, including the fixed name inside it
        sparse_entry("ninfer-run-7000/qsa/ninfer_qsa_tier_7000_0.bin", 4096 * 10, 4096),
        file_entry("ninfer-run-7000/legacy-spill/ninfer-kv-spill-7000-123-4.bin", 1000),
        file_entry("ninfer-run-7000/legacy-spill/ninfer-kv-spill-123-4.bin", 2000),
        file_entry("ninfer-run-7000/legacy-spill/ninfer-kv-spill.bin", 3000),
        // files inside a dead run dir that are not ours, or whose name disagrees with the dir
        file_entry("ninfer-run-7000/qsa/ninfer_qsa_tier_7001_0.bin", 4096),
        file_entry("ninfer-run-7000/qsa/notes.txt", 10),
        file_entry("ninfer-run-7000/notes.txt", 10),
        file_entry("ninfer-run-7000/qsa/sub/x.bin", 10),
        file_entry("ninfer-run-notanumber/qsa/ninfer_qsa_tier_1_0.bin", 4096),
        file_entry("ninfer-run-6000/legacy-spill/ninfer-kv-spill-7000-1-2.bin", 4096),
        // flat legacy files in the old temp layout
        file_entry("ninfer_qsa_tier_7000_5.bin", 5000),
        file_entry("ninfer_qsa_tier_5000_5.bin", 5000),
        file_entry("ninfer_qsa_tier_abc_0.bin", 5000),
        file_entry("ninfer-kv-spill-12345-7.bin", 7000),
        file_entry("ninfer-kv-spill-7000-12345-7.bin", 6000),
        file_entry("ninfer-kv-spill-6000-12345-7.bin", 6000),
        file_entry("ninfer-kv-spill.bin", 8000),
        file_entry("README.txt", 10),
    };
    input.roots.push_back(root);

    const std::vector<std::uint32_t> alive = {kAlivePid};
    const SsdGcPlan plan = plan_ssd_gc(input, &alive_set_lookup, const_cast<std::vector<std::uint32_t>*>(&alive));
    check(plan.decisions.size() == root.files.size(), "gc unified: one decision per file");

    const auto* d = find_decision(plan, "ninfer-run-5000/qsa/ninfer_qsa_tier_5000_0.bin",
                                  0);
    check(d != nullptr && d->action == SsdGcAction::keep_live &&
              d->kind == SsdGcFileKind::qsa_backing_run && d->pid == kCurrentPid,
          "gc unified: current pid run file kept live");
    d = find_decision(plan, "ninfer-run-6000/qsa/ninfer_qsa_tier_6000_0.bin",
                      0);
    check(d != nullptr && d->action == SsdGcAction::keep_live && d->pid == kAlivePid,
          "gc unified: live pid run file kept");
    d = find_decision(plan, "ninfer-run-6000/legacy-spill/ninfer-kv-spill-6000-12-1.bin",
                      0);
    check(d != nullptr && d->action == SsdGcAction::keep_live &&
              d->kind == SsdGcFileKind::kv_spill_run,
          "gc unified: live pid spill kept");

    d = find_decision(plan, "ninfer-run-7000/qsa/ninfer_qsa_tier_7000_0.bin",
                      0);
    check(d != nullptr && d->action == SsdGcAction::delete_stale && d->pid == kDeadPid,
          "gc unified: dead pid qsa run file deleted");
    check(d != nullptr && d->reclaimable_bytes == 4096,
          "gc unified: sparse allocation counted, not logical size");
    check(d != nullptr && d->quarantine_relative_path ==
                              "ninfer-quarantine/ninfer-run-7000/qsa/ninfer_qsa_tier_7000_0.bin",
          "gc unified: quarantine suggestion path");
    d = find_decision(plan, "ninfer-run-7000/legacy-spill/ninfer-kv-spill-7000-123-4.bin",
                      0);
    check(d != nullptr && d->action == SsdGcAction::delete_stale,
          "gc unified: dead pid spill 3-field deleted");
    d = find_decision(plan, "ninfer-run-7000/legacy-spill/ninfer-kv-spill-123-4.bin",
                      0);
    check(d != nullptr && d->action == SsdGcAction::delete_stale && d->pid == kDeadPid,
          "gc unified: 2-field spill inherits the run dir pid");
    d = find_decision(plan, "ninfer-run-7000/legacy-spill/ninfer-kv-spill.bin",
                      0);
    check(d != nullptr && d->action == SsdGcAction::delete_stale,
          "gc unified: fixed name inside a dead private run dir is stale");

    d = find_decision(plan, "ninfer-run-7000/qsa/ninfer_qsa_tier_7001_0.bin",
                      0);
    check(d != nullptr && d->action == SsdGcAction::keep_unrelated,
          "gc unified: name/dir pid mismatch unrelated");
    d = find_decision(plan, "ninfer-run-7000/qsa/notes.txt", 0);
    check(d != nullptr && d->action == SsdGcAction::keep_unrelated,
          "gc unified: unrelated file in dead run dir kept");
    d = find_decision(plan, "ninfer-run-7000/notes.txt", 0);
    check(d != nullptr && d->action == SsdGcAction::keep_unrelated,
          "gc unified: file directly in run dir kept");
    d = find_decision(plan, "ninfer-run-7000/qsa/sub/x.bin", 0);
    check(d != nullptr && d->action == SsdGcAction::keep_unrelated,
          "gc unified: nested file in dead run dir kept");
    d = find_decision(plan, "ninfer-run-notanumber/qsa/ninfer_qsa_tier_1_0.bin",
                      0);
    check(d != nullptr && d->action == SsdGcAction::keep_unrelated,
          "gc unified: malformed run dir name unrelated");
    d = find_decision(plan, "ninfer-run-6000/legacy-spill/ninfer-kv-spill-7000-1-2.bin",
                      0);
    check(d != nullptr && d->action == SsdGcAction::keep_unrelated,
          "gc unified: foreign pid-tagged file inside a live run dir unrelated");

    d = find_decision(plan, "ninfer_qsa_tier_7000_5.bin", 0);
    check(d != nullptr && d->action == SsdGcAction::delete_stale &&
              d->kind == SsdGcFileKind::qsa_backing_flat && d->pid == kDeadPid,
          "gc unified: flat legacy qsa file with dead pid deleted");
    d = find_decision(plan, "ninfer_qsa_tier_5000_5.bin", 0);
    check(d != nullptr && d->action == SsdGcAction::keep_live,
          "gc unified: flat legacy qsa file with current pid kept");
    d = find_decision(plan, "ninfer_qsa_tier_abc_0.bin", 0);
    check(d != nullptr && d->action == SsdGcAction::keep_unrelated,
          "gc unified: malformed qsa-looking file unrelated");

    d = find_decision(plan, "ninfer-kv-spill-12345-7.bin", 0);
    check(d != nullptr && d->action == SsdGcAction::quarantine_owner_unknown &&
              !d->pid.has_value() && d->reclaimable_bytes == 0,
          "gc unified: legacy 2-field spill has no attributable pid -> quarantine suggestion");
    check(d != nullptr &&
              d->quarantine_relative_path == "ninfer-quarantine/ninfer-kv-spill-12345-7.bin",
          "gc unified: owner-unknown quarantine suggestion path");
    d = find_decision(plan, "ninfer-kv-spill-7000-12345-7.bin", 0);
    check(d != nullptr && d->action == SsdGcAction::delete_stale &&
              d->kind == SsdGcFileKind::kv_spill_flat_auto && d->pid == kDeadPid,
          "gc unified: flat pid-tagged spill with dead pid deleted");
    d = find_decision(plan, "ninfer-kv-spill-6000-12345-7.bin", 0);
    check(d != nullptr && d->action == SsdGcAction::keep_live,
          "gc unified: flat pid-tagged spill with live pid kept");
    d = find_decision(plan, "ninfer-kv-spill.bin", 0);
    check(d != nullptr && d->action == SsdGcAction::keep_fixed_name &&
              d->kind == SsdGcFileKind::kv_spill_flat_fixed,
          "gc unified: explicit fixed spill name never auto-deleted");
    d = find_decision(plan, "README.txt", 0);
    check(d != nullptr && d->action == SsdGcAction::keep_unrelated,
          "gc unified: unrelated root file kept");

    check(plan.stale_files == 6, "gc unified: stale file count");
    check(plan.stale_bytes == 4096 + 1000 + 2000 + 3000 + 5000 + 6000,
          "gc unified: stale reclaimable bytes");
    check(plan.live_files == 5, "gc unified: live file count");
    check(plan.owner_unknown_files == 1 && plan.owner_unknown_bytes == 7000,
          "gc unified: owner-unknown count/bytes");
    check(plan.fixed_name_files == 1, "gc unified: fixed-name count");
    check(plan.unrelated_files == 8, "gc unified: unrelated count");
    check(plan.stale_run_pids.size() == 1 && plan.stale_run_pids[0] == kDeadPid,
          "gc unified: stale run pid list");
}

void test_gc_explicit_legacy_dirs() {
    constexpr std::uint32_t kCurrentPid = 5000;
    constexpr std::uint32_t kAlivePid = 6000;

    SsdGcInput input;
    input.current_pid = kCurrentPid;
    SsdGcRootInput qsa_root;
    qsa_root.kind = SsdGcRootKind::legacy_qsa_dir;
    qsa_root.root = "R:\\qsa";
    qsa_root.files = {
        file_entry("ninfer_qsa_tier_7000_0.bin", 4096),
        file_entry("ninfer_qsa_tier_6000_0.bin", 4096),
        file_entry("notes.txt", 10),
        file_entry("ninfer-kv-spill-7000-1-2.bin", 4096),
        file_entry("ninfer-kv-spill.bin", 4096),
        file_entry("ninfer-run-7000/qsa/ninfer_qsa_tier_7000_1.bin", 4096),
    };
    SsdGcRootInput spill_root;
    spill_root.kind = SsdGcRootKind::legacy_spill_dir;
    spill_root.root = "R:\\spill";
    spill_root.files = {
        file_entry("ninfer-kv-spill-7000-123-4.bin", 4096),
        file_entry("ninfer-kv-spill-6000-123-4.bin", 4096),
        file_entry("ninfer-kv-spill-123-4.bin", 4096),
        file_entry("ninfer-kv-spill.bin", 4096),
        file_entry("ninfer_qsa_tier_7000_0.bin", 4096),
        file_entry("user-file.bin", 4096),
    };
    input.roots = {qsa_root, spill_root};
    const std::vector<std::uint32_t> alive = {kAlivePid};
    const SsdGcPlan plan = plan_ssd_gc(
        input, &alive_set_lookup, const_cast<std::vector<std::uint32_t>*>(&alive));

    const auto* d = find_decision(plan, "ninfer_qsa_tier_7000_0.bin",
                                  0);
    check(d != nullptr && d->action == SsdGcAction::delete_stale && d->root_index == 0,
          "gc legacy qsa: dead pid file deleted");
    d = find_decision(plan, "ninfer_qsa_tier_6000_0.bin", 0);
    check(d != nullptr && d->action == SsdGcAction::keep_live, "gc legacy qsa: live pid kept");
    d = find_decision(plan, "notes.txt", 0);
    check(d != nullptr && d->action == SsdGcAction::keep_unrelated,
          "gc legacy qsa: unrelated file kept");
    d = find_decision(plan, "ninfer-kv-spill-7000-1-2.bin", 0);
    check(d != nullptr && d->action == SsdGcAction::keep_unrelated,
          "gc legacy qsa: spill-pattern file in a qsa dir is unrelated");
    d = find_decision(plan, "ninfer-kv-spill.bin", 0);
    check(d != nullptr && d->action == SsdGcAction::keep_unrelated,
          "gc legacy qsa: fixed spill name in a qsa dir is unrelated");
    d = find_decision(plan, "ninfer-run-7000/qsa/ninfer_qsa_tier_7000_1.bin",
                      0);
    check(d != nullptr && d->action == SsdGcAction::delete_stale && d->root_index == 0,
          "gc legacy qsa: run dir owned by dead pid still recognized");

    d = find_decision(plan, "ninfer-kv-spill-7000-123-4.bin", 1);
    check(d != nullptr && d->action == SsdGcAction::delete_stale && d->root_index == 1,
          "gc legacy spill: dead pid-tagged file deleted");
    d = find_decision(plan, "ninfer-kv-spill-6000-123-4.bin", 1);
    check(d != nullptr && d->action == SsdGcAction::keep_live, "gc legacy spill: live file kept");
    d = find_decision(plan, "ninfer-kv-spill-123-4.bin", 1);
    check(d != nullptr && d->action == SsdGcAction::quarantine_owner_unknown,
          "gc legacy spill: 2-field spill is quarantine suggestion only");
    d = find_decision(plan, "ninfer-kv-spill.bin", 1);
    check(d != nullptr && d->action == SsdGcAction::keep_fixed_name,
          "gc legacy spill: fixed name kept");
    d = find_decision(plan, "ninfer_qsa_tier_7000_0.bin", 1);
    check(d != nullptr && d->action == SsdGcAction::keep_unrelated,
          "gc legacy spill: qsa file in spill dir unrelated");
    d = find_decision(plan, "user-file.bin", 1);
    check(d != nullptr && d->action == SsdGcAction::keep_unrelated,
          "gc legacy spill: user file kept");

    check(plan.stale_files == 3, "gc explicit: stale count");
    check(plan.stale_bytes == 4096 * 3, "gc explicit: stale bytes");
    check(plan.owner_unknown_files == 1, "gc explicit: owner unknown count");
    check(plan.unrelated_files == 5, "gc explicit: unrelated count");
    check(plan.live_files == 2, "gc explicit: live count");
    check(plan.fixed_name_files == 1, "gc explicit: fixed name count");
}

void test_gc_liveness_conservative() {
    constexpr std::uint32_t kCurrentPid = 5000;
    SsdGcInput input;
    input.current_pid = kCurrentPid;
    SsdGcRootInput root;
    root.kind = SsdGcRootKind::unified;
    root.files = {file_entry("ninfer_qsa_tier_7000_0.bin", 4096),
                  file_entry("ninfer-run-7000/qsa/ninfer_qsa_tier_7000_0.bin", 4096),
                  file_entry("ninfer_qsa_tier_5000_0.bin", 4096)};
    input.roots = {root};

    // A null liveness callback means "no facts": nothing may be deleted.
    const SsdGcPlan conservative = plan_ssd_gc(input, nullptr, nullptr);
    bool all_kept = true;
    for (const auto& decision : conservative.decisions) {
        if (decision.action != SsdGcAction::keep_live) { all_kept = false; }
    }
    check(all_kept && conservative.stale_files == 0,
          "gc liveness: null callback keeps everything");
    check(conservative.live_files == 3, "gc liveness: null callback reports live");

    // Even a callback that says the current PID is dead cannot make the current process's file
    // stale; unknown/access-denied PIDs are the callback's responsibility to report as alive.
    const std::vector<std::uint32_t> alive = {7000};
    SsdGcRootInput second;
    second.kind = SsdGcRootKind::unified;
    second.files = {file_entry("ninfer_qsa_tier_5000_0.bin", 4096),
                    file_entry("ninfer_qsa_tier_7000_0.bin", 4096)};
    input.roots = {second};
    const SsdGcPlan current = plan_ssd_gc(
        input, &alive_set_lookup, const_cast<std::vector<std::uint32_t>*>(&alive));
    check(current.decisions[0].action == SsdGcAction::keep_live,
          "gc liveness: current pid is always live");
    check(current.decisions[1].action == SsdGcAction::keep_live,
          "gc liveness: alive pid from callback kept");
}

void test_reason_names_and_stats_schema() {
    // Reason names are the key=value log tokens and JSON strings.
    check(std::string(ssd_reason_name(SsdReason::none)) == "none", "reason name: none");
    check(std::string(ssd_reason_name(SsdReason::free_low)) == "free_low",
          "reason name: free_low");
    check(std::string(ssd_reason_name(SsdReason::explicit_capacity_refused)) ==
              "explicit_capacity_refused",
          "reason name: explicit_capacity_refused");
    check(std::string(ssd_reason_name(SsdReason::store_full)) == "store_full",
          "reason name: store_full");
    check(std::string(ssd_reason_name(SsdReason::minimum_grant_not_met)) ==
              "minimum_grant_not_met",
          "reason name: minimum_grant_not_met");
    check(ssd_reason_is_refusal(SsdReason::free_low), "reason refusal: free_low");
    check(ssd_reason_is_refusal(SsdReason::explicit_capacity_refused),
          "reason refusal: explicit_capacity_refused");
    check(!ssd_reason_is_refusal(SsdReason::automatic_reduced),
          "reason refusal: automatic_reduced is a warning");
    check(!ssd_reason_is_refusal(SsdReason::none), "reason refusal: none");
    check(!ssd_reason_is_refusal(SsdReason::disabled), "reason refusal: disabled");

    check(std::string(ssd_dir_source_name(SsdDirSource::legacy_qsa_env)) == "legacy_qsa_env",
          "dir source name: legacy_qsa_env");
    check(std::string(ssd_dir_source_name(SsdDirSource::unified_env)) == "unified_env",
          "dir source name: unified_env");
    check(std::string(ssd_store_kind_name(SsdStoreKind::qsa_backing)) == "qsa_backing",
          "store kind name: qsa_backing");
    check(std::string(ssd_gc_action_name(SsdGcAction::delete_stale)) == "delete_stale",
          "gc action name: delete_stale");
    check(std::string(ssd_gc_action_name(SsdGcAction::quarantine_owner_unknown)) ==
              "quarantine_owner_unknown",
          "gc action name: quarantine_owner_unknown");

    // The stats struct is the schema source: defaults are zero/empty and headroom is 2 GiB.
    const SsdTierStats stats;
    check(stats.headroom_bytes == kSsdTierHeadroomBytes, "stats: default headroom 2 GiB");
    check(stats.free_bytes == 0 && stats.qsa.logical_capacity_bytes == 0 &&
              stats.spill.logical_capacity_bytes == 0 && stats.stale_files == 0 &&
              stats.counters.qsa_backing_reads == 0,
          "stats: default zero-initialized");
    check(std::string(ssd_store_kind_name(stats.qsa.store)) == "qsa_backing",
          "stats: qsa store kind default");
}

} // namespace

int main() {
    test_directory_priority_qsa();
    test_directory_priority_spill();
    test_directory_invalid_explicit_never_falls_back();
    test_path_safety();
    test_volume_key();
    test_names();
    test_quota_single_required_headroom_boundary();
    test_quota_multiple_stores_share_volume();
    test_quota_explicit_is_never_truncated();
    test_quota_automatic_reduced_and_minimum();
    test_quota_separate_volumes_independent();
    test_quota_free_unknown();
    test_growth_check_boundaries();
    test_growth_sparse_sequence();
    test_growth_free_unknown_optional_vs_required();
    test_sparse_policy();
    test_unallocated_reservation_deduction();
    test_gc_unified_root();
    test_gc_explicit_legacy_dirs();
    test_gc_liveness_conservative();
    test_gc_executor();
    test_reason_names_and_stats_schema();
    if (failures == 0) { std::printf("ok\n"); }
    return failures == 0 ? 0 : 1;
}
