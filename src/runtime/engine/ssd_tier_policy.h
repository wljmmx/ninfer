#pragma once

// SSD third-tier unified policy (task-34) -- pure, host-only, no I/O, no process-environment writes.
//
// Design: docs/maintainer/three-tier-memory-design-2026-12-31.md section 5 (SSD tier design) and
// docs/maintainer/ssd-tier-policy-2026-12-31.md (decision record + wiring points).
//
// This header is the single place that decides the SSD-tier rules shared by the two existing
// stores (QSA host-tier backing files and the legacy paged-KV spill file):
//
//   1. Directory resolution and per-engine run subdirectories.
//      Priority for each store: its legacy store-specific env (NINFER_QSA_HOST_TIER_DIR for QSA,
//      NINFER_KV_SPILL_DIR for the legacy spill) > the new unified root NINFER_TIER_SSD_DIR > the
//      OS temp directory. A store-specific env keeps its historical flat layout (file directly in
//      that directory, legacy fixed/unique names) so existing harnesses keep working; the unified
//      env and the temp fallback place files under <root>/ninfer-run-<pid>/<qsa|legacy-spill>/.
//      Paths must be absolute and must not contain "." / ".." components, control characters or
//      Windows-invalid component characters; an invalid explicit env is refused, never silently
//      replaced by a lower-priority directory.
//
//   2. Volume quota and headroom.
//      Every store's worst-case *logical* capacity is reserved against the volume usable bytes,
//      `usable = free - 2 GiB headroom` (the existing per-file `free >= bytes + 2 GiB` invariant,
//      shared across all stores on that volume). Explicit operator capacities and required stores
//      (QSA backing) are never silently truncated: they either receive the full request or are
//      refused with a reason/shortfall. The automatic legacy spill may be reduced and reports it.
//      Stores on different volumes are planned independently.
//
//   3. Growth checks.
//      Before allocating/writing physical bytes (or before creating a fixed-length file), the
//      caller checks `check_ssd_growth`: additions may not exceed the store's logical capacity,
//      and the volume must keep `headroom` free afterwards. A required write (dirty QSA flush that
//      cannot be dropped) may proceed with a warning when free space is unmeasurable; an optional
//      spill is refused instead. Refusals never overwrite or discard data that is still in RAM.
//
//   4. Sparse/lazy physical growth (policy decision, see the design doc).
//      QSA backing: opt-in NTFS sparse file (NINFER_QSA_HOST_TIER_SPARSE=1 at the runtime wiring;
//      default OFF keeps the fixed SetLength layout) -- FSCTL_SET_SPARSE on the empty file BEFORE
//      SetEndOfFile sets the full logical length + fixed-length mapping. Physical clusters grow
//      with the host-side flush writes; the linear CPU backing pointer and the existing
//      mapping/cleanup contract do not change. If the volume does not support sparse files the
//      policy falls back to the fixed SetLength layout, which must pass the logical admission
//      check. Chunk files are rejected (they break the linear backing pointer). Legacy spill
//      keeps lazy fixed-length creation by default and accepts the same opt-in sparse layout via
//      its own NINFER_KV_SPILL_SPARSE=1 wiring.
//
//   5. Startup GC.
//      Classify strictly by name/shape: `ninfer-run-<pid>/qsa/ninfer_qsa_tier_<pid>_<n>.bin`,
//      `ninfer-run-<pid>/legacy-spill/ninfer-kv-spill[-<pid>-<stamp>-<seq>|-<stamp>-<seq>].bin`,
//      flat legacy `ninfer_qsa_tier_<pid>_<n>.bin`, flat auto spill names (`ninfer-kv-spill-...`),
//      and the explicit fixed name `ninfer-kv-spill.bin`. A PID that is provably dead makes a
//      strictly tool-owned file `delete_stale`; a live/unknown PID is kept; a tool-named spill
//      file without an attributable PID is only suggested for quarantine; the explicit fixed
//      name and every unrelated file are never deleted.
//
//   6. Stats schema.
//      `SsdTierStats` / `SsdCounters` hold the byte/counter fields behind `/control/state.tiers.ssd`
//      and the `[tier-plan] ssd` log line; see the design doc for the JSON field mapping.
//
// Portability: pure C++17, no OS calls. Facts that require the OS (free space, PID liveness, env
// values, directory enumeration, FSCTL_SET_SPARSE result) are inputs/callbacks supplied by the
// caller. An injectable env lookup keeps tests independent of the process environment.

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::runtime {

// ---------------------------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------------------------

// Shared volume reserve: every store's creation/write leaves at least this much free on its
// volume. Equal to core/kv_spill_file.h kSpillDiskHeadroomBytes and the QSA backing constant.
inline constexpr std::uint64_t kSsdTierHeadroomBytes = 2ULL << 30;
inline constexpr std::uint64_t kSsdTierMibBytes = 1ULL << 20;

inline constexpr const char* kSsdTierUnifiedDirEnv = "NINFER_TIER_SSD_DIR";
inline constexpr const char* kSsdTierQsaDirEnv = "NINFER_QSA_HOST_TIER_DIR";
inline constexpr const char* kSsdTierSpillDirEnv = "NINFER_KV_SPILL_DIR";
// Opt-in sparse QSA backing: only the exact value "1" asks for sparse; unset/empty/any other value
// keeps the pre-sparse fixed SetLength layout (default OFF preserves the existing behaviour).
inline constexpr const char* kSsdTierQsaSparseEnv = "NINFER_QSA_HOST_TIER_SPARSE";

inline constexpr const char* kSsdRunDirPrefix = "ninfer-run-";
inline constexpr const char* kSsdQsaSubdirName = "qsa";
inline constexpr const char* kSsdLegacySpillSubdirName = "legacy-spill";
inline constexpr const char* kSsdQuarantineDirName = "ninfer-quarantine";
inline constexpr const char* kSsdQsaBackingFilePrefix = "ninfer_qsa_tier_";
inline constexpr const char* kSsdKvSpillFilePrefix = "ninfer-kv-spill-";
inline constexpr const char* kSsdKvSpillFixedFileName = "ninfer-kv-spill.bin";
inline constexpr const char* kSsdBackingFileSuffix = ".bin";

// ---------------------------------------------------------------------------------------------
// Shared enums / names
// ---------------------------------------------------------------------------------------------

enum class SsdStoreKind : std::uint8_t {
    qsa_backing = 0,
    legacy_kv_spill = 1,
};

inline const char* ssd_store_kind_name(SsdStoreKind kind) noexcept {
    switch (kind) {
    case SsdStoreKind::qsa_backing: return "qsa_backing";
    case SsdStoreKind::legacy_kv_spill: return "legacy_kv_spill";
    }
    return "unknown";
}

// Reason codes for refusals, warnings and fallbacks. `none` and the warning codes
// (free_unknown_allowed, automatic_reduced, sparse_unsupported, sparse_disabled) are not refusal
// outcomes; everything else with `requested > 0` means the store did not receive its request.
enum class SsdReason : std::uint8_t {
    none = 0,
    disabled,                  // requested_bytes == 0; store not asked for
    invalid_argument,          // caller passed an impossible fact (e.g. pid 0, bad volume index)
    invalid_directory,         // a directory input is empty or not a directory string
    unsafe_path,               // relative / "." / ".." / control char / invalid component
    free_unknown,              // free space not measurable and the caller did not allow it
    free_unknown_allowed,      // warning only: proceeded without a free-space guarantee
    free_low,                  // free - headroom < requested/growth (shortfall reported)
    store_full,                // growth would exceed the store's logical capacity
    explicit_capacity_refused, // explicit operator capacity does not fit; never truncated
    automatic_reduced,         // auto store granted less than requested (not a refusal)
    minimum_grant_not_met,     // auto store was refused below its minimum usable grant
    sparse_unsupported,        // warning: sparse not available, fixed-growth fallback chosen
    sparse_disabled,           // env asked for the fixed layout
};

inline const char* ssd_reason_name(SsdReason reason) noexcept {
    switch (reason) {
    case SsdReason::none: return "none";
    case SsdReason::disabled: return "disabled";
    case SsdReason::invalid_argument: return "invalid_argument";
    case SsdReason::invalid_directory: return "invalid_directory";
    case SsdReason::unsafe_path: return "unsafe_path";
    case SsdReason::free_unknown: return "free_unknown";
    case SsdReason::free_unknown_allowed: return "free_unknown_allowed";
    case SsdReason::free_low: return "free_low";
    case SsdReason::store_full: return "store_full";
    case SsdReason::explicit_capacity_refused: return "explicit_capacity_refused";
    case SsdReason::automatic_reduced: return "automatic_reduced";
    case SsdReason::minimum_grant_not_met: return "minimum_grant_not_met";
    case SsdReason::sparse_unsupported: return "sparse_unsupported";
    case SsdReason::sparse_disabled: return "sparse_disabled";
    }
    return "unknown";
}

// True when a store request with requested_bytes > 0 was not (fully) satisfied.
inline bool ssd_reason_is_refusal(SsdReason reason) noexcept {
    switch (reason) {
    case SsdReason::invalid_argument:
    case SsdReason::invalid_directory:
    case SsdReason::unsafe_path:
    case SsdReason::free_unknown:
    case SsdReason::free_low:
    case SsdReason::store_full:
    case SsdReason::explicit_capacity_refused:
    case SsdReason::minimum_grant_not_met:
        return true;
    default:
        return false;
    }
}

// ---------------------------------------------------------------------------------------------
// Injectable environment lookup
// ---------------------------------------------------------------------------------------------

// (context, name) -> NUL-terminated value or nullptr. Same shape as repeatable_mode.h.
using SsdEnvLookup = const char* (*)(void* context, const char* name);

inline const char* ssd_process_env(void* /*context*/, const char* name) noexcept {
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)
#endif
    return std::getenv(name);
#if defined(_MSC_VER)
#pragma warning(pop)
#endif
}

// Empty value == unset, matching the existing getenv("...") && *value != '\0' checks.
inline std::string_view ssd_env_value(SsdEnvLookup lookup, void* context, const char* name) noexcept {
    if (lookup == nullptr || name == nullptr) { return {}; }
    const char* value = lookup(context, name);
    if (value == nullptr || *value == '\0') { return {}; }
    return std::string_view(value);
}

// ---------------------------------------------------------------------------------------------
// Path safety helpers
// ---------------------------------------------------------------------------------------------

enum class SsdPathSafety : std::uint8_t {
    ok = 0,
    empty,
    relative,
    dot_component,
    control_character,
    invalid_character,
    reserved_device_name,
};

inline const char* ssd_path_safety_name(SsdPathSafety safety) noexcept {
    switch (safety) {
    case SsdPathSafety::ok: return "ok";
    case SsdPathSafety::empty: return "empty";
    case SsdPathSafety::relative: return "relative";
    case SsdPathSafety::dot_component: return "dot_component";
    case SsdPathSafety::control_character: return "control_character";
    case SsdPathSafety::invalid_character: return "invalid_character";
    case SsdPathSafety::reserved_device_name: return "reserved_device_name";
    }
    return "unknown";
}

namespace ssd_detail {

inline bool is_separator(char c) noexcept { return c == '/' || c == '\\'; }

inline bool ascii_iequal(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) { return false; }
    for (std::size_t i = 0; i < a.size(); ++i) {
        const unsigned char ca = static_cast<unsigned char>(a[i]);
        const unsigned char cb = static_cast<unsigned char>(b[i]);
        if (std::tolower(ca) != std::tolower(cb)) { return false; }
    }
    return true;
}

inline bool is_reserved_device_component(std::string_view part) noexcept {
    if (part.empty()) { return false; }
    std::string_view stem = part;
    const std::size_t dot = part.find('.');
    if (dot != std::string_view::npos) { stem = part.substr(0, dot); }
    while (!stem.empty() && stem.back() == ' ') { stem.remove_suffix(1); }
    static constexpr const char* kNames[] = {"con", "prn", "aux", "nul"};
    for (const char* name : kNames) {
        if (ascii_iequal(stem, name)) { return true; }
    }
    if (stem.size() == 4) {
        const auto digits = stem.substr(3);
        if (digits.size() == 1 && digits[0] >= '1' && digits[0] <= '9' &&
            (ascii_iequal(stem.substr(0, 3), "com") || ascii_iequal(stem.substr(0, 3), "lpt"))) {
            return true;
        }
    }
    return false;
}

inline bool parse_u64(std::string_view text, std::uint64_t& out) noexcept {
    if (text.empty() || text.size() > 20) { return false; }
    std::uint64_t value = 0;
    for (const char c : text) {
        if (c < '0' || c > '9') { return false; }
        const std::uint64_t digit = static_cast<std::uint64_t>(c - '0');
        if (value > (std::numeric_limits<std::uint64_t>::max() - digit) / 10) { return false; }
        value = value * 10 + digit;
    }
    out = value;
    return true;
}

inline bool parse_pid(std::string_view text, std::uint32_t& out) noexcept {
    std::uint64_t value = 0;
    if (!parse_u64(text, value) || value == 0 ||
        value > std::numeric_limits<std::uint32_t>::max()) {
        return false;
    }
    out = static_cast<std::uint32_t>(value);
    return true;
}

inline bool has_prefix(std::string_view text, std::string_view prefix) noexcept {
    return text.size() >= prefix.size() && text.substr(0, prefix.size()) == prefix;
}

inline bool has_suffix(std::string_view text, std::string_view suffix) noexcept {
    return text.size() >= suffix.size() &&
           text.substr(text.size() - suffix.size()) == suffix;
}

inline char preferred_separator(std::string_view root) noexcept {
    if (root.find('\\') != std::string_view::npos) { return '\\'; }
    if (root.size() >= 2 && root[1] == ':') { return '\\'; }
    return '/';
}

} // namespace ssd_detail

// Validate a directory path that came from an operator env or the OS temp API. The path must be
// absolute (drive-rooted "X:\..." / "X:/...", UNC "\\server\share...", or POSIX "/..."), must
// not contain "."/".." components, control characters, ':' beyond a drive prefix, Windows-invalid
// component characters, or reserved device names. It does not touch the filesystem.
inline SsdPathSafety ssd_check_dir_path(std::string_view path) noexcept {
    using namespace ssd_detail;
    if (path.empty()) { return SsdPathSafety::empty; }
    if (path.size() > 32767) { return SsdPathSafety::invalid_character; }
    for (const char c : path) {
        const unsigned char u = static_cast<unsigned char>(c);
        if (u < 0x20 || u == 0x7f) { return SsdPathSafety::control_character; }
    }
    bool drive_rooted = false;
    if (path.size() >= 2 && std::isalpha(static_cast<unsigned char>(path[0])) != 0 &&
        path[1] == ':') {
        if (path.size() < 3 || !is_separator(path[2])) { return SsdPathSafety::relative; }
        drive_rooted = true;
    } else if (!is_separator(path[0])) {
        return SsdPathSafety::relative;
    }
    const std::size_t start = drive_rooted ? 2 : 0;
    std::size_t pos = start;
    while (pos < path.size()) {
        while (pos < path.size() && is_separator(path[pos])) { ++pos; }
        if (pos >= path.size()) { break; }
        const std::size_t begin = pos;
        while (pos < path.size() && !is_separator(path[pos])) { ++pos; }
        const std::string_view part = path.substr(begin, pos - begin);
        if (part == "." || part == "..") { return SsdPathSafety::dot_component; }
        for (const char c : part) {
            if (c == ':' || c == '<' || c == '>' || c == '"' || c == '|' || c == '?' || c == '*') {
                return SsdPathSafety::invalid_character;
            }
        }
        if (is_reserved_device_component(part)) { return SsdPathSafety::reserved_device_name; }
    }
    return SsdPathSafety::ok;
}

// Join a directory and a child with the separator style of the root. A drive root "C:\" becomes
// "C:\child"; "/" becomes "/child"; trailing separators on the root are collapsed.
inline std::string ssd_join_path(std::string_view root, std::string_view child) {
    using namespace ssd_detail;
    if (root.empty()) { return std::string(child); }
    std::string out(root);
    while (out.size() > 1 && ssd_detail::is_separator(out.back())) { out.pop_back(); }
    if (!ssd_detail::is_separator(out.back())) { out.push_back(preferred_separator(root)); }
    out.append(child);
    return out;
}

// Volume identity for quota grouping: "C:" for drive-rooted paths (upper-cased drive letter),
// "//server/share" for UNC paths (lower-cased), "/" for POSIX-rooted or unrecognised paths (the
// caller may override with a real volume identifier when it knows better). Pure string helper.
inline std::string ssd_volume_key_from_dir(std::string_view path) {
    using namespace ssd_detail;
    std::string key;
    if (path.size() >= 2 && std::isalpha(static_cast<unsigned char>(path[0])) != 0 &&
        path[1] == ':' && path.size() >= 3 && is_separator(path[2])) {
        key.push_back(static_cast<char>(std::toupper(static_cast<unsigned char>(path[0]))));
        key.push_back(':');
        return key;
    }
    if (path.size() >= 2 && is_separator(path[0]) && is_separator(path[1]) && path[0] == path[1]) {
        std::size_t pos = 2;
        std::vector<std::string_view> parts;
        while (pos < path.size() && parts.size() < 2) {
            while (pos < path.size() && is_separator(path[pos])) { ++pos; }
            if (pos >= path.size()) { break; }
            const std::size_t begin = pos;
            while (pos < path.size() && !is_separator(path[pos])) { ++pos; }
            parts.push_back(path.substr(begin, pos - begin));
        }
        if (parts.size() == 2 && !parts[0].empty() && !parts[1].empty()) {
            key = "//";
            for (const std::string_view part : parts) {
                if (key.size() > 2) { key.push_back('/'); }
                for (const char c : part) {
                    key.push_back(static_cast<char>(
                        std::tolower(static_cast<unsigned char>(c))));
                }
            }
            return key;
        }
    }
    return "/";
}

// ---------------------------------------------------------------------------------------------
// File / directory naming and parsing
// ---------------------------------------------------------------------------------------------

inline std::string ssd_run_dir_name(std::uint32_t pid) {
    return std::string(kSsdRunDirPrefix) + std::to_string(pid);
}

inline std::string ssd_qsa_backing_file_name(std::uint32_t pid, std::uint64_t serial) {
    return std::string(kSsdQsaBackingFilePrefix) + std::to_string(pid) + "_" +
           std::to_string(serial) + kSsdBackingFileSuffix;
}

// New auto-spill name: pins the owning PID into the file name so a flat file (or a file moved out
// of its run directory) is still attributable. The older 2-field form is accepted by the GC parser
// as owner-unknown.
inline std::string ssd_kv_spill_auto_file_name(std::uint32_t pid, std::uint64_t stamp,
                                               std::uint64_t sequence) {
    return std::string(kSsdKvSpillFilePrefix) + std::to_string(pid) + "-" +
           std::to_string(stamp) + "-" + std::to_string(sequence) + kSsdBackingFileSuffix;
}

struct SsdQsaBackingName {
    std::uint32_t pid = 0;
    std::uint64_t serial = 0;
};

// `ninfer_qsa_tier_<pid>_<serial>.bin` with strictly decimal fields and pid != 0.
inline std::optional<SsdQsaBackingName> parse_ssd_qsa_backing_name(std::string_view name) {
    using namespace ssd_detail;
    const std::string_view prefix = kSsdQsaBackingFilePrefix;
    const std::string_view suffix = kSsdBackingFileSuffix;
    if (!has_prefix(name, prefix) || !has_suffix(name, suffix)) { return std::nullopt; }
    if (name.size() <= prefix.size() + suffix.size()) { return std::nullopt; }
    const std::string_view middle =
        name.substr(prefix.size(), name.size() - prefix.size() - suffix.size());
    const std::size_t underscore = middle.find('_');
    if (underscore == std::string_view::npos) { return std::nullopt; }
    if (middle.find('_', underscore + 1) != std::string_view::npos) { return std::nullopt; }
    SsdQsaBackingName parsed;
    if (!parse_pid(middle.substr(0, underscore), parsed.pid)) { return std::nullopt; }
    if (!parse_u64(middle.substr(underscore + 1), parsed.serial)) { return std::nullopt; }
    return parsed;
}

struct SsdKvSpillName {
    bool fixed = false;      // ninfer-kv-spill.bin (explicit capacity, legacy fixed name)
    bool pid_known = false;  // 3-field form ninfer-kv-spill-<pid>-<stamp>-<seq>.bin
    std::uint32_t pid = 0;
    std::uint64_t stamp = 0;
    std::uint64_t sequence = 0;
};

// Accepted names:
//   ninfer-kv-spill.bin                              -> fixed
//   ninfer-kv-spill-<stamp>-<seq>.bin                -> legacy auto, owner unknown
//   ninfer-kv-spill-<pid>-<stamp>-<seq>.bin          -> pid-attributed auto
inline std::optional<SsdKvSpillName> parse_ssd_kv_spill_name(std::string_view name) {
    using namespace ssd_detail;
    if (name == kSsdKvSpillFixedFileName) {
        SsdKvSpillName fixed;
        fixed.fixed = true;
        return fixed;
    }
    const std::string_view prefix = kSsdKvSpillFilePrefix;
    const std::string_view suffix = kSsdBackingFileSuffix;
    if (!has_prefix(name, prefix) || !has_suffix(name, suffix)) { return std::nullopt; }
    if (name.size() <= prefix.size() + suffix.size()) { return std::nullopt; }
    const std::string_view middle =
        name.substr(prefix.size(), name.size() - prefix.size() - suffix.size());
    std::vector<std::string_view> parts;
    std::size_t start = 0;
    while (true) {
        const std::size_t dash = middle.find('-', start);
        if (dash == std::string_view::npos) {
            parts.push_back(middle.substr(start));
            break;
        }
        parts.push_back(middle.substr(start, dash - start));
        start = dash + 1;
    }
    SsdKvSpillName parsed;
    if (parts.size() == 2) {
        if (!parse_u64(parts[0], parsed.stamp) || !parse_u64(parts[1], parsed.sequence)) {
            return std::nullopt;
        }
        return parsed;
    }
    if (parts.size() == 3) {
        if (!parse_pid(parts[0], parsed.pid) || !parse_u64(parts[1], parsed.stamp) ||
            !parse_u64(parts[2], parsed.sequence)) {
            return std::nullopt;
        }
        parsed.pid_known = true;
        return parsed;
    }
    return std::nullopt;
}

struct SsdRunDirName {
    std::uint32_t pid = 0;
};

// `ninfer-run-<pid>` with strictly decimal pid != 0.
inline std::optional<SsdRunDirName> parse_ssd_run_dir_name(std::string_view name) {
    using namespace ssd_detail;
    const std::string_view prefix = kSsdRunDirPrefix;
    if (!has_prefix(name, prefix) || name.size() == prefix.size()) { return std::nullopt; }
    SsdRunDirName parsed;
    if (!parse_pid(name.substr(prefix.size()), parsed.pid)) { return std::nullopt; }
    return parsed;
}

// Split a relative GC path into components. Returns false for empty paths, absolute paths, empty
// components and "." / ".." components. Both '/' and '\\' are separators.
inline bool ssd_split_relative_path(std::string_view path,
                                    std::vector<std::string_view>& out) {
    using namespace ssd_detail;
    out.clear();
    if (path.empty()) { return false; }
    if (is_separator(path.front())) { return false; }
    std::size_t start = 0;
    while (true) {
        std::size_t end = start;
        while (end < path.size() && !is_separator(path[end])) { ++end; }
        const std::string_view part = path.substr(start, end - start);
        if (part.empty() || part == "." || part == "..") { return false; }
        out.push_back(part);
        if (end >= path.size()) { break; }
        start = end + 1;
    }
    return !out.empty();
}

// ---------------------------------------------------------------------------------------------
// 1. Directory resolution
// ---------------------------------------------------------------------------------------------

enum class SsdDirSource : std::uint8_t {
    legacy_qsa_env = 0,    // NINFER_QSA_HOST_TIER_DIR (QSA only; legacy flat layout)
    legacy_spill_env = 1,  // NINFER_KV_SPILL_DIR (legacy spill only; legacy flat layout)
    unified_env = 2,       // NINFER_TIER_SSD_DIR (run subdirectory)
    temp = 3,              // OS temp (run subdirectory)
};

inline const char* ssd_dir_source_name(SsdDirSource source) noexcept {
    switch (source) {
    case SsdDirSource::legacy_qsa_env: return "legacy_qsa_env";
    case SsdDirSource::legacy_spill_env: return "legacy_spill_env";
    case SsdDirSource::unified_env: return "unified_env";
    case SsdDirSource::temp: return "temp";
    }
    return "unknown";
}

struct SsdDirRequest {
    SsdStoreKind store = SsdStoreKind::qsa_backing;
    std::uint32_t pid = 0;
    // Caller-provided OS temp directory (GetTempPathW / temp_directory_path). Must be absolute.
    std::string temp_dir;
    // QSA: per-layer backing file serial (`ninfer_qsa_tier_<pid>_<serial>.bin`).
    std::uint32_t qsa_file_serial = 0;
    // Legacy spill: NINFER_KV_SPILL_MB > 0 selects the historical fixed file name; unset/auto uses
    // the pid-attributed unique name.
    bool legacy_explicit_capacity = false;
    std::uint64_t spill_stamp = 0;
    std::uint64_t spill_sequence = 0;
};

struct SsdStoreDir {
    bool ok = false;
    SsdStoreKind store = SsdStoreKind::qsa_backing;
    SsdDirSource source = SsdDirSource::temp;
    // True when the directory came from the store's legacy store-specific env. In that case the
    // historical flat layout (file directly in the directory, no run subdirectory) is kept.
    bool explicit_override = false;
    bool use_run_subdir = false;
    std::string root;       // env or temp directory (no trailing separator except a root)
    std::string directory;  // where files are created (root, or root/ninfer-run-<pid>/<store>)
    std::string file_name;
    std::string file_path;
    SsdReason reason = SsdReason::none;
    SsdPathSafety path_safety = SsdPathSafety::ok;
    std::string detail;     // deterministic diagnostic, empty when ok
};

// Resolve the directory and file name for one store. Priority per store:
//   1. legacy store-specific env (NINFER_QSA_HOST_TIER_DIR / NINFER_KV_SPILL_DIR), flat layout;
//   2. NINFER_TIER_SSD_DIR, under <root>/ninfer-run-<pid>/<qsa|legacy-spill>/;
//   3. temp_dir, under the same run subdirectory layout.
// An invalid explicit env is a hard refusal (`ok=false`, reason unsafe_path / invalid_directory /
// invalid_argument) and never silently falls through to a lower-priority directory.
inline SsdStoreDir resolve_ssd_store_dir(const SsdDirRequest& request, SsdEnvLookup lookup,
                                         void* context) {
    SsdStoreDir out;
    out.store = request.store;
    if (request.pid == 0) {
        out.reason = SsdReason::invalid_argument;
        out.detail = "SSD tier: pid must be non-zero";
        return out;
    }
    std::string_view selected;
    std::string_view env_name;
    bool explicit_override = false;
    SsdDirSource source = SsdDirSource::temp;
    if (request.store == SsdStoreKind::qsa_backing) {
        env_name = kSsdTierQsaDirEnv;
        const std::string_view legacy = ssd_env_value(lookup, context, kSsdTierQsaDirEnv);
        const std::string_view unified = ssd_env_value(lookup, context, kSsdTierUnifiedDirEnv);
        if (!legacy.empty()) {
            selected = legacy;
            explicit_override = true;
            source = SsdDirSource::legacy_qsa_env;
        } else if (!unified.empty()) {
            selected = unified;
            source = SsdDirSource::unified_env;
        } else {
            selected = request.temp_dir;
            source = SsdDirSource::temp;
        }
    } else {
        env_name = kSsdTierSpillDirEnv;
        const std::string_view legacy = ssd_env_value(lookup, context, kSsdTierSpillDirEnv);
        const std::string_view unified = ssd_env_value(lookup, context, kSsdTierUnifiedDirEnv);
        if (!legacy.empty()) {
            selected = legacy;
            explicit_override = true;
            source = SsdDirSource::legacy_spill_env;
        } else if (!unified.empty()) {
            selected = unified;
            source = SsdDirSource::unified_env;
        } else {
            selected = request.temp_dir;
            source = SsdDirSource::temp;
        }
    }
    out.source = source;
    out.explicit_override = explicit_override;
    const SsdPathSafety safety = ssd_check_dir_path(selected);
    if (safety != SsdPathSafety::ok) {
        out.path_safety = safety;
        if (safety == SsdPathSafety::empty) {
            out.reason = SsdReason::invalid_directory;
            out.detail = source == SsdDirSource::temp
                             ? "SSD tier: OS temp directory is empty"
                             : std::string("SSD tier: ") + std::string(env_name) +
                                   " is set but empty";
        } else {
            out.reason = SsdReason::unsafe_path;
            out.detail = source == SsdDirSource::temp
                             ? std::string("SSD tier: OS temp directory is unsafe (") +
                                   ssd_path_safety_name(safety) + "): " + std::string(selected)
                             : std::string("SSD tier: ") + std::string(env_name) +
                                   " is not a safe absolute directory (" +
                                   ssd_path_safety_name(safety) + "): " + std::string(selected);
        }
        return out;
    }
    // Normalise trailing separators for logs/stats; keep a pure root ("C:\", "/", "\\") intact.
    std::string root_text(selected);
    while (root_text.size() > 1 && ssd_detail::is_separator(root_text.back())) {
        if (root_text.size() == 3 && root_text[1] == ':') { break; }
        bool all_separators = true;
        for (const char c : root_text) {
            if (!ssd_detail::is_separator(c)) {
                all_separators = false;
                break;
            }
        }
        if (all_separators) { break; }
        root_text.pop_back();
    }
    out.root = std::move(root_text);
    out.use_run_subdir = !explicit_override;
    if (out.use_run_subdir) {
        const std::string run_dir = ssd_run_dir_name(request.pid);
        const std::string store_dir = request.store == SsdStoreKind::qsa_backing
                                          ? kSsdQsaSubdirName
                                          : kSsdLegacySpillSubdirName;
        out.directory = ssd_join_path(ssd_join_path(out.root, run_dir), store_dir);
    } else {
        out.directory = out.root;
    }
    if (request.store == SsdStoreKind::qsa_backing) {
        out.file_name =
            ssd_qsa_backing_file_name(request.pid, request.qsa_file_serial);
    } else if (request.legacy_explicit_capacity) {
        out.file_name = kSsdKvSpillFixedFileName;
    } else {
        out.file_name = ssd_kv_spill_auto_file_name(request.pid, request.spill_stamp,
                                                    request.spill_sequence);
    }
    out.file_path = ssd_join_path(out.directory, out.file_name);
    out.ok = true;
    out.reason = SsdReason::none;
    return out;
}

// ---------------------------------------------------------------------------------------------
// 2. Volume quota and headroom
// ---------------------------------------------------------------------------------------------

enum class SsdStorePolicy : std::uint8_t {
    explicit_capacity = 0, // operator-named capacity: full grant or refusal, never truncated
    required = 1,          // QSA backing: full logical length needed, refusal must be handled
    automatic = 2,         // auto legacy spill: may be reduced or disabled safely
};

inline const char* ssd_store_policy_name(SsdStorePolicy policy) noexcept {
    switch (policy) {
    case SsdStorePolicy::explicit_capacity: return "explicit";
    case SsdStorePolicy::required: return "required";
    case SsdStorePolicy::automatic: return "automatic";
    }
    return "unknown";
}

struct SsdVolumeFacts {
    bool free_known = false;
    std::uint64_t free_bytes = 0;
    std::uint64_t headroom_bytes = kSsdTierHeadroomBytes;
};

struct SsdTierStoreRequest {
    SsdStoreKind store = SsdStoreKind::qsa_backing;
    SsdStorePolicy policy = SsdStorePolicy::automatic;
    std::uint64_t requested_bytes = 0;        // worst-case logical capacity asked for
    // automatic only: smallest grant that is still a usable tier (e.g. one spill extent).
    std::uint64_t minimum_grant_bytes = 0;
    std::size_t volume_index = 0;
};

struct SsdVolumePlan {
    bool free_known = false;
    std::uint64_t free_bytes = 0;
    std::uint64_t headroom_bytes = kSsdTierHeadroomBytes;
    std::uint64_t usable_bytes = 0;    // free - headroom (0 when unknown or below headroom)
    std::uint64_t committed_bytes = 0; // sum of granted logical capacities on this volume
    std::uint64_t remaining_bytes = 0; // usable - committed (saturating at 0)
};

struct SsdStoreGrant {
    SsdStoreKind store = SsdStoreKind::qsa_backing;
    SsdStorePolicy policy = SsdStorePolicy::automatic;
    std::size_t volume_index = 0;
    std::uint64_t requested_bytes = 0;
    std::uint64_t available_bytes = 0; // usable - committed before this store was considered
    std::uint64_t granted_bytes = 0;   // logical capacity granted (== capacity for fixed layout)
    // Bytes short of the requested capacity: requested - granted for a reduced grant, or
    // requested - available_bytes for a refusal (how much more usable space would have been
    // needed to satisfy it fully).
    std::uint64_t shortfall_bytes = 0;
    bool enabled = false;              // usable grant (granted > 0)
    bool reduced = false;              // automatic store served below its request
    SsdReason reason = SsdReason::none;
};

struct SsdTierQuotaInput {
    // Compatibility switch for hosts where free space cannot be measured. Default false: every
    // store is refused with free_unknown. When true, requests are granted with the warning reason
    // free_unknown_allowed (mirrors the pre-unification "allow with warning" behaviour).
    bool allow_unmeasured_free = false;
    std::vector<SsdVolumeFacts> volumes;
    std::vector<SsdTierStoreRequest> stores;
};

struct SsdTierQuotaPlan {
    bool allow_unmeasured_free = false;
    std::vector<SsdVolumePlan> volumes;
    std::vector<SsdStoreGrant> stores; // same order as the input requests
};

// Deterministic allocation order: explicit capacities first, then required stores, then automatic
// stores; within one class QSA backing before the legacy spill; original input order breaks ties.
inline SsdTierQuotaPlan plan_ssd_tier_quota(const SsdTierQuotaInput& input) {
    SsdTierQuotaPlan plan;
    plan.allow_unmeasured_free = input.allow_unmeasured_free;
    plan.volumes.resize(input.volumes.size());
    for (std::size_t i = 0; i < input.volumes.size(); ++i) {
        const SsdVolumeFacts& facts = input.volumes[i];
        SsdVolumePlan& vol = plan.volumes[i];
        vol.free_known = facts.free_known;
        vol.free_bytes = facts.free_bytes;
        vol.headroom_bytes = facts.headroom_bytes;
        vol.usable_bytes = facts.free_known && facts.free_bytes > facts.headroom_bytes
                               ? facts.free_bytes - facts.headroom_bytes
                               : 0;
        vol.committed_bytes = 0;
        vol.remaining_bytes = vol.usable_bytes;
    }
    plan.stores.resize(input.stores.size());
    std::vector<std::size_t> order(input.stores.size());
    for (std::size_t i = 0; i < order.size(); ++i) { order[i] = i; }
    const auto policy_rank = [](SsdStorePolicy policy) noexcept {
        switch (policy) {
        case SsdStorePolicy::explicit_capacity: return 0;
        case SsdStorePolicy::required: return 1;
        case SsdStorePolicy::automatic: return 2;
        }
        return 3;
    };
    const auto store_rank = [](SsdStoreKind store) noexcept {
        return store == SsdStoreKind::qsa_backing ? 0 : 1;
    };
    std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        const SsdTierStoreRequest& ra = input.stores[a];
        const SsdTierStoreRequest& rb = input.stores[b];
        const int pa = policy_rank(ra.policy);
        const int pb = policy_rank(rb.policy);
        if (pa != pb) { return pa < pb; }
        const int sa = store_rank(ra.store);
        const int sb = store_rank(rb.store);
        if (sa != sb) { return sa < sb; }
        return a < b;
    });
    for (const std::size_t index : order) {
        const SsdTierStoreRequest& request = input.stores[index];
        SsdStoreGrant& grant = plan.stores[index];
        grant.store = request.store;
        grant.policy = request.policy;
        grant.volume_index = request.volume_index;
        grant.requested_bytes = request.requested_bytes;
        if (request.volume_index >= plan.volumes.size()) {
            grant.reason = SsdReason::invalid_argument;
            grant.enabled = false;
            grant.shortfall_bytes = request.requested_bytes;
            continue;
        }
        SsdVolumePlan& vol = plan.volumes[request.volume_index];
        grant.available_bytes =
            vol.usable_bytes > vol.committed_bytes ? vol.usable_bytes - vol.committed_bytes : 0;
        if (request.requested_bytes == 0) {
            grant.reason = SsdReason::disabled;
            grant.enabled = false;
            continue;
        }
        if (!vol.free_known) {
            if (input.allow_unmeasured_free) {
                grant.granted_bytes = request.requested_bytes;
                grant.enabled = true;
                grant.reason = SsdReason::free_unknown_allowed;
                vol.committed_bytes += request.requested_bytes;
            } else {
                grant.enabled = false;
                grant.reason = SsdReason::free_unknown;
                grant.shortfall_bytes = request.requested_bytes;
            }
            continue;
        }
        const std::uint64_t available = grant.available_bytes;
        if (request.policy == SsdStorePolicy::automatic) {
            const std::uint64_t wanted = request.requested_bytes;
            if (available >= wanted) {
                grant.granted_bytes = wanted;
                grant.enabled = true;
                grant.reason = SsdReason::none;
            } else if (available > 0 && available >= request.minimum_grant_bytes) {
                grant.granted_bytes = available;
                grant.enabled = true;
                grant.reduced = true;
                grant.shortfall_bytes = wanted - available;
                grant.reason = SsdReason::automatic_reduced;
            } else {
                grant.granted_bytes = 0;
                grant.enabled = false;
                grant.shortfall_bytes = wanted - available;
                grant.reason = available == 0 ? SsdReason::free_low
                                              : SsdReason::minimum_grant_not_met;
            }
        } else if (request.policy == SsdStorePolicy::required) {
            if (available >= request.requested_bytes) {
                grant.granted_bytes = request.requested_bytes;
                grant.enabled = true;
                grant.reason = SsdReason::none;
            } else {
                grant.enabled = false;
                grant.shortfall_bytes = request.requested_bytes - available;
                grant.reason = SsdReason::free_low;
            }
        } else { // explicit_capacity
            if (available >= request.requested_bytes) {
                grant.granted_bytes = request.requested_bytes;
                grant.enabled = true;
                grant.reason = SsdReason::none;
            } else {
                grant.enabled = false;
                grant.shortfall_bytes = request.requested_bytes - available;
                grant.reason = SsdReason::explicit_capacity_refused;
            }
        }
        vol.committed_bytes += grant.granted_bytes;
    }
    for (SsdVolumePlan& vol : plan.volumes) {
        vol.remaining_bytes =
            vol.usable_bytes > vol.committed_bytes ? vol.usable_bytes - vol.committed_bytes : 0;
    }
    return plan;
}

// Convenience for one volume: wraps plan_ssd_tier_quota with volume index 0 for every request.
inline SsdTierQuotaPlan plan_ssd_volume_quota(const SsdVolumeFacts& volume,
                                              const std::vector<SsdTierStoreRequest>& stores,
                                              bool allow_unmeasured_free = false) {
    SsdTierQuotaInput input;
    input.allow_unmeasured_free = allow_unmeasured_free;
    input.volumes.push_back(volume);
    input.stores = stores;
    for (auto& store : input.stores) { store.volume_index = 0; }
    return plan_ssd_tier_quota(input);
}

// ---------------------------------------------------------------------------------------------
// 3. Growth checks (before allocating/writing physical bytes)
// ---------------------------------------------------------------------------------------------

struct SsdGrowthRequest {
    bool free_known = false;
    std::uint64_t free_bytes = 0;
    std::uint64_t headroom_bytes = kSsdTierHeadroomBytes;
    // Logical capacity granted to this store (plan_ssd_tier_quota). A growth beyond it is a
    // store_full refusal, even when `required` is set (the store is not allowed to exceed its
    // logical reservation).
    std::uint64_t store_logical_capacity_bytes = 0;
    // Physical bytes already allocated (or accounted as written) for this store.
    std::uint64_t store_allocated_bytes = 0;
    // New physical allocation requested by this operation (a flush batch, a file creation with
    // fixed length, ...). Zero is a no-op success.
    std::uint64_t additional_bytes = 0;
    // True when the write cannot simply be dropped (dirty QSA flush). A required write may
    // proceed with `free_unknown_allowed` when free space is unmeasurable, but is still refused
    // when a measurable free space would drop below headroom or the logical capacity would be
    // exceeded: the caller must then keep the dirty bytes pinned / fail the request safely.
    bool required = false;
};

struct SsdGrowthDecision {
    bool allowed = false;
    SsdReason reason = SsdReason::none;
    bool warning = false; // allowed with free_unknown_allowed
    std::uint64_t free_after_bytes = 0;
    std::uint64_t store_allocated_after_bytes = 0;
    std::uint64_t shortfall_bytes = 0;
};

inline SsdGrowthDecision check_ssd_growth(const SsdGrowthRequest& request) {
    SsdGrowthDecision out;
    out.store_allocated_after_bytes = request.store_allocated_bytes;
    out.free_after_bytes = request.free_known ? request.free_bytes : 0;
    if (request.additional_bytes == 0) {
        out.allowed = true;
        out.reason = SsdReason::none;
        return out;
    }
    // Logical capacity limit: never let a store grow past its granted capacity.
    const std::uint64_t capacity = request.store_logical_capacity_bytes;
    if (request.store_allocated_bytes > capacity ||
        request.additional_bytes > capacity - request.store_allocated_bytes) {
        const std::uint64_t wanted = request.store_allocated_bytes + request.additional_bytes;
        out.allowed = false;
        out.reason = SsdReason::store_full;
        out.shortfall_bytes = wanted > capacity ? wanted - capacity : 0;
        return out;
    }
    const std::uint64_t allocated_after =
        request.store_allocated_bytes + request.additional_bytes;
    if (!request.free_known) {
        if (request.required) {
            out.allowed = true;
            out.store_allocated_after_bytes = allocated_after;
            out.reason = SsdReason::free_unknown_allowed;
            out.warning = true;
            return out;
        }
        out.allowed = false;
        out.reason = SsdReason::free_unknown;
        return out;
    }
    const std::uint64_t usable =
        request.free_bytes > request.headroom_bytes
            ? request.free_bytes - request.headroom_bytes
            : 0;
    if (request.additional_bytes > usable) {
        out.allowed = false;
        out.reason = SsdReason::free_low;
        out.shortfall_bytes = request.additional_bytes - usable;
        out.free_after_bytes = request.free_bytes > request.additional_bytes
                                   ? request.free_bytes - request.additional_bytes
                                   : 0;
        return out;
    }
    out.allowed = true;
    out.store_allocated_after_bytes = allocated_after;
    out.reason = SsdReason::none;
    out.free_after_bytes = request.free_bytes - request.additional_bytes;
    return out;
}

// task-37: how much of an already-admitted store's logical capacity is still unallocated on the
// volume. A fixed-length store allocates its whole capacity at creation (0); a sparse store
// reserves the logical capacity but only consumes free space as clusters are written. A later
// store on the same volume subtracts this from the current free space before planning, so the
// shared invariant sum(logical) <= free - headroom keeps holding after a sparse QSA backing was
// created before the legacy spill tier was planned.
inline std::uint64_t ssd_unallocated_reservation_bytes(std::uint64_t logical_capacity_bytes,
                                                       std::uint64_t allocated_bytes) noexcept {
    return logical_capacity_bytes > allocated_bytes
               ? logical_capacity_bytes - allocated_bytes
               : 0;
}

// ---------------------------------------------------------------------------------------------
// 4. Sparse / lazy physical growth policy (QSA backing)
// ---------------------------------------------------------------------------------------------

enum class SsdGrowthMode : std::uint8_t {
    sparse_file = 0,      // FSCTL_SET_SPARSE + full logical length + fixed-length mapping
    lazy_fixed = 1,       // legacy spill: file created lazily, fixed length at first spill
    fixed_on_create = 2,  // pre-existing layout: fixed SetLength at creation
};

inline const char* ssd_growth_mode_name(SsdGrowthMode mode) noexcept {
    switch (mode) {
    case SsdGrowthMode::sparse_file: return "sparse";
    case SsdGrowthMode::lazy_fixed: return "lazy_fixed";
    case SsdGrowthMode::fixed_on_create: return "fixed";
    }
    return "unknown";
}

struct SsdQsaGrowthPolicy {
    SsdGrowthMode mode = SsdGrowthMode::fixed_on_create;
    // Physical bytes committed at file creation: 0 for sparse (clusters grow on flush writes);
    // equal to the logical capacity for the fixed layout (NTFS SetEndOfFile charges it now).
    std::uint64_t committed_on_create_bytes = 0;
    bool sparse_requested = true;
    bool sparse_supported = false;
    SsdReason reason = SsdReason::none; // none | sparse_disabled | sparse_unsupported
};

// Policy decision: sparse when requested and supported by the target volume; otherwise fall back
// to the historical fixed layout. In both modes the file's LOGICAL length is the full backing
// length and admission still uses the logical capacity against `free - headroom`.
inline SsdQsaGrowthPolicy choose_qsa_backing_growth_policy(std::uint64_t logical_capacity_bytes,
                                                           bool sparse_supported,
                                                           bool sparse_enabled_by_env) {
    SsdQsaGrowthPolicy policy;
    policy.sparse_requested = sparse_enabled_by_env;
    policy.sparse_supported = sparse_supported;
    if (sparse_enabled_by_env && sparse_supported) {
        policy.mode = SsdGrowthMode::sparse_file;
        policy.committed_on_create_bytes = 0;
        policy.reason = SsdReason::none;
    } else if (!sparse_enabled_by_env) {
        policy.mode = SsdGrowthMode::fixed_on_create;
        policy.committed_on_create_bytes = logical_capacity_bytes;
        policy.reason = SsdReason::sparse_disabled;
    } else {
        policy.mode = SsdGrowthMode::fixed_on_create;
        policy.committed_on_create_bytes = logical_capacity_bytes;
        policy.reason = SsdReason::sparse_unsupported;
    }
    return policy;
}

// NINFER_QSA_HOST_TIER_SPARSE: opt-in. Only the exact value "1" enables sparse; unset, empty and
// every other value keep the historical fixed SetLength layout (default OFF preserves behaviour).
inline bool ssd_qsa_sparse_enabled(SsdEnvLookup lookup, void* context) noexcept {
    const std::string_view value = ssd_env_value(lookup, context, kSsdTierQsaSparseEnv);
    return value.size() == 1 && value[0] == '1';
}

// ---------------------------------------------------------------------------------------------
// 5. Startup GC classification
// ---------------------------------------------------------------------------------------------

enum class SsdGcRootKind : std::uint8_t {
    unified = 0,         // NINFER_TIER_SSD_DIR or OS temp root (contains ninfer-run-*, old flat files)
    legacy_qsa_dir = 1,  // NINFER_QSA_HOST_TIER_DIR (flat ninfer_qsa_tier_*.bin; unrelated kept)
    legacy_spill_dir = 2,// NINFER_KV_SPILL_DIR (flat legacy spill names; unrelated kept)
};

inline const char* ssd_gc_root_kind_name(SsdGcRootKind kind) noexcept {
    switch (kind) {
    case SsdGcRootKind::unified: return "unified";
    case SsdGcRootKind::legacy_qsa_dir: return "legacy_qsa_dir";
    case SsdGcRootKind::legacy_spill_dir: return "legacy_spill_dir";
    }
    return "unknown";
}

struct SsdGcFileEntry {
    std::string relative_path; // relative to the scanned root, '/' or '\\' separated
    std::uint64_t size_bytes = 0;        // logical size (file length)
    bool allocation_known = false;       // true when allocation_bytes is a real on-disk value
    std::uint64_t allocation_bytes = 0;  // physical allocation (e.g. sparse file allocation)
};

struct SsdGcRootInput {
    SsdGcRootKind kind = SsdGcRootKind::unified;
    std::string root; // for diagnostics and quarantine path suggestions
    std::vector<SsdGcFileEntry> files;
};

struct SsdGcInput {
    std::uint32_t current_pid = 0;
    std::vector<SsdGcRootInput> roots;
};

enum class SsdGcFileKind : std::uint8_t {
    unrelated = 0,
    qsa_backing_run,      // ninfer-run-<pid>/qsa/ninfer_qsa_tier_<pid>_<n>.bin
    qsa_backing_flat,     // ninfer_qsa_tier_<pid>_<n>.bin at a root
    kv_spill_run,         // ninfer-run-<pid>/legacy-spill/ninfer-kv-spill...bin
    kv_spill_flat_auto,   // ninfer-kv-spill-...bin at a legacy/unified root
    kv_spill_flat_fixed,  // ninfer-kv-spill.bin at a legacy/unified root
};

inline const char* ssd_gc_file_kind_name(SsdGcFileKind kind) noexcept {
    switch (kind) {
    case SsdGcFileKind::unrelated: return "unrelated";
    case SsdGcFileKind::qsa_backing_run: return "qsa_backing_run";
    case SsdGcFileKind::qsa_backing_flat: return "qsa_backing_flat";
    case SsdGcFileKind::kv_spill_run: return "kv_spill_run";
    case SsdGcFileKind::kv_spill_flat_auto: return "kv_spill_flat_auto";
    case SsdGcFileKind::kv_spill_flat_fixed: return "kv_spill_flat_fixed";
    }
    return "unknown";
}

enum class SsdGcAction : std::uint8_t {
    keep_live = 0,             // owning PID is alive (or current): keep
    keep_unrelated = 1,        // not a ninfer-owned pattern in this root: keep
    keep_fixed_name = 2,       // explicit fixed name ninfer-kv-spill.bin: never auto-delete
    delete_stale = 3,          // strictly tool-owned, owning PID provably dead: safe to delete
    quarantine_owner_unknown = 4, // tool-named file with no attributable PID: suggest quarantine
};

inline const char* ssd_gc_action_name(SsdGcAction action) noexcept {
    switch (action) {
    case SsdGcAction::keep_live: return "keep_live";
    case SsdGcAction::keep_unrelated: return "keep_unrelated";
    case SsdGcAction::keep_fixed_name: return "keep_fixed_name";
    case SsdGcAction::delete_stale: return "delete_stale";
    case SsdGcAction::quarantine_owner_unknown: return "quarantine_owner_unknown";
    }
    return "unknown";
}

struct SsdGcDecision {
    std::size_t root_index = 0;
    std::string root;
    std::string relative_path;
    SsdGcFileKind kind = SsdGcFileKind::unrelated;
    SsdGcAction action = SsdGcAction::keep_unrelated;
    std::optional<std::uint32_t> pid;
    std::uint64_t size_bytes = 0;
    std::uint64_t reclaimable_bytes = 0; // physical bytes credited to delete_stale
    // Suggested destination relative to the same root when the operator prefers quarantine over
    // deletion: "ninfer-quarantine/<relative_path>". Set for delete_stale and owner-unknown.
    std::string quarantine_relative_path;
};

struct SsdGcPlan {
    std::vector<SsdGcDecision> decisions;
    std::uint64_t stale_files = 0;
    std::uint64_t stale_bytes = 0;
    std::uint64_t live_files = 0;
    std::uint64_t live_bytes = 0;
    std::uint64_t unrelated_files = 0;
    std::uint64_t unrelated_bytes = 0;
    std::uint64_t owner_unknown_files = 0;
    std::uint64_t owner_unknown_bytes = 0;
    std::uint64_t fixed_name_files = 0;
    // Dead run-directory PIDs from which at least one file is marked delete_stale. The host may
    // remove those run directories after deleting the files when they are empty.
    std::vector<std::uint32_t> stale_run_pids;
};

// (context, pid) -> true when the process exists OR liveness cannot be determined (access denied,
// transient error, kernel PIDs, ...). Return false ONLY when the OS definitively says the PID does
// not exist. A null callback is treated as "everything is alive" so nothing is ever deleted on
// missing facts; `current_pid` is always treated as alive.
using SsdPidAliveFn = bool (*)(void* context, std::uint32_t pid);

// Classify every enumerated file. Never touches the filesystem; the caller performs deletion only
// for action == delete_stale and its own quarantine policy for the suggestion entries.
inline SsdGcPlan plan_ssd_gc(const SsdGcInput& input, SsdPidAliveFn pid_alive = nullptr,
                             void* pid_context = nullptr) {
    using namespace ssd_detail;
    SsdGcPlan plan;
    const auto pid_is_alive = [&](std::uint32_t pid) -> bool {
        if (pid == 0) { return true; }
        if (pid == input.current_pid) { return true; }
        if (pid_alive == nullptr) { return true; }
        return pid_alive(pid_context, pid);
    };
    std::vector<std::string_view> parts;
    for (std::size_t root_index = 0; root_index < input.roots.size(); ++root_index) {
        const SsdGcRootInput& root = input.roots[root_index];
        for (const SsdGcFileEntry& entry : root.files) {
            SsdGcDecision decision;
            decision.root_index = root_index;
            decision.root = root.root;
            decision.relative_path = entry.relative_path;
            decision.size_bytes = entry.size_bytes;
            const std::uint64_t claim =
                entry.allocation_known ? entry.allocation_bytes : entry.size_bytes;
            const bool well_formed = ssd_split_relative_path(entry.relative_path, parts);
            bool in_run_dir = false;
            if (well_formed) {
                if (parts.size() == 1) {
                    const std::string_view name = parts[0];
                    if (root.kind == SsdGcRootKind::unified ||
                        root.kind == SsdGcRootKind::legacy_qsa_dir) {
                        if (const auto qsa = parse_ssd_qsa_backing_name(name); qsa.has_value()) {
                            decision.kind = SsdGcFileKind::qsa_backing_flat;
                            decision.pid = qsa->pid;
                            decision.action = pid_is_alive(qsa->pid)
                                                  ? SsdGcAction::keep_live
                                                  : SsdGcAction::delete_stale;
                        }
                    }
                    if (decision.kind == SsdGcFileKind::unrelated &&
                        (root.kind == SsdGcRootKind::unified ||
                         root.kind == SsdGcRootKind::legacy_spill_dir)) {
                        if (const auto spill = parse_ssd_kv_spill_name(name);
                            spill.has_value()) {
                            if (spill->fixed) {
                                decision.kind = SsdGcFileKind::kv_spill_flat_fixed;
                                decision.action = SsdGcAction::keep_fixed_name;
                            } else {
                                decision.kind = SsdGcFileKind::kv_spill_flat_auto;
                                if (spill->pid_known) {
                                    decision.pid = spill->pid;
                                    decision.action = pid_is_alive(spill->pid)
                                                          ? SsdGcAction::keep_live
                                                          : SsdGcAction::delete_stale;
                                } else {
                                    decision.action =
                                        SsdGcAction::quarantine_owner_unknown;
                                }
                            }
                        }
                    }
                } else if (parts.size() == 3) {
                    const auto run = parse_ssd_run_dir_name(parts[0]);
                    if (run.has_value() &&
                        (parts[1] == kSsdQsaSubdirName ||
                         parts[1] == kSsdLegacySpillSubdirName)) {
                        if (parts[1] == kSsdQsaSubdirName) {
                            if (const auto qsa = parse_ssd_qsa_backing_name(parts[2]);
                                qsa.has_value() && qsa->pid == run->pid) {
                                decision.kind = SsdGcFileKind::qsa_backing_run;
                                decision.pid = run->pid;
                                in_run_dir = true;
                                decision.action = pid_is_alive(run->pid)
                                                      ? SsdGcAction::keep_live
                                                      : SsdGcAction::delete_stale;
                            }
                        } else {
                            if (const auto spill = parse_ssd_kv_spill_name(parts[2]);
                                spill.has_value()) {
                                const bool consistent =
                                    spill->fixed ||
                                    (spill->pid_known ? spill->pid == run->pid : true);
                                if (consistent) {
                                    decision.kind = SsdGcFileKind::kv_spill_run;
                                    decision.pid = run->pid;
                                    in_run_dir = true;
                                    decision.action = pid_is_alive(run->pid)
                                                          ? SsdGcAction::keep_live
                                                          : SsdGcAction::delete_stale;
                                }
                            }
                        }
                    }
                }
            }
            if (decision.action == SsdGcAction::delete_stale ||
                decision.action == SsdGcAction::quarantine_owner_unknown) {
                decision.quarantine_relative_path =
                    std::string(kSsdQuarantineDirName) + "/" + decision.relative_path;
            }
            switch (decision.action) {
            case SsdGcAction::keep_live:
                plan.live_files += 1;
                plan.live_bytes += claim;
                break;
            case SsdGcAction::keep_unrelated:
                plan.unrelated_files += 1;
                plan.unrelated_bytes += claim;
                break;
            case SsdGcAction::keep_fixed_name:
                plan.fixed_name_files += 1;
                break;
            case SsdGcAction::delete_stale:
                plan.stale_files += 1;
                plan.stale_bytes += claim;
                decision.reclaimable_bytes = claim;
                if (in_run_dir && decision.pid.has_value()) {
                    const auto found = std::find(plan.stale_run_pids.begin(),
                                                 plan.stale_run_pids.end(), *decision.pid);
                    if (found == plan.stale_run_pids.end()) {
                        plan.stale_run_pids.push_back(*decision.pid);
                    }
                }
                break;
            case SsdGcAction::quarantine_owner_unknown:
                plan.owner_unknown_files += 1;
                plan.owner_unknown_bytes += claim;
                break;
            }
            plan.decisions.push_back(std::move(decision));
        }
    }
    return plan;
}

// ---------------------------------------------------------------------------------------------
// 6. Stats schema (/control/state.tiers.ssd and [tier-plan] ssd)
// ---------------------------------------------------------------------------------------------

// Per-store snapshot. Byte fields are stored in bytes here; the JSON schema uses `_mib` names
// (bytes / 1048576, see the design doc mapping table).
struct SsdStoreStats {
    SsdStoreKind store = SsdStoreKind::qsa_backing;
    bool enabled = false;          // store configured/requested
    bool file_created = false;     // backing/spill file physically exists
    bool sparse = false;           // sparse file in use (QSA backing)
    SsdGrowthMode growth_mode = SsdGrowthMode::fixed_on_create;
    SsdDirSource dir_source = SsdDirSource::temp;
    std::string dir;          // directory holding the store's files
    std::string path;         // current file path (empty when not created)
    std::uint64_t requested_capacity_bytes = 0;
    std::uint64_t logical_capacity_bytes = 0;   // granted worst-case logical capacity
    std::uint64_t allocated_bytes = 0;          // physical allocation on the volume
    std::uint64_t written_bytes = 0;            // logical bytes actually written/flushed/spilled
    bool free_known = false;
    std::uint64_t free_bytes = 0;               // volume free at the last sample
    SsdReason refusal = SsdReason::none;        // last refusal/fallback code (none when healthy)
    std::uint64_t refusal_count = 0;
};

// Live counters. QSA backing counters are new (KvStreamHostTier currently has none); the spill
// counters map onto KVSpillFile::spilled_bytes/restored_bytes and the [spill] log fields.
struct SsdCounters {
    std::uint64_t qsa_backing_reads = 0;         // blocks read back from the backing mapping
    std::uint64_t qsa_backing_writes = 0;        // dirty blocks flushed to the backing mapping
    std::uint64_t qsa_backing_bytes_read = 0;
    std::uint64_t qsa_backing_bytes_written = 0;
    std::uint64_t qsa_backing_grow_refusals = 0;
    std::uint64_t spill_need = 0;                // [spill] need=... events
    std::uint64_t spill_freed = 0;               // bytes reclaimed from the host arena by spill
    std::uint64_t spill_writes = 0;              // successful slot writes
    std::uint64_t spill_grow_refusals = 0;
    std::uint64_t kv_restored = 0;               // restored spill bytes / pages
    std::uint64_t gc_removed_files = 0;
    std::uint64_t gc_removed_bytes = 0;
    std::uint64_t gc_quarantined_files = 0;
    std::uint64_t gc_quarantined_bytes = 0;
};

// Top-level tiers.ssd snapshot. Field names intentionally match the design document schema:
//   dir, free_mib, headroom_mib, qsa_capacity_mib, qsa_allocated_mib, qsa_written_mib,
//   spill_capacity_mib, spill_allocated_mib, spill_written_mib, stale_files, counters
// plus the extensions documented in the design doc (usable_mib, committed capacities, sparse,
// dir_source, per-store paths, owner_unknown). `dir` is the primary (QSA) directory; each store's
// own directory is in its SsdStoreStats.
struct SsdTierStats {
    std::string dir; // primary QSA directory (run dir when the unified/temp layout is used)
    SsdDirSource dir_source = SsdDirSource::temp;
    bool free_known = false;
    std::uint64_t free_bytes = 0;       // primary volume free at the last sample
    std::uint64_t headroom_bytes = kSsdTierHeadroomBytes;
    std::uint64_t usable_bytes = 0;     // free - headroom (0 when unknown/below headroom)
    SsdStoreStats qsa;
    SsdStoreStats spill;
    std::uint64_t stale_files = 0;      // GC: files with action delete_stale
    std::uint64_t stale_bytes = 0;      // GC: physical bytes reclaimable by delete_stale
    std::uint64_t owner_unknown_files = 0;
    std::uint64_t gc_live_files = 0;
    SsdCounters counters;
};

} // namespace ninfer::runtime
