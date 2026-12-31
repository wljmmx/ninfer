#pragma once

// SSD third-tier runtime helpers (task-37) -- the OS-facing half of ssd_tier_policy.h.
//
// ssd_tier_policy.h stays pure (no filesystem, no process calls). This header holds the small
// amount of real OS work that both runtime stores share, so it can be host-tested without CUDA:
//
//   * UTF-8 <-> filesystem::path conversion, current PID, OS temp directory;
//   * existing-ancestor volume free-space sampling;
//   * the unified startup GC executor: enumerate the tier roots, classify every tool-owned file
//     with plan_ssd_gc(), delete the dead-PID owned files (or move them to ninfer-quarantine when
//     NINFER_SSD_GC_QUARANTINE=1), never touch unrelated files or the explicit fixed spill name,
//     and remove run directories that became empty.
//
// Every function is inline (header-only): no CMake registration and no link dependency is needed.
// run_ssd_tier_startup_gc() is once-per-process and idempotent; QsaStreamRuntime and the Program
// legacy-spill setup both call it, so whichever runs first performs the scan. The model_instance
// startup wiring (lead patch) can call it before create_program as well.

#include "runtime/engine/ssd_tier_policy.h"

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <csignal>
#include <unistd.h>
#endif

namespace ninfer::runtime {

namespace ssd_rt_detail {

#ifdef _WIN32
inline std::string utf8_from_wide(const wchar_t* text) {
    if (text == nullptr || *text == L'\0') { return {}; }
    const int size = WideCharToMultiByte(CP_UTF8, 0, text, -1, nullptr, 0, nullptr, nullptr);
    if (size <= 0) { return {}; }
    std::string out(static_cast<std::size_t>(size), '\0');
    if (WideCharToMultiByte(CP_UTF8, 0, text, -1, out.data(), size, nullptr, nullptr) <= 0) {
        return {};
    }
    out.resize(static_cast<std::size_t>(size - 1));
    return out;
}

inline std::wstring wide_from_utf8(std::string_view text) {
    if (text.empty()) { return {}; }
    const int size = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, text.data(),
                                         static_cast<int>(text.size()), nullptr, 0);
    if (size <= 0) { return {}; }
    std::wstring out(static_cast<std::size_t>(size), L'\0');
    if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, text.data(),
                            static_cast<int>(text.size()), out.data(), size) <= 0) {
        return {};
    }
    return out;
}
#endif

// generic (forward-slash) UTF-8 text of a path, portable across C++17's std::string and C++20's
// std::u8string return type of generic_u8string().
inline std::string u8_text(const std::filesystem::path& path) {
#if defined(__cpp_char8_t)
    const std::u8string text = path.generic_u8string();
    return std::string(reinterpret_cast<const char*>(text.data()), text.size());
#else
    return path.generic_u8string();
#endif
}

inline std::string strip_trailing_separators(std::string text) {
    while (text.size() > 1 && (text.back() == '/' || text.back() == '\\')) {
        if (text.size() == 3 && text[1] == ':') { break; }
        bool all_separators = true;
        for (const char c : text) {
            if (c != '/' && c != '\\') {
                all_separators = false;
                break;
            }
        }
        if (all_separators) { break; }
        text.pop_back();
    }
    return text;
}

// Directory identity for deduplicating GC roots: trailing separators removed, '/' == '\\', and
// case-insensitive on Windows (the filesystem there is case-insensitive by default).
inline std::string normalized_dir_key(std::string_view text) {
    std::string out = strip_trailing_separators(std::string(text));
    for (char& c : out) {
        if (c == '\\') { c = '/'; }
#ifdef _WIN32
        if (c >= 'A' && c <= 'Z') { c = static_cast<char>(c - 'A' + 'a'); }
#endif
    }
    return out;
}

} // namespace ssd_rt_detail

inline std::uint32_t ssd_current_pid() noexcept {
#ifdef _WIN32
    return static_cast<std::uint32_t>(GetCurrentProcessId());
#else
    return static_cast<std::uint32_t>(getpid());
#endif
}

// UTF-8 string -> filesystem path. On Windows the narrow filesystem encoding is the ANSI code
// page, so the tier's UTF-8 env values and file names must go through a wide conversion. On POSIX
// (and in MinGW host tests) the plain string is already UTF-8.
inline std::filesystem::path ssd_path_from_utf8(std::string_view utf8) {
#ifdef _WIN32
    return std::filesystem::path(ssd_rt_detail::wide_from_utf8(utf8));
#else
    return std::filesystem::path(std::string(utf8));
#endif
}

// OS temp directory as UTF-8 without a trailing separator; empty when unavailable.
inline std::string ssd_temp_dir_utf8() {
#ifdef _WIN32
    wchar_t buffer[MAX_PATH + 1];
    const DWORD length = GetTempPathW(MAX_PATH + 1, buffer);
    if (length == 0 || length >= MAX_PATH + 1) { return {}; }
    std::wstring text(buffer, length);
    while (!text.empty() && (text.back() == L'\\' || text.back() == L'/')) { text.pop_back(); }
    return ssd_rt_detail::utf8_from_wide(text.c_str());
#else
    std::error_code error;
    const auto path = std::filesystem::temp_directory_path(error);
    if (error) { return {}; }
    return path.generic_string();
#endif
}

struct SsdSpaceSample {
    bool known = false;
    std::uint64_t free_bytes = 0;
};

// Samples the volume available bytes for a directory that may not exist yet by walking up to the
// nearest existing ancestor (the legacy spill auto path did this inline). Mirrors the best-effort
// free-space report of the old code: a failed query is reported as known=false, never thrown.
inline SsdSpaceSample ssd_volume_free_bytes(std::string_view path_utf8) {
    SsdSpaceSample out;
    if (path_utf8.empty()) { return out; }
    std::filesystem::path probe = ssd_path_from_utf8(path_utf8);
    std::error_code error;
    while (!probe.empty()) {
        if (std::filesystem::exists(probe, error)) { break; }
        const std::filesystem::path parent = probe.parent_path();
        if (parent.empty() || parent == probe) { break; }
        probe = parent;
    }
    if (probe.empty()) { return out; }
    error.clear();
    const std::filesystem::space_info space = std::filesystem::space(probe, error);
    if (error) { return out; }
    out.known = true;
    out.free_bytes = static_cast<std::uint64_t>(space.available);
    return out;
}

// Liveness callback for the GC policy. TRUE means "the PID exists OR liveness cannot be
// determined" (access denied, transient error); FALSE only when the OS definitively reports that
// the PID does not exist. current_pid is always treated as alive by plan_ssd_gc().
inline bool ssd_os_pid_alive(void* /*context*/, std::uint32_t pid) {
    if (pid == 0) { return true; }
#ifdef _WIN32
    HANDLE process = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid);
    if (process != nullptr) {
        (void)CloseHandle(process);
        return true;
    }
    return GetLastError() != ERROR_INVALID_PARAMETER;
#else
    if (kill(static_cast<pid_t>(pid), 0) == 0) { return true; }
    return errno != ESRCH;
#endif
}

// ---------------------------------------------------------------------------------------------
// Unified startup GC executor
// ---------------------------------------------------------------------------------------------

struct SsdTierGcRoot {
    SsdGcRootKind kind = SsdGcRootKind::unified;
    std::string root; // UTF-8 directory
};

struct SsdTierGcRequest {
    std::uint32_t current_pid = 0;
    // NINFER_SSD_GC_QUARANTINE=1: move stale files (and owner-unknown suggestions) to
    // <root>/ninfer-quarantine/<relative path> instead of deleting them.
    bool quarantine_enabled = false;
    bool verbose = true;
    std::vector<SsdTierGcRoot> roots;
};

struct SsdTierGcSummary {
    bool executed = false;
    std::uint64_t roots = 0;
    std::uint64_t scanned_files = 0;
    std::uint64_t live_files = 0;
    std::uint64_t live_bytes = 0;
    std::uint64_t stale_files = 0; // detected dead-PID owned files (before this run's action)
    std::uint64_t stale_bytes = 0;
    std::uint64_t owner_unknown_files = 0;
    std::uint64_t owner_unknown_bytes = 0;
    std::uint64_t unrelated_files = 0;
    std::uint64_t unrelated_bytes = 0;
    std::uint64_t fixed_name_files = 0;
    std::uint64_t removed_files = 0;
    std::uint64_t removed_bytes = 0;
    std::uint64_t quarantined_files = 0;
    std::uint64_t quarantined_bytes = 0;
    std::uint64_t errors = 0;
};

namespace ssd_rt_detail {

inline std::uint64_t file_allocation_bytes(const std::filesystem::path& path,
                                           std::uint64_t fallback) {
#ifdef _WIN32
    DWORD high = 0;
    const DWORD low = GetCompressedFileSizeW(path.wstring().c_str(), &high);
    if (low == INVALID_FILE_SIZE && GetLastError() != NO_ERROR) { return fallback; }
    return (static_cast<std::uint64_t>(high) << 32) | static_cast<std::uint64_t>(low);
#else
    (void)path;
    return fallback;
#endif
}

inline std::filesystem::path join_relative_utf8(const std::filesystem::path& root,
                                                std::string_view relative) {
    std::filesystem::path out = root;
    std::size_t start = 0;
    while (start < relative.size()) {
        std::size_t end = relative.find_first_of("/\\", start);
        if (end == std::string_view::npos) { end = relative.size(); }
        if (end > start) {
            out /= ssd_path_from_utf8(relative.substr(start, end - start));
        }
        start = end + 1;
    }
    return out;
}

inline std::string unique_quarantine_name(const std::filesystem::path& target) {
    std::error_code error;
    std::string name = u8_text(target.filename());
    std::filesystem::path candidate = target;
    for (int i = 1; i < 1000; ++i) {
        if (!std::filesystem::exists(candidate, error)) { return name; }
        name = u8_text(target.filename()) + "." + std::to_string(i);
        candidate = target.parent_path() / ssd_path_from_utf8(name);
    }
    return name;
}

inline bool quarantine_move(const std::filesystem::path& root,
                            const std::filesystem::path& source,
                            const std::string& quarantine_relative_path,
                            std::filesystem::path* destination_out = nullptr) {
    if (quarantine_relative_path.empty()) { return false; }
    std::filesystem::path target = join_relative_utf8(root, quarantine_relative_path);
    std::error_code error;
    if (!target.parent_path().empty()) {
        std::filesystem::create_directories(target.parent_path(), error);
        if (error) { return false; }
    }
    const std::string name = unique_quarantine_name(target);
    target = target.parent_path() / ssd_path_from_utf8(name);
    error.clear();
    std::filesystem::rename(source, target, error);
    if (error) { return false; }
    if (destination_out != nullptr) { *destination_out = target; }
    return true;
}

} // namespace ssd_rt_detail

// Runs the GC for the explicit roots in `request` and returns the before/after accounting. Only
// files classified delete_stale are removed (or quarantined); owner-unknown suggestions are only
// moved when quarantine is enabled; unrelated files and the fixed spill name are never touched.
inline SsdTierGcSummary execute_ssd_tier_gc(const SsdTierGcRequest& request,
                                            SsdPidAliveFn pid_alive = &ssd_os_pid_alive,
                                            void* pid_context = nullptr) {
    using namespace ssd_rt_detail;
    SsdTierGcSummary summary;
    summary.executed = true;
    for (const SsdTierGcRoot& gc_root : request.roots) {
        const std::filesystem::path root_path = ssd_path_from_utf8(gc_root.root);
        std::error_code error;
        if (!std::filesystem::is_directory(root_path, error)) {
            if (request.verbose && !gc_root.root.empty()) {
                std::fprintf(stderr, "[ssd-gc] skip root=%s kind=%s (missing or not a directory)\n",
                             gc_root.root.c_str(), ssd_gc_root_kind_name(gc_root.kind));
                std::fflush(stderr);
            }
            continue;
        }
        ++summary.roots;
        SsdGcRootInput root_input;
        root_input.kind = gc_root.kind;
        root_input.root = gc_root.root;
        std::vector<std::filesystem::path> absolute_paths;
        std::vector<std::uint64_t> claims;
        auto add_file = [&](const std::filesystem::path& path, const std::string& relative) {
            std::error_code size_error;
            const auto size = std::filesystem::file_size(path, size_error);
            SsdGcFileEntry entry;
            entry.relative_path = relative;
            entry.size_bytes = size_error ? 0 : static_cast<std::uint64_t>(size);
            entry.allocation_known = true;
            entry.allocation_bytes = file_allocation_bytes(path, entry.size_bytes);
            root_input.files.push_back(entry);
            absolute_paths.push_back(path);
            claims.push_back(entry.allocation_known ? entry.allocation_bytes
                                                    : entry.size_bytes);
        };
        std::filesystem::directory_iterator it(root_path,
                                               std::filesystem::directory_options::skip_permission_denied,
                                               error);
        const std::filesystem::directory_iterator end;
        while (!error && it != end) {
            const std::filesystem::directory_entry entry = *it;
            std::error_code type_error;
            const std::string name = u8_text(entry.path().filename());
            if (entry.is_directory(type_error)) {
                // Only our own run directories are inspected; every other directory is left
                // entirely alone. Inside a run directory only the direct qsa/ and legacy-spill/
                // children are collected (nested files are unrelated by policy).
                if (parse_ssd_run_dir_name(name).has_value()) {
                    for (const char* subdir_name :
                         {kSsdQsaSubdirName, kSsdLegacySpillSubdirName}) {
                        const std::filesystem::path subdir =
                            entry.path() / ssd_path_from_utf8(subdir_name);
                        std::error_code sub_error;
                        if (!std::filesystem::is_directory(subdir, sub_error)) { continue; }
                        std::filesystem::directory_iterator sit(
                            subdir,
                            std::filesystem::directory_options::skip_permission_denied, sub_error);
                        while (!sub_error && sit != end) {
                            std::error_code file_error;
                            if (sit->is_regular_file(file_error)) {
                                add_file(sit->path(),
                                         name + "/" + subdir_name + "/" +
                                             u8_text(sit->path().filename()));
                            }
                            sit.increment(sub_error);
                        }
                    }
                }
            } else if (entry.is_regular_file(type_error)) {
                add_file(entry.path(), name);
            }
            it.increment(error);
        }
        if (error) {
            if (request.verbose) {
                std::fprintf(stderr, "[ssd-gc] root=%s enumeration error: %s\n",
                             gc_root.root.c_str(), error.message().c_str());
                std::fflush(stderr);
            }
            error.clear();
        }
        SsdGcInput plan_input;
        plan_input.current_pid = request.current_pid;
        plan_input.roots.push_back(std::move(root_input));
        const SsdGcPlan plan = plan_ssd_gc(plan_input, pid_alive, pid_context);
        std::uint64_t root_stale = 0, root_deleted = 0, root_quarantined = 0;
        std::uint64_t root_owner_unknown = 0, root_live = 0, root_unrelated = 0, root_fixed = 0;
        for (std::size_t i = 0; i < plan.decisions.size(); ++i) {
            const SsdGcDecision& decision = plan.decisions[i];
            const std::filesystem::path& source = absolute_paths[i];
            switch (decision.action) {
            case SsdGcAction::keep_live:
                ++root_live;
                ++summary.live_files;
                summary.live_bytes += claims[i];
                break;
            case SsdGcAction::keep_unrelated:
                ++root_unrelated;
                ++summary.unrelated_files;
                summary.unrelated_bytes += claims[i];
                break;
            case SsdGcAction::keep_fixed_name:
                ++root_fixed;
                ++summary.fixed_name_files;
                break;
            case SsdGcAction::delete_stale: {
                ++root_stale;
                ++summary.stale_files;
                summary.stale_bytes += decision.reclaimable_bytes;
                std::error_code remove_error;
                if (request.quarantine_enabled) {
                    std::filesystem::path destination;
                    if (quarantine_move(root_path, source, decision.quarantine_relative_path,
                                        &destination)) {
                        ++root_quarantined;
                        ++summary.quarantined_files;
                        summary.quarantined_bytes += decision.reclaimable_bytes;
                        if (request.verbose) {
                            std::fprintf(stderr, "[ssd-gc] quarantined %s -> %s\n",
                                         decision.relative_path.c_str(),
                                         u8_text(destination).c_str());
                        }
                    } else {
                        ++summary.errors;
                    }
                } else {
                    std::filesystem::remove(source, remove_error);
                    if (!remove_error) {
                        ++root_deleted;
                        ++summary.removed_files;
                        summary.removed_bytes += decision.reclaimable_bytes;
                    } else {
                        ++summary.errors;
                    }
                }
                break;
            }
            case SsdGcAction::quarantine_owner_unknown:
                ++root_owner_unknown;
                ++summary.owner_unknown_files;
                summary.owner_unknown_bytes += claims[i];
                if (request.quarantine_enabled) {
                    if (quarantine_move(root_path, source, decision.quarantine_relative_path)) {
                        ++root_quarantined;
                        ++summary.quarantined_files;
                        summary.quarantined_bytes += claims[i];
                    } else {
                        ++summary.errors;
                    }
                } else if (request.verbose) {
                    std::fprintf(stderr,
                                 "[ssd-gc] quarantine suggestion path=%s -> %s\n",
                                 decision.relative_path.c_str(),
                                 decision.quarantine_relative_path.c_str());
                }
                break;
            }
        }
        // Remove run directories that became empty after this run's deletions. Never recursive:
        // a directory that still holds any file (ours or unrelated) is left untouched.
        for (const std::uint32_t pid : plan.stale_run_pids) {
            const std::filesystem::path run_dir =
                root_path / ssd_path_from_utf8(ssd_run_dir_name(pid));
            for (const char* subdir_name : {kSsdQsaSubdirName, kSsdLegacySpillSubdirName}) {
                std::error_code remove_error;
                std::filesystem::remove(run_dir / ssd_path_from_utf8(subdir_name), remove_error);
            }
            std::error_code remove_error;
            std::filesystem::remove(run_dir, remove_error);
        }
        summary.scanned_files += plan.decisions.size();
        if (request.verbose) {
            std::fprintf(stderr,
                         "[ssd-gc] root=%s kind=%s scanned=%llu live=%llu stale=%llu deleted=%llu "
                         "reclaimed_mib=%.1f owner_unknown=%llu unrelated=%llu fixed=%llu "
                         "quarantined=%llu\n",
                         gc_root.root.c_str(), ssd_gc_root_kind_name(gc_root.kind),
                         static_cast<unsigned long long>(plan.decisions.size()),
                         static_cast<unsigned long long>(root_live),
                         static_cast<unsigned long long>(root_stale),
                         static_cast<unsigned long long>(root_deleted),
                         static_cast<double>(summary.removed_bytes) / 1048576.0,
                         static_cast<unsigned long long>(root_owner_unknown),
                         static_cast<unsigned long long>(root_unrelated),
                         static_cast<unsigned long long>(root_fixed),
                         static_cast<unsigned long long>(root_quarantined));
            std::fflush(stderr);
        }
    }
    return summary;
}

// Roots for the startup GC, derived from the same env priority as resolve_ssd_store_dir():
//   * unified root: NINFER_TIER_SSD_DIR when set, else the OS temp directory;
//   * NINFER_QSA_HOST_TIER_DIR (legacy flat qsa files) and NINFER_KV_SPILL_DIR (legacy flat
//     spill files) when set. A directory named by both legacy envs is scanned once as `unified`
//     so both flat naming families are recognized. Directories equal to the unified root are not
//     scanned twice. Unsafe/relative env values are skipped (never used for deletion).
inline std::vector<SsdTierGcRoot> ssd_env_gc_roots() {
    using namespace ssd_rt_detail;
    std::vector<SsdTierGcRoot> roots;
    const std::string_view unified_env = ssd_env_value(&ssd_process_env, nullptr, kSsdTierUnifiedDirEnv);
    const std::string temp = ssd_temp_dir_utf8();
    std::string unified;
    if (!unified_env.empty()) {
        if (ssd_check_dir_path(unified_env) == SsdPathSafety::ok) {
            unified = std::string(unified_env);
        } else {
            std::fprintf(stderr,
                         "[ssd-gc] skipping unsafe %s value (not a safe absolute directory)\n",
                         kSsdTierUnifiedDirEnv);
            std::fflush(stderr);
        }
    } else if (!temp.empty() && ssd_check_dir_path(temp) == SsdPathSafety::ok) {
        unified = temp;
    }
    if (!unified.empty()) {
        roots.push_back(SsdTierGcRoot{SsdGcRootKind::unified, unified});
    }
    const std::string_view qsa_env = ssd_env_value(&ssd_process_env, nullptr, kSsdTierQsaDirEnv);
    const std::string_view spill_env = ssd_env_value(&ssd_process_env, nullptr, kSsdTierSpillDirEnv);
    const auto same_as_unified = [&](std::string_view dir) {
        return !unified.empty() &&
               normalized_dir_key(dir) == normalized_dir_key(unified);
    };
    const auto add_legacy = [&](std::string_view dir, const char* env_name,
                                SsdGcRootKind kind) {
        if (dir.empty()) { return; }
        if (ssd_check_dir_path(dir) != SsdPathSafety::ok) {
            std::fprintf(stderr,
                         "[ssd-gc] skipping unsafe %s value (not a safe absolute directory)\n",
                         env_name);
            std::fflush(stderr);
            return;
        }
        if (same_as_unified(dir)) { return; }
        for (const SsdTierGcRoot& existing : roots) {
            if (normalized_dir_key(existing.root) == normalized_dir_key(dir)) { return; }
        }
        roots.push_back(SsdTierGcRoot{kind, std::string(dir)});
    };
    if (!qsa_env.empty() && !spill_env.empty() &&
        normalized_dir_key(qsa_env) == normalized_dir_key(spill_env)) {
        add_legacy(qsa_env, kSsdTierQsaDirEnv, SsdGcRootKind::unified);
    } else {
        add_legacy(qsa_env, kSsdTierQsaDirEnv, SsdGcRootKind::legacy_qsa_dir);
        add_legacy(spill_env, kSsdTierSpillDirEnv, SsdGcRootKind::legacy_spill_dir);
    }
    return roots;
}

// Summary of the once-per-process startup GC (zero before the first run).
inline SsdTierGcSummary& ssd_tier_gc_last_summary() {
    static SsdTierGcSummary summary;
    return summary;
}

// Unified startup GC: runs exactly once per process over the roots from the env, deletes stale
// tool-owned files (quarantine instead when NINFER_SSD_GC_QUARANTINE=1), logs `[ssd-gc]` lines and
// caches the summary. Safe to call from QsaStreamRuntime, the Program spill setup and the engine
// startup; later calls return the cached summary without touching the filesystem.
inline SsdTierGcSummary run_ssd_tier_startup_gc() {
    static std::once_flag once;
    std::call_once(once, [] {
        SsdTierGcRequest request;
        request.current_pid = ssd_current_pid();
        const std::string_view quarantine =
            ssd_env_value(&ssd_process_env, nullptr, "NINFER_SSD_GC_QUARANTINE");
        request.quarantine_enabled = quarantine.size() == 1 && quarantine[0] == '1';
        request.verbose = true;
        request.roots = ssd_env_gc_roots();
        SsdTierGcSummary& cached = ssd_tier_gc_last_summary();
        cached = request.roots.empty() ? SsdTierGcSummary{}
                                       : execute_ssd_tier_gc(request);
        cached.executed = true;
    });
    return ssd_tier_gc_last_summary();
}

} // namespace ninfer::runtime
