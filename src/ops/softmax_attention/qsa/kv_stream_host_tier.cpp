#include "ops/softmax_attention/qsa/kv_stream_host_tier.h"
#include "ops/softmax_attention/qsa/kv_stream_pin_fallback.h"
#include "core/controller_mode.h"
#include "runtime/engine/ssd_tier_runtime.h"

#include <cuda_runtime.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <winioctl.h>
#endif

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace ninfer::ops::detail::qsa {

namespace {
std::atomic<std::uint64_t> g_window_epoch{0};
} // namespace

std::uint64_t qsa_host_tier_window_epoch() noexcept {
    return g_window_epoch.load(std::memory_order_acquire);
}

KvStreamHostSsdRefused::KvStreamHostSsdRefused(const std::string& what,
                                               ninfer::runtime::SsdReason reason,
                                               std::string operation, std::uint64_t need_bytes,
                                               bool free_known, std::uint64_t free_bytes,
                                               std::uint64_t shortfall_bytes, std::string path)
    : std::runtime_error(what), reason_(reason), operation_(std::move(operation)),
      need_bytes_(need_bytes), free_known_(free_known), free_bytes_(free_bytes),
      shortfall_bytes_(shortfall_bytes), path_(std::move(path)) {}

KvStreamHostTierBackingPlan plan_kv_stream_host_tier_backing(std::uint64_t n_blocks,
                                                              std::uint64_t block_bytes,
                                                              std::uint64_t layers) {
    using namespace ninfer::runtime;
    KvStreamHostTierBackingPlan out;
    out.headroom_bytes = kSsdTierHeadroomBytes;
    if (n_blocks == 0 || block_bytes == 0 || layers == 0 ||
        n_blocks > std::numeric_limits<std::uint64_t>::max() / block_bytes) {
        out.ok = false;
        out.reason = SsdReason::invalid_argument;
        out.detail = "kv stream host tier: invalid backing geometry";
        return out;
    }
    const std::uint64_t per_layer = n_blocks * block_bytes;
    const char* file_env = std::getenv("NINFER_QSA_HOST_TIER_FILE");
    const bool file_mapping =
        per_layer >= (512ULL << 20) &&
        (file_env == nullptr || *file_env == '\0' || std::strcmp(file_env, "0") != 0);
    if (!file_mapping) { return out; } // RAM-backed/malloc: no SSD store
    out.requested = true;
    if (layers > std::numeric_limits<std::uint64_t>::max() / per_layer) {
        out.ok = false;
        out.reason = SsdReason::invalid_argument;
        out.detail = "kv stream host tier: total backing size overflows";
        return out;
    }
    out.requested_bytes = layers * per_layer;
    out.sparse_requested = ssd_qsa_sparse_enabled(&ssd_process_env, nullptr);

    SsdDirRequest request;
    request.store = SsdStoreKind::qsa_backing;
    request.pid = ssd_current_pid();
    request.temp_dir = ssd_temp_dir_utf8();
    request.qsa_file_serial = 0;
    const SsdStoreDir dir = resolve_ssd_store_dir(request, &ssd_process_env, nullptr);
    if (!dir.ok) {
        out.ok = false;
        out.reason = dir.reason;
        out.dir_source = dir.source;
        out.detail = dir.detail.empty()
                         ? std::string("kv stream host tier: backing directory is unavailable")
                         : dir.detail;
        return out;
    }
    out.root = dir.root;
    out.directory = dir.directory;
    out.dir_source = dir.source;
    std::error_code error;
    const std::filesystem::path root_path = ssd_path_from_utf8(dir.root);
    if (!std::filesystem::is_directory(root_path, error)) {
        out.ok = false;
        out.reason = SsdReason::invalid_directory;
        out.detail =
            "kv stream host tier: backing directory does not exist or is not a directory: " +
            dir.root +
            (dir.explicit_override
                 ? " (set NINFER_QSA_HOST_TIER_DIR to an existing data SSD directory)"
                 : " (create the SSD tier root or unset NINFER_TIER_SSD_DIR)");
        return out;
    }
    if (dir.use_run_subdir) {
        error.clear();
        std::filesystem::create_directories(ssd_path_from_utf8(dir.directory), error);
        if (error) {
            out.ok = false;
            out.reason = SsdReason::invalid_directory;
            out.detail = "kv stream host tier: backing directory create failed at " + dir.directory +
                         ": " + error.message();
            return out;
        }
    }
    const SsdSpaceSample space = ssd_volume_free_bytes(dir.root);
    out.free_known = space.known;
    out.free_bytes = space.free_bytes;

    SsdTierQuotaInput input;
    input.allow_unmeasured_free = false;
    SsdVolumeFacts volume;
    volume.free_known = space.known;
    volume.free_bytes = space.free_bytes;
    volume.headroom_bytes = kSsdTierHeadroomBytes;
    input.volumes.push_back(volume);
    SsdTierStoreRequest qsa;
    qsa.store = SsdStoreKind::qsa_backing;
    qsa.policy = SsdStorePolicy::required;
    qsa.requested_bytes = out.requested_bytes;
    qsa.volume_index = 0;
    input.stores.push_back(qsa);

    // An explicit NINFER_KV_SPILL_MB capacity on the same volume has operator priority over the
    // required QSA store (policy order explicit > required > automatic). Reserve it here so the
    // QSA plan does not consume space the explicit spill will need when ProgramImpl plans it.
    if (const std::string_view spill_text_view =
            ssd_env_value(&ssd_process_env, nullptr, "NINFER_KV_SPILL_MB");
        !spill_text_view.empty()) {
        const std::string spill_text(spill_text_view);
        char* end = nullptr;
        const long long spill_mib = std::strtoll(spill_text.c_str(), &end, 10);
        if (end != spill_text.c_str() && *end == '\0' && spill_mib > 0 &&
            static_cast<std::uint64_t>(spill_mib) <=
                (std::numeric_limits<std::uint64_t>::max() >> 20)) {
            SsdDirRequest spill_request;
            spill_request.store = SsdStoreKind::legacy_kv_spill;
            spill_request.pid = request.pid;
            spill_request.temp_dir = request.temp_dir;
            spill_request.legacy_explicit_capacity = true;
            const SsdStoreDir spill_dir =
                resolve_ssd_store_dir(spill_request, &ssd_process_env, nullptr);
            if (spill_dir.ok &&
                ssd_volume_key_from_dir(spill_dir.root) == ssd_volume_key_from_dir(dir.root)) {
                SsdTierStoreRequest spill;
                spill.store = SsdStoreKind::legacy_kv_spill;
                spill.policy = SsdStorePolicy::explicit_capacity;
                spill.requested_bytes = static_cast<std::uint64_t>(spill_mib) << 20;
                spill.volume_index = 0;
                input.stores.push_back(spill);
                out.spill_reserved = true;
                out.spill_reserved_bytes = spill.requested_bytes;
            }
        }
    }

    const SsdTierQuotaPlan plan = plan_ssd_tier_quota(input);
    const SsdStoreGrant& grant = plan.stores[0];
    out.usable_bytes = plan.volumes[0].usable_bytes;
    out.available_bytes = grant.available_bytes;
    out.granted_bytes = grant.granted_bytes;
    out.shortfall_bytes = grant.shortfall_bytes;
    out.reason = grant.reason;
    if (!grant.enabled || grant.granted_bytes < out.requested_bytes) {
        out.ok = false;
        if (grant.reason == SsdReason::free_unknown) {
            out.detail = "kv stream host tier: backing free space is unknown in " + dir.root +
                         " (reason=free_unknown; free-space check unavailable)";
        } else if (grant.reason == SsdReason::free_low) {
            out.detail = "kv stream host tier: backing needs " +
                         std::to_string(out.requested_bytes / 1048576ULL) + " MiB + " +
                         std::to_string(kSsdTierHeadroomBytes / 1048576ULL) +
                         " MiB disk headroom but the usable free space is " +
                         std::to_string(grant.available_bytes / 1048576ULL) + " MiB in " +
                         dir.root +
                         " (reason=free_low; set NINFER_QSA_HOST_TIER_DIR or NINFER_TIER_SSD_DIR "
                         "to a data SSD with free space)";
        } else {
            out.detail = "kv stream host tier: backing admission refused in " + dir.root +
                         " (reason=" + ssd_reason_name(grant.reason) + ")";
        }
        return out;
    }
    out.ok = true;
    return out;
}

KvStreamHostTier::KvStreamHostTier(std::uint64_t n_blocks, std::uint64_t block_bytes,
                                   std::uint64_t window_blocks, const SsdConfig* ssd_config,
                                   bool pageable_window) {
    if (n_blocks == 0 || block_bytes == 0 ||
        n_blocks > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max()) ||
        n_blocks > std::numeric_limits<std::uint64_t>::max() / block_bytes) {
        throw std::invalid_argument("kv stream host tier: invalid geometry");
    }
    if (window_blocks == 0) window_blocks = std::min<std::uint64_t>(n_blocks, 32768);
    if (window_blocks > n_blocks) window_blocks = n_blocks;
    if (window_blocks > std::numeric_limits<std::uint64_t>::max() / block_bytes) {
        throw std::overflow_error("kv stream host tier: window too large");
    }
    if (n_blocks > std::numeric_limits<std::size_t>::max() / block_bytes) {
        throw std::overflow_error("kv stream host tier: backing too large");
    }
    n_blocks_ = n_blocks;
    block_bytes_ = block_bytes;
    window_blocks_ = window_blocks;
    try {
        slot_guard_.assign(static_cast<std::size_t>(window_blocks_), std::uint64_t(0));
        const char* file_env = std::getenv("NINFER_QSA_HOST_TIER_FILE");
        const bool use_file_mapping =
            backing_bytes() >= (512ULL << 20) &&
            (file_env == nullptr || *file_env == '\0' || std::strcmp(file_env, "0") != 0);
#ifdef _WIN32
        if (use_file_mapping) {
            // task-37: the c4/c8 1m backing is a file mapping on the unified SSD tier. The
            // directory, run subdirectory and TOTAL logical admission were planned by
            // QsaStreamRuntime (plan_kv_stream_host_tier_backing). A standalone construction
            // (tests, other callers) resolves the directory and admits its single file here
            // through the same policy.
            using namespace ninfer::runtime;
            const std::uint64_t bytes = backing_bytes();
            static std::atomic<unsigned long> serial{0};
            const unsigned long n = serial.fetch_add(1, std::memory_order_relaxed);
            logical_capacity_bytes_ = bytes;
            const bool preplanned = ssd_config != nullptr && ssd_config->preplanned;
            std::string directory_utf8;
            std::string root_utf8;
            std::string path_utf8;
            SsdDirSource dir_source = SsdDirSource::temp;
            bool sparse_requested = false;
            std::uint64_t free_bytes = 0;
            bool have_free = false;
            if (preplanned) {
                directory_utf8 = ssd_config->directory;
                dir_source = ssd_config->dir_source;
                sparse_requested = ssd_config->sparse_requested;
                const SsdSpaceSample sample = ssd_volume_free_bytes(directory_utf8);
                have_free = sample.known;
                free_bytes = sample.free_bytes;
                path_utf8 = ssd_join_path(
                    directory_utf8, ssd_qsa_backing_file_name(ssd_current_pid(), n));
            } else {
                SsdDirRequest request;
                request.store = SsdStoreKind::qsa_backing;
                request.pid = ssd_current_pid();
                request.temp_dir = ssd_temp_dir_utf8();
                request.qsa_file_serial = n;
                const SsdStoreDir dir =
                    resolve_ssd_store_dir(request, &ssd_process_env, nullptr);
                if (!dir.ok) {
                    throw std::runtime_error(
                        dir.detail.empty()
                            ? "kv stream host tier: backing directory resolution failed"
                            : dir.detail);
                }
                std::error_code dir_error;
                if (!std::filesystem::is_directory(ssd_path_from_utf8(dir.root), dir_error)) {
                    throw std::runtime_error(
                        "kv stream host tier: backing directory does not exist or is not a "
                        "directory: " +
                        dir.root +
                        (dir.explicit_override
                             ? " (set NINFER_QSA_HOST_TIER_DIR to an existing data SSD directory)"
                             : " (create the SSD tier root or unset NINFER_TIER_SSD_DIR)"));
                }
                if (dir.use_run_subdir) {
                    dir_error.clear();
                    std::filesystem::create_directories(ssd_path_from_utf8(dir.directory),
                                                        dir_error);
                    if (dir_error) {
                        throw std::runtime_error(
                            "kv stream host tier: backing directory create failed at " +
                            dir.directory + ": " + dir_error.message());
                    }
                }
                const SsdSpaceSample sample = ssd_volume_free_bytes(dir.root);
                have_free = sample.known;
                free_bytes = sample.free_bytes;
                SsdVolumeFacts volume;
                volume.free_known = have_free;
                volume.free_bytes = free_bytes;
                volume.headroom_bytes = kSsdTierHeadroomBytes;
                SsdTierStoreRequest qsa;
                qsa.store = SsdStoreKind::qsa_backing;
                qsa.policy = SsdStorePolicy::required;
                qsa.requested_bytes = bytes;
                const SsdTierQuotaPlan plan = plan_ssd_volume_quota(volume, {qsa});
                const SsdStoreGrant& grant = plan.stores[0];
                if (!grant.enabled) {
                    if (!have_free) {
                        throw std::runtime_error(
                            "kv stream host tier: backing free space is unknown in " + dir.root +
                            " (reason=free_unknown; free-space check unavailable)");
                    }
                    throw std::runtime_error(
                        "kv stream host tier: backing needs " +
                        std::to_string(bytes / 1048576ULL) + " MiB + " +
                        std::to_string(kSsdTierHeadroomBytes / 1048576ULL) +
                        " MiB disk headroom but only " +
                        std::to_string(free_bytes / 1048576ULL) + " MiB is free in " + dir.root +
                        " (reason=" + ssd_reason_name(grant.reason) +
                        "; set NINFER_QSA_HOST_TIER_DIR to a data SSD with free space)");
                }
                directory_utf8 = dir.directory;
                root_utf8 = dir.root;
                dir_source = dir.source;
                path_utf8 = dir.file_path;
                sparse_requested = ssd_qsa_sparse_enabled(&ssd_process_env, nullptr);
            }
            last_free_known_ = have_free;
            last_free_bytes_ = free_bytes;
            const std::wstring path_wide = ssd_rt_detail::wide_from_utf8(path_utf8);
            HANDLE file = CreateFileW(path_wide.c_str(), GENERIC_READ | GENERIC_WRITE,
                                      FILE_SHARE_READ,
                                      nullptr, CREATE_ALWAYS,
                                      FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE, nullptr);
            if (file == INVALID_HANDLE_VALUE)
                throw std::runtime_error("kv stream host tier: backing file create failed at " +
                                         path_utf8 + " (Win32 error " +
                                         std::to_string(GetLastError()) + ")");
            // task-37 sparse opt-in: set the sparse flag on the empty file BEFORE extending the
            // logical length. On NTFS SetEndOfFile then sets the full logical length without
            // allocating clusters; allocation happens as the host flush path writes pages. If
            // the flag cannot be set (non-NTFS volume, EFS/compression conflict, ...) fall back
            // to the historical fixed-length layout and record the policy reason.
            bool sparse = false;
            if (sparse_requested) {
                DWORD returned = 0;
                if (DeviceIoControl(file, FSCTL_SET_SPARSE, nullptr, 0, nullptr, 0, &returned,
                                    nullptr) != 0) {
                    sparse = true;
                } else {
                    const DWORD sparse_error = GetLastError();
                    std::fprintf(stderr,
                                 "[qsa-tier] sparse unavailable path=%s (Win32 error %lu); "
                                 "fallback=fixed\n",
                                 path_utf8.c_str(),
                                 static_cast<unsigned long>(sparse_error));
                    std::fflush(stderr);
                }
            }
            const SsdQsaGrowthPolicy growth =
                choose_qsa_backing_growth_policy(bytes, sparse, sparse_requested);
            growth_mode_ = growth.mode;
            // `refusal` stays none while healthy; the sparse-disabled/unsupported fallback is
            // reported through growth_mode (fixed) and the sparse-unavailable log line.
            last_growth_reason_ = SsdReason::none;
            LARGE_INTEGER size{}; size.QuadPart = static_cast<LONGLONG>(bytes);
            if (!SetFilePointerEx(file, size, nullptr, FILE_BEGIN) || !SetEndOfFile(file)) {
                const DWORD error = GetLastError();
                (void)CloseHandle(file);
                throw std::runtime_error("kv stream host tier: backing file resize failed at " +
                                         path_utf8 + " (" +
                                         std::to_string(bytes / 1048576ULL) +
                                         " MiB, Win32 error " + std::to_string(error) + ")");
            }
            void* mapping = CreateFileMappingW(file, nullptr, PAGE_READWRITE,
                static_cast<DWORD>(bytes >> 32), static_cast<DWORD>(bytes & 0xffffffffULL), nullptr);
            if (mapping == nullptr) {
                const DWORD error = GetLastError();
                (void)CloseHandle(file);
                throw std::runtime_error("kv stream host tier: CreateFileMapping failed at " +
                                         path_utf8 + " (Win32 error " +
                                         std::to_string(error) + ")");
            }
            void* view = MapViewOfFile(mapping, FILE_MAP_ALL_ACCESS, 0, 0,
                                       static_cast<SIZE_T>(bytes));
            if (view == nullptr) {
                const DWORD error = GetLastError();
                (void)CloseHandle(mapping);
                (void)CloseHandle(file);
                throw std::runtime_error("kv stream host tier: MapViewOfFile failed at " +
                                         path_utf8 + " (Win32 error " +
                                         std::to_string(error) + ")");
            }
            backing_ = static_cast<std::uint8_t*>(view);
            backing_mapping_ = mapping;
            backing_file_ = file;
            backing_mapped_ = true;
            backing_path_ = path_utf8;
            file_backed_ = true;
            backing_sparse_ = sparse;
            allocated_bytes_ = sparse ? 0 : bytes;
            ssd_root_ = root_utf8;
            ssd_dir_ = directory_utf8;
            ssd_dir_source_ = dir_source;
            if (sparse) {
                written_bitmap_.assign(
                    static_cast<std::size_t>((n_blocks_ + 63ULL) / 64ULL), std::uint64_t(0));
                // task-40 deterministic refusal hook for host/GPU tests: after N distinct
                // first-write blocks every further growth reservation is refused as free_low.
                // Only read for a sparse tier, and only when the explicit diagnostic env is set;
                // the default path never consults it.
                if (const char* refuse_after =
                        std::getenv("NINFER_QSA_SSD_GROW_REFUSE_AFTER");
                    refuse_after != nullptr && *refuse_after != '\0') {
                    char* end = nullptr;
                    const unsigned long long parsed = std::strtoull(refuse_after, &end, 10);
                    if (end != refuse_after && *end == '\0') {
                        ssd_test_refuse_after_blocks_ = static_cast<std::uint64_t>(parsed);
                    }
                }
            }
            if (n == 0) {
                std::fprintf(stderr,
                             "[qsa-tier] backing=file path=%s bytes=%.1f MiB sparse=%d "
                             "allocated_mib=%.1f free_before=%.1f MiB headroom_mib=2048 "
                             "dir_source=%s grow=%s\n",
                             path_utf8.c_str(), static_cast<double>(bytes) / 1048576.0,
                             sparse ? 1 : 0,
                             static_cast<double>(allocated_bytes_) / 1048576.0,
                             have_free ? static_cast<double>(free_bytes) / 1048576.0 : -1.0,
                             ssd_dir_source_name(dir_source),
                             ssd_growth_mode_name(growth_mode_));
                std::fflush(stderr);
            }
        } else
#endif
        {
            backing_ = static_cast<std::uint8_t*>(std::malloc(backing_bytes()));
            if (backing_ == nullptr) throw std::bad_alloc();
        }
        // task-42 (A7 Layer 2): pageable-window mode. Explicit constructor request wins; a direct
        // caller can also force it with NINFER_QSA_HOST_TIER_PAGEABLE=1 (QsaStreamRuntime selects
        // it either by operator override or after the pinned window ladder was refused).
        if (!pageable_window) {
            const char* p = std::getenv("NINFER_QSA_HOST_TIER_PAGEABLE");
            pageable_window = p != nullptr && *p != '\0' && !kv_stream_env_off_value(p);
        }
        pageable_window_ = pageable_window;
        if (pageable_window_) {
            // Host window in ordinary pageable RAM, device-visible window as a cudaMalloc mirror,
            // and the slot table in the same pageable-host + device-mirror split. No pinned
            // allocation is attempted, so a refused cudaHostAllocMapped / UVA registration can no
            // longer abort the tier; every host<->device window/slot-table hand-off is copied at
            // the same points the mapped-pinned tier shares one allocation.
            window_host_ = static_cast<std::uint8_t*>(std::malloc(window_bytes()));
            if (window_host_ == nullptr) throw std::bad_alloc();
            if (cudaMalloc(reinterpret_cast<void**>(&window_device_), window_bytes()) !=
                cudaSuccess) {
                throw std::runtime_error(
                    "kv stream host tier: pageable window device mirror allocation failed");
            }
            slot_table_host_ = static_cast<std::int32_t*>(
                std::malloc(static_cast<std::size_t>(n_blocks_) * sizeof(std::int32_t)));
            if (slot_table_host_ == nullptr) throw std::bad_alloc();
            slot_table_mirrored_ = true;
            if (cudaMalloc(reinterpret_cast<void**>(&slot_table_device_),
                           static_cast<std::size_t>(n_blocks_) * sizeof(std::int32_t)) !=
                cudaSuccess) {
                throw std::runtime_error(
                    "kv stream host tier: pageable slot table device mirror allocation failed");
            }
            static std::atomic<unsigned> pageable_logged{0};
            if (pageable_logged.fetch_add(1, std::memory_order_relaxed) == 0) {
                std::fprintf(stderr,
                             "[qsa-tier] window_mode=pageable window_blocks=%llu "
                             "window_mib=%.1f mirror_mib=%.1f slot_table_mib=%.1f\n",
                             static_cast<unsigned long long>(window_blocks_),
                             static_cast<double>(window_bytes()) / 1048576.0,
                             static_cast<double>(window_bytes()) / 1048576.0,
                             static_cast<double>(n_blocks_) * sizeof(std::int32_t) / 1048576.0);
                std::fflush(stderr);
            }
        } else {
            if (cudaHostAlloc(reinterpret_cast<void**>(&window_host_), window_bytes(),
                              cudaHostAllocMapped) != cudaSuccess) {
                // task-22 (A7 part 3): classified so QsaStreamRuntime can retry with the KV fully
                // resident in device slots instead of aborting startup. Message unchanged.
                throw KvStreamHostPinRefused("kv stream host tier: cudaHostAllocMapped failed");
            }
            void* dev = nullptr;
            if (cudaHostGetDevicePointer(&dev, window_host_, 0) != cudaSuccess) {
                throw KvStreamHostPinRefused("kv stream host tier: cudaHostGetDevicePointer failed");
            }
            window_device_ = static_cast<std::uint8_t*>(dev);
            // The slot table is read by GPU kernels (window upload) and updated by the host paging
            // path; keep it in one mapped pinned allocation so both see the same entries without a
            // per-update H2D copy.
            if (cudaHostAlloc(reinterpret_cast<void**>(&slot_table_host_),
                              static_cast<std::size_t>(n_blocks_) * sizeof(std::int32_t),
                              cudaHostAllocMapped) != cudaSuccess) {
                throw KvStreamHostPinRefused("kv stream host tier: slot table allocation failed");
            }
            if (cudaHostGetDevicePointer(reinterpret_cast<void**>(&slot_table_device_),
                                         slot_table_host_, 0) != cudaSuccess) {
                throw KvStreamHostPinRefused("kv stream host tier: slot table device view failed");
            }
        }
        slot_block_ = static_cast<std::int32_t*>(
            std::malloc(static_cast<std::size_t>(window_blocks_) * sizeof(std::int32_t)));
        slot_dirty_ = static_cast<std::uint8_t*>(
            std::calloc(static_cast<std::size_t>(window_blocks_), sizeof(std::uint8_t)));
        if (slot_table_host_ == nullptr || slot_block_ == nullptr || slot_dirty_ == nullptr)
            throw std::bad_alloc();
        reset();
        if (pageable_window_) publish_mapping();
        const auto controller_policy = ninfer::qsa_host_tier_policy(ninfer::controller_mode());
        demand_enabled_ = controller_policy.demand_paging;
        pager_batch_blocks_ = controller_policy.pager_batch_blocks;
        const char* demand = std::getenv("NINFER_QSA_HOST_TIER_DEMAND");
        if (demand != nullptr && *demand != '\0')
            demand_enabled_ = std::strcmp(demand, "0") != 0;
        const char* batch = std::getenv("NINFER_QSA_HOST_TIER_BATCH_BLOCKS");
        if (batch != nullptr && *batch != '\0') {
            char* end = nullptr;
            const unsigned long parsed = std::strtoul(batch, &end, 10);
            if (end != batch && *end == '\0' && parsed >= 1UL && parsed <= 1048576UL)
                pager_batch_blocks_ = static_cast<std::uint32_t>(
                    std::min<unsigned long>(parsed, static_cast<unsigned long>(window_blocks_)));
        }
        pager_batch_blocks_ = static_cast<std::uint32_t>(std::min<std::uint64_t>(
            std::max<std::uint32_t>(pager_batch_blocks_, 1U), window_blocks_));
    } catch (...) {
        if (pageable_window_) {
            if (window_device_ != nullptr) (void)cudaFree(window_device_);
            if (window_host_ != nullptr) std::free(window_host_);
        } else {
            if (window_host_ != nullptr) (void)cudaFreeHost(window_host_);
        }
        window_host_ = nullptr;
        window_device_ = nullptr;
        if (slot_table_mirrored_) {
            if (slot_table_device_ != nullptr) (void)cudaFree(slot_table_device_);
            if (slot_table_host_ != nullptr) std::free(slot_table_host_);
        } else {
            if (slot_table_host_ != nullptr) (void)cudaFreeHost(slot_table_host_);
        }
        slot_table_host_ = nullptr;
        slot_table_device_ = nullptr;
        if (slot_block_ != nullptr) { std::free(slot_block_); slot_block_ = nullptr; }
        if (slot_dirty_ != nullptr) { std::free(slot_dirty_); slot_dirty_ = nullptr; }
        if (backing_ != nullptr) {
            if (backing_mapped_) {
#ifdef _WIN32
                (void)UnmapViewOfFile(backing_);
                if (backing_mapping_ != nullptr) (void)CloseHandle(static_cast<HANDLE>(backing_mapping_));
                if (backing_file_ != nullptr) (void)CloseHandle(static_cast<HANDLE>(backing_file_));
#endif
            } else {
                std::free(backing_);
            }
            backing_ = nullptr;
        }
        throw;
    }
}

KvStreamHostTier::~KvStreamHostTier() {
    if (window_release_ != nullptr) {
        (void)cudaEventDestroy(window_release_);
        window_release_ = nullptr;
    }
    if (pageable_window_) {
        if (window_device_ != nullptr) (void)cudaFree(window_device_);
        if (window_host_ != nullptr) std::free(window_host_);
    } else {
        if (window_host_ != nullptr) (void)cudaFreeHost(window_host_);
    }
    window_host_ = nullptr;
    window_device_ = nullptr;
    if (slot_table_mirrored_) {
        if (slot_table_device_ != nullptr) (void)cudaFree(slot_table_device_);
        if (slot_table_host_ != nullptr) std::free(slot_table_host_);
    } else {
        if (slot_table_host_ != nullptr) (void)cudaFreeHost(slot_table_host_);
    }
    slot_table_host_ = nullptr;
    slot_table_device_ = nullptr;
    if (slot_block_ != nullptr) std::free(slot_block_);
    if (slot_dirty_ != nullptr) std::free(slot_dirty_);
    if (backing_ != nullptr) {
        if (backing_mapped_) {
#ifdef _WIN32
            (void)UnmapViewOfFile(backing_);
            if (backing_mapping_ != nullptr) (void)CloseHandle(static_cast<HANDLE>(backing_mapping_));
            if (backing_file_ != nullptr) (void)CloseHandle(static_cast<HANDLE>(backing_file_));
#endif
        } else {
            std::free(backing_);
        }
    }
}

KvStreamHostTier::KvStreamHostTier(KvStreamHostTier&& other) noexcept
    : n_blocks_(other.n_blocks_), block_bytes_(other.block_bytes_),
      window_blocks_(other.window_blocks_), backing_(other.backing_),
      backing_mapping_(other.backing_mapping_), backing_file_(other.backing_file_),
      backing_mapped_(other.backing_mapped_),
      backing_path_(std::move(other.backing_path_)),
      window_host_(other.window_host_), window_device_(other.window_device_),
      slot_table_host_(other.slot_table_host_), slot_table_device_(other.slot_table_device_),
      pageable_window_(other.pageable_window_), slot_table_mirrored_(other.slot_table_mirrored_),
      slot_block_(other.slot_block_), slot_dirty_(other.slot_dirty_),
      clock_(other.clock_), pinned_count_(other.pinned_count_),
      demand_enabled_(other.demand_enabled_),
      pager_batch_blocks_(other.pager_batch_blocks_),
      window_release_(other.window_release_), window_release_pending_(other.window_release_pending_),
      slot_guard_(std::move(other.slot_guard_)), pin_epoch_(other.pin_epoch_),
      mapping_epoch_(other.mapping_epoch_),
      file_backed_(other.file_backed_), backing_sparse_(other.backing_sparse_),
      growth_mode_(other.growth_mode_), ssd_dir_source_(other.ssd_dir_source_),
      ssd_root_(std::move(other.ssd_root_)), ssd_dir_(std::move(other.ssd_dir_)),
      logical_capacity_bytes_(other.logical_capacity_bytes_),
      allocated_bytes_(other.allocated_bytes_), last_free_bytes_(other.last_free_bytes_),
      last_free_known_(other.last_free_known_), last_growth_reason_(other.last_growth_reason_),
      growth_refusals_(other.growth_refusals_), backing_reads_(other.backing_reads_),
      backing_writes_(other.backing_writes_), backing_bytes_read_(other.backing_bytes_read_),
      backing_bytes_written_(other.backing_bytes_written_),
      written_bitmap_(std::move(other.written_bitmap_)) {
    other.n_blocks_ = other.block_bytes_ = other.window_blocks_ = 0;
    other.backing_ = nullptr;
    other.backing_mapping_ = nullptr;
    other.backing_file_ = nullptr;
    other.backing_mapped_ = false;
    other.backing_path_.clear();
    other.window_host_ = other.window_device_ = nullptr;
    other.slot_table_host_ = other.slot_table_device_ = nullptr;
    other.pageable_window_ = false;
    other.slot_table_mirrored_ = false;
    other.slot_block_ = nullptr;
    other.slot_dirty_ = nullptr;
    other.demand_enabled_ = false;
    other.clock_ = 0;
    other.pinned_count_ = 0;
    other.window_release_ = nullptr;
    other.window_release_pending_ = false;
    other.pin_epoch_ = 0;
    other.mapping_epoch_ = 0;
    other.file_backed_ = false;
    other.backing_sparse_ = false;
    other.growth_mode_ = ninfer::runtime::SsdGrowthMode::fixed_on_create;
    other.ssd_dir_source_ = ninfer::runtime::SsdDirSource::temp;
    other.ssd_root_.clear();
    other.ssd_dir_.clear();
    other.logical_capacity_bytes_ = 0;
    other.allocated_bytes_ = 0;
    other.last_free_bytes_ = 0;
    other.last_free_known_ = false;
    other.last_growth_reason_ = ninfer::runtime::SsdReason::none;
    other.growth_refusals_ = 0;
    other.backing_reads_ = 0;
    other.backing_writes_ = 0;
    other.backing_bytes_read_ = 0;
    other.backing_bytes_written_ = 0;
    other.last_refusal_ = SsdRefusal{};
    other.ssd_test_refuse_after_blocks_ = 0;
    other.ssd_first_write_blocks_ = 0;
}

KvStreamHostTier& KvStreamHostTier::operator=(KvStreamHostTier&& other) noexcept {
    if (this != &other) {
        this->~KvStreamHostTier();
        new (this) KvStreamHostTier(std::move(other));
    }
    return *this;
}

void KvStreamHostTier::reset() {
    std::fill_n(slot_table_host_, n_blocks_, -1);
    std::fill_n(slot_block_, window_blocks_, -1);
    std::fill_n(slot_dirty_, window_blocks_, std::uint8_t(0));
    clock_ = 0;
    pinned_count_ = 0;
    ++mapping_epoch_;
    std::atomic_thread_fence(std::memory_order_seq_cst);
}

bool KvStreamHostTier::backing_block_written(std::uint64_t global) const noexcept {
    if (global >= n_blocks_ || written_bitmap_.empty()) { return false; }
    return (written_bitmap_[static_cast<std::size_t>(global >> 6)] &
            (std::uint64_t(1) << (global & 63U))) != 0;
}

void KvStreamHostTier::mark_backing_block_written(std::uint64_t global) noexcept {
    if (global >= n_blocks_ || written_bitmap_.empty()) { return; }
    written_bitmap_[static_cast<std::size_t>(global >> 6)] |=
        (std::uint64_t(1) << (global & 63U));
}

void KvStreamHostTier::reserve_backing_growth(const std::uint64_t* globals, std::size_t count,
                                              const char* what) {
    if (!backing_sparse_ || count == 0 || globals == nullptr) { return; }
    std::uint64_t additional = 0, new_blocks = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const std::uint64_t global = globals[i];
        if (global >= n_blocks_ || backing_block_written(global)) { continue; }
        bool duplicate = false;
        for (std::size_t j = 0; j < i; ++j) {
            if (globals[j] == global) {
                duplicate = true;
                break;
            }
        }
        if (!duplicate) {
            additional += block_bytes_;
            ++new_blocks;
        }
    }
    if (additional == 0) { return; }
    const ninfer::runtime::SsdSpaceSample space =
        ninfer::runtime::ssd_volume_free_bytes(ssd_dir_);
    last_free_known_ = space.known;
    last_free_bytes_ = space.free_bytes;
    ninfer::runtime::SsdGrowthRequest request;
    request.free_known = space.known;
    request.free_bytes = space.free_bytes;
    request.headroom_bytes = ninfer::runtime::kSsdTierHeadroomBytes;
    request.store_logical_capacity_bytes = logical_capacity_bytes_;
    request.store_allocated_bytes = allocated_bytes_;
    request.additional_bytes = additional;
    request.required = true; // dirty window bytes cannot be silently dropped
    ninfer::runtime::SsdGrowthDecision decision =
        ninfer::runtime::check_ssd_growth(request);
    // Diagnostic hook: a deterministic refusal after N first-write blocks (never active unless
    // NINFER_QSA_SSD_GROW_REFUSE_AFTER was set for this sparse tier).
    if (decision.allowed && ssd_test_refuse_after_blocks_ != 0 &&
        ssd_first_write_blocks_ + new_blocks > ssd_test_refuse_after_blocks_) {
        decision.allowed = false;
        decision.reason = ninfer::runtime::SsdReason::free_low;
        decision.shortfall_bytes = additional;
    }
    if (!decision.allowed) {
        ++growth_refusals_;
        last_growth_reason_ = decision.reason;
        last_refusal_.refused = true;
        last_refusal_.reason = decision.reason;
        last_refusal_.operation = what != nullptr ? what : "flush";
        last_refusal_.need_bytes = additional;
        last_refusal_.free_known = space.known;
        last_refusal_.free_bytes = space.free_bytes;
        last_refusal_.shortfall_bytes = decision.shortfall_bytes;
        constexpr double kMib = 1024.0 * 1024.0;
        std::fprintf(stderr,
                     "[qsa-tier] backing grow refused store=qsa reason=%s need_mib=%.2f "
                     "free_mib=%.1f free_known=%d headroom_mib=2048 shortfall_mib=%.2f "
                     "allocated_mib=%.1f logical_mib=%.1f what=%s path=%s\n",
                     ninfer::runtime::ssd_reason_name(decision.reason),
                     static_cast<double>(additional) / kMib,
                     static_cast<double>(space.free_bytes) / kMib, space.known ? 1 : 0,
                     static_cast<double>(decision.shortfall_bytes) / kMib,
                     static_cast<double>(allocated_bytes_) / kMib,
                     static_cast<double>(logical_capacity_bytes_) / kMib,
                     what != nullptr ? what : "flush", backing_path_.c_str());
        std::fflush(stderr);
        throw KvStreamHostSsdRefused(
            std::string("kv stream host tier: sparse backing grow refused (") +
                (what != nullptr ? what : "flush") + "): reason=" +
                ninfer::runtime::ssd_reason_name(decision.reason) + " need=" +
                std::to_string(additional >> 20) + " MiB shortfall=" +
                std::to_string(decision.shortfall_bytes >> 20) + " MiB path=" + backing_path_,
            decision.reason, what != nullptr ? what : "flush", additional, space.known,
            space.free_bytes, decision.shortfall_bytes, backing_path_);
    }
}

void KvStreamHostTier::commit_backing_written(const std::uint64_t* globals,
                                              std::size_t count) noexcept {
    if (!backing_sparse_ || globals == nullptr) { return; }
    std::uint64_t additional = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const std::uint64_t global = globals[i];
        if (global >= n_blocks_ || backing_block_written(global)) { continue; }
        mark_backing_block_written(global);
        additional += block_bytes_;
        ++ssd_first_write_blocks_;
    }
    allocated_bytes_ += additional;
}

std::uint64_t KvStreamHostTier::backing_allocated_bytes() const {
    if (!file_backed_) { return 0; }
    if (!backing_sparse_) { return logical_capacity_bytes_; }
#ifdef _WIN32
    if (backing_file_ != nullptr) {
        FILE_STANDARD_INFO info{};
        if (GetFileInformationByHandleEx(static_cast<HANDLE>(backing_file_), FileStandardInfo,
                                         &info, sizeof(info)) != 0) {
            return static_cast<std::uint64_t>(info.AllocationSize.QuadPart);
        }
    }
#endif
    return allocated_bytes_;
}

ninfer::runtime::SsdStoreStats KvStreamHostTier::ssd_stats() const {
    ninfer::runtime::SsdStoreStats out;
    out.store = ninfer::runtime::SsdStoreKind::qsa_backing;
    out.enabled = file_backed_;
    out.file_created = file_backed_ && backing_file_ != nullptr;
    out.sparse = backing_sparse_;
    out.growth_mode = file_backed_ ? growth_mode_
                                   : ninfer::runtime::SsdGrowthMode::fixed_on_create;
    out.dir_source = ssd_dir_source_;
    out.dir = ssd_dir_;
    out.path = backing_path_;
    out.requested_capacity_bytes = logical_capacity_bytes_;
    out.logical_capacity_bytes = logical_capacity_bytes_;
    out.allocated_bytes = backing_allocated_bytes();
    out.written_bytes = backing_bytes_written_;
    out.free_known = last_free_known_;
    out.free_bytes = last_free_bytes_;
    out.refusal = last_growth_reason_;
    out.refusal_count = growth_refusals_;
    return out;
}

ninfer::runtime::SsdCounters KvStreamHostTier::ssd_counters() const {
    ninfer::runtime::SsdCounters counters;
    counters.qsa_backing_reads = backing_reads_;
    counters.qsa_backing_writes = backing_writes_;
    counters.qsa_backing_bytes_read = backing_bytes_read_;
    counters.qsa_backing_bytes_written = backing_bytes_written_;
    counters.qsa_backing_grow_refusals = growth_refusals_;
    return counters;
}

// task-40 non-throwing wrappers. Only the SSD growth refusal is converted to false; every other
// failure (bad block id, CUDA failure, ...) propagates as before. On false the tier state is the
// same as after the throwing form: refused dirty bytes stay mapped+dirty in the pinned window,
// nothing was written for the refused operation, and last_ssd_refusal() names the operation.
bool KvStreamHostTier::try_pin_block(std::uint64_t global, std::int32_t* slot) {
    try {
        const std::int32_t pinned = pin_block(global);
        if (slot != nullptr) { *slot = pinned; }
        return true;
    } catch (const KvStreamHostSsdRefused&) {
        return false;
    }
}

bool KvStreamHostTier::try_pin_blocks(const std::uint64_t* globals, std::size_t count,
                                      cudaStream_t stream) {
    try {
        pin_blocks(globals, count, stream);
        return true;
    } catch (const KvStreamHostSsdRefused&) {
        return false;
    }
}

bool KvStreamHostTier::try_flush_block(std::uint64_t global) {
    try {
        flush_block(global);
        return true;
    } catch (const KvStreamHostSsdRefused&) {
        return false;
    }
}

bool KvStreamHostTier::try_flush_all() {
    try {
        flush_all();
        return true;
    } catch (const KvStreamHostSsdRefused&) {
        return false;
    }
}

bool KvStreamHostTier::try_write_backing_block(std::uint64_t global, const std::uint8_t* bytes) {
    try {
        write_backing_block(global, bytes);
        return true;
    } catch (const KvStreamHostSsdRefused&) {
        return false;
    }
}

bool KvStreamHostTier::try_drop_window_mappings() {
    try {
        drop_window_mappings();
        return true;
    } catch (const KvStreamHostSsdRefused&) {
        return false;
    }
}

bool KvStreamHostTier::try_resize_window(std::uint64_t new_window_blocks,
                                         KvStreamHostWindowResize* result) {
    try {
        const KvStreamHostWindowResize resized = resize_window(new_window_blocks);
        if (result != nullptr) { *result = resized; }
        return true;
    } catch (const KvStreamHostSsdRefused&) {
        return false;
    }
}

std::uint8_t* KvStreamHostTier::backing_block(std::uint64_t global) noexcept {
    return backing_ + global * block_bytes_;
}

const std::uint8_t* KvStreamHostTier::backing_block(std::uint64_t global) const noexcept {
    return backing_ + global * block_bytes_;
}

std::uint8_t* KvStreamHostTier::window_block(std::uint64_t slot) noexcept {
    return window_host_ + slot * block_bytes_;
}

const std::uint8_t* KvStreamHostTier::window_block(std::uint64_t slot) const noexcept {
    return window_host_ + slot * block_bytes_;
}

const std::uint8_t* KvStreamHostTier::window_device_base() const noexcept {
    return window_device_;
}

const std::int32_t* KvStreamHostTier::device_slot_table() const noexcept {
    return slot_table_device_;
}

std::int32_t KvStreamHostTier::slot_of(std::uint64_t global) const noexcept {
    return global < n_blocks_ ? slot_table_host_[global] : -1;
}

bool KvStreamHostTier::stream_is_capturing(cudaStream_t stream) noexcept {
    if (!pageable_window_ || stream == nullptr) return false;
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &status) != cudaSuccess) return false;
    return status != cudaStreamCaptureStatusNone;
}

void KvStreamHostTier::pull_window_slot(std::uint32_t slot) {
    if (!pageable_window_) return;
    const std::size_t offset = static_cast<std::size_t>(slot) * block_bytes_;
    if (cudaMemcpy(window_host_ + offset, window_device_ + offset, block_bytes_,
                   cudaMemcpyDeviceToHost) != cudaSuccess) {
        throw std::runtime_error("kv stream host tier: pageable window D2H copy failed");
    }
}

std::uint32_t KvStreamHostTier::allocate_slot() {
    const std::uint64_t start = clock_++ % window_blocks_;
    for (std::uint64_t i = 0; i < window_blocks_; ++i) {
        const std::uint64_t s = (start + i) % window_blocks_;
        if (slot_block_[s] < 0) return static_cast<std::uint32_t>(s);
    }
    return static_cast<std::uint32_t>(start);
}

void KvStreamHostTier::release_slot(std::uint32_t slot) {
    const std::int32_t old = slot_block_[slot];
    if (old < 0) return;
    if (slot_dirty_[slot] != 0) {
        const std::uint64_t global = static_cast<std::uint64_t>(old);
        // Sparse backing: reserve growth before writing. A refusal throws before anything is
        // modified, so the victim stays mapped and dirty (no data loss, no stale backing).
        reserve_backing_growth(&global, 1, "evict");
        // task-42: in pageable mode the kernel-written bytes live in the device mirror; pull them
        // into the host window before copying to backing. A growth refusal already threw above,
        // leaving mirror, host window and the dirty flag untouched.
        pull_window_slot(slot);
        std::memcpy(backing_block(global), window_block(slot), block_bytes_);
        commit_backing_written(&global, 1);
        if (file_backed_) {
            ++backing_writes_;
            backing_bytes_written_ += block_bytes_;
        }
        slot_dirty_[slot] = 0;
    }
    slot_table_host_[old] = -1;
    slot_block_[slot] = -1;
    if (pinned_count_ > 0) --pinned_count_;
    // task-98: a live mapping was removed (pin_block_host()/pin_blocks() victims included).
    ++mapping_epoch_;
}

std::int32_t KvStreamHostTier::pin_block_host(std::uint64_t global) {
    if (global >= n_blocks_) throw std::out_of_range("kv stream host tier: block id");
    const std::int32_t existing = slot_table_host_[global];
    if (existing >= 0) return existing;
    const std::uint32_t slot = allocate_slot();
    release_slot(slot);
    std::memcpy(window_block(slot), backing_block(global), block_bytes_);
    if (file_backed_) {
        ++backing_reads_;
        backing_bytes_read_ += block_bytes_;
    }
    slot_dirty_[slot] = 0;
    slot_block_[slot] = static_cast<std::int32_t>(global);
    slot_table_host_[global] = static_cast<std::int32_t>(slot);
    ++pinned_count_;
    return static_cast<std::int32_t>(slot);
}

std::int32_t KvStreamHostTier::pin_block(std::uint64_t global) {
    if (!pageable_window_) return pin_block_host(global);
    // Single-block host entry point: a dirty victim may only be pulled after the producing
    // kernels completed; the batch pager goes through pin_blocks() which waits on its window-
    // release contract before evicting, so this path synchronizes the device for direct callers.
    if (cudaDeviceSynchronize() != cudaSuccess)
        throw std::runtime_error("kv stream host tier: pageable pin device sync failed");
    const std::int32_t slot = pin_block_host(global);
    if (cudaMemcpy(window_device_ + static_cast<std::size_t>(slot) * block_bytes_,
                   window_host_ + static_cast<std::size_t>(slot) * block_bytes_, block_bytes_,
                   cudaMemcpyHostToDevice) != cudaSuccess) {
        throw std::runtime_error("kv stream host tier: pageable pin H2D copy failed");
    }
    publish_mapping();
    return slot;
}

void KvStreamHostTier::pin_blocks(const std::uint64_t* globals, std::size_t count,
                                  cudaStream_t stream) {
    if (count == 0) return;
    if (globals == nullptr) throw std::invalid_argument("kv stream host tier: pin batch is null");
    ++pin_epoch_;
    std::size_t new_needed = 0;
    for (std::size_t i = 0; i < count; ++i) {
        if (globals[i] >= n_blocks_)
            throw std::out_of_range("kv stream host tier: block id");
        const std::int32_t slot = slot_table_host_[globals[i]];
        if (slot < 0)
            ++new_needed;
        else
            slot_guard_[static_cast<std::size_t>(slot)] = pin_epoch_;
    }
    // A victim slot may still be read by a previously launched upload/prepare kernel. Only wait
    // when the batch would actually evict: if the window still has enough free slots the pins
    // touch entries no in-flight kernel can observe.
    if (new_needed > free_slots()) {
        wait_window_release(stream);
        // Reserve every needed slot *before* pinning any block of this batch. allocate_slot()
        // falls back to its rotating clock start when no free slot remains; if free slots were
        // scattered, that fallback can land on a slot this same batch just filled and silently
        // evict it before the upload kernel runs. Explicit victims (never a current-batch block)
        // leave enough free slots for all incoming pins to take the free-slot path.
        std::size_t need = new_needed - free_slots();
        std::size_t released = 0;
        for (std::uint64_t i = 0; i < window_blocks_ && released < need; ++i) {
            const std::uint64_t s = (clock_ + i) % window_blocks_;
            if (slot_block_[s] < 0) continue;
            if (slot_guard_[static_cast<std::size_t>(s)] == pin_epoch_) continue;
            release_slot(static_cast<std::uint32_t>(s));
            ++released;
        }
        if (released < need)
            throw std::logic_error("kv stream host tier: unable to reserve pin batch slots");
    }
    std::vector<std::uint32_t> new_slots;
    if (pageable_window_) new_slots.reserve(new_needed);
    for (std::size_t i = 0; i < count; ++i) {
        const bool was_missing = slot_table_host_[globals[i]] < 0;
        const std::uint32_t slot =
            static_cast<std::uint32_t>(pin_block_host(globals[i]));
        if (pageable_window_ && was_missing) new_slots.push_back(slot);
    }
    if (pageable_window_) {
        // Push the newly pinned block bytes into the device mirror on the caller's stream so they
        // are ordered before the upload/prepare kernels the caller launches next. During an active
        // stream capture the copy is skipped (capturing a copy from pageable host memory is not
        // permitted); the host pre-pin before every graph launch runs this outside capture and
        // republishes both the blocks and the slot table before the recorded kernels read them.
        if (!stream_is_capturing(stream)) {
            for (const std::uint32_t slot : new_slots) {
                const std::size_t offset = static_cast<std::size_t>(slot) * block_bytes_;
                const cudaError_t status =
                    stream != nullptr
                        ? cudaMemcpyAsync(window_device_ + offset, window_host_ + offset,
                                          block_bytes_, cudaMemcpyHostToDevice, stream)
                        : cudaMemcpy(window_device_ + offset, window_host_ + offset, block_bytes_,
                                     cudaMemcpyHostToDevice);
                if (status != cudaSuccess)
                    throw std::runtime_error("kv stream host tier: pageable batch pin H2D failed");
            }
        }
        publish_mapping(stream);
        return;
    }
    // The host and device views are one mapped allocation; order the host stores before the
    // caller launches the upload-range kernel on the GPU.
    publish_mapping();
}

void KvStreamHostTier::record_window_release(cudaStream_t stream) {
    if (window_release_ == nullptr) {
        if (cudaEventCreateWithFlags(&window_release_, cudaEventDisableTiming) != cudaSuccess)
            throw std::runtime_error("kv stream host tier: window-release event create failed");
    }
    if (cudaEventRecord(window_release_, stream) != cudaSuccess)
        throw std::runtime_error("kv stream host tier: window-release event record failed");
    window_release_pending_ = true;
}

void KvStreamHostTier::wait_window_release(cudaStream_t stream) {
    if (window_release_pending_ && window_release_ != nullptr) {
        cudaError_t status = cudaEventQuery(window_release_);
        if (status == cudaErrorNotReady) status = cudaEventSynchronize(window_release_);
        if (status != cudaSuccess)
            throw std::runtime_error("kv stream host tier: window-release event wait failed");
        window_release_pending_ = false;
        return;
    }
    // No event recorded yet: fall back to the old full-stream fence so an eviction never races
    // a prepare/upload kernel that has not been bracketed by record_window_release.
    if (cudaStreamSynchronize(stream) != cudaSuccess)
        throw std::runtime_error("kv stream host tier: window-release stream sync failed");
}

void KvStreamHostTier::mark_dirty_global(std::uint64_t global) noexcept {
    if (global >= n_blocks_) return;
    const std::int32_t slot = slot_table_host_[global];
    if (slot >= 0 && static_cast<std::uint64_t>(slot) < window_blocks_)
        slot_dirty_[static_cast<std::uint64_t>(slot)] = 1;
}

void KvStreamHostTier::mark_all_mapped_dirty() noexcept {
    if (slot_block_ == nullptr || slot_dirty_ == nullptr) return;
    for (std::uint64_t s = 0; s < window_blocks_; ++s) {
        if (slot_block_[s] >= 0) slot_dirty_[s] = 1;
    }
}

void KvStreamHostTier::flush_block(std::uint64_t global) {
    if (global >= n_blocks_) throw std::out_of_range("kv stream host tier: block id");
    const std::int32_t slot = slot_table_host_[global];
    if (slot < 0) return;
    // Sparse backing: a refusal throws before the copy; the window keeps the only copy.
    reserve_backing_growth(&global, 1, "flush_block");
    if (pageable_window_) {
        // The caller may be a checkpoint export on any stream: synchronize before pulling the
        // mirror so the host copy observes every kernel write. A growth refusal threw above.
        if (cudaDeviceSynchronize() != cudaSuccess)
            throw std::runtime_error("kv stream host tier: pageable flush device sync failed");
        pull_window_slot(static_cast<std::uint32_t>(slot));
    }
    std::memcpy(backing_block(global), window_block(static_cast<std::uint64_t>(slot)), block_bytes_);
    commit_backing_written(&global, 1);
    if (file_backed_) {
        ++backing_writes_;
        backing_bytes_written_ += block_bytes_;
    }
    slot_dirty_[static_cast<std::uint64_t>(slot)] = 0;
}

void KvStreamHostTier::flush_all() {
    if (pageable_window_ && cudaDeviceSynchronize() != cudaSuccess)
        throw std::runtime_error("kv stream host tier: pageable flush_all device sync failed");
    for (std::uint64_t s = 0; s < window_blocks_; ++s) {
        const std::int32_t global = slot_block_[s];
        if (global >= 0) {
            const std::uint64_t global_u = static_cast<std::uint64_t>(global);
            reserve_backing_growth(&global_u, 1, "flush_all");
            if (pageable_window_) pull_window_slot(static_cast<std::uint32_t>(s));
            std::memcpy(backing_block(global_u), window_block(s), block_bytes_);
            commit_backing_written(&global_u, 1);
            if (file_backed_) {
                ++backing_writes_;
                backing_bytes_written_ += block_bytes_;
            }
            slot_dirty_[s] = 0;
        }
    }
}

void KvStreamHostTier::drop_window_mappings() {
    if (n_blocks_ == 0 || window_blocks_ == 0 || slot_table_host_ == nullptr) { return; }
    // The pinned window may be the only up-to-date copy of a block: persist it before dropping the
    // mapping (flush_all copies every mapped slot, not only the marked-dirty ones).
    flush_all();
    reset();
    window_release_pending_ = false;
    publish_mapping();
    g_window_epoch.fetch_add(1, std::memory_order_release);
}

KvStreamHostWindowResize KvStreamHostTier::resize_window(std::uint64_t new_window_blocks) {
    if (n_blocks_ == 0 || block_bytes_ == 0)
        throw std::logic_error("kv stream host tier: resize on a moved-from tier");
    if (new_window_blocks == 0)
        throw std::invalid_argument("kv stream host tier: window target must be positive");
    if (new_window_blocks > n_blocks_) new_window_blocks = n_blocks_;
    KvStreamHostWindowResize result;
    result.before_blocks = window_blocks_;
    result.after_blocks = new_window_blocks;
    if (new_window_blocks == window_blocks_) return result;
    // Idle contract: drain every stream that can still read the old window/slot table before the
    // old pinned allocation is freed. A capture active on this thread makes this fail, which is
    // exactly the refusal we want (a captured graph cannot be resized in place).
    if (cudaDeviceSynchronize() != cudaSuccess)
        throw std::runtime_error("kv stream host tier: window resize device sync failed");
    window_release_pending_ = false;

    // Allocate every replacement object before mutating the live window.
    std::uint8_t* new_host = nullptr;
    void* new_device_view = nullptr;
    if (pageable_window_) {
        new_host = static_cast<std::uint8_t*>(std::malloc(new_window_blocks * block_bytes_));
        if (new_host == nullptr) throw std::bad_alloc();
        if (cudaMalloc(&new_device_view, new_window_blocks * block_bytes_) != cudaSuccess) {
            std::free(new_host);
            throw std::runtime_error(
                "kv stream host tier: pageable window resize mirror allocation failed");
        }
    } else {
        if (cudaHostAlloc(reinterpret_cast<void**>(&new_host), new_window_blocks * block_bytes_,
                          cudaHostAllocMapped) != cudaSuccess) {
            throw KvStreamHostPinRefused("kv stream host tier: window resize allocation failed");
        }
        if (cudaHostGetDevicePointer(&new_device_view, new_host, 0) != cudaSuccess) {
            (void)cudaFreeHost(new_host);
            throw KvStreamHostPinRefused("kv stream host tier: window resize device view failed");
        }
    }
    const auto free_new_window = [&]() {
        if (pageable_window_) {
            if (new_host != nullptr) std::free(new_host);
            if (new_device_view != nullptr) (void)cudaFree(new_device_view);
        } else if (new_host != nullptr) {
            (void)cudaFreeHost(new_host);
        }
    };
    std::int32_t* new_slot_block = static_cast<std::int32_t*>(
        std::malloc(static_cast<std::size_t>(new_window_blocks) * sizeof(std::int32_t)));
    std::uint8_t* new_slot_dirty = static_cast<std::uint8_t*>(
        std::calloc(static_cast<std::size_t>(new_window_blocks), sizeof(std::uint8_t)));
    if (new_slot_block == nullptr || new_slot_dirty == nullptr) {
        std::free(new_slot_block);
        std::free(new_slot_dirty);
        free_new_window();
        throw std::bad_alloc();
    }
    std::fill_n(new_slot_block, new_window_blocks, std::int32_t(-1));
    const std::uint64_t keep = std::min<std::uint64_t>(window_blocks_, new_window_blocks);
    // task-37: with a sparse backing every evicted block is a new physical write; reserve all of
    // them before the loop so a refusal leaves the live window untouched and frees the replacement
    // objects. (flush_all()/eviction below already writes every mapped block unconditionally.)
    if (backing_sparse_) {
        std::vector<std::uint64_t> evicted;
        for (std::uint64_t s = keep; s < window_blocks_; ++s) {
            const std::int32_t global = slot_block_[s];
            if (global >= 0) evicted.push_back(static_cast<std::uint64_t>(global));
        }
        try {
            reserve_backing_growth(evicted.data(), evicted.size(), "resize_window");
        } catch (...) {
            std::free(new_slot_block);
            std::free(new_slot_dirty);
            free_new_window();
            throw;
        }
    }
    if (pageable_window_) {
        // The device is idle (synchronized above): refresh the old host window from the old
        // device mirror for every mapped slot so retained copies and evicted flushes read the
        // latest kernel-written bytes. The sparse growth reservation above already succeeded.
        for (std::uint64_t s = 0; s < window_blocks_; ++s) {
            if (slot_block_[s] < 0) continue;
            if (cudaMemcpy(window_host_ + s * block_bytes_, window_device_ + s * block_bytes_,
                           block_bytes_, cudaMemcpyDeviceToHost) != cudaSuccess) {
                std::free(new_slot_block);
                std::free(new_slot_dirty);
                free_new_window();
                throw std::runtime_error(
                    "kv stream host tier: pageable window resize D2H failed");
            }
        }
    }
    std::uint64_t retained = 0, flushed = 0;
    for (std::uint64_t s = 0; s < window_blocks_; ++s) {
        const std::int32_t global = slot_block_[s];
        if (global < 0) continue;
        if (s < keep) {
            std::memcpy(new_host + s * block_bytes_, window_host_ + s * block_bytes_, block_bytes_);
            new_slot_block[s] = global;
            new_slot_dirty[s] = slot_dirty_[s];
            ++retained;
        } else {
            // The window may hold the only up-to-date copy (prepare writes through the mapped
            // pointer and the direct branch does not mark every block dirty): always flush.
            const std::uint64_t global_u = static_cast<std::uint64_t>(global);
            std::memcpy(backing_block(global_u), window_host_ + s * block_bytes_, block_bytes_);
            commit_backing_written(&global_u, 1);
            if (file_backed_) {
                ++backing_writes_;
                backing_bytes_written_ += block_bytes_;
            }
            slot_table_host_[global_u] = -1;
            ++flushed;
        }
    }
    if (pageable_window_) {
        // Push the retained host bytes into the replacement device mirror before committing.
        for (std::uint64_t s = 0; s < keep; ++s) {
            if (new_slot_block[s] < 0) continue;
            if (cudaMemcpy(static_cast<std::uint8_t*>(new_device_view) + s * block_bytes_,
                           new_host + s * block_bytes_, block_bytes_,
                           cudaMemcpyHostToDevice) != cudaSuccess) {
                std::free(new_slot_block);
                std::free(new_slot_dirty);
                free_new_window();
                throw std::runtime_error(
                    "kv stream host tier: pageable window resize H2D failed");
            }
        }
    }
    // Commit. Every allocation succeeded and the GPU is idle by the sync above.
    if (pageable_window_) {
        if (window_device_ != nullptr) (void)cudaFree(window_device_);
        std::free(window_host_);
    } else {
        (void)cudaFreeHost(window_host_);
    }
    window_host_ = new_host;
    window_device_ = static_cast<std::uint8_t*>(new_device_view);
    window_blocks_ = new_window_blocks;
    std::free(slot_block_);
    slot_block_ = new_slot_block;
    std::free(slot_dirty_);
    slot_dirty_ = new_slot_dirty;
    slot_guard_.assign(static_cast<std::size_t>(new_window_blocks), std::uint64_t(0));
    pinned_count_ = retained;
    pager_batch_blocks_ = static_cast<std::uint32_t>(std::min<std::uint64_t>(
        std::max<std::uint32_t>(pager_batch_blocks_, 1U), window_blocks_));
    if (clock_ >= window_blocks_) clock_ = 0;
    publish_mapping();
    // A resize re-keys the window even when every retained mapping kept its slot index; force
    // incremental pin cursors to fall back to a full pin.
    ++mapping_epoch_;
    g_window_epoch.fetch_add(1, std::memory_order_release);
    result.retained_blocks = retained;
    result.flushed_blocks = flushed;
    return result;
}

void KvStreamHostTier::publish_mapping(cudaStream_t stream) {
    if (slot_table_mirrored_) {
        // task-42 pageable mode: copy the CPU slot table into the cudaMalloc device mirror. During
        // an active stream capture skip the copy (pageable source is not capturable); the host
        // pre-pin before every graph launch calls publish_mapping() outside capture.
        if (!stream_is_capturing(stream)) {
            const std::size_t bytes = static_cast<std::size_t>(n_blocks_) * sizeof(std::int32_t);
            const cudaError_t status =
                stream != nullptr
                    ? cudaMemcpyAsync(slot_table_device_, slot_table_host_, bytes,
                                      cudaMemcpyHostToDevice, stream)
                    : cudaMemcpy(slot_table_device_, slot_table_host_, bytes,
                                 cudaMemcpyHostToDevice);
            if (status != cudaSuccess)
                throw std::runtime_error("kv stream host tier: pageable slot table publish failed");
        }
        std::atomic_thread_fence(std::memory_order_seq_cst);
        return;
    }
    // The host and device views are the same mapped allocation; a release fence makes the host's
    // slot-table stores visible before the next kernel launch. No H2D copy is needed.
    std::atomic_thread_fence(std::memory_order_seq_cst);
}

void KvStreamHostTier::write_backing_block(std::uint64_t global, const std::uint8_t* bytes) {
    if (global >= n_blocks_) throw std::out_of_range("kv stream host tier: block id");
    reserve_backing_growth(&global, 1, "write_backing_block");
    std::memcpy(backing_block(global), bytes, block_bytes_);
    commit_backing_written(&global, 1);
    if (file_backed_) {
        ++backing_writes_;
        backing_bytes_written_ += block_bytes_;
    }
    const std::int32_t slot = slot_table_host_[global];
    if (slot >= 0) {
        std::memcpy(window_block(static_cast<std::uint64_t>(slot)), bytes, block_bytes_);
        if (pageable_window_ &&
            cudaMemcpy(window_device_ + static_cast<std::size_t>(slot) * block_bytes_, bytes,
                       block_bytes_, cudaMemcpyHostToDevice) != cudaSuccess) {
            throw std::runtime_error(
                "kv stream host tier: pageable write_backing_block H2D failed");
        }
    }
}

void KvStreamHostTier::upload_blocks_to_device(const std::uint64_t* globals,
                                               const std::int32_t* slots, std::size_t count,
                                               std::uint8_t* device_slots, cudaStream_t stream) {
    if (count == 0) return;
    if (globals == nullptr || slots == nullptr || device_slots == nullptr) {
        throw std::invalid_argument("kv stream host tier: upload missing pointer");
    }
    if (count > window_blocks_) {
        throw std::invalid_argument(
            "kv stream host tier: upload batch exceeds pinned working window");
    }
    for (std::size_t i = 0; i < count; ++i) {
        if (slots[i] < 0) throw std::invalid_argument("kv stream host tier: negative upload slot");
    }
    std::vector<std::uint64_t> batch(globals, globals + count);
    pin_blocks(batch.data(), count, stream);
    for (std::size_t i = 0; i < count; ++i) {
        const std::uint64_t slot = std::uint64_t(slot_table_host_[globals[i]]);
        const std::uint8_t* source =
            pageable_window_ ? window_device_ + slot * block_bytes_
                             : window_host_ + slot * block_bytes_;
        auto* destination =
            device_slots + std::uint64_t(static_cast<std::uint32_t>(slots[i])) * block_bytes_;
        if (cudaMemcpyAsync(destination, source, block_bytes_,
                            pageable_window_ ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice,
                            stream) !=
            cudaSuccess) {
            throw std::runtime_error("kv stream host tier: upload copy failed");
        }
    }
}

} // namespace ninfer::ops::detail::qsa
