#include "ops/softmax_attention/qsa/kv_stream_host_tier.h"
#include "ops/softmax_attention/qsa/kv_stream_pin_fallback.h"
#include "core/controller_mode.h"

#include <cuda_runtime.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cwchar>
#include <limits>
#include <new>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ninfer::ops::detail::qsa {

namespace {
std::atomic<std::uint64_t> g_window_epoch{0};

#ifdef _WIN32
// Keep a real reserve on the backing volume: the 10 layer files at C8+1M already occupy 42.5 GiB
// and the SSD must still have room for Windows, the pagefile and the rest of the workload. Every
// layer's create check therefore requires its bytes PLUS this headroom to be free, so the volume
// is never filled to the last byte.
constexpr std::uint64_t kBackingDiskHeadroomBytes = 2ULL << 30;

struct BackingDir {
    std::wstring wide; // trailing backslash included
    std::string utf8;  // for diagnostics only
};

std::wstring widen_utf8(const char* text) {
    if (text == nullptr || *text == '\0') return {};
    const int size = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, text, -1, nullptr, 0);
    if (size <= 0)
        throw std::runtime_error("kv stream host tier: backing dir is not valid UTF-8");
    std::wstring out(static_cast<std::size_t>(size), L'\0');
    if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, text, -1, out.data(), size) <= 0)
        throw std::runtime_error("kv stream host tier: backing dir is not valid UTF-8");
    out.resize(static_cast<std::size_t>(size - 1));
    return out;
}

std::string narrow_utf8(const std::wstring& text) {
    if (text.empty()) return {};
    const int size = WideCharToMultiByte(CP_UTF8, 0, text.c_str(), -1, nullptr, 0, nullptr,
                                         nullptr);
    if (size <= 0) return {};
    std::string out(static_cast<std::size_t>(size), '\0');
    WideCharToMultiByte(CP_UTF8, 0, text.c_str(), -1, out.data(), size, nullptr, nullptr);
    out.resize(static_cast<std::size_t>(size - 1));
    return out;
}

BackingDir choose_backing_dir() {
    BackingDir out;
    const char* dir_env = std::getenv("NINFER_QSA_HOST_TIER_DIR");
    if (dir_env != nullptr && *dir_env != '\0') {
        out.wide = widen_utf8(dir_env);
    } else {
        wchar_t temp[MAX_PATH];
        const DWORD length = GetTempPathW(MAX_PATH, temp);
        if (length == 0 || length >= MAX_PATH)
            throw std::runtime_error("kv stream host tier: temp directory lookup failed");
        out.wide.assign(temp, length);
    }
    if (out.wide.empty())
        throw std::runtime_error("kv stream host tier: empty backing directory");
    const DWORD attributes = GetFileAttributesW(out.wide.c_str());
    if (attributes == INVALID_FILE_ATTRIBUTES ||
        (attributes & FILE_ATTRIBUTE_DIRECTORY) == 0) {
        const std::string shown =
            dir_env != nullptr && *dir_env != '\0' ? std::string(dir_env) : narrow_utf8(out.wide);
        throw std::runtime_error(
            "kv stream host tier: backing directory does not exist or is not a directory: " +
            shown + " (set NINFER_QSA_HOST_TIER_DIR to an existing data SSD directory)");
    }
    if (out.wide.back() != L'\\' && out.wide.back() != L'/') out.wide.push_back(L'\\');
    out.utf8 = narrow_utf8(out.wide);
    return out;
}

bool directory_free_bytes(const std::wstring& directory, std::uint64_t& free_bytes) {
    ULARGE_INTEGER available{};
    ULARGE_INTEGER total{};
    ULARGE_INTEGER total_free{};
    if (!GetDiskFreeSpaceExW(directory.c_str(), &available, &total, &total_free)) return false;
    free_bytes = static_cast<std::uint64_t>(available.QuadPart);
    return true;
}

// Startup warning for backing files left in the directory. The files are DELETE_ON_CLOSE, so
// leftovers only matter after a crash or while the previous process is still tearing down; this
// never deletes another process's file (a live PID is reported as live, a dead one as stale for
// the operator to remove after checking no ninfer process is still running).
void sweep_stale_backing_files(const BackingDir& dir) {
    const std::wstring pattern = dir.wide + L"ninfer_qsa_tier_*.bin";
    WIN32_FIND_DATAW entry{};
    HANDLE find = FindFirstFileW(pattern.c_str(), &entry);
    if (find == INVALID_HANDLE_VALUE) return;
    unsigned long stale = 0, live = 0;
    std::uint64_t stale_bytes = 0, live_bytes = 0;
    do {
        if ((entry.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0) continue;
        unsigned long pid = 0, serial = 0;
        if (swscanf_s(entry.cFileName, L"ninfer_qsa_tier_%lu_%lu.bin", &pid, &serial) != 2 ||
            pid == 0)
            continue;
        const std::uint64_t bytes =
            (static_cast<std::uint64_t>(entry.nFileSizeHigh) << 32) | entry.nFileSizeLow;
        bool alive = pid == GetCurrentProcessId();
        if (!alive) {
            HANDLE process = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid);
            if (process != nullptr) {
                (void)CloseHandle(process);
                alive = true;
            } else if (GetLastError() != ERROR_INVALID_PARAMETER) {
                alive = true; // access denied or transient: assume the owner is still alive
            }
        }
        if (alive) {
            ++live;
            live_bytes += bytes;
        } else {
            ++stale;
            stale_bytes += bytes;
        }
    } while (FindNextFileW(find, &entry));
    (void)FindClose(find);
    if (stale != 0 || live != 0) {
        std::fprintf(stderr,
                     "[qsa-tier] backing dir %s: existing backing files stale=%lu (%.1f MiB), "
                     "live=%lu (%.1f MiB); stale files are left untouched (remove "
                     "ninfer_qsa_tier_*.bin only after confirming no ninfer process is running)\n",
                     dir.utf8.c_str(), stale, static_cast<double>(stale_bytes) / 1048576.0,
                     live, static_cast<double>(live_bytes) / 1048576.0);
        std::fflush(stderr);
    }
}
#endif
} // namespace

std::uint64_t qsa_host_tier_window_epoch() noexcept {
    return g_window_epoch.load(std::memory_order_acquire);
}

KvStreamHostTier::KvStreamHostTier(std::uint64_t n_blocks, std::uint64_t block_bytes,
                                   std::uint64_t window_blocks) {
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
            // The c4/c8 1m backing would otherwise commit 21-43 GiB of pageable RAM and fail with
            // bad_alloc when OS free memory is low. An actual disk-file mapping keeps the same
            // CPU linear pointer while only resident pages consume physical RAM and no commit
            // charge is taken for the cold tail.
            const std::uint64_t bytes = backing_bytes();
            const BackingDir dir = choose_backing_dir();
            static std::atomic<bool> stale_scanned{false};
            if (!stale_scanned.exchange(true, std::memory_order_relaxed))
                sweep_stale_backing_files(dir);
            std::uint64_t free_bytes = 0;
            const bool have_free = directory_free_bytes(dir.wide, free_bytes);
            if (have_free &&
                (free_bytes < bytes ||
                 free_bytes - bytes < kBackingDiskHeadroomBytes)) {
                throw std::runtime_error(
                    "kv stream host tier: backing needs " +
                    std::to_string(bytes / 1048576ULL) + " MiB + " +
                    std::to_string(kBackingDiskHeadroomBytes / 1048576ULL) +
                    " MiB disk headroom but only " +
                    std::to_string(free_bytes / 1048576ULL) + " MiB is free in " + dir.utf8 +
                    " (set NINFER_QSA_HOST_TIER_DIR to a data SSD with free space)");
            }
            static std::atomic<unsigned long> serial{0};
            const unsigned long n = serial.fetch_add(1, std::memory_order_relaxed);
            const std::wstring name = L"ninfer_qsa_tier_" +
                                      std::to_wstring(GetCurrentProcessId()) + L"_" +
                                      std::to_wstring(n) + L".bin";
            const std::wstring path = dir.wide + name;
            const std::string path_utf8 = dir.utf8 + narrow_utf8(name);
            HANDLE file = CreateFileW(path.c_str(), GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ,
                                      nullptr, CREATE_ALWAYS,
                                      FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE, nullptr);
            if (file == INVALID_HANDLE_VALUE)
                throw std::runtime_error("kv stream host tier: backing file create failed at " +
                                         path_utf8 + " (Win32 error " +
                                         std::to_string(GetLastError()) + ")");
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
            if (n == 0) {
                std::fprintf(stderr,
                             "[qsa-tier] backing=file path=%s bytes=%.1f MiB free_before=%.1f MiB\n",
                             path_utf8.c_str(), static_cast<double>(bytes) / 1048576.0,
                             have_free ? static_cast<double>(free_bytes) / 1048576.0 : -1.0);
                std::fflush(stderr);
            }
        } else
#endif
        {
            backing_ = static_cast<std::uint8_t*>(std::malloc(backing_bytes()));
            if (backing_ == nullptr) throw std::bad_alloc();
        }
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
        if (cudaHostGetDevicePointer(reinterpret_cast<void**>(&slot_table_device_), slot_table_host_,
                                     0) != cudaSuccess) {
            throw KvStreamHostPinRefused("kv stream host tier: slot table device view failed");
        }
        slot_block_ = static_cast<std::int32_t*>(
            std::malloc(static_cast<std::size_t>(window_blocks_) * sizeof(std::int32_t)));
        slot_dirty_ = static_cast<std::uint8_t*>(
            std::calloc(static_cast<std::size_t>(window_blocks_), sizeof(std::uint8_t)));
        if (slot_table_host_ == nullptr || slot_block_ == nullptr || slot_dirty_ == nullptr)
            throw std::bad_alloc();
        reset();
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
        slot_table_device_ = nullptr;
        if (window_host_ != nullptr) { (void)cudaFreeHost(window_host_); window_host_ = nullptr; }
        if (slot_table_host_ != nullptr) { (void)cudaFreeHost(slot_table_host_); slot_table_host_ = nullptr; }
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
    slot_table_device_ = nullptr;
    if (window_host_ != nullptr) (void)cudaFreeHost(window_host_);
    if (slot_table_host_ != nullptr) (void)cudaFreeHost(slot_table_host_);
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
      slot_block_(other.slot_block_), slot_dirty_(other.slot_dirty_),
      clock_(other.clock_), pinned_count_(other.pinned_count_),
      demand_enabled_(other.demand_enabled_),
      pager_batch_blocks_(other.pager_batch_blocks_),
      window_release_(other.window_release_), window_release_pending_(other.window_release_pending_),
      slot_guard_(std::move(other.slot_guard_)), pin_epoch_(other.pin_epoch_) {
    other.n_blocks_ = other.block_bytes_ = other.window_blocks_ = 0;
    other.backing_ = nullptr;
    other.backing_mapping_ = nullptr;
    other.backing_file_ = nullptr;
    other.backing_mapped_ = false;
    other.backing_path_.clear();
    other.window_host_ = other.window_device_ = nullptr;
    other.slot_table_host_ = other.slot_table_device_ = nullptr;
    other.slot_block_ = nullptr;
    other.slot_dirty_ = nullptr;
    other.demand_enabled_ = false;
    other.clock_ = 0;
    other.pinned_count_ = 0;
    other.window_release_ = nullptr;
    other.window_release_pending_ = false;
    other.pin_epoch_ = 0;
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
    std::atomic_thread_fence(std::memory_order_seq_cst);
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
        std::memcpy(backing_block(static_cast<std::uint64_t>(old)), window_block(slot),
                    block_bytes_);
        slot_dirty_[slot] = 0;
    }
    slot_table_host_[old] = -1;
    slot_block_[slot] = -1;
    if (pinned_count_ > 0) --pinned_count_;
}

std::int32_t KvStreamHostTier::pin_block(std::uint64_t global) {
    if (global >= n_blocks_) throw std::out_of_range("kv stream host tier: block id");
    const std::int32_t existing = slot_table_host_[global];
    if (existing >= 0) return existing;
    const std::uint32_t slot = allocate_slot();
    release_slot(slot);
    std::memcpy(window_block(slot), backing_block(global), block_bytes_);
    slot_dirty_[slot] = 0;
    slot_block_[slot] = static_cast<std::int32_t>(global);
    slot_table_host_[global] = static_cast<std::int32_t>(slot);
    ++pinned_count_;
    return static_cast<std::int32_t>(slot);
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
    for (std::size_t i = 0; i < count; ++i) (void)pin_block(globals[i]);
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
    std::memcpy(backing_block(global), window_block(static_cast<std::uint64_t>(slot)), block_bytes_);
    slot_dirty_[static_cast<std::uint64_t>(slot)] = 0;
}

void KvStreamHostTier::flush_all() {
    for (std::uint64_t s = 0; s < window_blocks_; ++s) {
        const std::int32_t global = slot_block_[s];
        if (global >= 0) {
            std::memcpy(backing_block(static_cast<std::uint64_t>(global)), window_block(s),
                        block_bytes_);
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
    if (cudaHostAlloc(reinterpret_cast<void**>(&new_host), new_window_blocks * block_bytes_,
                      cudaHostAllocMapped) != cudaSuccess) {
        throw KvStreamHostPinRefused("kv stream host tier: window resize allocation failed");
    }
    if (cudaHostGetDevicePointer(&new_device_view, new_host, 0) != cudaSuccess) {
        (void)cudaFreeHost(new_host);
        throw KvStreamHostPinRefused("kv stream host tier: window resize device view failed");
    }
    std::int32_t* new_slot_block = static_cast<std::int32_t*>(
        std::malloc(static_cast<std::size_t>(new_window_blocks) * sizeof(std::int32_t)));
    std::uint8_t* new_slot_dirty = static_cast<std::uint8_t*>(
        std::calloc(static_cast<std::size_t>(new_window_blocks), sizeof(std::uint8_t)));
    if (new_slot_block == nullptr || new_slot_dirty == nullptr) {
        std::free(new_slot_block);
        std::free(new_slot_dirty);
        (void)cudaFreeHost(new_host);
        throw std::bad_alloc();
    }
    std::fill_n(new_slot_block, new_window_blocks, std::int32_t(-1));
    const std::uint64_t keep = std::min<std::uint64_t>(window_blocks_, new_window_blocks);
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
            std::memcpy(backing_block(static_cast<std::uint64_t>(global)),
                        window_host_ + s * block_bytes_, block_bytes_);
            slot_table_host_[static_cast<std::uint64_t>(global)] = -1;
            ++flushed;
        }
    }
    // Commit. Every allocation succeeded and the GPU is idle by the sync above.
    (void)cudaFreeHost(window_host_);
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
    g_window_epoch.fetch_add(1, std::memory_order_release);
    result.retained_blocks = retained;
    result.flushed_blocks = flushed;
    return result;
}

void KvStreamHostTier::publish_mapping() {
    // The host and device views are the same mapped allocation; a release fence makes the host's
    // slot-table stores visible before the next kernel launch. No H2D copy is needed.
    std::atomic_thread_fence(std::memory_order_seq_cst);
}

void KvStreamHostTier::write_backing_block(std::uint64_t global, const std::uint8_t* bytes) {
    if (global >= n_blocks_) throw std::out_of_range("kv stream host tier: block id");
    std::memcpy(backing_block(global), bytes, block_bytes_);
    const std::int32_t slot = slot_table_host_[global];
    if (slot >= 0) {
        std::memcpy(window_block(static_cast<std::uint64_t>(slot)), bytes, block_bytes_);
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
        const auto* source = window_host_ +
                             std::uint64_t(slot_table_host_[globals[i]]) * block_bytes_;
        auto* destination =
            device_slots + std::uint64_t(static_cast<std::uint32_t>(slots[i])) * block_bytes_;
        if (cudaMemcpyAsync(destination, source, block_bytes_, cudaMemcpyHostToDevice, stream) !=
            cudaSuccess) {
            throw std::runtime_error("kv stream host tier: upload copy failed");
        }
    }
}

} // namespace ninfer::ops::detail::qsa
