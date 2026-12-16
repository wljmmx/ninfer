#include "ops/softmax_attention/qsa/kv_stream_host_tier.h"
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
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cwchar>
#include <limits>
#include <new>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace ninfer::ops::detail::qsa {

struct KvStreamHostTier::Pager {
    KvStreamHostTier* tier = nullptr;
    std::recursive_mutex mutex;
    std::atomic<bool> stop{false};
    std::thread worker;
    std::uint64_t served = 0;

    void run() {
        constexpr int kSlots = 256;
        std::uint64_t idle_spins = 0;
        auto last_active = std::chrono::steady_clock::now();
        while (!stop.load(std::memory_order_relaxed)) {
            bool any = false;
            for (int i = 0; i < kSlots; ++i) {
                volatile KvStreamPageRequest* request = &tier->requests_host_[i];
                if (request->state != 1) continue;
                any = true;
                const std::int32_t block = request->block;
                std::int32_t slot = -1;
                const std::uint32_t prefetch =
                    static_cast<std::uint32_t>(std::min<std::uint64_t>(
                        tier->pager_prefetch_blocks_, tier->window_blocks_));
                for (std::uint32_t d = 0; d < prefetch; ++d) {
                    const std::uint64_t b = static_cast<std::uint64_t>(block) + d;
                    if (b >= tier->n_blocks_) break;
                    const std::int32_t s = tier->pin_block(b);
                    if (d == 0) slot = s;
                }
                request->slot = slot;
                ++served;
                std::atomic_thread_fence(std::memory_order_seq_cst);
                request->state = 2;
                std::atomic_thread_fence(std::memory_order_seq_cst);
            }
            if (any) {
                idle_spins = 0;
                last_active = std::chrono::steady_clock::now();
                continue;
            }
            // Ten tiers have independent pagers. An idle spin-wait steals CPU cores from the
            // model/host-expert threads; stay hot (yield) while work is arriving, and sleep only
            // after a long quiet period. Sleeping 50us on Windows often quantizes to a millisecond
            // and adds that latency to every layer/token handshake.
            ++idle_spins;
            if ((idle_spins & 1023U) == 0) {
                const auto quiet = std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - last_active).count();
                if (quiet >= 500) {
                    std::this_thread::sleep_for(
                        std::chrono::microseconds(tier->pager_idle_us_));
                    idle_spins = 0;
                    continue;
                }
            }
            if (idle_spins < 1000000ULL) {
                std::this_thread::yield();
            } else {
                std::this_thread::yield();
            }
        }
    }
};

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
            wchar_t dir[MAX_PATH]; wchar_t path[MAX_PATH + 96];
            const DWORD dir_len = GetTempPathW(MAX_PATH, dir);
            static std::atomic<unsigned long> serial{0};
            const unsigned long n = serial.fetch_add(1, std::memory_order_relaxed);
            if (dir_len == 0 || dir_len >= MAX_PATH ||
                swprintf(path, MAX_PATH + 96, L"%sninfer_qsa_tier_%lu_%lu.bin", dir,
                         static_cast<unsigned long>(GetCurrentProcessId()), n) <= 0)
                throw std::runtime_error("kv stream host tier: temp path failed");
            HANDLE file = CreateFileW(path, GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ,
                                      nullptr, CREATE_ALWAYS,
                                      FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE, nullptr);
            if (file == INVALID_HANDLE_VALUE)
                throw std::runtime_error("kv stream host tier: backing file create failed");
            LARGE_INTEGER size{}; size.QuadPart = static_cast<LONGLONG>(bytes);
            if (!SetFilePointerEx(file, size, nullptr, FILE_BEGIN) || !SetEndOfFile(file)) {
                (void)CloseHandle(file);
                throw std::runtime_error("kv stream host tier: backing file resize failed");
            }
            void* mapping = CreateFileMappingW(file, nullptr, PAGE_READWRITE,
                static_cast<DWORD>(bytes >> 32), static_cast<DWORD>(bytes & 0xffffffffULL), nullptr);
            if (mapping == nullptr) {
                (void)CloseHandle(file);
                throw std::runtime_error("kv stream host tier: CreateFileMapping failed");
            }
            void* view = MapViewOfFile(mapping, FILE_MAP_ALL_ACCESS, 0, 0,
                                       static_cast<SIZE_T>(bytes));
            if (view == nullptr) {
                (void)CloseHandle(mapping);
                (void)CloseHandle(file);
                throw std::runtime_error("kv stream host tier: MapViewOfFile failed");
            }
            backing_ = static_cast<std::uint8_t*>(view);
            backing_mapping_ = mapping;
            backing_file_ = file;
            backing_mapped_ = true;
        } else
#endif
        {
            backing_ = static_cast<std::uint8_t*>(std::malloc(backing_bytes()));
            if (backing_ == nullptr) throw std::bad_alloc();
        }
        if (cudaHostAlloc(reinterpret_cast<void**>(&window_host_), window_bytes(),
                          cudaHostAllocMapped) != cudaSuccess) {
            throw std::runtime_error("kv stream host tier: cudaHostAllocMapped failed");
        }
        void* dev = nullptr;
        if (cudaHostGetDevicePointer(&dev, window_host_, 0) != cudaSuccess) {
            throw std::runtime_error("kv stream host tier: cudaHostGetDevicePointer failed");
        }
        window_device_ = static_cast<std::uint8_t*>(dev);
        // The slot table is read by GPU kernels (window upload) and updated by the host paging
        // path; keep it in one mapped pinned allocation so both see the same entries without a
        // per-update H2D copy.
        if (cudaHostAlloc(reinterpret_cast<void**>(&slot_table_host_),
                          static_cast<std::size_t>(n_blocks_) * sizeof(std::int32_t),
                          cudaHostAllocMapped) != cudaSuccess) {
            throw std::runtime_error("kv stream host tier: slot table allocation failed");
        }
        if (cudaHostGetDevicePointer(reinterpret_cast<void**>(&slot_table_device_), slot_table_host_,
                                     0) != cudaSuccess) {
            throw std::runtime_error("kv stream host tier: slot table device view failed");
        }
        slot_block_ = static_cast<std::int32_t*>(
            std::malloc(static_cast<std::size_t>(window_blocks_) * sizeof(std::int32_t)));
        slot_dirty_ = static_cast<std::uint8_t*>(
            std::calloc(static_cast<std::size_t>(window_blocks_), sizeof(std::uint8_t)));
        if (slot_table_host_ == nullptr || slot_block_ == nullptr || slot_dirty_ == nullptr)
            throw std::bad_alloc();
        if (cudaHostAlloc(reinterpret_cast<void**>(&requests_host_),
                          sizeof(KvStreamPageRequest) * 256U, cudaHostAllocMapped) != cudaSuccess) {
            throw std::runtime_error("kv stream host tier: request mailbox allocation failed");
        }
        std::memset(static_cast<void*>(requests_host_), 0, sizeof(KvStreamPageRequest) * 256U);
        void* request_dev = nullptr;
        if (cudaHostGetDevicePointer(&request_dev, requests_host_, 0) != cudaSuccess) {
            throw std::runtime_error("kv stream host tier: request mailbox device view failed");
        }
        requests_device_ = static_cast<KvStreamPageRequest*>(request_dev);
        reset();
        pager_ = std::make_unique<Pager>();
        pager_->tier = this;
        const auto controller_policy = ninfer::qsa_host_tier_policy(ninfer::controller_mode());
        demand_enabled_ = controller_policy.demand_paging;
        pager_idle_us_ = controller_policy.pager_idle_sleep_us;
        pager_prefetch_blocks_ = controller_policy.pager_prefetch_blocks;
        const char* demand = std::getenv("NINFER_QSA_HOST_TIER_DEMAND");
        if (demand != nullptr && *demand != '\0')
            demand_enabled_ = std::strcmp(demand, "0") != 0;
        const char* idle = std::getenv("NINFER_QSA_HOST_TIER_PAGER_IDLE_US");
        if (idle != nullptr && *idle != '\0') {
            char* end = nullptr;
            const unsigned long parsed = std::strtoul(idle, &end, 10);
            if (end != idle && *end == '\0' && parsed <= 100000UL)
                pager_idle_us_ = static_cast<std::uint32_t>(parsed);
        }
        const char* prefetch = std::getenv("NINFER_QSA_HOST_TIER_PREFETCH_BLOCKS");
        if (prefetch != nullptr && *prefetch != '\0') {
            char* end = nullptr;
            const unsigned long parsed = std::strtoul(prefetch, &end, 10);
            if (end != prefetch && *end == '\0' && parsed >= 1UL && parsed <= 16UL)
                pager_prefetch_blocks_ = static_cast<std::uint32_t>(parsed);
        }
        if (demand_enabled_) {
            pager_->worker = std::thread([this] { pager_->run(); });
        }
    } catch (...) {
        if (pager_) {
            pager_->stop.store(true);
            if (pager_->worker.joinable()) pager_->worker.join();
            pager_.reset();
        }
        slot_table_device_ = nullptr;
        if (window_host_ != nullptr) { (void)cudaFreeHost(window_host_); window_host_ = nullptr; }
        if (slot_table_host_ != nullptr) { (void)cudaFreeHost(slot_table_host_); slot_table_host_ = nullptr; }
        if (slot_block_ != nullptr) { std::free(slot_block_); slot_block_ = nullptr; }
        if (slot_dirty_ != nullptr) { std::free(slot_dirty_); slot_dirty_ = nullptr; }
        requests_device_ = nullptr;
        if (requests_host_ != nullptr) { (void)cudaFreeHost(requests_host_); requests_host_ = nullptr; }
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
    if (pager_) {
        pager_->stop.store(true, std::memory_order_relaxed);
        if (pager_->worker.joinable()) pager_->worker.join();
        if (std::getenv("NINFER_QSA_HOST_TIER_STATS") != nullptr) {
            std::fprintf(stderr, "[qsa-host-demand] served=%llu window=%llu\n",
                         static_cast<unsigned long long>(pager_->served),
                         static_cast<unsigned long long>(window_blocks_));
            std::fflush(stderr);
        }
        pager_.reset();
    }
    slot_table_device_ = nullptr;
    if (window_host_ != nullptr) (void)cudaFreeHost(window_host_);
    if (slot_table_host_ != nullptr) (void)cudaFreeHost(slot_table_host_);
    if (slot_block_ != nullptr) std::free(slot_block_);
    if (slot_dirty_ != nullptr) std::free(slot_dirty_);
    requests_device_ = nullptr;
    if (requests_host_ != nullptr) { (void)cudaFreeHost(requests_host_); requests_host_ = nullptr; }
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
      window_host_(other.window_host_), window_device_(other.window_device_),
      slot_table_host_(other.slot_table_host_), slot_table_device_(other.slot_table_device_),
      slot_block_(other.slot_block_), slot_dirty_(other.slot_dirty_),
      clock_(other.clock_), pinned_count_(other.pinned_count_),
      requests_host_(other.requests_host_), requests_device_(other.requests_device_),
      pager_(std::move(other.pager_)), demand_enabled_(other.demand_enabled_),
      pager_idle_us_(other.pager_idle_us_),
      pager_prefetch_blocks_(other.pager_prefetch_blocks_) {
    if (pager_) pager_->tier = this;
    other.n_blocks_ = other.block_bytes_ = other.window_blocks_ = 0;
    other.backing_ = nullptr;
    other.backing_mapping_ = nullptr;
    other.backing_file_ = nullptr;
    other.backing_mapped_ = false;
    other.window_host_ = other.window_device_ = nullptr;
    other.slot_table_host_ = other.slot_table_device_ = nullptr;
    other.slot_block_ = nullptr;
    other.slot_dirty_ = nullptr;
    other.requests_host_ = nullptr;
    other.requests_device_ = nullptr;
    other.demand_enabled_ = false;
    other.clock_ = 0;
    other.pinned_count_ = 0;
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
    std::lock_guard<std::recursive_mutex> lock(pager_->mutex);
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

void KvStreamHostTier::mark_dirty_global(std::uint64_t global) noexcept {
    std::lock_guard<std::recursive_mutex> lock(pager_->mutex);
    if (global >= n_blocks_) return;
    const std::int32_t slot = slot_table_host_[global];
    if (slot >= 0 && static_cast<std::uint64_t>(slot) < window_blocks_)
        slot_dirty_[static_cast<std::uint64_t>(slot)] = 1;
}

void KvStreamHostTier::flush_block(std::uint64_t global) {
    std::lock_guard<std::recursive_mutex> lock(pager_->mutex);
    if (global >= n_blocks_) throw std::out_of_range("kv stream host tier: block id");
    const std::int32_t slot = slot_table_host_[global];
    if (slot < 0) return;
    std::memcpy(backing_block(global), window_block(static_cast<std::uint64_t>(slot)), block_bytes_);
    slot_dirty_[static_cast<std::uint64_t>(slot)] = 0;
}

void KvStreamHostTier::flush_all() {
    std::lock_guard<std::recursive_mutex> lock(pager_->mutex);
    for (std::uint64_t s = 0; s < window_blocks_; ++s) {
        const std::int32_t global = slot_block_[s];
        if (global >= 0) {
            std::memcpy(backing_block(static_cast<std::uint64_t>(global)), window_block(s),
                        block_bytes_);
            slot_dirty_[s] = 0;
        }
    }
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
    std::vector<std::uint32_t> pinned_slots(count);
    for (std::size_t i = 0; i < count; ++i) {
        if (slots[i] < 0) throw std::invalid_argument("kv stream host tier: negative upload slot");
        pinned_slots[i] = static_cast<std::uint32_t>(pin_block(globals[i]));
    }
    for (std::size_t i = 0; i < count; ++i) {
        const auto* source = window_host_ + std::uint64_t(pinned_slots[i]) * block_bytes_;
        auto* destination =
            device_slots + std::uint64_t(static_cast<std::uint32_t>(slots[i])) * block_bytes_;
        if (cudaMemcpyAsync(destination, source, block_bytes_, cudaMemcpyHostToDevice, stream) !=
            cudaSuccess) {
            throw std::runtime_error("kv stream host tier: upload copy failed");
        }
    }
}

} // namespace ninfer::ops::detail::qsa
