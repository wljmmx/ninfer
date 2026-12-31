#include "models/common/text_arch/ple/prepare.h"

#include "models/common/text_arch/ple/hash.h"
#include "models/common/text_arch/ple/row_reader.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <stdexcept>

namespace ninfer::models::text_arch {
namespace {

using Clock = std::chrono::steady_clock;

std::uint64_t elapsed_ns(Clock::time_point begin) {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - begin).count());
}

// Opt-in environment knob: a positive number, otherwise the fallback. Keep-alive defaults to off,
// so an unset NINFER_PLE_KEEPALIVE_MS changes nothing.
double env_positive(const char* name, double fallback) {
    const char* text = std::getenv(name);
    if (text == nullptr || *text == '\0') return fallback;
    char* end          = nullptr;
    const double value = std::strtod(text, &end);
    return end != text && value > 0 ? value : fallback;
}

PlePrepareOptions checked_options(PlePrepareOptions options, std::span<const MemorySpan> outputs,
                                  std::int32_t eos) {
    // Ledger 120 A/B: the direct path is the one the mapped section serialised.
    if (std::getenv("NINFER_PLE_DIRECT_IO") != nullptr) { options.io_cached = false; }
    if (!options.max_positions || options.max_positions > UINT32_MAX / kPleHeads ||
        !options.windows || options.windows != outputs.size() || eos < 0)
        throw std::invalid_argument("invalid PLE preparation capacity");
    const auto bytes = std::size_t(options.max_positions) * kPleEmbeddingBytes;
    for (std::size_t i = 0; i < outputs.size(); ++i) {
        const auto output = outputs[i];
        validate_memory(output);
        if (output.device != Device::cpu() || output.bytes < bytes ||
            reinterpret_cast<std::uintptr_t>(output.data) % alignof(std::uint16_t))
            throw std::invalid_argument("invalid PLE Host output buffer");
        const auto begin = reinterpret_cast<std::uintptr_t>(output.data);
        for (std::size_t j = 0; j < i; ++j) {
            const auto other = reinterpret_cast<std::uintptr_t>(outputs[j].data);
            if (begin < other + bytes && other < begin + bytes)
                throw std::invalid_argument("PLE Host outputs overlap");
        }
    }
    return options;
}

void check_ids(std::span<const std::int32_t> ids) {
    for (auto id : ids)
        if (id < 0) throw std::invalid_argument("negative PLE token ID");
}

} // namespace

struct PlePrepareService::Impl {
    struct Window {
        MemorySpan output;
        std::vector<std::int32_t> ids;
        // Tree-16 windows supply the hash rows directly (computed on the Host from each node's
        // ancestor path by ple_tree16_hash_rows); chain windows leave both empty and the worker
        // calls ple_hash over `ids` with the identity tail.
        std::vector<std::uint32_t> hashes;
        bool supplied_hashes = false;
        std::array<PleSequenceIdentity, 8> identities{};
        std::array<std::uint32_t, 8> known{}, planned{}, valid{};
        std::uint64_t generation = 0;
        std::uint32_t tokens = 0, batch = 0;
        PlePrepareStatus status = PlePrepareStatus::Preparing;
        std::exception_ptr error;
        bool allocated = false, released = false, bound = false, required = true, promoted = false;
        bool sealed = false, seal_applied = false, cancelled = false, cancel_applied = false;
        bool drained = true;
    };

    const ple::TableSource& table;
    const std::int32_t eos;
    const PlePrepareOptions options;
    mutable std::mutex mutex;
    // Wakes a caller blocked in wait() as soon as a window leaves Preparing (publish or failure).
    mutable std::condition_variable status_cv;
    std::vector<Window> windows;
    ple_detail::RowReader reader;
    std::vector<std::thread> workers;
    std::exception_ptr fatal;
    bool stopping = false;
    // NINFER_PLE_KEEPALIVE_MS / _WINDOW_S: opt-in keep-alive, 0 = off (the default).
    double keepalive_ms       = 0;
    double keepalive_window_s = 0;
    bool keepalive_bound      = false;

    Impl(const ple::TableSource& table, std::int32_t eos, PlePrepareOptions options,
         std::span<const MemorySpan> outputs)
        : table(table), eos(eos), options(checked_options(std::move(options), outputs, eos)),
          windows(this->options.windows),
          reader(table, this->options.windows, this->options.max_positions * kPleHeads,
                 this->options.io_depth, this->options.cache_bytes, this->options.io_cached) {
        keepalive_ms       = env_positive("NINFER_PLE_KEEPALIVE_MS", 0.0);
        keepalive_window_s = env_positive("NINFER_PLE_KEEPALIVE_WINDOW_S", 2.0);
        for (std::size_t i = 0; i < windows.size(); ++i) {
            windows[i].output = outputs[i];
            windows[i].ids.resize(this->options.max_positions);
        }
        std::optional<CpuTopology> topology;
        if (!this->options.affinity.empty()) {
            topology.emplace();
            validate_cpu_affinity(topology->info(), this->options.affinity);
        }
        workers = cpu_detail::start_workers(
            1,
            [&](std::uint32_t) {
                if (topology) bind_current_thread(*topology, this->options.affinity);
            },
            [](void* self, std::uint32_t) noexcept { static_cast<Impl*>(self)->run(); }, this);
    }

    ~Impl() {
        {
            std::lock_guard lock(mutex);
            stopping = true;
        }
        reader.wake();
        cpu_detail::join_workers(workers);
    }

    Window& get(PleTicket ticket) {
        if (ticket.slot >= windows.size()) throw std::invalid_argument("invalid PLE ticket slot");
        auto& w = windows[ticket.slot];
        if (!w.allocated || w.released || w.generation != ticket.generation)
            throw std::invalid_argument("stale PLE ticket");
        return w;
    }

    static PleWindowSnapshot snapshot(const Window& w) {
        return {w.status, w.drained, w.tokens, w.batch, w.valid, w.identities, w.error};
    }

    bool tick() {
        // This bounded critical section serializes control changes with all E writers.
        // No mutex is held while waiting for disk completion or caller input.
        std::lock_guard lock(mutex);
        for (std::uint32_t i = 0; i < windows.size(); ++i) {
            auto& w = windows[i];
            if (!w.allocated) continue;
            if (w.released) {
                if (w.bound) reader.release(i);
                w.bound = w.allocated = false;
                continue;
            }
            if (stopping) w.cancelled = true;
            if (!w.bound && !w.cancelled) {
                reader.begin(i,
                             {static_cast<std::uint16_t*>(w.output.data),
                              std::size_t(w.tokens) * w.batch * ple_shape().embedding_elements},
                             w.required);
                w.bound    = true;
                w.promoted = w.required;
            }
            if (w.cancelled && !w.cancel_applied) {
                if (w.bound) reader.cancel(i, 0, w.tokens * w.batch * kPleHeads);
                w.cancel_applied = true;
                w.status         = w.error ? PlePrepareStatus::Failed : PlePrepareStatus::Cancelled;
            }
            if (w.cancelled) continue;
            if (w.required && !w.promoted) {
                reader.prioritize(i);
                w.promoted = true;
            }
            if (w.sealed && !w.seal_applied) {
                for (std::uint32_t b = 0; b < w.batch; ++b) {
                    const auto first = b * w.tokens + w.valid[b];
                    const auto end   = (b + 1) * w.tokens;
                    reader.cancel(i, first * kPleHeads, end * kPleHeads);
                    auto* output = static_cast<std::uint16_t*>(w.output.data);
                    std::fill(output + std::size_t(first) * ple_shape().embedding_elements,
                              output + std::size_t(end) * ple_shape().embedding_elements, 0);
                }
                w.seal_applied = true;
            }
        }
        // Keep-alive (Strata's PleReader::set_keepalive): while a window is bound one small read per
        // period keeps the SSD awake between windows. Opt-in so the A/B is measurable on one binary;
        // only an arm/disarm transition re-arms, so a failed keep-alive read stays disabled.
        if (keepalive_ms > 0) {
            bool bound = false;
            for (const auto& w : windows) bound = bound || (w.allocated && w.bound && !w.released);
            if (bound != keepalive_bound) {
                reader.set_keepalive(bound ? keepalive_ms : 0.0, keepalive_window_s);
                keepalive_bound = bound;
            }
        }
        reader.pump();
        std::size_t budget = 32;
        for (bool required : {true, false}) {
            for (std::uint32_t i = 0; i < windows.size() && budget; ++i) {
                auto& w = windows[i];
                if (!w.allocated || w.released || w.cancelled || w.required != required) continue;
                for (std::uint32_t b = 0; b < w.batch && budget; ++b) {
                    const auto end   = w.sealed ? w.valid[b] : w.known[b];
                    const auto start = w.planned[b];
                    if (start >= end) continue;
                    const auto count = std::min<std::size_t>(budget, end - start);
                    if (w.supplied_hashes) {
                        const auto* hash =
                            w.hashes.data() + std::size_t(b * w.tokens + start) * kPleHeads;
                        for (std::size_t r = 0; r < count * kPleHeads; ++r) {
                            reader.request(i, (b * w.tokens + start) * kPleHeads + r, hash[r]);
                        }
                        w.planned[b] += count;
                        budget -= count;
                        continue;
                    }
                    const auto* ids  = w.ids.data() + b * w.tokens;
                    const std::array tail{start >= 2 ? ids[start - 2]
                                                     : (start == 1 ? w.identities[b].raw_tail[1]
                                                                   : w.identities[b].raw_tail[0]),
                                          start ? ids[start - 1] : w.identities[b].raw_tail[1]};
                    std::array<std::uint32_t, 32 * kPleHeads> rows;
                    const auto hash_begin = Clock::now();
                    ple_hash({ids + start, count}, tail, eos, table.controls(),
                             std::span(rows).first(count * kPleHeads));
                    reader.record_hash(elapsed_ns(hash_begin));
                    for (std::size_t r = 0; r < count * kPleHeads; ++r)
                        reader.request(i, (b * w.tokens + start) * kPleHeads + r, rows[r]);
                    w.planned[b] += count;
                    budget -= count;
                }
            }
        }
        reader.pump();
        bool more      = false;
        bool published = false;
        for (std::uint32_t i = 0; i < windows.size(); ++i) {
            auto& w = windows[i];
            if (!w.allocated) continue;
            if (w.bound && !w.error && reader.error(i)) {
                w.error     = reader.error(i);
                w.status    = PlePrepareStatus::Failed;
                w.cancelled = true;
                more        = true;
                published   = true;
            }
            w.drained    = (!w.cancelled || w.cancel_applied) && (!w.bound || reader.drained(i));
            bool planned = true;
            for (std::uint32_t b = 0; b < w.batch; ++b)
                planned &= w.planned[b] >= (w.sealed ? w.valid[b] : w.known[b]);
            if (!w.cancelled && w.sealed && planned && !reader.pending(i) &&
                w.status != PlePrepareStatus::HostReady) {
                w.status  = PlePrepareStatus::HostReady;
                published = true;
            }
            if (!w.cancelled && !planned) more = true;
            if (stopping && w.drained) {
                if (w.bound) reader.release(i);
                w.bound = w.allocated = false;
                published = true;
            }
        }
        if (published) status_cv.notify_all();
        return more || reader.runnable();
    }

    void run() noexcept {
        try {
            for (;;) {
                const bool more = tick();
                {
                    std::lock_guard lock(mutex);
                    if (stopping && std::none_of(windows.begin(), windows.end(),
                                                 [](const auto& w) { return w.allocated; }))
                        return;
                }
                if (!more) reader.wait();
            }
        } catch (...) {
            std::lock_guard lock(mutex);
            fatal = std::current_exception();
            for (auto& w : windows) {
                if (!w.allocated) continue;
                w.error  = fatal;
                w.status = PlePrepareStatus::Failed;
                // The worker exits here. Outstanding kernel reads only target reader-owned slabs.
                w.drained = true;
            }
            status_cv.notify_all();
        }
    }
};

PlePrepareService::PlePrepareService(const ple::TableSource& table, std::int32_t eos,
                                     PlePrepareOptions options, std::span<const MemorySpan> outputs)
    : impl_(std::make_unique<Impl>(table, eos, std::move(options), outputs)) {}

PlePrepareService::~PlePrepareService() = default;

std::optional<PleTicket>
PlePrepareService::prepare(std::uint32_t tokens, std::span<const PleInputRow> rows, bool required) {
    auto& p = *impl_;
    std::lock_guard lock(p.mutex);
    if (p.fatal) std::rethrow_exception(p.fatal);
    if (!tokens || rows.empty() || rows.size() > 8 ||
        std::uint64_t(tokens) * rows.size() > p.options.max_positions)
        throw std::invalid_argument("invalid PLE window shape");
    for (const auto& row : rows) {
        if (row.ids.size() > tokens || row.identity.raw_tail[0] < 0 || row.identity.raw_tail[1] < 0)
            throw std::invalid_argument("invalid PLE input prefix");
        check_ids(row.ids);
        if (!row.hashes.empty() && row.hashes.size() != row.ids.size() * kPleHeads)
            throw std::invalid_argument("invalid PLE precomputed hash prefix");
    }
    const bool supplied_hashes = !rows[0].hashes.empty();
    if (supplied_hashes) {
        for (const auto& row : rows) {
            if (row.hashes.empty())
                throw std::invalid_argument("PLE precomputed hashes must cover every row or none");
        }
    }
    std::size_t free  = 0;
    bool has_required = false;
    for (const auto& w : p.windows) {
        free += !w.allocated;
        has_required |= w.allocated && !w.released && !w.cancelled && w.required;
    }
    if (!free || (!required && !has_required && free < 2)) return {};
    for (std::uint32_t slot = 0; slot < p.windows.size(); ++slot) {
        auto& w = p.windows[slot];
        if (w.allocated) continue;
        ++w.generation;
        w.tokens    = tokens;
        w.batch     = rows.size();
        w.allocated = true;
        w.released = w.bound = w.promoted = w.sealed = w.seal_applied = false;
        w.cancelled = w.cancel_applied = false;
        w.required                     = required;
        w.drained                      = false;
        w.status                       = PlePrepareStatus::Preparing;
        w.error                        = {};
        w.known = w.planned = w.valid = {};
        w.identities                  = {};
        w.supplied_hashes             = supplied_hashes;
        w.hashes.clear();
        if (supplied_hashes) {
            w.hashes.assign(std::size_t(tokens) * rows.size() * kPleHeads, 0u);
        }
        for (std::size_t b = 0; b < rows.size(); ++b) {
            w.identities[b] = rows[b].identity;
            w.known[b]      = rows[b].ids.size();
            std::copy(rows[b].ids.begin(), rows[b].ids.end(), w.ids.begin() + b * tokens);
            if (supplied_hashes) {
                std::copy(rows[b].hashes.begin(), rows[b].hashes.end(),
                          w.hashes.begin() + std::size_t(b) * tokens * kPleHeads);
            }
        }
        p.reader.wake();
        return PleTicket{slot, w.generation};
    }
    throw std::logic_error("PLE free slot disappeared");
}

void PlePrepareService::prioritize(PleTicket ticket) {
    auto& p = *impl_;
    std::lock_guard lock(p.mutex);
    auto& w = p.get(ticket);
    if (w.cancelled || w.status == PlePrepareStatus::Failed)
        throw std::invalid_argument("terminal PLE window cannot be prioritized");
    w.required = true;
    p.reader.wake();
}

void PlePrepareService::append(PleTicket ticket, std::span<const PleAppend> rows) {
    auto& p = *impl_;
    std::lock_guard lock(p.mutex);
    auto& w = p.get(ticket);
    if (w.sealed || w.cancelled || w.status != PlePrepareStatus::Preparing)
        throw std::invalid_argument("PLE window is closed to append");
    if (w.supplied_hashes && !rows.empty())
        throw std::invalid_argument("PLE window with precomputed hashes cannot be appended");
    std::array<bool, 8> seen{};
    for (const auto& row : rows) {
        if (row.batch_row >= w.batch || seen[row.batch_row] ||
            row.ids.size() > w.tokens - w.known[row.batch_row])
            throw std::invalid_argument("invalid PLE appended prefix");
        seen[row.batch_row] = true;
        check_ids(row.ids);
    }
    for (const auto& row : rows) {
        const auto b = row.batch_row;
        std::copy(row.ids.begin(), row.ids.end(), w.ids.begin() + b * w.tokens + w.known[b]);
        w.known[b] += row.ids.size();
    }
    p.reader.wake();
}

void PlePrepareService::seal(PleTicket ticket, std::span<const std::uint32_t> valid) {
    auto& p = *impl_;
    std::lock_guard lock(p.mutex);
    auto& w = p.get(ticket);
    if (w.sealed || w.cancelled || w.status != PlePrepareStatus::Preparing ||
        valid.size() != w.batch)
        throw std::invalid_argument("invalid PLE seal");
    for (std::size_t b = 0; b < valid.size(); ++b)
        if (valid[b] > w.known[b]) throw std::invalid_argument("PLE seal exceeds known IDs");
    std::copy(valid.begin(), valid.end(), w.valid.begin());
    w.sealed = true;
    p.reader.wake();
}

void PlePrepareService::cancel(PleTicket ticket) {
    auto& p = *impl_;
    std::lock_guard lock(p.mutex);
    auto& w = p.get(ticket);
    if (w.cancelled) return;
    w.cancelled      = true;
    w.status         = w.error ? PlePrepareStatus::Failed : PlePrepareStatus::Cancelled;
    w.cancel_applied = bool(p.fatal);
    w.drained        = bool(p.fatal);
    p.reader.wake();
    p.status_cv.notify_all();
}

PleWindowSnapshot PlePrepareService::poll(PleTicket ticket) const {
    std::lock_guard lock(impl_->mutex);
    return Impl::snapshot(impl_->get(ticket));
}

PleWindowSnapshot PlePrepareService::wait(PleTicket ticket, std::uint64_t timeout_us) const {
    auto& p = *impl_;
    std::unique_lock lock(p.mutex);
    auto& w = p.get(ticket);
    if (w.status == PlePrepareStatus::Preparing)
        p.status_cv.wait_for(lock, std::chrono::microseconds(timeout_us),
                             [&w] { return w.status != PlePrepareStatus::Preparing; });
    return Impl::snapshot(w);
}

PleHostEmbedding PlePrepareService::embedding(PleTicket ticket) const {
    std::lock_guard lock(impl_->mutex);
    const auto& w = impl_->get(ticket);
    if (w.cancelled || w.status != PlePrepareStatus::HostReady)
        throw std::logic_error("PLE embedding is not HostReady");
    return {w.output.subspan(0, std::size_t(w.tokens) * w.batch * kPleEmbeddingBytes),
            Impl::snapshot(w)};
}

void PlePrepareService::release(PleTicket ticket) {
    auto& p = *impl_;
    std::lock_guard lock(p.mutex);
    auto& w = p.get(ticket);
    if (w.status == PlePrepareStatus::Preparing || !w.drained ||
        (w.cancelled && !w.cancel_applied && !p.fatal))
        throw std::logic_error("PLE window still has Host work");
    w.released = true;
    if (p.fatal) w.allocated = false;
    p.reader.wake();
}

PleReadStats PlePrepareService::stats() const {
    std::lock_guard lock(impl_->mutex);
    return impl_->reader.stats();
}

std::size_t PlePrepareService::memory_bytes() const noexcept {
    const auto& p = *impl_;
    return sizeof(Impl) +
           p.windows.size() * (sizeof(Impl::Window) +
                               std::size_t(p.options.max_positions) * sizeof(std::int32_t)) +
           p.reader.memory_bytes();
}

} // namespace ninfer::models::text_arch
