#pragma once

// task-90: worker-thread identity for EngineCore's idle-resize park helpers.
//
// EngineCore::park_expert_pool_resize / park_kv_resize_pages take queue_mutex_ as a wait-predicate
// handshake with a *sleeping* worker. The model's 32-layer slow dial (slow_pool_step / slow_kv_step
// -> ParamBus::set -> these appliers) runs on the worker thread itself, including inside a runtime
// graph recapture whose idle-resize contract already holds queue_mutex_; taking it again throws
// std::system_error EDEADLK and fails the recapture. The worker is executing in that case, not
// sleeping in the wait predicate, so skipping the handshake lock on the worker thread is safe;
// external callers keep lock + notify so a sleeping worker cannot miss the store.

namespace ninfer::runtime {

inline thread_local bool t_engine_core_worker_thread = false;

class ScopedEngineWorkerThread {
public:
    ScopedEngineWorkerThread() noexcept : previous_(t_engine_core_worker_thread) {
        t_engine_core_worker_thread = true;
    }
    ~ScopedEngineWorkerThread() noexcept { t_engine_core_worker_thread = previous_; }
    ScopedEngineWorkerThread(const ScopedEngineWorkerThread&) = delete;
    ScopedEngineWorkerThread& operator=(const ScopedEngineWorkerThread&) = delete;

private:
    bool previous_;
};

[[nodiscard]] inline bool park_resize_needs_queue_mutex() noexcept {
    return !t_engine_core_worker_thread;
}

} // namespace ninfer::runtime
