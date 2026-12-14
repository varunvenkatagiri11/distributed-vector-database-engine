// =============================================================================
// thread_pool.cpp: implementation of ThreadPool (see thread_pool.h)
// =============================================================================
//
// PURPOSE
//   The classic mutex + condition-variable work queue. Each worker loops:
//   sleep until there is a task (or shutdown), take one task under the lock,
//   run it WITHOUT the lock held, repeat.

#include "vecdb/thread_pool.h"

namespace vecdb {

ThreadPool::ThreadPool(std::size_t n) {
    if (n == 0) n = 1;  // hardware_concurrency() returns 0 when it can't tell
    for (std::size_t i = 0; i < n; ++i) {
        workers_.emplace_back([this] {
            for (;;) {
                std::function<void()> task;
                {
                    std::unique_lock lock(mu_);
                    // Sleep until there is work or we are shutting down. The
                    // predicate form re-checks after every wake-up, which
                    // handles spurious wake-ups correctly.
                    cv_.wait(lock, [this] { return stop_ || !tasks_.empty(); });

                    // Exit only once the queue is drained: shutdown finishes
                    // all submitted work rather than discarding it.
                    if (stop_ && tasks_.empty()) return;

                    task = std::move(tasks_.front());
                    tasks_.pop();
                }
                // Run outside the lock, so other workers can take tasks and
                // callers can submit while this task runs.
                task();
            }
        });
    }
}

ThreadPool::~ThreadPool() {
    {
        std::lock_guard lock(mu_);
        stop_ = true;
    }
    cv_.notify_all();  // wake every sleeping worker so each sees stop_
    for (auto& w : workers_) w.join();
}

void ThreadPool::submit(std::function<void()> task) {
    {
        std::lock_guard lock(mu_);
        tasks_.push(std::move(task));
    }
    // Notify after unlocking, so the woken worker doesn't immediately block
    // on the mutex we still hold.
    cv_.notify_one();
}

}  // namespace vecdb
