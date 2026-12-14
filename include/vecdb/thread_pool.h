// =============================================================================
// thread_pool.h: fixed-size pool of worker threads
// =============================================================================
//
// PURPOSE
//   Runs many small tasks on a fixed set of long-lived threads, instead of
//   creating a thread per task (which costs tens of microseconds each and
//   can oversubscribe the CPU). Callers submit() work; idle workers pick it
//   up in FIFO order.
//
// HOW IT FITS (planned)
//   The storage node will use it to serve concurrent search requests and to
//   search several shards in parallel; the coordinator to fan a query out to
//   many nodes at once. Not wired into the engine yet.
//
// SEMANTICS
//   * Tasks run in submission order (FIFO), possibly in parallel.
//   * The destructor finishes EVERY task already submitted, then joins all
//     workers: no task is silently dropped on shutdown.
//   * A task that throws terminates the program (std::function called from a
//     thread with no handler). Tasks should catch their own exceptions.
//   * submit() itself is thread-safe and may be called from any thread,
//     including from inside a task.

#pragma once

#include <condition_variable>
#include <functional>
#include <mutex>
#include <queue>
#include <thread>
#include <vector>

namespace vecdb {

class ThreadPool {
public:
    // Starts `n` worker threads (default: one per hardware thread). n == 0,
    // which hardware_concurrency() may return when unknown, is treated as 1.
    explicit ThreadPool(std::size_t n = std::thread::hardware_concurrency());

    // Runs every pending task to completion, then stops and joins all workers.
    ~ThreadPool();

    // Queues `task` to run on some worker thread. Returns immediately.
    void submit(std::function<void()> task);

private:
    std::vector<std::thread> workers_;         // the threads, started in the constructor
    std::queue<std::function<void()>> tasks_;  // pending work, FIFO
    std::mutex mu_;                            // guards tasks_ and stop_
    std::condition_variable cv_;               // wakes workers when work or stop arrives
    bool stop_ = false;                        // set once, by the destructor
};

}  // namespace vecdb
