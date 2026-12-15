// =============================================================================
// shared_mutex.h: a reader/writer lock where a waiting writer goes first
// =============================================================================
//
// PURPOSE
//   DurableHNSWIndex lets many searches (and snapshot saves) run at once
//   under a SHARED lock, while each insert takes it EXCLUSIVELY. That only
//   works if an insert can actually get the lock while searches keep coming.
//   This lock guarantees it on every platform: once a writer is waiting, new
//   readers wait behind it; the readers already inside finish, the writer
//   runs, then readers continue.
//
// WHY NOT std::shared_mutex (bug 17)
//   The C++ standard leaves the policy open, and the platforms differ:
//     * macOS (libc++): writer-preferring, as here;
//     * Linux (libstdc++ on glibc): built on pthread_rwlock with glibc's
//       default "prefer readers" policy: a new reader gets in whenever any
//       reader already holds the lock, even with a writer waiting.
//   With two threads that keep taking the shared lock (a search loop and a
//   snapshot loop) their holds overlap, the lock is never free, and on
//   Linux an insert waits forever. That hung two concurrency tests in CI
//   (25-minute timeouts under ThreadSanitizer) while they passed in about a
//   second on macOS, and in production a steady search load could block
//   inserts indefinitely.
//
// HOW IT WORKS (Howard Hinnant's two-gate design, the one libc++ uses)
//   One integer `state_` holds a "writer entered" bit and a reader count,
//   guarded by a plain mutex:
//     gate 1  everyone passes it to enter; it is closed while a writer has
//             entered (bit set), so new readers and other writers wait here;
//     gate 2  a writer that has passed gate 1 waits here until the readers
//             already inside have all left.
//   So a writer waits at most for the readers that were inside when it
//   arrived, never for readers that came later.
//
// TRADE-OFF
//   A steady stream of WRITERS can delay readers instead; for this database
//   that is the right side to favor (inserts are rarer than searches and
//   must not starve), and each insert holds the lock only briefly.
//
// USAGE
//   A drop-in for std::shared_mutex (meets SharedMutex): use it with
//   std::unique_lock / std::shared_lock / std::lock_guard. Not recursive:
//   a thread must not take it twice, shared or exclusive.

#pragma once

#include <condition_variable>
#include <limits>
#include <mutex>

namespace vecdb {

class WriterPreferringSharedMutex {
public:
    WriterPreferringSharedMutex() = default;
    WriterPreferringSharedMutex(const WriterPreferringSharedMutex&) = delete;
    WriterPreferringSharedMutex& operator=(const WriterPreferringSharedMutex&) = delete;

    // ---- Exclusive (writer) -------------------------------------------------------------

    void lock() {
        std::unique_lock lk(mutex_);
        // Gate 1: wait for any other writer, then announce ourselves. From
        // here on, new readers queue up behind us.
        gate1_.wait(lk, [this] { return (state_ & kWriterEntered) == 0; });
        state_ |= kWriterEntered;
        // Gate 2: wait for the readers that were already inside to leave.
        gate2_.wait(lk, [this] { return (state_ & kReaderMask) == 0; });
    }

    bool try_lock() {
        std::lock_guard lk(mutex_);
        if (state_ != 0) return false;
        state_ = kWriterEntered;
        return true;
    }

    void unlock() {
        {
            std::lock_guard lk(mutex_);
            state_ = 0;
        }
        gate1_.notify_all();  // readers and writers queued at gate 1 may proceed
    }

    // ---- Shared (reader) ----------------------------------------------------------------

    void lock_shared() {
        std::unique_lock lk(mutex_);
        // Wait while a writer has entered (that is the "writer goes first"
        // rule), or in the practically impossible case the count is full.
        gate1_.wait(lk, [this] { return (state_ & kWriterEntered) == 0 && (state_ & kReaderMask) != kReaderMask; });
        ++state_;
    }

    bool try_lock_shared() {
        std::lock_guard lk(mutex_);
        if ((state_ & kWriterEntered) != 0 || (state_ & kReaderMask) == kReaderMask) return false;
        ++state_;
        return true;
    }

    void unlock_shared() {
        std::lock_guard lk(mutex_);
        const unsigned readers = (state_ & kReaderMask) - 1;
        state_ = (state_ & kWriterEntered) | readers;
        if ((state_ & kWriterEntered) != 0) {
            // A writer is waiting at gate 2 for the last reader to leave.
            if (readers == 0) gate2_.notify_one();
        } else if (readers == kReaderMask - 1) {
            // The count was full: one reader waiting at gate 1 may now enter.
            gate1_.notify_one();
        }
    }

private:
    static constexpr unsigned kWriterEntered = 1u << (std::numeric_limits<unsigned>::digits - 1);  // top bit
    static constexpr unsigned kReaderMask = ~kWriterEntered;                                       // the rest: reader count

    std::mutex mutex_;              // guards state_
    std::condition_variable gate1_;  // entry gate: closed while a writer has entered
    std::condition_variable gate2_;  // a writer waits here for readers already inside
    unsigned state_ = 0;
};

}  // namespace vecdb
