// =============================================================================
// test_shared_mutex.cpp: tests for WriterPreferringSharedMutex
// =============================================================================
//
// PURPOSE
//   Proves the reader/writer lock in shared_mutex.h
//     1. is a correct lock: writers exclude everyone, readers share;
//     2. never starves a writer, however readers keep arriving (bug 17:
//        on Linux, std::shared_mutex let overlapping readers lock out
//        inserts forever, hanging two concurrency tests in CI);
//   and that DurableHNSWIndex inserts make progress under a constant search
//   load.
//
//   The starvation tests bound the writer's wait with a watchdog, so a
//   regression FAILS in seconds instead of hanging the test run. All suite
//   names contain "Concurren" so the ThreadSanitizer CI job runs them.

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <filesystem>
#include <future>
#include <mutex>
#include <random>
#include <shared_mutex>
#include <thread>
#include <vector>

#include "vecdb/durable_index.h"
#include "vecdb/shared_mutex.h"

using namespace vecdb;
using namespace std::chrono_literals;
namespace fs = std::filesystem;

namespace {

// How long a writer may wait before the test calls it starvation. Normal
// waits are a few milliseconds; the margin covers slow sanitizer builds.
constexpr auto kStarvationLimit = 20s;

}  // namespace

TEST(SharedMutexConcurrency, WritersExcludeEveryoneReadersShare) {
    // Writers bump two counters that must always be equal; readers check
    // they are, and count how many readers are inside at once. Any broken
    // exclusion shows up as a mismatch (and as a data race under TSan).
    WriterPreferringSharedMutex m;
    long a = 0, b = 0;  // guarded by m: written only under the exclusive lock
    std::atomic<int> readers_inside{0}, max_readers{0};
    std::atomic<bool> mismatch{false}, writer_saw_reader{false};

    std::vector<std::thread> threads;
    for (int w = 0; w < 3; ++w) {
        threads.emplace_back([&] {
            for (int i = 0; i < 2000; ++i) {
                std::unique_lock lock(m);
                if (readers_inside.load() != 0) writer_saw_reader = true;
                ++a;
                ++b;
            }
        });
    }
    for (int r = 0; r < 4; ++r) {
        threads.emplace_back([&] {
            for (int i = 0; i < 2000; ++i) {
                std::shared_lock lock(m);
                const int inside = ++readers_inside;
                int seen = max_readers.load();
                while (inside > seen && !max_readers.compare_exchange_weak(seen, inside)) {
                }
                if (a != b) mismatch = true;
                --readers_inside;
            }
        });
    }
    for (auto& t : threads) t.join();
    EXPECT_FALSE(mismatch);
    EXPECT_FALSE(writer_saw_reader);
    EXPECT_EQ(a, 3 * 2000);
    EXPECT_EQ(b, 3 * 2000);
}

TEST(SharedMutexConcurrency, TryLockRespectsHolders) {
    WriterPreferringSharedMutex m;
    {
        std::shared_lock reader(m);
        EXPECT_FALSE(m.try_lock());       // a reader is inside
        EXPECT_TRUE(m.try_lock_shared());  // readers share
        m.unlock_shared();
    }
    {
        std::unique_lock writer(m);
        // From another thread (try_lock on the owning thread would be misuse).
        std::thread([&] {
            EXPECT_FALSE(m.try_lock());
            EXPECT_FALSE(m.try_lock_shared());
        }).join();
    }
    EXPECT_TRUE(m.try_lock());
    m.unlock();
}

TEST(SharedMutexConcurrency, WriterIsNotStarvedByOverlappingReaders) {
    // Two readers take turns so that, at almost every moment, at least one
    // holds the lock: the pattern that starved writers on Linux. A writer
    // must still get in quickly.
    WriterPreferringSharedMutex m;
    std::atomic<bool> stop{false};
    auto reader = [&] {
        while (!stop) {
            std::shared_lock lock(m);
            std::this_thread::sleep_for(2ms);  // hold long enough to overlap the other reader
        }
    };
    std::thread r1(reader);
    std::this_thread::sleep_for(1ms);
    std::thread r2(reader);
    std::this_thread::sleep_for(20ms);  // the readers are now overlapping continuously

    for (int i = 0; i < 20; ++i) {
        auto got = std::async(std::launch::async, [&] {
            std::unique_lock lock(m);
            return true;
        });
        if (got.wait_for(kStarvationLimit) != std::future_status::ready) {
            stop = true;  // let the readers finish so the writer (and test) can end
            got.wait();
            r1.join();
            r2.join();
            FAIL() << "writer starved by readers on attempt " << i;
        }
    }
    stop = true;
    r1.join();
    r2.join();
}

TEST(DurableIndexConcurrency, InsertsMakeProgressUnderConstantSearchLoad) {
    // The production form of bug 17: searches in tight loops on two threads
    // must not block inserts.
    const fs::path dir = fs::temp_directory_path() / ("vecdb_rwlock_" + std::to_string(::getpid()));
    fs::remove_all(dir);
    fs::create_directories(dir);
    {
        HNSWParams p;
        p.dim = 16;
        p.M = 12;
        p.seed = 3;
        DurableHNSWIndex db(p, (dir / "wal.log").string(), WalOptions{SyncMode::None});
        std::mt19937 rng(5);
        std::normal_distribution<float> coord;
        auto vec = [&] {
            Vector v(16);
            for (auto& x : v) x = coord(rng);
            return v;
        };
        for (VectorId id = 0; id < 200; ++id) db.insert(id, vec());

        std::atomic<bool> stop{false};
        const Vector q = vec();
        auto searcher = [&] {
            while (!stop) db.search(q, 10);
        };
        std::thread s1(searcher), s2(searcher);

        std::vector<Vector> more;
        for (int i = 0; i < 100; ++i) more.push_back(vec());
        auto inserts = std::async(std::launch::async, [&] {
            for (VectorId id = 200; id < 300; ++id) db.insert(id, more[id - 200]);
        });
        const bool finished = inserts.wait_for(kStarvationLimit * 3) == std::future_status::ready;
        stop = true;
        inserts.wait();
        s1.join();
        s2.join();
        EXPECT_TRUE(finished) << "inserts starved by concurrent searches";
        EXPECT_EQ(db.size(), 300u);
    }
    fs::remove_all(dir);
}
