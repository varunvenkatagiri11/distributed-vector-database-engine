// =============================================================================
// test_wal.cpp: tests for the write-ahead log (WriteAheadLog, storage.h)
// =============================================================================
//
// PURPOSE
//   Proves the log keeps every acknowledged record, in order, through
//   repeated insertions, reopen cycles, crashes and failures:
//     1. REPEATED INSERTIONS  10,000 appends read back exactly; many reopen
//                             cycles; the same id logged repeatedly.
//     2. SYNC                 when syncs happen under each SyncMode; one
//                             sync per batch (group commit).
//     3. RECOVERY             a torn last record (crash mid-append) is trimmed
//                             at every possible cut point and appending
//                             resumes cleanly; corruption refuses to open and
//                             leaves the file untouched.
//     4. CRASHES & FAILURES   a process killed with SIGKILL loses no
//                             acknowledged append; a write that fails (file
//                             size limit) is rolled back, leaving only
//                             complete records.
//     5. CONCURRENCY          threads appending at once never interleave
//                             bytes; a second writer is locked out.
//
//   What a test cannot do is pull the power cord: that fsync really reaches
//   the platter is the operating system's promise. These tests check that we
//   call it at the right moments (stats().syncs) and handle everything else.

#include <gtest/gtest.h>

#include <signal.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "vecdb/portable_random.h"
#include "vecdb/serialization.h"
#include "vecdb/storage.h"

using namespace vecdb;
namespace fs = std::filesystem;

namespace {

// A unique, initially absent file path for the running test, deleted at the
// end. Includes the process id because ctest runs tests in parallel.
struct TempLog {
    fs::path path;
    TempLog() {
        const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
        path = fs::temp_directory_path() /
               ("vecdb_wal_" + std::string(info->name()) + "_" + std::to_string(::getpid()) + ".log");
        fs::remove(path);
    }
    ~TempLog() { fs::remove(path); }
    std::string str() const { return path.string(); }
};

WalOptions no_sync() { return WalOptions{SyncMode::None}; }

// Every log starts with a LogStart header record (log id + base LSN).
const std::size_t kHeader = encoded_size(log_start_record(0, 0));

// Deterministic vector for an id, so a reader can check any record on its own.
Vector vector_for(VectorId id, std::size_t dim = 16) {
    Vector v(dim);
    for (std::size_t j = 0; j < dim; ++j) v[j] = static_cast<float>(id) * 0.5f + static_cast<float>(j);
    return v;
}

std::vector<std::uint8_t> file_bytes(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

void write_bytes(const fs::path& p, const std::vector<std::uint8_t>& bytes) {
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
}

// Reads exactly sizeof(T) bytes from a pipe; false at end of stream.
template <typename T>
bool read_exact(int fd, T& value) {
    auto* p = reinterpret_cast<char*>(&value);
    std::size_t got = 0;
    while (got < sizeof(T)) {
        const ssize_t n = ::read(fd, p + got, sizeof(T) - got);
        if (n == 0) return false;
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        got += static_cast<std::size_t>(n);
    }
    return true;
}

}  // namespace

// =============================================================================
// 1. Repeated insertions
// =============================================================================

TEST(WalBasics, NewLogIsCreatedEmptyAndSyncsByDefault) {
    TempLog file;
    WriteAheadLog wal(file.str());
    EXPECT_TRUE(wal.recovery().created);
    EXPECT_EQ(wal.size_bytes(), kHeader);        // just the header
    EXPECT_NE(wal.log_id(), 0u);                 // a fresh random id
    EXPECT_EQ(wal.base_lsn(), 0u);
    EXPECT_EQ(wal.end_lsn(), 0u);
    EXPECT_EQ(wal.sync_mode(), SyncMode::Full);  // durable unless told otherwise
    EXPECT_TRUE(fs::exists(file.path));          // created eagerly, on open

    wal.append_insert(7, {1.f, 2.f});
    EXPECT_EQ(wal.stats().syncs, 1u);  // synced before append returned
    EXPECT_EQ(wal.size_bytes(), fs::file_size(file.path));
    EXPECT_EQ(wal.read_all().records, std::vector<Record>{insert_record(7, {1.f, 2.f})});
}

TEST(WalRepeatedInsertions, TenThousandAppendsReadBackExactly) {
    TempLog file;
    std::mt19937 rng(3);
    PortableNormal<float> coord;
    std::vector<Record> expected;
    {
        WriteAheadLog wal(file.str(), no_sync());
        for (VectorId id = 0; id < 10'000; ++id) {
            Vector v(128);
            for (auto& x : v) x = coord(rng);
            wal.append_insert(id, v);
            expected.push_back(insert_record(id, std::move(v)));
        }
        const WalStats s = wal.stats();
        EXPECT_EQ(s.appends, 10'000u);
        EXPECT_EQ(s.records, 10'000u);
        EXPECT_EQ(s.syncs, 0u);  // SyncMode::None
        const std::uint64_t record_size = encoded_size(expected[0]);
        EXPECT_EQ(s.bytes_written, 10'000u * record_size);
        EXPECT_EQ(wal.size_bytes(), fs::file_size(file.path));

        const ReadResult r = wal.read_all();
        EXPECT_TRUE(r.clean()) << r.error;
        EXPECT_EQ(r.records, expected);
    }
    // Reopening finds all of them and nothing to repair.
    WriteAheadLog reopened(file.str(), no_sync());
    EXPECT_FALSE(reopened.recovery().created);
    EXPECT_EQ(reopened.recovery().records, 10'000u);
    EXPECT_EQ(reopened.recovery().truncated_bytes, 0u);
    EXPECT_EQ(reopened.take_recovered_records(), expected);
    EXPECT_TRUE(reopened.take_recovered_records().empty());  // handed over only once
}

TEST(WalRepeatedInsertions, ReopenAndAppendCyclesKeepEverythingInOrder) {
    TempLog file;
    constexpr int kCycles = 20, kPerCycle = 100;
    for (int cycle = 0; cycle < kCycles; ++cycle) {
        WriteAheadLog wal(file.str(), no_sync());
        ASSERT_EQ(wal.recovery().records, static_cast<std::size_t>(cycle * kPerCycle)) << "cycle " << cycle;
        for (int i = 0; i < kPerCycle; ++i) {
            const VectorId id = static_cast<VectorId>(cycle * kPerCycle + i);
            wal.append_insert(id, vector_for(id));
        }
    }
    const ReadResult r = WriteAheadLog::read(file.str());
    EXPECT_TRUE(r.clean()) << r.error;
    ASSERT_EQ(r.records.size(), static_cast<std::size_t>(kCycles * kPerCycle));
    for (std::size_t i = 0; i < r.records.size(); ++i) {
        EXPECT_EQ(r.records[i], insert_record(i, vector_for(i))) << "record " << i;
    }
}

TEST(WalRepeatedInsertions, TheSameIdIsLoggedEveryTime) {
    // The log records operations, it doesn't judge them: deciding what a
    // repeated id means is the index's job at replay (durable_index.h).
    TempLog file;
    WriteAheadLog wal(file.str(), no_sync());
    const std::vector<Record> ops = {insert_record(5, {1.f}), insert_record(5, {1.f}), insert_record(5, {2.f}),
                                     delete_record(5), insert_record(5, {3.f})};
    for (const Record& r : ops) wal.append(r);
    EXPECT_EQ(wal.read_all().records, ops);
}

TEST(WalBasics, InvalidRecordWritesNothing) {
    TempLog file;
    WriteAheadLog wal(file.str());
    EXPECT_THROW(wal.append_insert(1, {}), std::invalid_argument);
    EXPECT_EQ(wal.size_bytes(), kHeader);
    EXPECT_EQ(fs::file_size(file.path), kHeader);
    EXPECT_EQ(wal.stats().appends, 0u);
    EXPECT_EQ(wal.stats().syncs, 0u);
    EXPECT_FALSE(wal.failed());  // validation errors don't break the log
}

TEST(WalBasics, MissingDirectoryThrows) {
    EXPECT_THROW(WriteAheadLog("/nonexistent/dir/vecdb.log"), std::runtime_error);
}

// =============================================================================
// 2. Sync behavior
// =============================================================================

TEST(WalSync, EachModeSyncsWhenItPromises) {
    {
        TempLog file;
        WriteAheadLog wal(file.str(), WalOptions{SyncMode::None});
        for (int i = 0; i < 10; ++i) wal.append_delete(i);
        EXPECT_EQ(wal.stats().syncs, 0u);
        wal.sync();  // explicit sync still works
        EXPECT_EQ(wal.stats().syncs, 1u);
    }
    for (SyncMode mode : {SyncMode::Fsync, SyncMode::Full}) {
        TempLog file;
        WriteAheadLog wal(file.str(), WalOptions{mode});
        for (int i = 0; i < 5; ++i) wal.append_delete(i);
        EXPECT_EQ(wal.stats().syncs, 5u) << "one sync per append";
    }
}

TEST(WalSync, BatchIsOneWriteAndOneSync) {
    TempLog file;
    WriteAheadLog wal(file.str(), WalOptions{SyncMode::Fsync});
    std::vector<Record> batch;
    for (VectorId id = 0; id < 500; ++id) batch.push_back(insert_record(id, vector_for(id)));
    wal.append_batch(batch);
    EXPECT_EQ(wal.stats().appends, 1u);
    EXPECT_EQ(wal.stats().records, 500u);
    EXPECT_EQ(wal.stats().syncs, 1u);  // group commit: the sync cost is shared
    EXPECT_EQ(wal.read_all().records, batch);

    wal.append_batch({});  // empty batch: no write, no sync
    EXPECT_EQ(wal.stats().syncs, 1u);

    // One bad record: the whole batch is refused and nothing is written.
    const std::uint64_t before = wal.size_bytes();
    const std::vector<Record> bad = {insert_record(1000, {1.f}), insert_record(1001, {})};
    EXPECT_THROW(wal.append_batch(bad), std::invalid_argument);
    EXPECT_EQ(wal.size_bytes(), before);
    EXPECT_EQ(fs::file_size(file.path), before);
}

// =============================================================================
// 3. Recovery on open
// =============================================================================

TEST(WalRecovery, TornTailIsTrimmedAtEveryCutPoint) {
    // Build a 3-record log once, then simulate a crash at every byte of the
    // last record: reopening must keep the first two, trim the rest, and let
    // new appends follow cleanly.
    TempLog file;
    const std::vector<Record> records = {insert_record(1, vector_for(1)), delete_record(1),
                                         insert_record(2, vector_for(2))};
    {
        WriteAheadLog wal(file.str(), no_sync());
        for (const Record& r : records) wal.append(r);
    }
    const std::vector<std::uint8_t> full = file_bytes(file.path);
    const std::size_t two = full.size() - encoded_size(records[2]);  // end of record 2

    for (std::size_t cut = two; cut < full.size(); ++cut) {
        write_bytes(file.path, std::vector<std::uint8_t>(full.begin(), full.begin() + static_cast<long>(cut)));
        WriteAheadLog wal(file.str(), no_sync());
        EXPECT_EQ(wal.recovery().records, 2u) << "cut " << cut;
        EXPECT_EQ(wal.recovery().valid_bytes, two) << "cut " << cut;
        EXPECT_EQ(wal.recovery().truncated_bytes, cut - two) << "cut " << cut;
        EXPECT_EQ(fs::file_size(file.path), two) << "torn bytes removed from disk, cut " << cut;

        wal.append_insert(3, vector_for(3));
        const ReadResult r = wal.read_all();
        EXPECT_TRUE(r.clean()) << "cut " << cut << ": " << r.error;
        EXPECT_EQ(r.records, (std::vector<Record>{records[0], records[1], insert_record(3, vector_for(3))}))
            << "cut " << cut;
    }
}

TEST(WalRecovery, CorruptLogRefusesToOpenAndIsLeftUntouched) {
    TempLog file;
    {
        WriteAheadLog wal(file.str(), no_sync());
        for (VectorId id = 0; id < 3; ++id) wal.append_insert(id, vector_for(id));
    }
    std::vector<std::uint8_t> bytes = file_bytes(file.path);
    const std::size_t second = encoded_size(insert_record(0, vector_for(0)));
    bytes[kHeader + second + 30] ^= 0x01;  // one flipped bit inside record 2's vector
    write_bytes(file.path, bytes);

    try {
        WriteAheadLog wal(file.str(), no_sync());
        FAIL() << "opened a corrupt log";
    } catch (const std::runtime_error& e) {
        EXPECT_NE(std::string(e.what()).find("corrupt"), std::string::npos) << e.what();
        EXPECT_NE(std::string(e.what()).find("checksum mismatch"), std::string::npos) << e.what();
    }
    EXPECT_EQ(file_bytes(file.path), bytes);  // nothing trimmed or overwritten

    // It can still be inspected read-only: the record before the damage is there.
    const ReadResult r = WriteAheadLog::read(file.str());
    EXPECT_EQ(r.records.size(), 1u);
    EXPECT_FALSE(r.error.empty());
}

TEST(WalRecovery, ReadingAMissingLogIsEmpty) {
    const ReadResult r = WriteAheadLog::read("/nonexistent/vecdb.log");
    EXPECT_TRUE(r.clean());
    EXPECT_TRUE(r.records.empty());
}

// =============================================================================
// 4. Crashes and failures (child processes)
// =============================================================================

TEST(WalCrash, KilledProcessKeepsEveryAcknowledgedAppend) {
    // A child appends forever, reporting each id over a pipe only AFTER its
    // append returned (= acknowledged). The parent kills it with SIGKILL (no
    // cleanup, no destructors) at a few different moments, then reopens the
    // log: every acknowledged id must be there, in order, with its vector.
    for (int round = 0; round < 3; ++round) {
        TempLog file;
        int pipefd[2];
        ASSERT_EQ(::pipe(pipefd), 0);
        const pid_t child = ::fork();
        ASSERT_GE(child, 0);
        if (child == 0) {
            ::close(pipefd[0]);
            try {
                WriteAheadLog wal(file.str(), WalOptions{SyncMode::Fsync});
                for (VectorId id = 0;; ++id) {
                    wal.append_insert(id, vector_for(id, 64));
                    if (::write(pipefd[1], &id, sizeof id) != sizeof id) ::_exit(4);
                }
            } catch (...) {
                ::_exit(3);
            }
        }
        ::close(pipefd[1]);

        const VectorId kill_after = 40 + 60 * static_cast<VectorId>(round);
        VectorId acked = 0;
        bool any = false;
        while (read_exact(pipefd[0], acked)) {
            any = true;
            if (acked >= kill_after) break;
        }
        ::kill(child, SIGKILL);
        int status = 0;
        ::waitpid(child, &status, 0);
        // Acknowledgments already in the pipe count too.
        for (VectorId more; read_exact(pipefd[0], more);) acked = more;
        ::close(pipefd[0]);
        ASSERT_TRUE(any) << "child never acknowledged an append (exit status " << status << ")";

        WriteAheadLog wal(file.str(), no_sync());
        const std::vector<Record> got = wal.take_recovered_records();
        ASSERT_GE(got.size(), acked + 1) << "round " << round << ": lost acknowledged appends";
        for (std::size_t i = 0; i < got.size(); ++i) {
            ASSERT_EQ(got[i], insert_record(i, vector_for(i, 64))) << "round " << round << ", record " << i;
        }
    }
}

TEST(WalCrash, FailedWriteIsRolledBackAndTheLogStaysUsable) {
    // In a child process, cap the file size (RLIMIT_FSIZE) at 3.5 records:
    // the 4th append fails partway through its write. The log must cut off
    // the partial bytes, throw, stay usable, and accept a smaller record that
    // still fits. Results come back as the child's exit code.
    TempLog file;
    const std::size_t rec = encoded_size(insert_record(0, vector_for(0, 32)));
    const pid_t child = ::fork();
    ASSERT_GE(child, 0);
    if (child == 0) {
        int code = 0;
        try {
            ::signal(SIGXFSZ, SIG_IGN);  // get EFBIG from write() instead of being killed
            const rlim_t limit = static_cast<rlim_t>(kHeader + 3 * rec + rec / 2);
            rlimit rl{limit, limit};
            if (::setrlimit(RLIMIT_FSIZE, &rl) != 0) ::_exit(90);

            WriteAheadLog wal(file.str(), no_sync());
            for (VectorId id = 0; id < 3; ++id) wal.append_insert(id, vector_for(id, 32));
            bool threw = false;
            try {
                wal.append_insert(3, vector_for(3, 32));
            } catch (const std::runtime_error&) {
                threw = true;
            }
            if (!threw) code |= 1;                         // the over-limit append must fail
            if (wal.failed()) code |= 2;                   // ...without breaking the log
            if (wal.size_bytes() != kHeader + 3 * rec) code |= 4;    // ...or counting the failed bytes
            if (fs::file_size(file.path) != kHeader + 3 * rec) code |= 8;  // partial bytes rolled back
            wal.append_delete(42);                         // a small record still fits
            const ReadResult r = wal.read_all();
            if (!r.clean() || r.records.size() != 4) code |= 16;
        } catch (...) {
            code |= 64;
        }
        ::_exit(code);
    }
    int status = 0;
    ASSERT_EQ(::waitpid(child, &status, 0), child);
    ASSERT_TRUE(WIFEXITED(status)) << "child crashed";
    EXPECT_EQ(WEXITSTATUS(status), 0) << "failure bits (see the test): " << WEXITSTATUS(status);
}

// =============================================================================
// 5. Concurrency and locking
// =============================================================================

TEST(WalConcurrency, ThreadsAppendingTogetherNeverInterleave) {
    TempLog file;
    constexpr int kThreads = 8, kPerThread = 500;
    {
        WriteAheadLog wal(file.str(), no_sync());
        std::vector<std::thread> threads;
        for (int t = 0; t < kThreads; ++t) {
            threads.emplace_back([&, t] {
                for (int i = 0; i < kPerThread; ++i) {
                    const VectorId id = static_cast<VectorId>(t) * 1'000'000 + static_cast<VectorId>(i);
                    // Different sizes per thread make any interleaving visible.
                    wal.append_insert(id, vector_for(id, 1 + static_cast<std::size_t>(t) * 7));
                }
            });
        }
        for (auto& th : threads) th.join();
        EXPECT_EQ(wal.stats().records, static_cast<std::uint64_t>(kThreads * kPerThread));
    }
    const ReadResult r = WriteAheadLog::read(file.str());
    ASSERT_TRUE(r.clean()) << r.error;
    ASSERT_EQ(r.records.size(), static_cast<std::size_t>(kThreads * kPerThread));
    std::vector<int> next(kThreads, 0);  // each thread's records appear in its own order
    for (const Record& rec : r.records) {
        const int t = static_cast<int>(rec.id / 1'000'000);
        ASSERT_LT(t, kThreads);
        EXPECT_EQ(rec.id % 1'000'000, static_cast<VectorId>(next[t]++));
        EXPECT_EQ(rec, insert_record(rec.id, vector_for(rec.id, 1 + static_cast<std::size_t>(t) * 7)));
    }
}

TEST(WalConcurrency, SecondWriterIsLockedOutUntilTheFirstCloses) {
    TempLog file;
    {
        WriteAheadLog first(file.str(), no_sync());
        first.append_delete(1);
        try {
            WriteAheadLog second(file.str(), no_sync());
            FAIL() << "two writers opened the same log";
        } catch (const std::runtime_error& e) {
            EXPECT_NE(std::string(e.what()).find("already open"), std::string::npos) << e.what();
        }
        first.append_delete(2);  // the failed open didn't disturb the owner
    }
    WriteAheadLog again(file.str(), no_sync());  // lock released on close
    EXPECT_EQ(again.recovery().records, 2u);
}
