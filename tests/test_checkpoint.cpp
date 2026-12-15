// =============================================================================
// test_checkpoint.cpp: tests for log compaction and checkpoints
// =============================================================================
//
// PURPOSE
//   Proves the write-ahead log no longer grows forever when snapshots
//   succeed, without ever losing data:
//     1. LSNs          positions are absolute: they survive compaction and
//                      reopening; the log id never changes.
//     2. COMPACTION    retires exactly the requested records; replaces the
//                      file atomically (a process killed mid-compaction leaves
//                      a complete log); failures leave the log untouched and
//                      usable; the lock follows the new file; stray temp
//                      files are discarded; legacy (header-less) logs work.
//     3. CHECKPOINTS   snapshot first, compaction second: the log stays
//                      bounded with automatic checkpoints and the restored
//                      state is identical; a crash between the two steps is
//                      finished on startup; a failed snapshot retires nothing;
//                      a missing or outdated snapshot next to a compacted log
//                      refuses to start instead of losing records; killing
//                      the process at random moments loses no acknowledged
//                      insert; checkpoints run safely alongside inserts and
//                      searches.

#include <gtest/gtest.h>

#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "vecdb/durable_index.h"
#include "vecdb/portable_random.h"
#include "vecdb/serialization.h"
#include "vecdb/snapshot.h"
#include "vecdb/storage.h"

using namespace vecdb;
namespace fs = std::filesystem;

namespace {

struct TempDir {
    fs::path dir;
    TempDir() {
        const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
        dir = fs::temp_directory_path() /
              ("vecdb_ckpt_" + std::string(info->name()) + "_" + std::to_string(::getpid()));
        fs::remove_all(dir);
        fs::create_directories(dir);
    }
    ~TempDir() { fs::remove_all(dir); }
    std::string wal() const { return (dir / "wal.log").string(); }
    std::string snap() const { return (dir / "snapshot.bin").string(); }
};

const std::size_t kHeader = encoded_size(log_start_record(0, 0));

WalOptions no_sync() { return WalOptions{SyncMode::None}; }

HNSWParams params(std::size_t dim = 16) {
    HNSWParams p;
    p.dim = dim;
    p.M = 12;
    p.ef_construction = 100;
    p.seed = 42;
    return p;
}

// Snapshots on, automatic checkpoints at `auto_bytes` (0 = off).
DurableOptions opts(const TempDir& d, std::uint64_t auto_bytes = 0, SyncMode sync = SyncMode::None) {
    DurableOptions o;
    o.wal.sync = sync;
    o.snapshot_path = d.snap();
    o.checkpoint_log_bytes = auto_bytes;
    return o;
}

std::vector<Vector> random_vectors(std::size_t n, std::size_t dim, unsigned seed) {
    std::mt19937 rng(seed);
    PortableNormal<float> coord;
    std::vector<Vector> out(n, Vector(dim));
    for (auto& v : out)
        for (auto& x : v) x = coord(rng);
    return out;
}

// A record whose id equals the LSN it is expected to get.
Record rec_for(std::uint64_t lsn) { return insert_record(lsn, {static_cast<float>(lsn), 1.f}); }

std::vector<std::vector<NodeId>> graph_snapshot(const HNSWIndex& index) {
    std::vector<std::vector<NodeId>> snap;
    snap.push_back({static_cast<NodeId>(index.max_layer()), index.entry_point().value_or(0)});
    for (NodeId n = 0; n < index.size(); ++n) {
        snap.push_back({static_cast<NodeId>(index.external_id(n))});
        for (int layer = 0; layer <= index.level(n); ++layer) {
            const auto nb = index.neighbors(n, layer);
            snap.emplace_back(nb.begin(), nb.end());
        }
    }
    return snap;
}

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
// 1-2. Log sequence numbers and compaction (WriteAheadLog)
// =============================================================================

TEST(WalCompaction, LsnsStayAbsoluteAcrossCompactionAndReopen) {
    TempDir d;
    std::uint64_t id = 0;
    {
        WriteAheadLog wal(d.wal(), no_sync());
        id = wal.log_id();
        for (std::uint64_t lsn = 0; lsn < 100; ++lsn) wal.append(rec_for(lsn));
        const CompactionResult c = wal.compact(60);
        EXPECT_EQ(c.records_removed, 60u);
        EXPECT_EQ(c.records_kept, 40u);
        EXPECT_LT(c.bytes_after, c.bytes_before);
        EXPECT_EQ(wal.base_lsn(), 60u);
        EXPECT_EQ(wal.record_count(), 40u);
        EXPECT_EQ(wal.end_lsn(), 100u);
        EXPECT_EQ(wal.size_bytes(), fs::file_size(d.wal()));

        const ReadResult r = wal.read_all();
        ASSERT_TRUE(r.clean()) << r.error;
        ASSERT_EQ(r.records.size(), 40u);
        for (std::size_t i = 0; i < 40; ++i) EXPECT_EQ(r.records[i], rec_for(60 + i));

        wal.append(rec_for(100));  // appends continue on the new file
        EXPECT_EQ(wal.end_lsn(), 101u);
    }
    WriteAheadLog wal(d.wal(), no_sync());
    EXPECT_EQ(wal.log_id(), id);  // the same log, compacted
    EXPECT_EQ(wal.base_lsn(), 60u);
    EXPECT_EQ(wal.recovery().records, 41u);
    EXPECT_EQ(wal.end_lsn(), 101u);
    const auto recs = wal.take_recovered_records();
    for (std::size_t i = 0; i < recs.size(); ++i) EXPECT_EQ(recs[i], rec_for(60 + i));
}

TEST(WalCompaction, RangeIsCheckedAndNoOpsChangeNothing) {
    TempDir d;
    WriteAheadLog wal(d.wal(), no_sync());
    for (std::uint64_t lsn = 0; lsn < 10; ++lsn) wal.append(rec_for(lsn));
    wal.compact(4);
    const auto size = wal.size_bytes();
    EXPECT_THROW(wal.compact(3), std::invalid_argument);   // before the log's start
    EXPECT_THROW(wal.compact(11), std::invalid_argument);  // past its end
    const CompactionResult none = wal.compact(4);          // already compacted to here
    EXPECT_EQ(none.records_removed, 0u);
    EXPECT_EQ(wal.size_bytes(), size);
    EXPECT_EQ(wal.stats().compactions, 1u);
    EXPECT_THROW(wal.append(log_start_record(1, 2)), std::invalid_argument);  // headers are the log's job
}

TEST(WalCompaction, RepeatedFullCompactionKeepsTheLogAtItsHeader) {
    // Append, retire everything, repeat: the file never grows, the LSNs do.
    TempDir d;
    WriteAheadLog wal(d.wal(), no_sync());
    std::uint64_t lsn = 0;
    for (int cycle = 0; cycle < 50; ++cycle) {
        for (int i = 0; i < 100; ++i) wal.append(rec_for(lsn++));
        EXPECT_GT(wal.size_bytes(), kHeader);
        wal.compact(wal.end_lsn());
        ASSERT_EQ(fs::file_size(d.wal()), kHeader) << "cycle " << cycle;
    }
    EXPECT_EQ(wal.base_lsn(), 5000u);
    EXPECT_EQ(wal.end_lsn(), 5000u);
}

TEST(WalCompaction, TheLockFollowsTheNewFile) {
    // compact() locks the new file before renaming it into place, so no other
    // writer can open the log at any point.
    TempDir d;
    WriteAheadLog wal(d.wal(), no_sync());
    for (std::uint64_t lsn = 0; lsn < 5; ++lsn) wal.append(rec_for(lsn));
    wal.compact(3);
    EXPECT_THROW(WriteAheadLog(d.wal(), no_sync()), std::runtime_error);
}

TEST(WalCompaction, StrayCompactionFileIsDiscardedOnOpen) {
    TempDir d;
    {
        WriteAheadLog wal(d.wal(), no_sync());
        for (std::uint64_t lsn = 0; lsn < 5; ++lsn) wal.append(rec_for(lsn));
    }
    // A crash mid-compaction leaves a partial temp file; it never became the log.
    std::ofstream(WriteAheadLog::compaction_temp_path(d.wal())) << "partial garbage";
    WriteAheadLog wal(d.wal(), no_sync());
    EXPECT_FALSE(fs::exists(WriteAheadLog::compaction_temp_path(d.wal())));
    EXPECT_EQ(wal.recovery().records, 5u);
}

TEST(WalCompaction, FailedCompactionLeavesTheLogUntouchedAndUsable) {
    // Block the temp file's path with a non-empty directory: creating the
    // new log fails before anything is renamed.
    TempDir d;
    WriteAheadLog wal(d.wal(), no_sync());
    for (std::uint64_t lsn = 0; lsn < 20; ++lsn) wal.append(rec_for(lsn));
    const auto before = wal.read_all().records;
    const fs::path blocker = WriteAheadLog::compaction_temp_path(d.wal());
    fs::create_directories(blocker / "x");
    EXPECT_THROW(wal.compact(10), std::runtime_error);
    EXPECT_FALSE(wal.failed());
    EXPECT_EQ(wal.base_lsn(), 0u);
    EXPECT_EQ(wal.read_all().records, before);
    wal.append(rec_for(20));  // still appendable
    EXPECT_EQ(wal.end_lsn(), 21u);
    fs::remove_all(blocker);
    wal.compact(10);  // and compactable once the obstacle is gone
    EXPECT_EQ(wal.base_lsn(), 10u);
}

TEST(WalCompaction, KilledMidCompactionLeavesACompleteLog) {
    // A child appends and compacts in a loop, reporting each acknowledged
    // LSN; it is killed at varying moments. The log must always reopen
    // cleanly, with consecutive LSNs, and contain every acknowledged record
    // that hadn't been retired.
    for (int round = 0; round < 6; ++round) {
        TempDir d;
        int pipefd[2];
        ASSERT_EQ(::pipe(pipefd), 0);
        const pid_t child = ::fork();
        ASSERT_GE(child, 0);
        if (child == 0) {
            ::close(pipefd[0]);
            try {
                WriteAheadLog wal(d.wal(), WalOptions{SyncMode::Fsync});
                for (std::uint64_t lsn = 0;; ++lsn) {
                    wal.append(rec_for(lsn));
                    if (::write(pipefd[1], &lsn, sizeof lsn) != sizeof lsn) ::_exit(4);
                    if (lsn % 25 == 24) wal.compact(wal.end_lsn() - 10);  // keep the last 10
                }
            } catch (...) {
                ::_exit(3);
            }
        }
        ::close(pipefd[1]);
        const std::uint64_t kill_after = 60 + 47 * static_cast<std::uint64_t>(round);
        std::uint64_t acked = 0;
        bool any = false;
        while (read_exact(pipefd[0], acked)) {
            any = true;
            if (acked >= kill_after) break;
        }
        ::kill(child, SIGKILL);
        int status = 0;
        ::waitpid(child, &status, 0);
        for (std::uint64_t more; read_exact(pipefd[0], more);) acked = more;
        ::close(pipefd[0]);
        ASSERT_TRUE(any) << "status " << status;

        WriteAheadLog wal(d.wal(), no_sync());  // throws if anything is damaged
        ASSERT_GE(wal.end_lsn(), acked + 1) << "round " << round << ": lost acknowledged records";
        ASSERT_LE(wal.base_lsn(), acked + 1);
        const auto recs = wal.take_recovered_records();
        for (std::size_t i = 0; i < recs.size(); ++i) {
            ASSERT_EQ(recs[i], rec_for(wal.base_lsn() + i)) << "round " << round << " record " << i;
        }
    }
}

TEST(WalCompaction, LegacyLogsWithoutAHeaderStillWork) {
    // Logs written before LogStart existed: plain records from byte 0.
    TempDir d;
    std::vector<Record> old;
    for (std::uint64_t lsn = 0; lsn < 8; ++lsn) old.push_back(rec_for(lsn));
    write_records(d.wal(), old);
    WriteAheadLog wal(d.wal(), no_sync());
    EXPECT_TRUE(wal.recovery().legacy);
    EXPECT_EQ(wal.log_id(), 0u);
    EXPECT_EQ(wal.base_lsn(), 0u);
    EXPECT_EQ(wal.take_recovered_records(), old);
    wal.append(rec_for(8));
    wal.compact(5);
    EXPECT_EQ(wal.base_lsn(), 5u);
    const ReadResult r = wal.read_all();
    ASSERT_EQ(r.records.size(), 4u);
    EXPECT_EQ(r.records.front(), rec_for(5));
}

TEST(WalCompaction, HeaderInTheMiddleIsCorruption) {
    TempDir d;
    std::vector<std::uint8_t> bytes = encode_record(log_start_record(9, 0));
    encode_record(rec_for(0), bytes);
    encode_record(log_start_record(9, 1), bytes);
    std::ofstream(d.wal(), std::ios::binary).write(reinterpret_cast<const char*>(bytes.data()),
                                                    static_cast<std::streamsize>(bytes.size()));
    EXPECT_THROW(WriteAheadLog(d.wal(), no_sync()), std::runtime_error);
}

// =============================================================================
// 3. Checkpoints (DurableHNSWIndex)
// =============================================================================

TEST(Checkpoint, ExplicitCheckpointRetiresWhatTheSnapshotCovers) {
    TempDir d;
    const auto data = random_vectors(500, 16, 1);
    DurableHNSWIndex db(params(), d.wal(), opts(d));
    for (VectorId id = 0; id < 400; ++id) db.insert(id, data[id]);
    const auto grown = db.wal().size_bytes();
    const CheckpointResult c = db.checkpoint();
    EXPECT_EQ(c.snapshot.vectors, 400u);
    EXPECT_EQ(c.snapshot.wal_lsn, 400u);
    EXPECT_EQ(c.compaction.records_removed, 400u);
    EXPECT_EQ(c.compaction.bytes_before, grown);
    EXPECT_EQ(db.wal().size_bytes(), kHeader);  // the log is back to just its header
    EXPECT_EQ(db.checkpoint_stats().checkpoints, 1u);
}

TEST(Checkpoint, AutomaticCheckpointsKeepTheLogBoundedAndRestoreIdentically) {
    TempDir d;
    const auto data = random_vectors(3000, 16, 2);
    const std::uint64_t limit = 20'000;  // bytes; each record is ~92
    const std::size_t record = encoded_size(insert_record(0, data[0]));
    std::vector<std::vector<NodeId>> live;
    {
        DurableHNSWIndex db(params(), d.wal(), opts(d, limit));
        std::uint64_t largest = 0;
        for (VectorId id = 0; id < data.size(); ++id) {
            db.insert(id, data[id]);
            largest = std::max(largest, static_cast<std::uint64_t>(fs::file_size(d.wal())));
        }
        // Total logged: ~276 KB; the file never exceeded the limit.
        EXPECT_LT(largest, limit);
        EXPECT_GT(data.size() * record, 10 * limit);
        const CheckpointStats s = db.checkpoint_stats();
        EXPECT_GE(s.automatic, 10u);
        EXPECT_EQ(s.failures, 0u);
        live = graph_snapshot(db.index());
    }
    DurableHNSWIndex db(params(), d.wal(), opts(d, limit));
    EXPECT_TRUE(db.recovery().snapshot_loaded);
    EXPECT_EQ(db.size(), 3000u);
    EXPECT_EQ(db.recovery().snapshot_vectors + db.recovery().inserts_applied, 3000u);
    EXPECT_EQ(graph_snapshot(db.index()), live);
}

TEST(Checkpoint, CrashBetweenSnapshotAndCompactionIsFinishedOnStartup) {
    // Reproduce the state a crash right after step 1 leaves: a durable
    // snapshot covering LSN 500, and a log that still holds those records.
    TempDir d;
    const auto data = random_vectors(600, 16, 3);
    std::vector<std::vector<NodeId>> live;
    {
        DurableHNSWIndex db(params(), d.wal(), opts(d));
        for (VectorId id = 0; id < 500; ++id) db.insert(id, data[id]);
        write_snapshot(d.snap(), db.index().params(), db.index().store(), db.wal().end_lsn(), db.wal().log_id(),
                       SyncMode::None);  // step 1 only
        for (VectorId id = 500; id < 600; ++id) db.insert(id, data[id]);
        live = graph_snapshot(db.index());
    }
    {
        DurableHNSWIndex db(params(), d.wal(), opts(d));
        const ReplayReport& r = db.recovery();
        EXPECT_EQ(r.snapshot_vectors, 500u);
        EXPECT_EQ(r.records_skipped, 500u);  // covered by the snapshot: not replayed
        EXPECT_EQ(r.inserts_applied, 100u);
        EXPECT_TRUE(r.compaction_finished);  // ...and now retired
        EXPECT_EQ(db.wal().base_lsn(), 500u);
        EXPECT_EQ(db.wal().record_count(), 100u);
        EXPECT_EQ(graph_snapshot(db.index()), live);
    }
    DurableHNSWIndex db(params(), d.wal(), opts(d));
    EXPECT_FALSE(db.recovery().compaction_finished);  // nothing left to finish
    EXPECT_EQ(db.size(), 600u);
}

TEST(Checkpoint, FailedSnapshotRetiresNothing) {
    TempDir d;
    const auto data = random_vectors(200, 16, 4);
    {
        DurableHNSWIndex db(params(), d.wal(), opts(d));
        for (VectorId id = 0; id < 100; ++id) db.insert(id, data[id]);
        db.checkpoint();
        for (VectorId id = 100; id < 200; ++id) db.insert(id, data[id]);
        const auto log_before = db.wal().read_all().records;
        // Block the snapshot's temp path so the next save fails.
        fs::create_directories(fs::path(snapshot_temp_path(d.snap())) / "x");
        EXPECT_THROW(db.checkpoint(), std::runtime_error);
        EXPECT_EQ(db.wal().read_all().records, log_before);  // step 2 never ran
        EXPECT_EQ(db.wal().base_lsn(), 100u);
        db.insert(200, data[0]);  // the index keeps working
        fs::remove_all(snapshot_temp_path(d.snap()));
    }
    DurableHNSWIndex db(params(), d.wal(), opts(d));
    EXPECT_EQ(db.size(), 201u);  // old snapshot (100) + log (101)
}

TEST(Checkpoint, MissingSnapshotNextToACompactedLogRefusesToStart) {
    TempDir d;
    const auto data = random_vectors(50, 16, 5);
    {
        DurableHNSWIndex db(params(), d.wal(), opts(d));
        for (VectorId id = 0; id < 50; ++id) db.insert(id, data[id]);
        db.checkpoint();
        db.insert(50, data[0]);
    }
    fs::remove(d.snap());
    try {
        DurableHNSWIndex db(params(), d.wal(), opts(d));
        FAIL() << "started without the snapshot holding 50 retired records";
    } catch (const std::runtime_error& e) {
        EXPECT_NE(std::string(e.what()).find("refusing to start without it"), std::string::npos) << e.what();
    }
    // Same with snapshots switched off.
    EXPECT_THROW(DurableHNSWIndex(params(), d.wal(), no_sync()), std::runtime_error);
}

TEST(Checkpoint, OutdatedSnapshotNextToACompactedLogRefusesToStart) {
    // A snapshot replaced by an OLDER copy (e.g. restored from a backup)
    // would miss the records the newer checkpoint retired from the log.
    TempDir d;
    const auto data = random_vectors(200, 16, 6);
    {
        DurableHNSWIndex db(params(), d.wal(), opts(d));
        for (VectorId id = 0; id < 100; ++id) db.insert(id, data[id]);
        db.checkpoint();
        fs::copy_file(d.snap(), d.snap() + ".old");
        for (VectorId id = 100; id < 200; ++id) db.insert(id, data[id]);
        db.checkpoint();  // log now starts at LSN 200
    }
    fs::rename(d.snap() + ".old", d.snap());
    try {
        DurableHNSWIndex db(params(), d.wal(), opts(d));
        FAIL() << "started from a snapshot older than the log";
    } catch (const std::runtime_error& e) {
        EXPECT_NE(std::string(e.what()).find("records in between are missing"), std::string::npos) << e.what();
    }
}

TEST(Checkpoint, KilledAtRandomMomentsLosesNoAcknowledgedInsert) {
    // Inserts with frequent automatic checkpoints, killed at varying moments:
    // possibly mid-snapshot, between snapshot and compaction, or
    // mid-compaction. Every acknowledged insert must come back.
    const auto data = random_vectors(5000, 16, 7);
    for (int round = 0; round < 5; ++round) {
        TempDir d;
        int pipefd[2];
        ASSERT_EQ(::pipe(pipefd), 0);
        const pid_t child = ::fork();
        ASSERT_GE(child, 0);
        if (child == 0) {
            ::close(pipefd[0]);
            try {
                DurableHNSWIndex db(params(), d.wal(), opts(d, 3000, SyncMode::Fsync));  // checkpoint every ~30 inserts
                for (VectorId id = 0; id < data.size(); ++id) {
                    db.insert(id, data[id]);
                    if (::write(pipefd[1], &id, sizeof id) != sizeof id) ::_exit(4);
                }
            } catch (...) {
                ::_exit(3);
            }
            ::_exit(0);
        }
        ::close(pipefd[1]);
        const VectorId kill_after = 70 + 53 * static_cast<VectorId>(round);
        VectorId acked = 0;
        bool any = false;
        while (read_exact(pipefd[0], acked)) {
            any = true;
            if (acked >= kill_after) break;
        }
        ::kill(child, SIGKILL);
        int status = 0;
        ::waitpid(child, &status, 0);
        for (VectorId more; read_exact(pipefd[0], more);) acked = more;
        ::close(pipefd[0]);
        ASSERT_TRUE(any) << "status " << status;

        DurableHNSWIndex db(params(), d.wal(), opts(d, 3000));
        ASSERT_GE(db.size(), acked + 1) << "round " << round << ": lost acknowledged inserts";
        for (VectorId id = 0; id < db.size(); ++id) ASSERT_TRUE(db.contains(id)) << "round " << round;
        EXPECT_TRUE(db.index().check_invariants().empty());
        EXPECT_LT(db.wal().size_bytes(), 3000u + 200u) << "log left unbounded";
    }
}

TEST(CheckpointConcurrency, CheckpointsDuringInsertsAndSearchesStayConsistent) {
    TempDir d;
    constexpr int kWriters = 3, kPerWriter = 300;
    const auto data = random_vectors(kWriters * kPerWriter, 16, 8);
    std::vector<std::vector<NodeId>> live;
    {
        DurableHNSWIndex db(params(), d.wal(), opts(d, 8000));  // automatic ones too
        std::atomic<bool> done{false};
        std::thread checkpointer([&] {
            while (!done) {
                const CheckpointResult c = db.checkpoint();
                EXPECT_EQ(c.snapshot.vectors, c.snapshot.wal_lsn);
            }
        });
        std::thread reader([&] {
            const auto q = random_vectors(1, 16, 9)[0];
            while (!done) db.search(q, 5);
        });
        std::vector<std::thread> writers;
        for (int w = 0; w < kWriters; ++w) {
            writers.emplace_back([&, w] {
                for (int i = 0; i < kPerWriter; ++i) {
                    const auto id = static_cast<VectorId>(w * kPerWriter + i);
                    db.insert(id, data[id]);
                }
            });
        }
        for (auto& t : writers) t.join();
        done = true;
        checkpointer.join();
        reader.join();
        EXPECT_EQ(db.checkpoint_stats().failures, 0u);
        live = graph_snapshot(db.index());
    }
    DurableHNSWIndex db(params(), d.wal(), opts(d, 8000));
    EXPECT_EQ(db.size(), data.size());
    EXPECT_EQ(graph_snapshot(db.index()), live);
}
