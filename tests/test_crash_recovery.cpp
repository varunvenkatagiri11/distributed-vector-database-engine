// =============================================================================
// test_crash_recovery.cpp: crash recovery and corruption tests
// =============================================================================
//
// PURPOSE
//   One place that proves the database recovers correctly from every
//   failure it claims to survive, and refuses (instead of silently losing
//   data) on the ones it can't:
//
//     1. CRASH AT EVERY STEP OF AN INSERT   a forked child is killed by a
//        named crash point (fault_injection.h) mid-append, after the append
//        but before its sync, after the sync but before the acknowledgment,
//        and after logging but before applying. After a restart, every
//        acknowledged vector is back bit for bit, the one in flight is back
//        exactly when its record was complete, and the graph is identical to
//        one built fresh from the recovered vectors.
//     2. CRASH AT EVERY STEP OF A CHECKPOINT   half-written snapshot, unsynced
//        snapshot, before/after its rename, between snapshot and compaction,
//        half-written compacted log, before/after its rename. Restart always
//        finds a consistent snapshot + log pair, loses nothing, and leaves
//        the log compacted when the new snapshot made it.
//     3. CRASH DURING RECOVERY ITSELF   startup also writes snapshots and
//        compacts; crashing there and restarting again still works.
//     4. REPEATED CRASH/RESTART CYCLES   30 cycles on one directory, each
//        killed at a seeded random crash point; the acknowledged set only
//        grows and always comes back bit for bit.
//     5. INCOMPLETE LOG RECORDS   every possible truncation of the last
//        record, and the zero-filled ends a power loss leaves (bug 15).
//     6. CHECKSUM VALIDATION   a flipped bit anywhere in an acknowledged log
//        record or in a snapshot makes startup refuse, naming the problem,
//        without modifying the files.
//
//   Forced termination by SIGKILL at random moments is tested in
//   test_wal.cpp, test_durable_index.cpp, test_snapshot.cpp and
//   test_checkpoint.cpp; the crash points here hit each step exactly.

#include <gtest/gtest.h>

#include <sys/wait.h>
#include <unistd.h>

#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "vecdb/durable_index.h"
#include "vecdb/fault_injection.h"
#include "vecdb/serialization.h"
#include "vecdb/snapshot.h"
#include "vecdb/storage.h"

using namespace vecdb;
namespace fs = std::filesystem;

namespace {

// ---- Test fixtures ----------------------------------------------------------------------

// A fresh directory per test, removed afterwards.
struct TempDir {
    fs::path dir;
    TempDir() {
        const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
        std::string name = std::string(info->name());
        for (char& c : name)
            if (c == '/') c = '_';  // parameterized test names contain '/'
        dir = fs::temp_directory_path() / ("vecdb_crash_" + name + "_" + std::to_string(::getpid()));
        fs::remove_all(dir);
        fs::create_directories(dir);
    }
    ~TempDir() { fs::remove_all(dir); }
    std::string wal() const { return (dir / "wal.log").string(); }
    std::string snap() const { return (dir / "snapshot.bin").string(); }
};

constexpr std::size_t kDim = 8;

// The vector stored under `id`: a pure function of the id, so the parent
// can check every recovered vector bit for bit without a shared copy.
Vector vector_for(VectorId id) {
    std::mt19937 rng(static_cast<unsigned>(id * 2654435761u + 17));
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    Vector v(kDim);
    for (auto& x : v) x = u(rng);
    return v;
}

HNSWParams params() {
    HNSWParams p;
    p.dim = kDim;
    p.M = 12;
    p.ef_construction = 60;
    p.seed = 7;
    return p;
}

// Index options: Fsync (so the sync step really runs), snapshots optional,
// automatic checkpoints off unless asked for.
DurableOptions options(const TempDir& d, bool snapshots, std::uint64_t auto_bytes = 0) {
    DurableOptions o;
    o.wal.sync = SyncMode::Fsync;
    if (snapshots) o.snapshot_path = d.snap();
    o.checkpoint_log_bytes = auto_bytes;
    return o;
}

// ---- Running a child that crashes -------------------------------------------------------

// What a child process did.
struct ChildOutcome {
    bool crashed_at_point = false;  // ended by a crash point (exit code 77)
    int status = 0;                 // raw waitpid status, for failure messages
    std::vector<VectorId> acked;    // ids whose insert returned in the child
};

// Runs `body` in a forked child. `body` gets an `ack(id)` callback to call
// right after each insert returns: those ids reach the parent through a
// pipe, so the parent knows exactly what was acknowledged before the crash.
ChildOutcome run_child(const std::function<void(const std::function<void(VectorId)>&)>& body) {
    int pipefd[2];
    if (::pipe(pipefd) != 0) throw std::runtime_error("pipe failed");
    const pid_t pid = ::fork();
    if (pid < 0) throw std::runtime_error("fork failed");
    if (pid == 0) {
        ::close(pipefd[0]);
        const int out = pipefd[1];
        try {
            body([out](VectorId id) {
                if (::write(out, &id, sizeof id) != sizeof id) std::_Exit(4);
            });
        } catch (const std::exception& e) {
            std::fprintf(stderr, "child threw: %s\n", e.what());
            std::_Exit(3);
        }
        std::_Exit(0);  // the crash point was never reached
    }
    ::close(pipefd[1]);
    ChildOutcome result;
    VectorId id = 0;
    for (;;) {
        std::size_t got = 0;
        auto* p = reinterpret_cast<char*>(&id);
        while (got < sizeof id) {
            const ssize_t n = ::read(pipefd[0], p + got, sizeof id - got);
            if (n <= 0) break;
            got += static_cast<std::size_t>(n);
        }
        if (got < sizeof id) break;
        result.acked.push_back(id);
    }
    ::close(pipefd[0]);
    ::waitpid(pid, &result.status, 0);
    result.crashed_at_point = WIFEXITED(result.status) && WEXITSTATUS(result.status) == fault::kCrashExitCode;
    return result;
}

// ---- Checks on a recovered index --------------------------------------------------------

// Every acknowledged id is present with its exact vector; every present id
// is one the child tried to insert (no invented data).
void expect_holds(const DurableHNSWIndex& db, const std::vector<VectorId>& acked, VectorId attempted_below) {
    for (VectorId id : acked) {
        ASSERT_TRUE(db.contains(id)) << "acknowledged id " << id << " lost";
    }
    const VectorStore& store = db.index().store();
    for (std::size_t row = 0; row < store.size(); ++row) {
        const VectorId id = store.id_at(row);
        ASSERT_LT(id, attempted_below) << "recovered an id that was never inserted";
        const Vector expected = vector_for(id);
        const VectorView got = store.row(row);
        ASSERT_EQ(std::memcmp(got.data(), expected.data(), kDim * sizeof(float)), 0) << "id " << id << " changed";
    }
    EXPECT_TRUE(db.index().check_invariants().empty());
}

// The graph as plain data, to compare two indexes edge for edge.
std::vector<std::vector<NodeId>> graph_of(const HNSWIndex& index) {
    std::vector<std::vector<NodeId>> g;
    g.push_back({static_cast<NodeId>(index.max_layer()), index.entry_point().value_or(0)});
    for (NodeId n = 0; n < index.size(); ++n) {
        g.push_back({static_cast<NodeId>(index.external_id(n))});
        for (int layer = 0; layer <= index.level(n); ++layer) {
            const auto nb = index.neighbors(n, layer);
            g.emplace_back(nb.begin(), nb.end());
        }
    }
    return g;
}

// A plain in-memory index built from the recovered vectors in the same order.
// Recovery must rebuild exactly this graph (same seed, same order).
std::vector<std::vector<NodeId>> fresh_graph_like(const DurableHNSWIndex& db) {
    HNSWIndex fresh(params());
    const VectorStore& store = db.index().store();
    for (std::size_t row = 0; row < store.size(); ++row) fresh.insert(store.id_at(row), vector_for(store.id_at(row)));
    return graph_of(fresh);
}

std::vector<std::uint8_t> file_bytes(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), {}};
}

void write_bytes(const std::string& path, const std::vector<std::uint8_t>& bytes) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
}

// Inserts ids [from, to) into `db`, reporting each acknowledgment.
void insert_range(DurableHNSWIndex& db, VectorId from, VectorId to, const std::function<void(VectorId)>& ack) {
    for (VectorId id = from; id < to; ++id) {
        db.insert(id, vector_for(id));
        ack(id);
    }
}

}  // namespace

// =============================================================================
// 1. Crash at every step of an insert
// =============================================================================

// (crash point, does the in-flight insert survive?)
struct InsertCrash {
    const char* point;
    bool in_flight_survives;  // its whole record reached the file before the crash
};

class InsertCrashTest : public ::testing::TestWithParam<InsertCrash> {};

TEST_P(InsertCrashTest, AcknowledgedVectorsSurviveAndTheGraphIsRebuiltExactly) {
    const InsertCrash c = GetParam();
    for (std::uint64_t skip : {0ull, 9ull, 61ull}) {  // the 1st, 10th and 62nd insert crash
        SCOPED_TRACE(std::string(c.point) + " on hit " + std::to_string(skip + 1));
        TempDir d;
        const ChildOutcome child = run_child([&](const auto& ack) {
            DurableHNSWIndex db(params(), d.wal(), options(d, false));
            fault::arm(c.point, skip);
            insert_range(db, 0, 1000, ack);
        });
        ASSERT_TRUE(child.crashed_at_point) << "status " << child.status;
        ASSERT_EQ(child.acked.size(), skip);  // exactly the inserts before the crashing one

        {
            DurableHNSWIndex db(params(), d.wal(), options(d, false));
            expect_holds(db, child.acked, skip + 1);
            // The insert in flight was never acknowledged. It comes back
            // exactly when its complete record was in the file.
            EXPECT_EQ(db.size(), skip + (c.in_flight_survives ? 1 : 0));
            EXPECT_EQ(db.recovery().truncated_bytes > 0, !c.in_flight_survives);
            EXPECT_EQ(graph_of(db.index()), fresh_graph_like(db));
            // Recovery leaves a working database: keep inserting.
            db.insert(5000, vector_for(5000));
        }
        DurableHNSWIndex again(params(), d.wal(), options(d, false));
        EXPECT_TRUE(again.contains(5000));
        EXPECT_EQ(again.recovery().truncated_bytes, 0u);  // nothing torn the second time
    }
}

INSTANTIATE_TEST_SUITE_P(EveryInsertStep, InsertCrashTest,
                         ::testing::Values(InsertCrash{"wal.torn_write", false}, InsertCrash{"wal.after_write", true},
                                           InsertCrash{"wal.after_sync", true},
                                           InsertCrash{"insert.after_log", true}),
                         [](const auto& info) {
                             std::string n = info.param.point;
                             for (char& ch : n)
                                 if (ch == '.') ch = '_';
                             return n;
                         });

// =============================================================================
// 2. Crash at every step of a checkpoint
// =============================================================================

// (crash point, did the NEW snapshot take effect?, was the log already compacted?)
struct CheckpointCrash {
    const char* point;
    bool new_snapshot;    // the snapshot covering all 400 vectors is in place
    bool log_compacted;   // the compacted log replaced the old one
};

class CheckpointCrashTest : public ::testing::TestWithParam<CheckpointCrash> {};

TEST_P(CheckpointCrashTest, RestartFindsAConsistentSnapshotAndLog) {
    const CheckpointCrash c = GetParam();
    TempDir d;
    // Child: 200 inserts, a clean checkpoint (snapshot at LSN 200, log
    // compacted), 200 more inserts, then a checkpoint that crashes.
    const ChildOutcome child = run_child([&](const auto& ack) {
        DurableHNSWIndex db(params(), d.wal(), options(d, true));
        insert_range(db, 0, 200, ack);
        db.checkpoint();
        insert_range(db, 200, 400, ack);
        fault::arm(c.point);
        db.checkpoint();
    });
    ASSERT_TRUE(child.crashed_at_point) << "status " << child.status;
    ASSERT_EQ(child.acked.size(), 400u);

    // What is on disk before recovery touches it.
    const SnapshotInfo on_disk = read_snapshot_info(d.snap());
    EXPECT_EQ(on_disk.wal_lsn, c.new_snapshot ? 400u : 200u);
    EXPECT_EQ(WriteAheadLog::read(d.wal()).records.size(), c.log_compacted ? 0u : 200u);

    std::vector<std::vector<NodeId>> recovered;
    {
        DurableHNSWIndex db(params(), d.wal(), options(d, true));
        const ReplayReport& r = db.recovery();
        expect_holds(db, child.acked, 400);
        EXPECT_EQ(db.size(), 400u);
        EXPECT_EQ(r.snapshot_vectors, c.new_snapshot ? 400u : 200u);
        // A new snapshot over an uncompacted log: startup skipped the
        // covered records and finished the compaction.
        const bool finish = c.new_snapshot && !c.log_compacted;
        EXPECT_EQ(r.records_skipped, finish ? 200u : 0u);
        EXPECT_EQ(r.compaction_finished, finish);
        EXPECT_EQ(db.wal().base_lsn(), c.new_snapshot ? 400u : 200u);
        EXPECT_FALSE(fs::exists(WriteAheadLog::compaction_temp_path(d.wal())));  // stray temp log removed
        EXPECT_EQ(graph_of(db.index()), fresh_graph_like(db));
        db.insert(400, vector_for(400));
        db.checkpoint();  // and checkpoints work again (overwrites any stray snapshot temp)
        recovered = graph_of(db.index());
    }
    DurableHNSWIndex db(params(), d.wal(), options(d, true));
    EXPECT_EQ(db.size(), 401u);
    EXPECT_EQ(graph_of(db.index()), recovered);
}

INSTANTIATE_TEST_SUITE_P(
    EveryCheckpointStep, CheckpointCrashTest,
    ::testing::Values(CheckpointCrash{"snapshot.torn_write", false, false},
                      CheckpointCrash{"snapshot.before_sync", false, false},
                      CheckpointCrash{"snapshot.before_rename", false, false},
                      CheckpointCrash{"snapshot.after_rename", true, false},
                      CheckpointCrash{"checkpoint.after_snapshot", true, false},
                      CheckpointCrash{"compact.torn_write", true, false},
                      CheckpointCrash{"compact.before_rename", true, false},
                      CheckpointCrash{"compact.after_rename", true, true}),
    [](const auto& info) {
        std::string n = info.param.point;
        for (char& ch : n)
            if (ch == '.') ch = '_';
        return n;
    });

// =============================================================================
// 3. Crash during recovery itself
// =============================================================================

TEST(CrashDuringRecovery, StartupCheckpointInterruptedAtEveryStep) {
    // Startup writes a snapshot when snapshots are switched on for a log
    // that has none, and compacts after it. Crash there, then start again.
    const char* points[] = {"snapshot.torn_write",       "snapshot.before_rename", "snapshot.after_rename",
                            "checkpoint.after_snapshot", "compact.torn_write",     "compact.before_rename",
                            "compact.after_rename"};
    for (const char* point : points) {
        SCOPED_TRACE(point);
        TempDir d;
        {
            DurableHNSWIndex db(params(), d.wal(), options(d, false));  // no snapshots yet
            for (VectorId id = 0; id < 300; ++id) db.insert(id, vector_for(id));
        }
        const ChildOutcome child = run_child([&](const auto&) {
            fault::arm(point);
            DurableHNSWIndex db(params(), d.wal(), options(d, true));  // crashes inside recovery
        });
        ASSERT_TRUE(child.crashed_at_point) << "status " << child.status;

        DurableHNSWIndex db(params(), d.wal(), options(d, true));
        std::vector<VectorId> all(300);
        for (VectorId id = 0; id < 300; ++id) all[id] = id;
        expect_holds(db, all, 300);
        EXPECT_EQ(db.size(), 300u);
        EXPECT_EQ(db.wal().record_count(), 0u);  // fully checkpointed now
        EXPECT_EQ(read_snapshot_info(d.snap()).vectors, 300u);
    }
}

TEST(CrashDuringRecovery, FinishingAnInterruptedCompactionCanItselfBeInterrupted) {
    TempDir d;
    // 1st crash: between snapshot and compaction.
    ChildOutcome first = run_child([&](const auto& ack) {
        DurableHNSWIndex db(params(), d.wal(), options(d, true));
        insert_range(db, 0, 250, ack);
        fault::arm("checkpoint.after_snapshot");
        db.checkpoint();
    });
    ASSERT_TRUE(first.crashed_at_point);
    // 2nd crash: while startup finishes that compaction.
    ChildOutcome second = run_child([&](const auto&) {
        fault::arm("compact.before_rename");
        DurableHNSWIndex db(params(), d.wal(), options(d, true));
    });
    ASSERT_TRUE(second.crashed_at_point);
    // 3rd start: completes it.
    DurableHNSWIndex db(params(), d.wal(), options(d, true));
    expect_holds(db, first.acked, 250);
    EXPECT_EQ(db.size(), 250u);
    EXPECT_TRUE(db.recovery().compaction_finished);
    EXPECT_EQ(db.wal().base_lsn(), 250u);
}

// =============================================================================
// 4. Repeated crash/restart cycles
// =============================================================================

TEST(CrashCycles, ThirtyCrashesAtRandomStepsLoseNothingAcknowledged) {
    // Every cycle continues where the recovered database left off, with
    // small automatic checkpoints so crashes land in checkpoints too.
    const char* points[] = {"wal.torn_write",         "wal.after_write",       "wal.after_sync",
                            "insert.after_log",       "snapshot.torn_write",   "snapshot.before_rename",
                            "snapshot.after_rename",  "checkpoint.after_snapshot", "compact.torn_write",
                            "compact.before_rename",  "compact.after_rename"};
    constexpr std::uint64_t kCheckpointBytes = 3000;  // a checkpoint every ~40 inserts
    TempDir d;
    std::mt19937 rng(2024);  // seeded: the same sequence of crashes every run
    std::set<VectorId> acknowledged;
    VectorId next = 0;
    int crashes = 0;
    for (int cycle = 0; cycle < 30; ++cycle) {
        const char* point = points[rng() % std::size(points)];
        const std::uint64_t skip = rng() % 4;
        SCOPED_TRACE("cycle " + std::to_string(cycle) + ": " + point + " hit " + std::to_string(skip + 1));
        const VectorId start = next;
        const ChildOutcome child = run_child([&](const auto& ack) {
            DurableHNSWIndex db(params(), d.wal(), options(d, true, kCheckpointBytes));
            fault::arm(point, skip);
            insert_range(db, start, start + 400, ack);
        });
        crashes += child.crashed_at_point ? 1 : 0;
        ASSERT_TRUE(child.crashed_at_point || (WIFEXITED(child.status) && WEXITSTATUS(child.status) == 0))
            << "status " << child.status;
        acknowledged.insert(child.acked.begin(), child.acked.end());

        DurableHNSWIndex db(params(), d.wal(), options(d, true, kCheckpointBytes));
        expect_holds(db, std::vector<VectorId>(acknowledged.begin(), acknowledged.end()), start + 400);
        EXPECT_EQ(graph_of(db.index()), fresh_graph_like(db));
        // The log stays bounded across all of it.
        EXPECT_LT(db.wal().size_bytes(), kCheckpointBytes + 200);
        // Ids survive only in order, so the next cycle starts after the last one present.
        next = static_cast<VectorId>(db.size());
        for (VectorId id = 0; id < next; ++id) ASSERT_TRUE(db.contains(id));
    }
    EXPECT_GE(crashes, 25);  // nearly every cycle really crashed (a few points may not be reached)
    EXPECT_GT(acknowledged.size(), 1000u);
}

// =============================================================================
// 5. Incomplete log records
// =============================================================================

TEST(IncompleteRecords, EveryTruncationOfTheLastRecordIsDroppedAndInsertsContinue) {
    TempDir d;
    {
        DurableHNSWIndex db(params(), d.wal(), options(d, false));
        for (VectorId id = 0; id < 5; ++id) db.insert(id, vector_for(id));
    }
    const std::vector<std::uint8_t> full = file_bytes(d.wal());
    const std::size_t rec = encoded_size(insert_record(0, vector_for(0)));
    for (std::size_t cut = 1; cut < rec; ++cut) {  // keep 1 .. rec-1 bytes of the 5th record
        std::vector<std::uint8_t> torn(full.begin(), full.end() - static_cast<std::ptrdiff_t>(rec - cut));
        write_bytes(d.wal(), torn);
        {
            DurableHNSWIndex db(params(), d.wal(), options(d, false));
            ASSERT_EQ(db.size(), 4u) << "cut " << cut;
            ASSERT_EQ(db.recovery().truncated_bytes, cut);
            db.insert(4, vector_for(4));  // re-insert lands cleanly after the trimmed tail
        }
        ASSERT_EQ(file_bytes(d.wal()), full) << "cut " << cut;  // byte-identical to the uncrashed log
    }
}

TEST(IncompleteRecords, PowerLossZeroFilledTailIsTrimmed) {
    // Bug 15: after a power loss some file systems keep a file's new size
    // but not its newest data, which reads back as zeros.
    TempDir d;
    {
        DurableHNSWIndex db(params(), d.wal(), options(d, false));
        for (VectorId id = 0; id < 20; ++id) db.insert(id, vector_for(id));
    }
    const std::vector<std::uint8_t> clean = file_bytes(d.wal());
    const std::size_t rec = encoded_size(insert_record(0, vector_for(0)));

    // (a) a whole unfinished append lost: the file ends in zeros.
    // (b) its first part reached the disk, the rest (incl. the checksum) is zeros.
    // (c) the same, plus extra zeros where the file was extended further.
    struct Case {
        const char* name;
        std::vector<std::uint8_t> bytes;
    };
    std::vector<std::uint8_t> a = clean, b = clean, c = clean;
    a.resize(clean.size() + 4096, 0);
    const std::vector<std::uint8_t> next = encode_record(insert_record(20, vector_for(20)));
    b.insert(b.end(), next.begin(), next.begin() + 20);
    b.resize(clean.size() + rec, 0);
    c = b;
    c.resize(c.size() + 3000, 0);
    for (const Case& k : {Case{"all zeros", a}, Case{"half record + zeros", b}, Case{"extended further", c}}) {
        SCOPED_TRACE(k.name);
        write_bytes(d.wal(), k.bytes);
        DurableHNSWIndex db(params(), d.wal(), options(d, false));
        EXPECT_EQ(db.size(), 20u);
        EXPECT_TRUE(db.wal().recovery().zero_filled_tail);
        EXPECT_EQ(file_bytes(d.wal()), clean);  // trimmed back to the last complete record
    }
}

TEST(IncompleteRecords, ZerosFollowedByDataAreStillCorruption) {
    // Zeros in the MIDDLE are not a power-loss tail: refuse.
    TempDir d;
    {
        DurableHNSWIndex db(params(), d.wal(), options(d, false));
        for (VectorId id = 0; id < 10; ++id) db.insert(id, vector_for(id));
    }
    std::vector<std::uint8_t> bytes = file_bytes(d.wal());
    const std::size_t rec = encoded_size(insert_record(0, vector_for(0)));
    const std::size_t third = bytes.size() - 7 * rec;
    std::fill(bytes.begin() + static_cast<std::ptrdiff_t>(third + 20), bytes.begin() + static_cast<std::ptrdiff_t>(third + rec), 0);
    write_bytes(d.wal(), bytes);
    EXPECT_THROW(DurableHNSWIndex(params(), d.wal(), options(d, false)), std::runtime_error);
    EXPECT_EQ(file_bytes(d.wal()), bytes);
}

// =============================================================================
// 6. Checksum validation
// =============================================================================

TEST(ChecksumValidation, EveryFlippedBitInTheLogRefusesToStart) {
    // Flip each of the 8 bits of every byte of a log of acknowledged
    // records, one at a time (2,176 damaged logs). Every one must refuse to
    // start, say "corrupt", and leave the damaged file exactly as it was:
    // no acknowledged record is ever silently dropped or changed. This is
    // the test that found bug 16 (a flipped length bit was mistaken for a
    // crash and the log was truncated).
    TempDir d;
    {
        DurableHNSWIndex db(params(), d.wal(), options(d, false));
        for (VectorId id = 0; id < 4; ++id) db.insert(id, vector_for(id));
    }
    const std::vector<std::uint8_t> clean = file_bytes(d.wal());
    std::size_t refused = 0;
    for (std::size_t byte = 0; byte < clean.size(); ++byte) {
        for (int bit = 0; bit < 8; ++bit) {
            std::vector<std::uint8_t> bad = clean;
            bad[byte] ^= static_cast<std::uint8_t>(1u << bit);
            write_bytes(d.wal(), bad);
            try {
                DurableHNSWIndex db(params(), d.wal(), options(d, false));
                ADD_FAILURE() << "opened a log with bit " << bit << " of byte " << byte << " flipped";
            } catch (const std::runtime_error& e) {
                ++refused;
                ASSERT_NE(std::string(e.what()).find("corrupt"), std::string::npos)
                    << "byte " << byte << " bit " << bit << ": " << e.what();
            }
            ASSERT_EQ(file_bytes(d.wal()), bad) << "byte " << byte << " bit " << bit << ": damaged log was modified";
        }
    }
    EXPECT_EQ(refused, clean.size() * 8);
}

TEST(ChecksumValidation, DamagedLengthFieldIsNotMistakenForACrash) {
    // Bug 16 regression, the exact cases: a length field made LARGER looks
    // like a record cut short by a crash.
    TempDir d;
    {
        DurableHNSWIndex db(params(), d.wal(), options(d, false));
        for (VectorId id = 0; id < 50; ++id) db.insert(id, vector_for(id));
    }
    const std::vector<std::uint8_t> clean = file_bytes(d.wal());
    const std::size_t header = encoded_size(log_start_record(0, 0));
    const std::size_t rec = encoded_size(insert_record(0, vector_for(0)));
    struct Case {
        const char* name;
        std::size_t length_field;  // offset of the 4-byte length to damage
    };
    for (const Case& c : {Case{"log header", 8}, Case{"first record", header + 8},
                          Case{"middle record", header + 20 * rec + 8},
                          Case{"last record", clean.size() - rec + 8}}) {
        SCOPED_TRACE(c.name);
        std::vector<std::uint8_t> bad = clean;
        bad[c.length_field + 2] ^= 0x02;  // length += 131,072: past the end of the file for every case
        write_bytes(d.wal(), bad);
        try {
            DurableHNSWIndex db(params(), d.wal(), options(d, false));
            FAIL() << "opened with " << db.size() << " of 50 vectors";
        } catch (const std::runtime_error& e) {
            EXPECT_NE(std::string(e.what()).find("length field"), std::string::npos) << e.what();
        }
        EXPECT_EQ(file_bytes(d.wal()), bad);
    }
    // A REAL torn tail (the end of the file missing) is still trimmed.
    write_bytes(d.wal(), std::vector<std::uint8_t>(clean.begin(), clean.end() - 7));
    DurableHNSWIndex db(params(), d.wal(), options(d, false));
    EXPECT_EQ(db.size(), 49u);
}

TEST(ChecksumValidation, AFlippedBitInTheSnapshotRefusesToStart) {
    TempDir d;
    {
        DurableHNSWIndex db(params(), d.wal(), options(d, true));
        for (VectorId id = 0; id < 30; ++id) db.insert(id, vector_for(id));
        db.checkpoint();
    }
    const std::vector<std::uint8_t> clean = file_bytes(d.snap());
    for (std::size_t byte = 0; byte < clean.size(); byte += 7) {
        std::vector<std::uint8_t> bad = clean;
        bad[byte] ^= static_cast<std::uint8_t>(1u << (byte % 8));
        write_bytes(d.snap(), bad);
        EXPECT_THROW(DurableHNSWIndex(params(), d.wal(), options(d, true)), std::runtime_error) << "byte " << byte;
        ASSERT_EQ(file_bytes(d.snap()), bad);  // left for inspection
    }
    write_bytes(d.snap(), clean);
    DurableHNSWIndex db(params(), d.wal(), options(d, true));  // and the clean one still works
    EXPECT_EQ(db.size(), 30u);
}
