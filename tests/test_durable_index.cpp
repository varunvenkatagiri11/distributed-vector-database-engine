// =============================================================================
// test_durable_index.cpp: tests for durable insertion and startup recovery
// =============================================================================
//
// PURPOSE
//   Proves DurableHNSWIndex (durable_index.h) keeps its promises:
//     1. DURABLE INSERTS   everything inserted is back after a reopen, and
//                          search answers are identical before and after.
//     2. VALIDATE FIRST    rejected inserts never reach the log.
//     3. REPLAY            rebuilds the IDENTICAL graph (every edge, entry
//                          point, top layer); reopen cycles; duplicate records
//                          (first wins); a torn trailing record is dropped;
//                          logs that don't fit the index refuse to start.
//     4. CRASHES/FAILURES  SIGKILL loses no acknowledged insert; a failed
//                          write is not acknowledged and not applied.
//     5. CONCURRENCY       parallel inserts and searches; the log order is the
//                          apply order, so replay matches the live graph.

#include <gtest/gtest.h>

#include <signal.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "vecdb/durable_index.h"
#include "vecdb/portable_random.h"

using namespace vecdb;
namespace fs = std::filesystem;

namespace {

struct TempLog {
    fs::path path;
    TempLog() {
        const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
        path = fs::temp_directory_path() /
               ("vecdb_durable_" + std::string(info->name()) + "_" + std::to_string(::getpid()) + ".log");
        fs::remove(path);
    }
    ~TempLog() { fs::remove(path); }
    std::string str() const { return path.string(); }
};

HNSWParams params(std::size_t dim = 16, Metric metric = Metric::L2) {
    HNSWParams p;
    p.dim = dim;
    p.metric = metric;
    p.M = 12;
    p.ef_construction = 100;
    p.seed = 42;
    return p;
}

WalOptions no_sync() { return WalOptions{SyncMode::None}; }

// Random vectors, the same for a given seed on every platform.
std::vector<Vector> random_vectors(std::size_t n, std::size_t dim, unsigned seed) {
    std::mt19937 rng(seed);
    PortableNormal<float> coord;
    std::vector<Vector> out(n, Vector(dim));
    for (auto& v : out)
        for (auto& x : v) x = coord(rng);
    return out;
}

// Every adjacency list on every layer, plus entry point and top layer: if two
// indexes agree on this, they are the same graph.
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

std::vector<std::uint8_t> file_bytes(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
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
// 1. Durable inserts
// =============================================================================

TEST(DurableIndex, FreshStartIsEmptyAndCreatesTheLog) {
    TempLog file;
    DurableHNSWIndex db(params(), file.str());
    EXPECT_TRUE(db.recovery().created);
    EXPECT_EQ(db.recovery().records_read, 0u);
    EXPECT_EQ(db.size(), 0u);
    EXPECT_TRUE(fs::exists(file.path));
    EXPECT_EQ(db.wal().sync_mode(), SyncMode::Full);  // durable by default
}

TEST(DurableIndex, InsertsSurviveAReopenWithIdenticalSearchResults) {
    TempLog file;
    const auto data = random_vectors(2000, 16, 1);
    const auto queries = random_vectors(50, 16, 2);
    std::vector<std::vector<SearchResult>> before;
    {
        DurableHNSWIndex db(params(), file.str(), no_sync());
        for (VectorId id = 0; id < data.size(); ++id) db.insert(id * 3 + 7, data[id]);  // non-dense ids
        EXPECT_EQ(db.wal().stats().records, data.size());  // one record per insert
        for (const auto& q : queries) before.push_back(db.search(q, 10));
    }
    DurableHNSWIndex db(params(), file.str(), no_sync());
    EXPECT_FALSE(db.recovery().created);
    EXPECT_EQ(db.recovery().records_read, data.size());
    EXPECT_EQ(db.recovery().inserts_applied, data.size());
    ASSERT_EQ(db.size(), data.size());
    for (VectorId id = 0; id < data.size(); ++id) {
        ASSERT_TRUE(db.contains(id * 3 + 7));
        const VectorView v = db.index().store().get(id * 3 + 7);
        EXPECT_TRUE(std::equal(v.begin(), v.end(), data[id].begin())) << "vector " << id;
    }
    for (std::size_t i = 0; i < queries.size(); ++i) {
        const auto after = db.search(queries[i], 10);
        ASSERT_EQ(after.size(), before[i].size());
        for (std::size_t j = 0; j < after.size(); ++j) {
            EXPECT_EQ(after[j].id, before[i][j].id) << "query " << i << " rank " << j;
            EXPECT_EQ(after[j].distance, before[i][j].distance);
        }
    }
    EXPECT_TRUE(db.index().check_invariants().empty());
}

// =============================================================================
// 2. Validate before writing
// =============================================================================

TEST(DurableIndex, RejectedInsertsAreNeverLogged) {
    TempLog file;
    {
        DurableHNSWIndex db(params(4, Metric::Cosine), file.str(), no_sync());
        db.insert(1, {1.f, 0.f, 0.f, 0.f});
        const std::uint64_t logged = db.wal().size_bytes();

        EXPECT_THROW(db.insert(2, {1.f, 2.f}), std::invalid_argument);                  // wrong dimension
        EXPECT_THROW(db.insert(2, {1.f, NAN, 0.f, 0.f}), std::invalid_argument);        // not finite
        EXPECT_THROW(db.insert(2, {INFINITY, 0.f, 0.f, 0.f}), std::invalid_argument);   // not finite
        EXPECT_THROW(db.insert(2, {0.f, 0.f, 0.f, 0.f}), std::invalid_argument);        // zero under cosine
        EXPECT_THROW(db.insert(1, {0.f, 1.f, 0.f, 0.f}), std::invalid_argument);        // duplicate id

        EXPECT_EQ(db.wal().size_bytes(), logged);
        EXPECT_EQ(fs::file_size(file.path), logged);
        EXPECT_EQ(db.wal().stats().records, 1u);
        EXPECT_EQ(db.size(), 1u);
        EXPECT_FALSE(db.failed());  // validation errors don't break anything

        db.insert(2, {0.f, 1.f, 0.f, 0.f});  // a valid insert still works
    }
    DurableHNSWIndex db(params(4, Metric::Cosine), file.str(), no_sync());
    EXPECT_EQ(db.recovery().records_read, 2u);
    EXPECT_EQ(db.size(), 2u);
}

TEST(DurableIndex, EachInsertIsSyncedBeforeItReturns) {
    TempLog file;
    DurableHNSWIndex db(params(4), file.str(), WalOptions{SyncMode::Fsync});
    for (VectorId id = 0; id < 5; ++id) {
        db.insert(id, {1.f, 2.f, 3.f, static_cast<float>(id)});
        EXPECT_EQ(db.wal().stats().syncs, id + 1) << "insert " << id << " acknowledged without a sync";
    }
}

// =============================================================================
// 3. Replay and startup recovery
// =============================================================================

TEST(DurableReplay, RebuildsTheIdenticalGraph) {
    // Same log + same parameters -> same graph, edge for edge. Rejected
    // inserts in between must not disturb this (they consume no randomness).
    TempLog file;
    const auto data = random_vectors(3000, 16, 5);
    std::vector<std::vector<NodeId>> live;
    {
        DurableHNSWIndex db(params(), file.str(), no_sync());
        for (VectorId id = 0; id < data.size(); ++id) {
            db.insert(id, data[id]);
            if (id % 100 == 0) EXPECT_THROW(db.insert(id, data[id]), std::invalid_argument);
        }
        live = graph_snapshot(db.index());
    }
    DurableHNSWIndex db(params(), file.str(), no_sync());
    EXPECT_EQ(graph_snapshot(db.index()), live);
    EXPECT_GT(db.index().max_layer(), 0);  // a real multi-layer graph was rebuilt
}

TEST(DurableReplay, ReopenAndInsertCyclesKeepEverything) {
    TempLog file;
    const auto data = random_vectors(1500, 16, 6);
    for (std::size_t cycle = 0; cycle < 5; ++cycle) {
        DurableHNSWIndex db(params(), file.str(), no_sync());
        ASSERT_EQ(db.size(), cycle * 300) << "cycle " << cycle;
        for (std::size_t i = cycle * 300; i < (cycle + 1) * 300; ++i) db.insert(i, data[i]);
        EXPECT_TRUE(db.index().check_invariants().empty()) << "cycle " << cycle;
    }
    DurableHNSWIndex db(params(), file.str(), no_sync());
    EXPECT_EQ(db.size(), 1500u);
    EXPECT_EQ(db.index().reachable_from_entry(), 1500u);
}

TEST(DurableReplay, DuplicateRecordsFirstInsertWins) {
    // Write a log by hand that the live path would never produce.
    TempLog file;
    const Vector a = {1.f, 0.f}, b = {0.f, 1.f}, c = {5.f, 5.f}, d = {2.f, 2.f};
    {
        WriteAheadLog wal(file.str(), no_sync());
        wal.append_insert(1, a);
        wal.append_insert(2, b);
        wal.append_insert(1, a);  // identical repeat: harmless
        wal.append_insert(2, c);  // same id, different vector: conflict
        wal.append_insert(3, d);
    }
    DurableHNSWIndex db(params(2), file.str(), no_sync());
    const ReplayReport& r = db.recovery();
    EXPECT_EQ(r.records_read, 5u);
    EXPECT_EQ(r.inserts_applied, 3u);
    EXPECT_EQ(r.identical_duplicates, 1u);
    EXPECT_EQ(r.conflicting_duplicates, 1u);
    EXPECT_EQ(db.size(), 3u);
    const VectorView two = db.index().store().get(2);
    EXPECT_EQ(Vector(two.begin(), two.end()), b);  // the first insert of id 2 won
}

TEST(DurableReplay, TornTrailingRecordIsDroppedAndInsertsContinue) {
    TempLog file;
    const auto data = random_vectors(101, 16, 7);
    {
        DurableHNSWIndex db(params(), file.str(), no_sync());
        for (VectorId id = 0; id < 100; ++id) db.insert(id, data[id]);
    }
    // Simulate a crash in the middle of logging id 100: half its bytes landed.
    const auto torn = encode_record(insert_record(100, data[100]));
    {
        std::ofstream out(file.path, std::ios::binary | std::ios::app);
        out.write(reinterpret_cast<const char*>(torn.data()), static_cast<std::streamsize>(torn.size() / 2));
    }
    {
        DurableHNSWIndex db(params(), file.str(), no_sync());
        EXPECT_EQ(db.recovery().truncated_bytes, torn.size() / 2);
        EXPECT_EQ(db.size(), 100u);
        EXPECT_FALSE(db.contains(100));  // never acknowledged, so not restored
        db.insert(100, data[100]);        // the client retries: accepted
    }
    DurableHNSWIndex db(params(), file.str(), no_sync());
    EXPECT_EQ(db.recovery().truncated_bytes, 0u);
    EXPECT_EQ(db.size(), 101u);
}

TEST(DurableReplay, CorruptLogRefusesToStart) {
    TempLog file;
    {
        DurableHNSWIndex db(params(4), file.str(), no_sync());
        for (VectorId id = 0; id < 3; ++id) db.insert(id, {1.f, 2.f, 3.f, static_cast<float>(id)});
    }
    auto bytes = file_bytes(file.path);
    bytes[30] ^= 0x10;  // inside the first record's vector
    std::ofstream(file.path, std::ios::binary | std::ios::trunc)
        .write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    EXPECT_THROW(DurableHNSWIndex(params(4), file.str(), no_sync()), std::runtime_error);
}

TEST(DurableReplay, LogFromDifferentParametersRefusesToStart) {
    TempLog file;
    {
        DurableHNSWIndex db(params(8), file.str(), no_sync());
        db.insert(1, Vector(8, 1.f));
    }
    try {
        DurableHNSWIndex db(params(16), file.str(), no_sync());
        FAIL() << "replayed 8-dimensional vectors into a 16-dimensional index";
    } catch (const std::runtime_error& e) {
        EXPECT_NE(std::string(e.what()).find("different parameters"), std::string::npos) << e.what();
    }
    // The log is untouched and still opens with the right parameters.
    DurableHNSWIndex db(params(8), file.str(), no_sync());
    EXPECT_EQ(db.size(), 1u);
}

TEST(DurableReplay, InvalidOrUnsupportedRecordsRefuseToStart) {
    {
        TempLog file;
        { WriteAheadLog(file.str(), no_sync()).append_delete(1); }
        EXPECT_THROW(DurableHNSWIndex(params(2), file.str(), no_sync()), std::runtime_error);  // no deletes yet
    }
    {
        TempLog file;
        { WriteAheadLog(file.str(), no_sync()).append_insert(1, {NAN, 1.f}); }
        EXPECT_THROW(DurableHNSWIndex(params(2), file.str(), no_sync()), std::runtime_error);
    }
}

TEST(DurableReplay, BadParametersThrowBeforeTheLogIsTouched) {
    TempLog file;
    HNSWParams p = params();
    p.M = 1;  // invalid
    EXPECT_THROW(DurableHNSWIndex(p, file.str()), std::invalid_argument);
    EXPECT_FALSE(fs::exists(file.path));
}

TEST(DurableReplay, SecondOpenIsLockedOut) {
    TempLog file;
    DurableHNSWIndex db(params(), file.str(), no_sync());
    EXPECT_THROW(DurableHNSWIndex(params(), file.str(), no_sync()), std::runtime_error);
}

// =============================================================================
// 4. Crashes and failures (child processes)
// =============================================================================

TEST(DurableCrash, KilledProcessKeepsEveryAcknowledgedInsert) {
    // The child inserts forever, reporting each id only after insert()
    // returned. After SIGKILL, every acknowledged id must be back, with a
    // consistent graph.
    const auto data = random_vectors(5000, 16, 8);
    for (int round = 0; round < 3; ++round) {
        TempLog file;
        int pipefd[2];
        ASSERT_EQ(::pipe(pipefd), 0);
        const pid_t child = ::fork();
        ASSERT_GE(child, 0);
        if (child == 0) {
            ::close(pipefd[0]);
            try {
                DurableHNSWIndex db(params(), file.str(), WalOptions{SyncMode::Fsync});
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
        const VectorId kill_after = 30 + 70 * static_cast<VectorId>(round);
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
        ASSERT_TRUE(any) << "child never acknowledged an insert (status " << status << ")";

        DurableHNSWIndex db(params(), file.str(), no_sync());
        ASSERT_GE(db.size(), acked + 1) << "round " << round << ": lost acknowledged inserts";
        for (VectorId id = 0; id < db.size(); ++id) ASSERT_TRUE(db.contains(id)) << "round " << round;
        EXPECT_TRUE(db.index().check_invariants().empty()) << "round " << round;
    }
}

TEST(DurableCrash, FailedWriteIsNotAcknowledgedOrApplied) {
    // Child process with a file size limit: inserts until the log can't
    // write. The failing insert must throw runtime_error, leave the index
    // unchanged, and later inserts must still be refused or succeed
    // consistently. Then the parent reopens and must see exactly the
    // acknowledged inserts.
    TempLog file;
    const auto data = random_vectors(100, 16, 9);
    const std::size_t rec = encoded_size(insert_record(0, data[0]));
    int pipefd[2];
    ASSERT_EQ(::pipe(pipefd), 0);
    const pid_t child = ::fork();
    ASSERT_GE(child, 0);
    if (child == 0) {
        ::close(pipefd[0]);
        int code = 0;
        try {
            ::signal(SIGXFSZ, SIG_IGN);
            const std::size_t header = encoded_size(log_start_record(0, 0));  // every log starts with one
            const rlim_t limit = static_cast<rlim_t>(header + 10 * rec + rec / 3);
            rlimit rl{limit, limit};
            if (::setrlimit(RLIMIT_FSIZE, &rl) != 0) ::_exit(90);
            DurableHNSWIndex db(params(), file.str(), no_sync());
            std::uint64_t acked = 0;
            for (VectorId id = 0; id < data.size(); ++id) {
                try {
                    db.insert(id, data[id]);
                    ++acked;
                } catch (const std::runtime_error&) {
                    if (db.contains(id)) code |= 1;          // a failed insert must not be applied
                    if (db.size() != acked) code |= 2;
                    if (db.failed()) code |= 4;              // write failure != inconsistency
                    break;
                }
            }
            if (acked != 10) code |= 8;
            if (::write(pipefd[1], &acked, sizeof acked) != sizeof acked) code |= 32;
        } catch (...) {
            code |= 64;
        }
        ::_exit(code);
    }
    ::close(pipefd[1]);
    std::uint64_t acked = 0;
    const bool got = read_exact(pipefd[0], acked);
    ::close(pipefd[0]);
    int status = 0;
    ASSERT_EQ(::waitpid(child, &status, 0), child);
    ASSERT_TRUE(WIFEXITED(status));
    EXPECT_EQ(WEXITSTATUS(status), 0) << "failure bits (see the test): " << WEXITSTATUS(status);
    ASSERT_TRUE(got);

    DurableHNSWIndex db(params(), file.str(), no_sync());
    EXPECT_EQ(db.size(), acked);
    EXPECT_EQ(db.recovery().truncated_bytes, 0u);  // the partial record was rolled back
}

// =============================================================================
// 5. Concurrency
// =============================================================================

TEST(DurableConcurrency, ParallelInsertsAndSearchesThenReplayMatches) {
    TempLog file;
    constexpr int kWriters = 4, kPerWriter = 250;
    const auto data = random_vectors(kWriters * kPerWriter, 16, 10);
    const auto queries = random_vectors(20, 16, 11);
    std::vector<std::vector<NodeId>> live;
    {
        DurableHNSWIndex db(params(), file.str(), no_sync());
        std::atomic<bool> done{false};
        std::atomic<std::size_t> searches{0};
        std::vector<std::thread> threads;
        for (int r = 0; r < 2; ++r) {
            threads.emplace_back([&] {
                while (!done) {
                    for (const auto& q : queries) {
                        for (const auto& hit : db.search(q, 5)) ASSERT_TRUE(std::isfinite(hit.distance));
                        ++searches;
                    }
                }
            });
        }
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
        for (auto& t : threads) t.join();
        EXPECT_GT(searches.load(), 0u);
        EXPECT_EQ(db.size(), data.size());
        EXPECT_TRUE(db.index().check_invariants().empty());
        live = graph_snapshot(db.index());
    }
    // Inserts interleaved arbitrarily, but the log recorded them in the order
    // they were applied, so replay reproduces the live graph exactly.
    DurableHNSWIndex db(params(), file.str(), no_sync());
    EXPECT_EQ(graph_snapshot(db.index()), live);
}
