// =============================================================================
// test_snapshot.cpp: tests for snapshots (snapshot.h) and snapshot recovery
// =============================================================================
//
// PURPOSE
//   Proves a consistent database state can be saved and restored:
//     1. FORMAT        configuration, WAL position and every vector round-trip
//                      bit for bit; the file size is exactly as documented;
//                      the incremental CRC matches the one-shot CRC.
//     2. DAMAGE        every truncation, every single-bit flip and extra
//                      trailing bytes are detected; nothing is half-loaded.
//     3. ATOMIC WRITE  a save replaces the old snapshot in one step: a stray
//                      temp file is ignored, a failed save (file size limit)
//                      leaves the old snapshot intact, and a process killed
//                      at random moments mid-save always leaves a complete
//                      old or new snapshot.
//     4. RESTORE       snapshot + log tail rebuilds the identical graph and
//                      search results; configuration is checked; a log that
//                      doesn't match the snapshot refuses to start;
//                      snapshots run safely alongside inserts and searches.

#include <gtest/gtest.h>

#include <signal.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <bit>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "vecdb/durable_index.h"
#include "vecdb/portable_random.h"
#include "vecdb/serialization.h"
#include "vecdb/snapshot.h"

using namespace vecdb;
namespace fs = std::filesystem;

namespace {

// A private directory per test (removed afterwards), holding the log, the
// snapshot and its temporary file.
struct TempDir {
    fs::path dir;
    TempDir() {
        const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
        dir = fs::temp_directory_path() /
              ("vecdb_snap_" + std::string(info->name()) + "_" + std::to_string(::getpid()));
        fs::remove_all(dir);
        fs::create_directories(dir);
    }
    ~TempDir() { fs::remove_all(dir); }
    std::string wal() const { return (dir / "wal.log").string(); }
    std::string snap() const { return (dir / "snapshot.bin").string(); }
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

std::vector<Vector> random_vectors(std::size_t n, std::size_t dim, unsigned seed) {
    std::mt19937 rng(seed);
    PortableNormal<float> coord;
    std::vector<Vector> out(n, Vector(dim));
    for (auto& v : out)
        for (auto& x : v) x = coord(rng);
    return out;
}

VectorStore store_with(std::size_t n, std::size_t dim, unsigned seed) {
    VectorStore s(dim, Metric::L2);
    const auto data = random_vectors(n, dim, seed);
    for (std::size_t i = 0; i < n; ++i) s.insert(i * 1'000'003ull + 5, data[i]);
    return s;
}

DurableOptions with_snapshots(const TempDir& d, SyncMode sync = SyncMode::None) {
    return DurableOptions{WalOptions{sync}, d.snap()};
}

std::vector<std::uint8_t> file_bytes(const std::string& p) {
    std::ifstream in(p, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

void write_bytes(const std::string& p, const std::vector<std::uint8_t>& bytes) {
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
}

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
// 1. Format
// =============================================================================

TEST(SnapshotFormat, IncrementalCrcMatchesOneShot) {
    std::vector<std::uint8_t> bytes(1000);
    for (std::size_t i = 0; i < bytes.size(); ++i) bytes[i] = static_cast<std::uint8_t>(i * 31 + 7);
    const std::uint32_t whole = crc32(bytes);
    for (std::size_t cut : {0u, 1u, 499u, 999u, 1000u}) {
        const std::span<const std::uint8_t> all(bytes);
        EXPECT_EQ(crc32(all.subspan(cut), crc32(all.first(cut))), whole) << "cut " << cut;
    }
}

TEST(SnapshotFormat, EverythingRoundTripsBitForBit) {
    TempDir d;
    HNSWParams p = params(5, Metric::Cosine);
    p.M = 7;
    p.M0 = 21;
    p.ef_construction = 333;
    p.ef_search = 77;
    p.max_level = 9;
    p.seed = 0xFEEDFACECAFEBEEFull;
    p.prune_alpha = 1.0625;
    VectorStore store(5, Metric::Cosine);
    using L = std::numeric_limits<float>;
    store.insert(0, {1.f, -0.f, L::denorm_min(), L::max(), -L::lowest()});
    store.insert(std::numeric_limits<VectorId>::max(), {-1.f, 2.5f, 3.f, L::min(), 1e-30f});
    store.insert(1ull << 63, {0.1f, 0.2f, 0.3f, 0.4f, 0.5f});

    const SnapshotInfo written = write_snapshot(d.snap(), p, store, 12345, 678910, SyncMode::Full);
    EXPECT_EQ(written.file_bytes, fs::file_size(d.snap()));
    EXPECT_FALSE(fs::exists(snapshot_temp_path(d.snap())));  // renamed, not left behind

    const SnapshotData got = read_snapshot(d.snap());
    const HNSWParams& q = got.info.params;
    EXPECT_EQ(q.dim, 5u);
    EXPECT_EQ(q.metric, Metric::Cosine);
    EXPECT_EQ(q.M, 7u);
    EXPECT_EQ(q.M0, 21u);
    EXPECT_EQ(q.ef_construction, 333u);
    EXPECT_EQ(q.ef_search, 77u);
    EXPECT_EQ(q.max_level, 9);
    EXPECT_EQ(q.seed, p.seed);
    EXPECT_EQ(q.prune_alpha, 1.0625);
    EXPECT_EQ(got.info.wal_lsn, 12345u);
    EXPECT_EQ(got.info.log_id, 678910u);
    ASSERT_EQ(got.ids.size(), 3u);
    for (std::size_t r = 0; r < 3; ++r) {
        EXPECT_EQ(got.ids[r], store.id_at(r));  // insertion order kept
        for (std::size_t j = 0; j < 5; ++j) {
            EXPECT_EQ(std::bit_cast<std::uint32_t>(got.row(r)[j]), std::bit_cast<std::uint32_t>(store.row(r)[j]));
        }
    }
    // The header alone, without reading the vectors.
    const SnapshotInfo info = read_snapshot_info(d.snap());
    EXPECT_EQ(info.vectors, 3u);
    EXPECT_EQ(info.params.M0, 21u);
}

TEST(SnapshotFormat, FileSizeIsExactlyHeaderRowsAndChecksum) {
    TempDir d;
    const VectorStore store = store_with(1000, 32, 1);
    write_snapshot(d.snap(), params(32), store, 0, 0, SyncMode::None);
    EXPECT_EQ(fs::file_size(d.snap()), kSnapshotHeaderSize + 1000 * (8 + 4 * 32) + 4);

    const VectorStore empty(32, Metric::L2);
    write_snapshot(d.snap(), params(32), empty, 0, 0, SyncMode::None);
    EXPECT_EQ(fs::file_size(d.snap()), kSnapshotHeaderSize + 4);
    EXPECT_EQ(read_snapshot(d.snap()).ids.size(), 0u);
}

TEST(SnapshotFormat, ParamsMustMatchTheStore) {
    TempDir d;
    const VectorStore store = store_with(3, 8, 2);
    EXPECT_THROW(write_snapshot(d.snap(), params(16), store, 0, 0), std::invalid_argument);
    EXPECT_THROW(write_snapshot(d.snap(), params(8, Metric::Cosine), store, 0, 0), std::invalid_argument);
    EXPECT_FALSE(fs::exists(d.snap()));
}

// =============================================================================
// 2. Damage
// =============================================================================

TEST(SnapshotDamage, EveryTruncationIsDetected) {
    TempDir d;
    write_snapshot(d.snap(), params(4), store_with(5, 4, 3), 1, 2, SyncMode::None);
    const auto good = file_bytes(d.snap());
    for (std::size_t cut = 0; cut < good.size(); ++cut) {
        write_bytes(d.snap(), std::vector<std::uint8_t>(good.begin(), good.begin() + static_cast<long>(cut)));
        EXPECT_THROW(read_snapshot(d.snap()), std::runtime_error) << "cut at " << cut;
    }
}

TEST(SnapshotDamage, EverySingleBitFlipIsDetected) {
    TempDir d;
    write_snapshot(d.snap(), params(4), store_with(5, 4, 4), 1, 2, SyncMode::None);
    const auto good = file_bytes(d.snap());
    for (std::size_t byte = 0; byte < good.size(); ++byte) {
        for (int bit = 0; bit < 8; ++bit) {
            auto bad = good;
            bad[byte] ^= static_cast<std::uint8_t>(1u << bit);
            write_bytes(d.snap(), bad);
            EXPECT_THROW(read_snapshot(d.snap()), std::runtime_error) << "byte " << byte << " bit " << bit;
        }
    }
}

TEST(SnapshotDamage, ExtraBytesAndWrongFilesAreRejectedWithReasons) {
    TempDir d;
    write_snapshot(d.snap(), params(4), store_with(5, 4, 5), 1, 2, SyncMode::None);
    auto bytes = file_bytes(d.snap());
    auto expect_error = [&](const std::vector<std::uint8_t>& b, const std::string& reason) {
        write_bytes(d.snap(), b);
        try {
            read_snapshot(d.snap());
            ADD_FAILURE() << "accepted: " << reason;
        } catch (const std::runtime_error& e) {
            EXPECT_NE(std::string(e.what()).find(reason), std::string::npos) << e.what();
        }
    };
    auto extended = bytes;
    extended.push_back(0);
    expect_error(extended, "truncated or extended");
    auto wrong_magic = bytes;
    wrong_magic[0] = 'X';
    expect_error(wrong_magic, "bad magic");
    auto wrong_version = bytes;
    wrong_version[4] = 3;
    expect_error(wrong_version, "unsupported version 3");
    auto old_version = bytes;
    old_version[4] = 1;
    expect_error(old_version, "version 1, written before log compaction");
    auto huge_count = bytes;
    for (int i = 81; i < 89; ++i) huge_count[i] = 0xFF;  // 2^64 - 1 vectors
    expect_error(huge_count, "does not match");
    EXPECT_THROW(read_snapshot((d.dir / "missing").string()), std::runtime_error);
}

// =============================================================================
// 3. Atomic write
// =============================================================================

TEST(SnapshotAtomic, StrayTempFileIsIgnoredAndOverwritten) {
    TempDir d;
    write_snapshot(d.snap(), params(8), store_with(10, 8, 6), 3, 4, SyncMode::None);
    write_bytes(snapshot_temp_path(d.snap()), {1, 2, 3});  // left by a crash mid-save
    EXPECT_EQ(read_snapshot(d.snap()).ids.size(), 10u);   // readers never look at it
    write_snapshot(d.snap(), params(8), store_with(20, 8, 7), 5, 6, SyncMode::None);
    EXPECT_EQ(read_snapshot(d.snap()).ids.size(), 20u);
    EXPECT_FALSE(fs::exists(snapshot_temp_path(d.snap())));
}

TEST(SnapshotAtomic, FailedSaveLeavesTheOldSnapshotIntact) {
    // In a child process, cap file sizes so the NEW snapshot can't be written
    // completely. The save must throw, remove its temporary file, and leave
    // the old snapshot byte for byte as it was.
    TempDir d;
    write_snapshot(d.snap(), params(16), store_with(50, 16, 8), 1, 1, SyncMode::None);
    const auto old_bytes = file_bytes(d.snap());
    const pid_t child = ::fork();
    ASSERT_GE(child, 0);
    if (child == 0) {
        int code = 0;
        ::signal(SIGXFSZ, SIG_IGN);
        const rlim_t limit = static_cast<rlim_t>(old_bytes.size() * 2);
        rlimit rl{limit, limit};
        if (::setrlimit(RLIMIT_FSIZE, &rl) != 0) ::_exit(90);
        try {
            write_snapshot(d.snap(), params(16), store_with(500, 16, 9), 2, 2, SyncMode::Full);
            code |= 1;  // should have failed
        } catch (const std::runtime_error&) {
        } catch (...) {
            code |= 2;
        }
        if (fs::exists(snapshot_temp_path(d.snap()))) code |= 4;
        ::_exit(code);
    }
    int status = 0;
    ASSERT_EQ(::waitpid(child, &status, 0), child);
    ASSERT_TRUE(WIFEXITED(status));
    EXPECT_EQ(WEXITSTATUS(status), 0) << "failure bits: " << WEXITSTATUS(status);
    EXPECT_EQ(file_bytes(d.snap()), old_bytes);
    EXPECT_EQ(read_snapshot(d.snap()).ids.size(), 50u);
}

TEST(SnapshotAtomic, KilledMidSaveLeavesACompleteOldOrNewSnapshot) {
    // A child saves two different states, A (2000 vectors) and B (3000),
    // alternately and forever; the parent kills it at varying moments. The
    // snapshot file must always be complete and exactly A or B, never a mix
    // or a fragment.
    TempDir d;
    const VectorStore a = store_with(2000, 32, 10);
    const VectorStore b = store_with(3000, 32, 11);
    write_snapshot(d.snap(), params(32), a, 1, 1, SyncMode::None);
    for (int round = 0; round < 8; ++round) {
        const pid_t child = ::fork();
        ASSERT_GE(child, 0);
        if (child == 0) {
            try {
                for (std::uint64_t i = 0;; ++i) {
                    write_snapshot(d.snap(), params(32), i % 2 ? b : a, i % 2 ? 2 : 1, 0, SyncMode::None);
                }
            } catch (...) {
                ::_exit(3);
            }
        }
        ::usleep(static_cast<useconds_t>(3000 + round * 4100));  // vary the kill moment
        ::kill(child, SIGKILL);
        int status = 0;
        ::waitpid(child, &status, 0);
        ASSERT_TRUE(WIFSIGNALED(status)) << "child exited on its own, status " << status;

        const SnapshotData s = read_snapshot(d.snap());  // throws if damaged
        const VectorStore& expected = s.info.wal_lsn == 2 ? b : a;
        ASSERT_EQ(s.ids.size(), expected.size()) << "round " << round;
        for (std::size_t r = 0; r < s.ids.size(); r += 97) {
            ASSERT_EQ(s.ids[r], expected.id_at(r)) << "round " << round;
        }
    }
}

// =============================================================================
// 4. Saving and restoring a database
// =============================================================================

TEST(SnapshotRestore, SnapshotPlusLogTailRestoresTheIdenticalState) {
    TempDir d;
    const auto data = random_vectors(2500, 16, 20);
    const auto queries = random_vectors(30, 16, 21);
    std::vector<std::vector<NodeId>> live_graph;
    std::vector<std::vector<SearchResult>> live_results;
    {
        DurableHNSWIndex db(params(), d.wal(), with_snapshots(d));
        for (VectorId id = 0; id < 2000; ++id) db.insert(id, data[id]);
        const SnapshotInfo info = db.save_snapshot();
        EXPECT_EQ(info.vectors, 2000u);
        EXPECT_EQ(info.wal_lsn, 2000u);                // first LSN not in the snapshot
        EXPECT_EQ(info.log_id, db.wal().log_id());
        EXPECT_EQ(db.wal().record_count(), 0u);         // the covered records were retired
        EXPECT_EQ(db.wal().base_lsn(), 2000u);
        for (VectorId id = 2000; id < 2500; ++id) db.insert(id, data[id]);  // after the snapshot
        live_graph = graph_snapshot(db.index());
        for (const auto& q : queries) live_results.push_back(db.search(q, 10));
    }
    DurableHNSWIndex db(params(), d.wal(), with_snapshots(d));
    const ReplayReport& r = db.recovery();
    EXPECT_TRUE(r.snapshot_loaded);
    EXPECT_EQ(r.snapshot_vectors, 2000u);
    EXPECT_EQ(r.records_read, 500u);      // the log holds only what came after the snapshot
    EXPECT_EQ(r.records_skipped, 0u);
    EXPECT_EQ(r.inserts_applied, 500u);
    EXPECT_FALSE(r.snapshot_written);
    EXPECT_EQ(db.size(), 2500u);
    EXPECT_EQ(graph_snapshot(db.index()), live_graph);
    for (std::size_t i = 0; i < queries.size(); ++i) {
        const auto got = db.search(queries[i], 10);
        ASSERT_EQ(got.size(), live_results[i].size());
        for (std::size_t j = 0; j < got.size(); ++j) EXPECT_EQ(got[j].id, live_results[i][j].id);
    }
}

TEST(SnapshotRestore, RepeatedSaveAndRestoreCycles) {
    TempDir d;
    const auto data = random_vectors(1200, 8, 22);
    std::size_t next = 0;
    for (int cycle = 0; cycle < 6; ++cycle) {
        DurableHNSWIndex db(params(8), d.wal(), with_snapshots(d));
        ASSERT_EQ(db.size(), next) << "cycle " << cycle;
        for (int i = 0; i < 200; ++i, ++next) db.insert(next, data[next]);
        if (cycle % 2 == 0) db.save_snapshot();  // every other cycle ends with a log tail
    }
    DurableHNSWIndex db(params(8), d.wal(), with_snapshots(d));
    EXPECT_EQ(db.size(), 1200u);
    EXPECT_TRUE(db.index().check_invariants().empty());
}

TEST(SnapshotRestore, FirstStartWritesTheConfiguration) {
    TempDir d;
    HNSWParams p = params(24, Metric::Cosine);
    p.M = 20;
    {
        DurableHNSWIndex db(p, d.wal(), with_snapshots(d));
        EXPECT_TRUE(db.recovery().snapshot_written);
    }
    // A tool can learn the collection's parameters without being told them.
    const SnapshotInfo info = read_snapshot_info(d.snap());
    EXPECT_EQ(info.params.dim, 24u);
    EXPECT_EQ(info.params.metric, Metric::Cosine);
    EXPECT_EQ(info.params.M, 20u);
    DurableHNSWIndex reopened(info.params, d.wal(), with_snapshots(d));
    EXPECT_TRUE(reopened.recovery().snapshot_loaded);
}

TEST(SnapshotRestore, EnablingSnapshotsOnAnExistingLogCoversIt) {
    TempDir d;
    const auto data = random_vectors(300, 16, 23);
    {
        DurableHNSWIndex db(params(), d.wal(), WalOptions{SyncMode::None});  // no snapshots
        for (VectorId id = 0; id < 300; ++id) db.insert(id, data[id]);
    }
    {
        DurableHNSWIndex db(params(), d.wal(), with_snapshots(d));
        EXPECT_EQ(db.recovery().inserts_applied, 300u);
        EXPECT_TRUE(db.recovery().snapshot_written);
    }
    DurableHNSWIndex db(params(), d.wal(), with_snapshots(d));
    EXPECT_EQ(db.recovery().records_read, 0u);  // the startup checkpoint retired them
    EXPECT_EQ(db.recovery().snapshot_vectors, 300u);
    EXPECT_EQ(db.size(), 300u);
}

TEST(SnapshotRestore, ConfigurationMismatchRefusesButEfSearchMayChange) {
    TempDir d;
    { DurableHNSWIndex db(params(), d.wal(), with_snapshots(d)); }
    for (auto [field, change] : std::vector<std::pair<std::string, void (*)(HNSWParams&)>>{
             {"M", [](HNSWParams& p) { p.M = 16; }},
             {"seed", [](HNSWParams& p) { p.seed = 7; }},
             {"metric", [](HNSWParams& p) { p.metric = Metric::Cosine; }},
             {"ef_construction", [](HNSWParams& p) { p.ef_construction = 64; }}}) {
        HNSWParams p = params();
        change(p);
        try {
            DurableHNSWIndex db(p, d.wal(), with_snapshots(d));
            ADD_FAILURE() << "opened with a different " << field;
        } catch (const std::runtime_error& e) {
            EXPECT_NE(std::string(e.what()).find("different " + field), std::string::npos) << e.what();
        }
    }
    HNSWParams p = params();
    p.ef_search = 300;  // query-time setting: allowed
    DurableHNSWIndex db(p, d.wal(), with_snapshots(d));
    EXPECT_EQ(db.index().params().ef_search, 300u);
}

TEST(SnapshotRestore, LogThatDoesNotMatchTheSnapshotRefusesToStart) {
    const auto data = random_vectors(100, 16, 24);
    {
        // The log was lost: the snapshot points past its end.
        TempDir d;
        {
            DurableHNSWIndex db(params(), d.wal(), with_snapshots(d));
            for (VectorId id = 0; id < 100; ++id) db.insert(id, data[id]);
            db.save_snapshot();
        }
        fs::remove(d.wal());
        EXPECT_THROW(DurableHNSWIndex(params(), d.wal(), with_snapshots(d)), std::runtime_error);
    }
    {
        // A different log of the right length: the snapshot's position isn't
        // a record boundary in it.
        TempDir d;
        {
            DurableHNSWIndex db(params(), d.wal(), with_snapshots(d));
            for (VectorId id = 0; id < 10; ++id) db.insert(id, data[id]);
            db.save_snapshot();
        }
        fs::remove(d.wal());
        {
            WriteAheadLog other(d.wal(), WalOptions{SyncMode::None});
            for (int i = 0; i < 200; ++i) other.append_delete(static_cast<VectorId>(i));  // 24-byte records
        }
        try {
            DurableHNSWIndex db(params(), d.wal(), with_snapshots(d));
            FAIL() << "started from a snapshot of another log";
        } catch (const std::runtime_error& e) {
            EXPECT_NE(std::string(e.what()).find("does not match the log"), std::string::npos) << e.what();
        }
    }
}

TEST(SnapshotRestore, CorruptSnapshotRefusesToStart) {
    TempDir d;
    {
        DurableHNSWIndex db(params(4), d.wal(), with_snapshots(d));
        db.insert(1, {1.f, 2.f, 3.f, 4.f});
        db.save_snapshot();
    }
    auto bytes = file_bytes(d.snap());
    bytes[bytes.size() - 10] ^= 0x01;
    write_bytes(d.snap(), bytes);
    try {
        DurableHNSWIndex db(params(4), d.wal(), with_snapshots(d));
        FAIL() << "started from a corrupt snapshot";
    } catch (const std::runtime_error& e) {
        EXPECT_NE(std::string(e.what()).find("checksum mismatch"), std::string::npos) << e.what();
    }
}

TEST(SnapshotRestore, SavingWithSnapshotsDisabledIsAnError) {
    TempDir d;
    DurableHNSWIndex db(params(), d.wal(), WalOptions{SyncMode::None});
    EXPECT_THROW(db.save_snapshot(), std::logic_error);
}

TEST(SnapshotRestore, DurableSaveSyncsTheLogFirst) {
    TempDir d;
    DurableHNSWIndex db(params(4), d.wal(), with_snapshots(d, SyncMode::Fsync));
    db.insert(1, {1.f, 2.f, 3.f, 4.f});
    const std::uint64_t before = db.wal().stats().syncs;
    db.save_snapshot();
    EXPECT_EQ(db.wal().stats().syncs, before + 1);
}

TEST(SnapshotConcurrency, SavesDuringInsertsAndSearchesStayConsistent) {
    // Writers insert, readers search, and another thread saves snapshots in a
    // loop. Every snapshot must be internally consistent (its vectors are
    // exactly the first wal_lsn inserts), and a restart must rebuild the
    // live graph exactly.
    TempDir d;
    constexpr int kWriters = 3, kPerWriter = 300;
    const auto data = random_vectors(kWriters * kPerWriter, 16, 25);
    std::vector<std::vector<NodeId>> live;
    {
        DurableHNSWIndex db(params(), d.wal(), with_snapshots(d));
        std::atomic<bool> done{false};
        std::atomic<int> saves{0};
        std::thread saver([&] {
            while (!done) {
                const SnapshotInfo info = db.save_snapshot();
                EXPECT_EQ(info.vectors, info.wal_lsn);  // vectors and log position agree
                ++saves;
            }
        });
        std::thread reader([&] {
            const auto q = random_vectors(1, 16, 26)[0];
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
        saver.join();
        reader.join();
        EXPECT_GT(saves.load(), 0);
        live = graph_snapshot(db.index());
    }
    DurableHNSWIndex db(params(), d.wal(), with_snapshots(d));
    EXPECT_EQ(db.size(), data.size());
    EXPECT_EQ(graph_snapshot(db.index()), live);
}

TEST(SnapshotCrash, KilledWhileInsertingAndSnapshottingLosesNothing) {
    // A child inserts and saves a snapshot every 50 inserts, reporting each
    // acknowledged insert. Killed at varying moments (possibly mid-save), a
    // restart must restore every acknowledged insert.
    const auto data = random_vectors(4000, 16, 27);
    for (int round = 0; round < 3; ++round) {
        TempDir d;
        int pipefd[2];
        ASSERT_EQ(::pipe(pipefd), 0);
        const pid_t child = ::fork();
        ASSERT_GE(child, 0);
        if (child == 0) {
            ::close(pipefd[0]);
            try {
                DurableHNSWIndex db(params(), d.wal(), with_snapshots(d, SyncMode::Fsync));
                for (VectorId id = 0; id < data.size(); ++id) {
                    db.insert(id, data[id]);
                    if (::write(pipefd[1], &id, sizeof id) != sizeof id) ::_exit(4);
                    if (id % 50 == 49) db.save_snapshot();
                }
            } catch (...) {
                ::_exit(3);
            }
            ::_exit(0);
        }
        ::close(pipefd[1]);
        const VectorId kill_after = 120 + 90 * static_cast<VectorId>(round);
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

        DurableHNSWIndex db(params(), d.wal(), with_snapshots(d));
        EXPECT_TRUE(db.recovery().snapshot_loaded) << "round " << round;
        ASSERT_GE(db.size(), acked + 1) << "round " << round << ": lost acknowledged inserts";
        for (VectorId id = 0; id < db.size(); ++id) ASSERT_TRUE(db.contains(id)) << "round " << round;
        EXPECT_TRUE(db.index().check_invariants().empty());
    }
}
