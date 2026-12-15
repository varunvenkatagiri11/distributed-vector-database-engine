// =============================================================================
// bench_wal.cpp: what durability costs
// =============================================================================
//
// PURPOSE
//   Measures the write-ahead log and the durable index, to choose defaults
//   and show the trade-offs:
//     1. WAL appends per second under each SyncMode, one record per call, and
//        with group commit (append_batch) where one sync covers many records;
//     2. durable inserts (validate + log + HNSW insert) against plain HNSW
//        inserts, to see what share of an insert the log adds;
//     3. startup replay time: how long a restart takes to rebuild the graph;
//     4. snapshots: save time and size, and restore (snapshot + log tail)
//        time against replaying the whole log;
//     5. checkpoints: log size with and without automatic checkpoints, and
//        what they cost in insert throughput.
//
// Usage:
//   bench_wal [--dim 128] [--n 20000] [--dir /tmp]
// Prints Markdown tables; benchmarks/results/wal_benchmark.md is a saved run.
// Build in Release (cmake -DCMAKE_BUILD_TYPE=Release) for meaningful numbers.
//
// Note: sync timings depend entirely on the storage device and file system
// (an SSD, a laptop's NVMe drive, a cloud volume all differ by orders of
// magnitude), and the log file must live on a real disk, not tmpfs, to mean
// anything.

#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

#include "vecdb/durable_index.h"
#include "vecdb/hnsw_index.h"
#include "vecdb/portable_random.h"
#include "vecdb/snapshot.h"
#include "vecdb/storage.h"

using namespace vecdb;
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

namespace {

double seconds_since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

const char* mode_name(SyncMode m) {
    switch (m) {
        case SyncMode::None: return "None";
        case SyncMode::Fsync: return "Fsync";
        case SyncMode::Full: return "Full";
    }
    return "?";
}

std::vector<Vector> make_vectors(std::size_t n, std::size_t dim) {
    std::mt19937 rng(1);
    PortableNormal<float> coord;
    std::vector<Vector> out(n, Vector(dim));
    for (auto& v : out)
        for (auto& x : v) x = coord(rng);
    return out;
}

HNSWParams index_params(std::size_t dim) {
    HNSWParams p;
    p.dim = dim;
    p.M = 16;
    p.ef_construction = 200;
    return p;
}

}  // namespace

int main(int argc, char** argv) {
    std::size_t dim = 128, n = 20'000;
    fs::path dir = fs::temp_directory_path();
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!std::strcmp(argv[i], "--dim")) dim = std::strtoul(argv[i + 1], nullptr, 10);
        else if (!std::strcmp(argv[i], "--n")) n = std::strtoul(argv[i + 1], nullptr, 10);
        else if (!std::strcmp(argv[i], "--dir")) dir = argv[i + 1];
    }
    const fs::path log = dir / ("bench_wal_" + std::to_string(::getpid()) + ".log");
    const auto data = make_vectors(n, dim);
    std::printf("dim %zu, %zu vectors, record size %zu bytes, log in %s\n\n", dim, n,
                encoded_size(insert_record(0, data[0])), dir.c_str());

    // ---- 1. Raw WAL appends -----------------------------------------------------
    std::printf("## WAL appends\n\n| Sync mode | Records per call | Records | Appends/s | Records/s | Mean latency per call |\n|---|---:|---:|---:|---:|---:|\n");
    auto run_appends = [&](SyncMode mode, std::size_t batch, std::size_t count) {
        fs::remove(log);
        WriteAheadLog wal(log.string(), WalOptions{mode});
        std::vector<Record> pending;
        const auto t = Clock::now();
        std::size_t calls = 0;
        for (std::size_t i = 0; i < count; ++i) {
            if (batch == 1) {
                wal.append_insert(i, data[i % n]);
                ++calls;
            } else {
                pending.push_back(insert_record(i, data[i % n]));
                if (pending.size() == batch) {
                    wal.append_batch(pending);
                    pending.clear();
                    ++calls;
                }
            }
        }
        const double s = seconds_since(t);
        std::printf("| %s | %zu | %zu | %.0f | %.0f | %.1f µs |\n", mode_name(mode), batch, count, calls / s,
                    count / s, 1e6 * s / static_cast<double>(calls));
    };
    run_appends(SyncMode::None, 1, n);
    run_appends(SyncMode::Fsync, 1, std::min<std::size_t>(n, 5000));
    run_appends(SyncMode::Full, 1, std::min<std::size_t>(n, 1000));
    run_appends(SyncMode::Full, 10, std::min<std::size_t>(n, 5000));
    run_appends(SyncMode::Full, 100, n);

    // ---- 2. Durable inserts vs plain HNSW inserts ---------------------------------
    std::printf("\n## Inserts into HNSW (M 16, ef_construction 200)\n\n| Path | Inserts | Inserts/s | Mean latency |\n|---|---:|---:|---:|\n");
    const std::size_t m = std::min<std::size_t>(n, 5000);
    {
        HNSWIndex plain(index_params(dim));
        const auto t = Clock::now();
        for (std::size_t i = 0; i < m; ++i) plain.insert(i, data[i]);
        const double s = seconds_since(t);
        std::printf("| HNSWIndex (in memory only) | %zu | %.0f | %.0f µs |\n", m, m / s, 1e6 * s / m);
    }
    for (SyncMode mode : {SyncMode::None, SyncMode::Fsync, SyncMode::Full}) {
        fs::remove(log);
        DurableHNSWIndex db(index_params(dim), log.string(), WalOptions{mode});
        const auto t = Clock::now();
        for (std::size_t i = 0; i < m; ++i) db.insert(i, data[i]);
        const double s = seconds_since(t);
        std::printf("| DurableHNSWIndex, %s | %zu | %.0f | %.0f µs |\n", mode_name(mode), m, m / s, 1e6 * s / m);
    }

    // ---- 3. Startup replay ------------------------------------------------------------
    std::printf("\n## Startup replay\n\n| Logged inserts | Log size | Replay time | Inserts/s |\n|---:|---:|---:|---:|\n");
    {
        fs::remove(log);
        {
            DurableHNSWIndex db(index_params(dim), log.string(), WalOptions{SyncMode::None});
            for (std::size_t i = 0; i < n; ++i) db.insert(i, data[i]);
            db.sync();
        }
        DurableHNSWIndex db(index_params(dim), log.string(), WalOptions{SyncMode::None});
        const ReplayReport& r = db.recovery();
        std::printf("| %zu | %.1f MiB | %.2f s | %.0f |\n", r.inserts_applied,
                    static_cast<double>(fs::file_size(log)) / (1 << 20), r.seconds, r.inserts_applied / r.seconds);
    }
    // ---- 4. Snapshots ---------------------------------------------------------------
    // Save a snapshot of n vectors, then restore from it with a log tail of
    // 10% more inserts. The inserts run without syncing (to keep the run
    // short); the save is timed both with and without a Full sync.
    std::printf("\n## Snapshots (%zu vectors)\n\n| Step | Time | Detail |\n|---|---:|---|\n", n);
    {
        const fs::path snap = dir / ("bench_wal_" + std::to_string(::getpid()) + ".snap");
        fs::remove(log);
        fs::remove(snap);
        const std::size_t tail = n / 10;
        const auto extra = make_vectors(n + tail, dim);
        {
            DurableHNSWIndex db(index_params(dim), log.string(), DurableOptions{WalOptions{SyncMode::None}, snap.string()});
            for (std::size_t i = 0; i < n; ++i) db.insert(i, extra[i]);
            const fs::path full = dir / ("bench_wal_full_" + std::to_string(::getpid()) + ".snap");
            for (SyncMode mode : {SyncMode::None, SyncMode::Full}) {
                const auto t = Clock::now();
                const SnapshotInfo info = write_snapshot(full.string(), db.index().params(), db.index().store(),
                                                         db.wal().end_lsn(), db.wal().log_id(), mode);
                const double s = seconds_since(t);
                std::printf("| write snapshot, sync %s | %.3f s | %.1f MiB, %.0f MiB/s |\n", mode_name(mode), s,
                            info.file_bytes / double(1 << 20), info.file_bytes / double(1 << 20) / s);
            }
            fs::remove(full);
            db.save_snapshot();  // the one the restore below starts from
            for (std::size_t i = n; i < n + tail; ++i) db.insert(i, extra[i]);
        }
        {
            const auto t = Clock::now();
            const SnapshotData data = read_snapshot(snap.string());
            std::printf("| read_snapshot (load + verify only) | %.3f s | %zu vectors |\n", seconds_since(t), data.ids.size());
        }
        {
            DurableHNSWIndex db(index_params(dim), log.string(), DurableOptions{WalOptions{SyncMode::None}, snap.string()});
            const ReplayReport& r = db.recovery();
            std::printf("| restore: snapshot + log tail | %.2f s | %zu from snapshot, %zu from log |\n", r.seconds,
                        r.snapshot_vectors, r.inserts_applied);
        }
        fs::remove(snap);
    }

    // ---- 5. Checkpoints: does the log stay bounded, and at what cost? -----------------------
    std::printf("\n## Log growth with automatic checkpoints (%zu inserts, no sync)\n\n"
                "| checkpoint_log_bytes | Inserts/s | Final log | Largest log | Checkpoints |\n|---|---:|---:|---:|---:|\n", n);
    for (std::uint64_t threshold : {std::uint64_t{0}, std::uint64_t{4} << 20, std::uint64_t{1} << 20}) {
        const fs::path snap = dir / ("bench_ckpt_" + std::to_string(::getpid()) + ".snap");
        fs::remove(log);
        fs::remove(snap);
        DurableOptions o{WalOptions{SyncMode::None}, threshold ? snap.string() : std::string{}, threshold};
        DurableHNSWIndex db(index_params(dim), log.string(), o);
        std::uint64_t largest = 0;
        const auto t = Clock::now();
        for (std::size_t i = 0; i < n; ++i) {
            db.insert(i, data[i]);
            largest = std::max(largest, db.wal().size_bytes());
        }
        const double s = seconds_since(t);
        std::printf("| %s | %.0f | %.2f MiB | %.2f MiB | %llu |\n",
                    threshold ? (std::to_string(threshold >> 20) + " MiB").c_str() : "off (no snapshots)", n / s,
                    db.wal().size_bytes() / double(1 << 20), largest / double(1 << 20),
                    static_cast<unsigned long long>(db.checkpoint_stats().checkpoints));
        fs::remove(snap);
    }
    fs::remove(log);
    return 0;
}
