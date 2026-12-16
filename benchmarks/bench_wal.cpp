// =============================================================================
// bench_wal.cpp: what durability costs
// =============================================================================
//
// PURPOSE
//   Measures the write-ahead log on its own: appends per second under each
//   SyncMode, one record per call, and with group commit (append_batch),
//   where one sync covers many records. This is what decides the sync
//   defaults and shows what batching could buy.
//
//   Everything at the level of the database (durable insert latency, file
//   sizes, snapshots, recovery, checkpoints) is in bench_storage.cpp, run via
//   benchmarks/run_storage_benchmark.py.
//
// Usage:
//   bench_wal [--dim 128] [--n 20000] [--dir /tmp]
// Prints a Markdown table; benchmarks/results/wal_benchmark.md is a saved run.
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

#include "vecdb/portable_random.h"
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

    fs::remove(log);
    return 0;
}
