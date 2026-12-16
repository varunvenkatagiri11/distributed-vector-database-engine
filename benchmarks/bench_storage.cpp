// =============================================================================
// bench_storage.cpp: persistent storage and recovery benchmark
// =============================================================================
//
// PURPOSE
//   Measures everything durability costs, in one reproducible run:
//     1. INSERT LATENCY AND THROUGHPUT: per-insert latency (mean, p50, p95,
//        p99, max) and inserts/s for the in-memory HNSWIndex and for
//        DurableHNSWIndex under each SyncMode, on identical data, plus the
//        latency of the log append alone so the log's share is visible;
//     2. FILE SIZES: write-ahead log and snapshot bytes per vector, against
//        the raw data size (id + floats), and the log after a checkpoint;
//     3. SNAPSHOT CREATION TIME: with and without syncing to disk;
//     4. RECOVERY TIME: restart from (a) the log alone, (b) a snapshot alone,
//        (c) a snapshot plus a 10% log tail, each split into reading +
//        verifying the files and rebuilding the HNSW graph, against building
//        the same graph from scratch in memory;
//     5. CHECKPOINTS: log size over a long insert run with automatic
//        checkpoints at different thresholds, and what they cost.
//
// REPRODUCIBILITY
//   * Data is generated from fixed seeds (PortableNormal, identical on every
//     platform), and the index seed is fixed, so every run builds the same
//     graphs and writes byte-identical files.
//   * Timed measurements are repeated --reps times; the report gives the
//     median and the range, so one noisy run doesn't decide a number.
//   * Results go to a JSON file (--json) that run_storage_benchmark.py turns
//     into benchmarks/results/storage_benchmark.md together with the
//     machine, OS, compiler, file system and git commit they came from.
//
// Usage (prefer the runner script, which builds the report):
//   bench_storage [--dim 128] [--sizes 10000,50000,100000] [--latency-n 3000]
//                 [--reps 3] [--dir benchmarks/data/storage] [--json out.json]
// Progress goes to stderr. Build in Release for meaningful numbers.
//
// Note: --dir must be on a real disk (not tmpfs); sync timings depend
// entirely on the storage device and file system.

#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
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

// ---- Small helpers ------------------------------------------------------------------------

double seconds_since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

const char* mode_name(SyncMode m) {
    switch (m) {
        case SyncMode::None: return "None";
        case SyncMode::Fsync: return "Fsync";
        case SyncMode::Full: return "Full";
    }
    return "?";
}

// n vectors of `dim` standard-normal floats from a fixed seed.
std::vector<Vector> make_vectors(std::size_t n, std::size_t dim, unsigned seed) {
    std::mt19937 rng(seed);
    PortableNormal<float> coord;
    std::vector<Vector> out(n, Vector(dim));
    for (auto& v : out)
        for (auto& x : v) x = coord(rng);
    return out;
}

// The same index settings as the HNSW benchmark: M 16, ef_construction 200.
HNSWParams index_params(std::size_t dim) {
    HNSWParams p;
    p.dim = dim;
    p.M = 16;
    p.ef_construction = 200;
    p.seed = 42;
    return p;
}

// Nearest-rank percentile of an already sorted sample.
double percentile(const std::vector<double>& sorted, double p) {
    if (sorted.empty()) return 0;
    const auto rank = static_cast<std::size_t>(p / 100.0 * static_cast<double>(sorted.size() - 1) + 0.5);
    return sorted[std::min(rank, sorted.size() - 1)];
}

// ---- JSON output ----------------------------------------------------------------------------
// A tiny writer: enough for numbers, strings, objects and arrays, with
// commas placed automatically.

class Json {
public:
    Json& open(const char* key, char bracket) {
        comma();
        if (key) out_ << '"' << key << "\":";
        out_ << bracket;
        first_ = true;
        return *this;
    }
    Json& close(char bracket) {
        out_ << bracket;
        first_ = false;
        return *this;
    }
    Json& num(const char* key, double v) {
        comma();
        if (key) out_ << '"' << key << "\":";
        out_ << v;
        return *this;
    }
    Json& str(const char* key, const std::string& v) {
        comma();
        out_ << '"' << key << "\":\"" << v << '"';
        return *this;
    }
    // {"median":..,"min":..,"max":..} of repeated measurements.
    Json& reps(const char* key, std::vector<double> v) {
        std::sort(v.begin(), v.end());
        open(key, '{');
        num("median", v[v.size() / 2]).num("min", v.front()).num("max", v.back());
        return close('}');
    }
    // {"mean","p50","p95","p99","max"} of a latency sample, in microseconds.
    Json& latency(const char* key, std::vector<double> us) {
        std::sort(us.begin(), us.end());
        double sum = 0;
        for (double x : us) sum += x;
        open(key, '{');
        num("mean", sum / static_cast<double>(us.size()))
            .num("p50", percentile(us, 50))
            .num("p95", percentile(us, 95))
            .num("p99", percentile(us, 99))
            .num("max", us.back())
            .num("samples", static_cast<double>(us.size()));
        return close('}');
    }
    std::string text() const { return out_.str(); }

private:
    void comma() {
        if (!first_) out_ << ',';
        first_ = false;
    }
    std::ostringstream out_;
    bool first_ = true;
};

// ---- Measurement pieces -----------------------------------------------------------------------

// A fresh, empty directory.
fs::path fresh_dir(const fs::path& base, const std::string& name) {
    const fs::path d = base / name;
    fs::remove_all(d);
    fs::create_directories(d);
    return d;
}

// Opens a durable index over existing files and returns (recovery seconds).
double time_open(const HNSWParams& p, const fs::path& wal, const std::string& snapshot) {
    DurableOptions o;
    o.wal.sync = SyncMode::None;  // recovery reads; the sync mode doesn't change what it does
    o.snapshot_path = snapshot;
    o.checkpoint_log_bytes = 0;
    const auto t = Clock::now();
    DurableHNSWIndex db(p, wal.string(), o);
    return seconds_since(t);
}

}  // namespace

int main(int argc, char** argv) {
    // ---- Arguments ---------------------------------------------------------------------------
    std::size_t dim = 128, latency_n = 3000, reps = 3;
    std::vector<std::size_t> sizes = {10'000, 50'000, 100'000};
    fs::path base = "benchmarks/data/storage";
    std::string json_path;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string a = argv[i];
        if (a == "--dim") dim = std::strtoul(argv[i + 1], nullptr, 10);
        else if (a == "--latency-n") latency_n = std::strtoul(argv[i + 1], nullptr, 10);
        else if (a == "--reps") reps = std::max<std::size_t>(1, std::strtoul(argv[i + 1], nullptr, 10));
        else if (a == "--dir") base = argv[i + 1];
        else if (a == "--json") json_path = argv[i + 1];
        else if (a == "--sizes") {
            sizes.clear();
            std::stringstream ss(argv[i + 1]);
            for (std::string s; std::getline(ss, s, ',');) sizes.push_back(std::strtoul(s.c_str(), nullptr, 10));
        }
    }
    fs::create_directories(base);
    const HNSWParams params = index_params(dim);
    const std::size_t max_n = *std::max_element(sizes.begin(), sizes.end());
    const auto data = make_vectors(std::max(max_n, std::max<std::size_t>(latency_n, 20'000)), dim, 1);
    const std::size_t record_bytes = encoded_size(insert_record(0, data[0]));

    Json j;
    j.open(nullptr, '{');
    j.open("config", '{')
        .num("dim", static_cast<double>(dim))
        .num("M", static_cast<double>(params.M))
        .num("ef_construction", static_cast<double>(params.ef_construction))
        .num("latency_n", static_cast<double>(latency_n))
        .num("reps", static_cast<double>(reps))
        .num("record_bytes", static_cast<double>(record_bytes))
        .num("raw_bytes_per_vector", static_cast<double>(8 + 4 * dim))
        .str("dir", fs::absolute(base).string())
        .close('}');

    // ---- 1. Insert latency and throughput ----------------------------------------------------
    // The same latency_n vectors into a fresh index each time. Latency grows
    // with the index (each insert searches it), identically for every path,
    // so the paths are comparable.
    std::fprintf(stderr, "[1/5] insert latency, %zu inserts x %zu reps per path\n", latency_n, reps);
    j.open("insert_latency", '[');
    {
        // In memory only.
        std::vector<double> lat, tput;
        for (std::size_t r = 0; r < reps; ++r) {
            HNSWIndex index(params);
            const auto t0 = Clock::now();
            for (std::size_t i = 0; i < latency_n; ++i) {
                const auto t = Clock::now();
                index.insert(i, data[i]);
                lat.push_back(1e6 * seconds_since(t));
            }
            tput.push_back(static_cast<double>(latency_n) / seconds_since(t0));
        }
        j.open(nullptr, '{').str("path", "in-memory").reps("inserts_per_s", tput).latency("latency_us", lat).close('}');
    }
    for (SyncMode mode : {SyncMode::None, SyncMode::Fsync, SyncMode::Full}) {
        std::fprintf(stderr, "      durable, sync %s\n", mode_name(mode));
        std::vector<double> lat, tput, append_lat;
        for (std::size_t r = 0; r < reps; ++r) {
            const fs::path d = fresh_dir(base, "latency");
            {
                DurableHNSWIndex db(params, (d / "wal.log").string(), WalOptions{mode});
                const auto t0 = Clock::now();
                for (std::size_t i = 0; i < latency_n; ++i) {
                    const auto t = Clock::now();
                    db.insert(i, data[i]);
                    lat.push_back(1e6 * seconds_since(t));
                }
                tput.push_back(static_cast<double>(latency_n) / seconds_since(t0));
            }
            // The log append on its own (same records, same sync), to show
            // how much of a durable insert is the log.
            WriteAheadLog wal((d / "append_only.log").string(), WalOptions{mode});
            for (std::size_t i = 0; i < latency_n; ++i) {
                const auto t = Clock::now();
                wal.append_insert(i, data[i]);
                append_lat.push_back(1e6 * seconds_since(t));
            }
        }
        j.open(nullptr, '{')
            .str("path", std::string("durable, sync ") + mode_name(mode))
            .reps("inserts_per_s", tput)
            .latency("latency_us", lat)
            .latency("log_append_us", append_lat)
            .close('}');
    }
    j.close(']');

    // ---- 2-4. Per dataset size: file sizes, snapshot creation, recovery ---------------------------
    j.open("sizes", '[');
    int step = 0;
    for (std::size_t n : sizes) {
        ++step;
        std::fprintf(stderr, "[2-4] size %zu (%d of %zu)\n", n, step, sizes.size());
        const std::size_t snap_n = n - n / 10;  // the snapshot+tail case: 90% in the snapshot
        const fs::path d = fresh_dir(base, "size_" + std::to_string(n));
        const fs::path wal = d / "wal.log", snap = d / "snapshot.bin";

        // In-memory build of the same graph: what recovery is compared against.
        std::fprintf(stderr, "      in-memory build\n");
        double mem_build = 0;
        {
            HNSWIndex index(params);
            index.reserve(n);
            const auto t = Clock::now();
            for (std::size_t i = 0; i < n; ++i) index.insert(i, data[i]);
            mem_build = seconds_since(t);
        }

        // A full log of all n inserts (scenario a), written directly.
        const fs::path full_dir = fresh_dir(base, "size_" + std::to_string(n) + "_logonly");
        const fs::path full_wal = full_dir / "wal.log";
        {
            WriteAheadLog log(full_wal.string(), WalOptions{SyncMode::None});
            std::vector<Record> batch;
            for (std::size_t i = 0; i < n; ++i) {
                batch.push_back(insert_record(i, data[i]));
                if (batch.size() == 1000 || i + 1 == n) {
                    log.append_batch(batch);
                    batch.clear();
                }
            }
        }
        const std::uint64_t wal_full_bytes = fs::file_size(full_wal);

        // The durable index: 90% inserts, checkpoint, last 10% (scenario c).
        std::fprintf(stderr, "      durable build + snapshots\n");
        std::vector<double> snap_none, snap_full;
        std::uint64_t snap_bytes = 0, wal_after_ckpt = 0, wal_tail_bytes = 0;
        double durable_build = 0;
        {
            DurableOptions o;
            o.wal.sync = SyncMode::None;  // build speed is measured in section 1; here we need the files
            o.snapshot_path = snap.string();
            o.checkpoint_log_bytes = 0;
            DurableHNSWIndex db(params, wal.string(), o);
            const auto t = Clock::now();
            for (std::size_t i = 0; i < snap_n; ++i) db.insert(i, data[i]);
            durable_build = seconds_since(t);

            // Snapshot creation of the 90% state, timed with and without syncing.
            const fs::path probe = d / "probe.bin";
            for (std::size_t r = 0; r < reps; ++r) {
                auto t1 = Clock::now();
                write_snapshot(probe.string(), params, db.index().store(), db.wal().end_lsn(), db.wal().log_id(),
                               SyncMode::None);
                snap_none.push_back(seconds_since(t1));
                t1 = Clock::now();
                write_snapshot(probe.string(), params, db.index().store(), db.wal().end_lsn(), db.wal().log_id(),
                               SyncMode::Full);
                snap_full.push_back(seconds_since(t1));
            }
            fs::remove(probe);
            db.checkpoint();
            wal_after_ckpt = fs::file_size(wal);
            snap_bytes = fs::file_size(snap);
            for (std::size_t i = snap_n; i < n; ++i) db.insert(i, data[i]);
            wal_tail_bytes = fs::file_size(wal);
        }

        // A copy that is fully checkpointed (scenario b).
        const fs::path snap_dir = fresh_dir(base, "size_" + std::to_string(n) + "_snaponly");
        fs::copy_file(wal, snap_dir / "wal.log");
        fs::copy_file(snap, snap_dir / "snapshot.bin");
        std::uint64_t snap_full_bytes = 0;
        {
            DurableOptions o;
            o.wal.sync = SyncMode::None;
            o.snapshot_path = (snap_dir / "snapshot.bin").string();
            o.checkpoint_log_bytes = 0;
            DurableHNSWIndex db(params, (snap_dir / "wal.log").string(), o);
            db.checkpoint();
        }
        snap_full_bytes = fs::file_size(snap_dir / "snapshot.bin");

        // Recovery, each scenario `reps` times: reading + verifying the
        // files alone, then the whole restart (which also rebuilds the graph).
        std::fprintf(stderr, "      recovery x %zu reps\n", reps);
        std::vector<double> a_read, a_total, b_read, b_total, c_read, c_total;
        for (std::size_t r = 0; r < reps; ++r) {
            auto t = Clock::now();
            const ReadResult rr = WriteAheadLog::read(full_wal.string());
            a_read.push_back(seconds_since(t));
            if (rr.records.size() != n) std::fprintf(stderr, "unexpected log size\n");
            a_total.push_back(time_open(params, full_wal, ""));

            t = Clock::now();
            (void)read_snapshot((snap_dir / "snapshot.bin").string());
            b_read.push_back(seconds_since(t));
            b_total.push_back(time_open(params, snap_dir / "wal.log", (snap_dir / "snapshot.bin").string()));

            t = Clock::now();
            (void)read_snapshot(snap.string());
            (void)WriteAheadLog::read(wal.string());
            c_read.push_back(seconds_since(t));
            c_total.push_back(time_open(params, wal, snap.string()));
        }

        j.open(nullptr, '{')
            .num("n", static_cast<double>(n))
            .num("raw_bytes", static_cast<double>(n * (8 + 4 * dim)))
            .num("wal_bytes", static_cast<double>(wal_full_bytes))
            .num("snapshot_bytes", static_cast<double>(snap_full_bytes))
            .num("snapshot_90_bytes", static_cast<double>(snap_bytes))
            .num("wal_after_checkpoint_bytes", static_cast<double>(wal_after_ckpt))
            .num("wal_tail_bytes", static_cast<double>(wal_tail_bytes))
            .num("tail_records", static_cast<double>(n - snap_n))
            .num("in_memory_build_s", mem_build)
            .num("durable_build_90_s", durable_build)
            .num("snapshot_vectors_timed", static_cast<double>(snap_n))
            .reps("snapshot_write_nosync_s", snap_none)
            .reps("snapshot_write_fullsync_s", snap_full)
            .open("recovery", '{');
        j.open("log_only", '{').reps("read_verify_s", a_read).reps("total_s", a_total).close('}');
        j.open("snapshot_only", '{').reps("read_verify_s", b_read).reps("total_s", b_total).close('}');
        j.open("snapshot_plus_tail", '{').reps("read_verify_s", c_read).reps("total_s", c_total).close('}');
        j.close('}').close('}');

        fs::remove_all(d);
        fs::remove_all(full_dir);
        fs::remove_all(snap_dir);
    }
    j.close(']');

    // ---- 5. Checkpoints: log size over a long run -----------------------------------------------
    const std::size_t ckpt_n = 20'000;
    std::fprintf(stderr, "[5/5] checkpoints, %zu inserts per threshold\n", ckpt_n);
    j.open("checkpoints", '[');
    for (std::uint64_t threshold : {std::uint64_t{0}, std::uint64_t{4} << 20, std::uint64_t{1} << 20}) {
        const fs::path d = fresh_dir(base, "checkpoints");
        DurableOptions o;
        o.wal.sync = SyncMode::None;
        o.snapshot_path = threshold ? (d / "snapshot.bin").string() : std::string{};
        o.checkpoint_log_bytes = threshold;
        DurableHNSWIndex db(params, (d / "wal.log").string(), o);
        std::uint64_t largest = 0;
        const auto t = Clock::now();
        for (std::size_t i = 0; i < ckpt_n; ++i) {
            db.insert(i, data[i]);
            largest = std::max(largest, db.wal().size_bytes());
        }
        const double s = seconds_since(t);
        j.open(nullptr, '{')
            .num("threshold_bytes", static_cast<double>(threshold))
            .num("inserts", static_cast<double>(ckpt_n))
            .num("inserts_per_s", static_cast<double>(ckpt_n) / s)
            .num("final_log_bytes", static_cast<double>(db.wal().size_bytes()))
            .num("largest_log_bytes", static_cast<double>(largest))
            .num("checkpoints", static_cast<double>(db.checkpoint_stats().checkpoints))
            .close('}');
    }
    j.close(']');
    fs::remove_all(base / "checkpoints");
    fs::remove_all(base / "latency");
    j.close('}');

    if (json_path.empty()) {
        std::printf("%s\n", j.text().c_str());
    } else {
        std::ofstream(json_path) << j.text() << '\n';
        std::fprintf(stderr, "wrote %s\n", json_path.c_str());
    }
    return 0;
}
