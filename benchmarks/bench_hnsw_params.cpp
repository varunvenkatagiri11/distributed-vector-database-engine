// =============================================================================
// bench_hnsw_params.cpp: measures HNSW's accuracy / speed / memory trade-offs
// =============================================================================
//
// PURPOSE
//   Shows, with real numbers, what each tuning parameter in HNSWParams buys
//   and what it costs, so you can choose values for your own data:
//     Table 1  ef_search sweep        (one graph; query-time dial)
//     Table 2  M sweep                (graph connectivity; build-time)
//     Table 3  ef_construction sweep  (insertion breadth; build-time)
//   Every row reports recall@k against ExactIndex (the ground truth), so
//   speed is never shown without the accuracy it came with.
//
// USAGE
//   cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
//   cmake --build build-release --target bench_hnsw_params
//   ./build-release/bench_hnsw_params [--n 20000] [--dim 64] [--queries 500] [--k 10]
//   Prints Markdown tables (benchmarks/results/hnsw_params.md is a saved run).
//   Build in Release: Debug timings are 10-30x slower and meaningless.
//
// METHOD
//   * Data and queries: seeded standard-normal vectors, so runs are
//     reproducible. Gaussian data has no clusters to exploit, which makes it
//     a deliberately hard case for graph search; real embeddings usually
//     reach higher recall at the same settings.
//   * Latency: wall time of each search() call, single thread, after a
//     warm-up pass. p50/p99 are percentiles over all queries; QPS = queries
//     divided by their total time.
//   * Work: distance computations per query, from SearchStats. Unlike time,
//     it is machine-independent.
//   * Memory: HNSWIndex::memory_usage() (vectors / IDs / graph links).

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "vecdb/exact_index.h"
#include "vecdb/hnsw_index.h"
#include "vecdb/portable_random.h"  // same random numbers on every platform

using namespace vecdb;
using Clock = std::chrono::steady_clock;

namespace {

// ---- Command line --------------------------------------------------------------

struct Options {
    std::size_t n = 20'000;      // vectors in the index
    std::size_t dim = 64;        // components per vector
    std::size_t queries = 500;   // queries per measurement
    std::size_t k = 10;          // results per query (recall@k)
};

Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string flag = argv[i];
        const auto value = static_cast<std::size_t>(std::strtoull(argv[i + 1], nullptr, 10));
        if (flag == "--n") o.n = value;
        else if (flag == "--dim") o.dim = value;
        else if (flag == "--queries") o.queries = value;
        else if (flag == "--k") o.k = value;
        else throw std::invalid_argument("unknown flag " + flag);
    }
    return o;
}

// ---- Data ------------------------------------------------------------------------

std::vector<Vector> gaussian(std::size_t n, std::size_t dim, unsigned seed) {
    std::mt19937 rng(seed);
    vecdb::PortableNormal<float> coord;
    std::vector<Vector> out(n, Vector(dim));
    for (auto& v : out)
        for (auto& x : v) x = coord(rng);
    return out;
}

double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

double mib(std::size_t bytes) { return static_cast<double>(bytes) / (1024.0 * 1024.0); }

// ---- One measurement ---------------------------------------------------------------

struct QueryMetrics {
    double recall = 0;        // fraction of true top-k found
    double p50_us = 0;        // median latency, microseconds
    double p99_us = 0;        // 99th-percentile latency
    double qps = 0;           // queries per second, single thread
    double distances = 0;     // mean distance computations per query
};

// Runs every query at breadth `ef` and compares with the exact answers.
QueryMetrics measure(const HNSWIndex& g, const std::vector<Vector>& queries,
                     const std::vector<std::set<VectorId>>& truth, std::size_t k, std::size_t ef) {
    // Warm-up: touch the graph once so the first timed queries don't pay
    // for cold caches.
    for (std::size_t i = 0; i < std::min<std::size_t>(50, queries.size()); ++i) {
        g.search(queries[i], k, ef);
    }

    std::vector<double> latency_us;
    latency_us.reserve(queries.size());
    std::size_t hits = 0, work = 0;
    double total_s = 0;
    for (std::size_t i = 0; i < queries.size(); ++i) {
        SearchStats stats;
        const auto t0 = Clock::now();
        const auto results = g.search(queries[i], k, ef, &stats);
        const double s = seconds_since(t0);
        total_s += s;
        latency_us.push_back(s * 1e6);
        work += stats.distance_computations;
        for (const auto& r : results) hits += truth[i].count(r.id);
    }

    std::sort(latency_us.begin(), latency_us.end());
    auto pct = [&](double p) {
        return latency_us[std::min(latency_us.size() - 1,
                                   static_cast<std::size_t>(p * static_cast<double>(latency_us.size())))];
    };
    QueryMetrics m;
    m.recall = static_cast<double>(hits) / static_cast<double>(queries.size() * k);
    m.p50_us = pct(0.50);
    m.p99_us = pct(0.99);
    m.qps = static_cast<double>(queries.size()) / total_s;
    m.distances = static_cast<double>(work) / static_cast<double>(queries.size());
    return m;
}

// Builds an index and reports how long it took.
HNSWIndex build(const std::vector<Vector>& data, std::size_t dim, std::size_t M,
                std::size_t ef_construction, double* build_s) {
    HNSWParams p;
    p.dim = dim;
    p.M = M;
    p.ef_construction = ef_construction;
    HNSWIndex g(p);
    const auto t0 = Clock::now();
    for (VectorId id = 0; id < data.size(); ++id) g.insert(id, data[id]);
    *build_s = seconds_since(t0);
    return g;
}

}  // namespace

int main(int argc, char** argv) {
    const Options o = parse(argc, argv);
    const auto data = gaussian(o.n, o.dim, 1);
    const auto queries = gaussian(o.queries, o.dim, 2);

    // ---- Ground truth: exact top-k for every query --------------------------
    std::vector<std::set<VectorId>> truth;
    {
        ExactIndex exact(o.dim);
        for (VectorId id = 0; id < data.size(); ++id) exact.insert(id, data[id]);
        for (const auto& q : queries) {
            std::set<VectorId> ids;
            for (const auto& r : exact.search(q, o.k)) ids.insert(r.id);
            truth.push_back(std::move(ids));
        }
    }
    std::printf("# HNSW parameter trade-offs\n\n");
    std::printf("%zu Gaussian vectors, %zu dimensions, L2, %zu queries, k = %zu, single thread.\n"
                "Recall is measured against ExactIndex.\n\n",
                o.n, o.dim, o.queries, o.k);

    // ---- Table 1: ef_search on one graph ------------------------------------
    // The graph is built once; only the query breadth changes, so every
    // difference in this table is pure query-time trade-off.
    {
        double build_s = 0;
        const HNSWIndex g = build(data, o.dim, 16, 200, &build_s);
        std::printf("## 1. ef_search (query breadth): M = 16, ef_construction = 200\n\n");
        std::printf("| ef_search | recall@%zu | p50 (us) | p99 (us) | QPS | distances / query |\n",
                    o.k);
        std::printf("|---:|---:|---:|---:|---:|---:|\n");
        for (std::size_t ef : {10, 20, 50, 100, 200, 400}) {
            const QueryMetrics m = measure(g, queries, truth, o.k, ef);
            std::printf("| %zu | %.3f | %.0f | %.0f | %.0f | %.0f |\n", ef, m.recall, m.p50_us,
                        m.p99_us, m.qps, m.distances);
        }
        std::printf("\nExact search would compute %zu distances per query.\n\n", o.n);
    }

    // ---- Table 2: M --------------------------------------------------------------
    // Each M builds a different graph. Queries use a fixed ef_search so the
    // table isolates what connectivity itself buys.
    {
        constexpr std::size_t kEf = 50;
        std::printf("## 2. M (graph connectivity): ef_construction = 200, ef_search = %zu\n\n", kEf);
        std::printf("| M | build (s) | graph (MiB) | total (MiB) | recall@%zu | p50 (us) | distances / query |\n",
                    o.k);
        std::printf("|---:|---:|---:|---:|---:|---:|---:|\n");
        for (std::size_t M : {4, 8, 16, 32, 48}) {
            double build_s = 0;
            const HNSWIndex g = build(data, o.dim, M, 200, &build_s);
            const MemoryUsage mem = g.memory_usage();
            const QueryMetrics m = measure(g, queries, truth, o.k, kEf);
            std::printf("| %zu | %.2f | %.2f | %.2f | %.3f | %.0f | %.0f |\n", M, build_s,
                        mib(mem.graph), mib(mem.total()), m.recall, m.p50_us, m.distances);
        }
        std::printf("\n");
    }

    // ---- Table 3: ef_construction ---------------------------------------------
    // Same M and query ef: only the build-time beam differs, so the recall
    // column shows how graph quality depends on insertion effort.
    {
        constexpr std::size_t kEf = 50;
        std::printf("## 3. ef_construction (insertion breadth): M = 16, ef_search = %zu\n\n", kEf);
        std::printf("| ef_construction | build (s) | recall@%zu | p50 (us) | distances / query |\n",
                    o.k);
        std::printf("|---:|---:|---:|---:|---:|\n");
        for (std::size_t efc : {16, 50, 100, 200, 400}) {
            double build_s = 0;
            const HNSWIndex g = build(data, o.dim, 16, efc, &build_s);
            const QueryMetrics m = measure(g, queries, truth, o.k, kEf);
            std::printf("| %zu | %.2f | %.3f | %.0f | %.0f |\n", efc, build_s, m.recall, m.p50_us,
                        m.distances);
        }
        std::printf("\n");
    }
    return 0;
}
