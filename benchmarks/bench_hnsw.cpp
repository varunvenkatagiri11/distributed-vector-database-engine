// =============================================================================
// bench_hnsw.cpp: HNSW vs exact search on one dataset (build, latency, memory)
// =============================================================================
//
// PURPOSE
//   The C++ half of the HNSW benchmark. For one dataset it:
//     1. builds an HNSWIndex and times the build (indexing time);
//     2. reports the index's memory (HNSWIndex::memory_usage());
//     3. times ExactIndex::search() on every query (the exact baseline);
//     4. times HNSWIndex::search() on every query at each ef_search value;
//     5. writes the HNSW result IDs to disk, so a separate tool can compute
//        recall@k against an independent ground truth.
//
//   It is driven by benchmarks/run_hnsw_benchmark.py, which generates the
//   data, computes the ground truth with NumPy, runs hnswlib and FAISS on
//   the same data for comparison, and writes the results tables.
//
// USAGE
//   bench_hnsw --base base.f32 --queries queries.f32 --dim 128 --k 10
//              --M 16 --efc 200 --ef 10,20,50,100,200 [--alpha 1.2] [--warmup 20]
//              [--out results_prefix] [--no-exact]
//
//   Input files: raw little-endian float32, row-major (NumPy's tofile()).
//   Row i of the base file is inserted with ID i.
//
// OUTPUT
//   * stdout: one JSON object with every measurement;
//   * with --out P: P.ef<ef>.ids for each ef: nq * k uint64 IDs, row-major.
//
// METHOD
//   Single thread throughout. Each search() call is timed individually with
//   a steady clock after a warm-up pass. Build time covers inserting every
//   vector (including validation and copying into the index).

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "vecdb/exact_index.h"
#include "vecdb/hnsw_index.h"

using namespace vecdb;
using Clock = std::chrono::steady_clock;

namespace {

// ---- Command line ------------------------------------------------------------------

struct Options {
    std::string base, queries, out;
    std::size_t dim = 0, k = 10, M = 16, efc = 200, warmup = 20;
    double alpha = HNSWParams{}.prune_alpha;  // pruning slack (HNSWParams::prune_alpha)
    std::vector<std::size_t> efs{10, 20, 50, 100, 200};
    bool exact = true;  // also time ExactIndex (skip to save time)
};

std::vector<std::size_t> parse_list(const std::string& s) {
    std::vector<std::size_t> out;
    std::stringstream in(s);
    for (std::string item; std::getline(in, item, ',');) out.push_back(std::stoull(item));
    return out;
}

Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string flag = argv[i];
        if (flag == "--no-exact") {
            o.exact = false;
            continue;
        }
        if (i + 1 >= argc) throw std::invalid_argument("missing value for " + flag);
        const std::string v = argv[++i];
        if (flag == "--base") o.base = v;
        else if (flag == "--queries") o.queries = v;
        else if (flag == "--out") o.out = v;
        else if (flag == "--dim") o.dim = std::stoull(v);
        else if (flag == "--k") o.k = std::stoull(v);
        else if (flag == "--M") o.M = std::stoull(v);
        else if (flag == "--efc") o.efc = std::stoull(v);
        else if (flag == "--alpha") o.alpha = std::stod(v);
        else if (flag == "--warmup") o.warmup = std::stoull(v);
        else if (flag == "--ef") o.efs = parse_list(v);
        else throw std::invalid_argument("unknown flag " + flag);
    }
    if (o.base.empty() || o.queries.empty() || o.dim == 0) {
        throw std::invalid_argument("--base, --queries and --dim are required");
    }
    return o;
}

// ---- Data files ----------------------------------------------------------------------

// Reads a raw float32 file as rows of `dim` components.
std::vector<Vector> read_rows(const std::string& path, std::size_t dim) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("cannot open " + path);
    const auto bytes = static_cast<std::size_t>(in.tellg());
    if (bytes % (dim * sizeof(float)) != 0) {
        throw std::runtime_error(path + ": size is not a multiple of dim * 4");
    }
    in.seekg(0);
    std::vector<Vector> rows(bytes / (dim * sizeof(float)), Vector(dim));
    for (auto& r : rows) in.read(reinterpret_cast<char*>(r.data()), static_cast<std::streamsize>(dim * sizeof(float)));
    return rows;
}

// ---- Timing helpers --------------------------------------------------------------------

struct Latency {
    double p50 = 0, p95 = 0, p99 = 0, mean = 0, qps = 0;  // microseconds; qps single-thread
};

Latency summarize(std::vector<double> us) {
    std::sort(us.begin(), us.end());
    auto pct = [&](double p) {
        return us[std::min(us.size() - 1, static_cast<std::size_t>(p * static_cast<double>(us.size())))];
    };
    double total = 0;
    for (double x : us) total += x;
    Latency l;
    l.p50 = pct(0.50);
    l.p95 = pct(0.95);
    l.p99 = pct(0.99);
    l.mean = total / static_cast<double>(us.size());
    l.qps = 1e6 / l.mean;
    return l;
}

void print_latency(const Latency& l) {
    std::printf("\"p50_us\": %.2f, \"p95_us\": %.2f, \"p99_us\": %.2f, \"mean_us\": %.2f, \"qps\": %.1f",
                l.p50, l.p95, l.p99, l.mean, l.qps);
}

double micros_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
}

}  // namespace

int main(int argc, char** argv) try {
    const Options o = parse(argc, argv);
    const auto base = read_rows(o.base, o.dim);
    const auto queries = read_rows(o.queries, o.dim);
    const std::size_t warm = std::min(o.warmup, queries.size());

    // ---- 1-2. Build the HNSW index: indexing time and memory ----------------------
    HNSWParams p;
    p.dim = o.dim;
    p.M = o.M;
    p.ef_construction = o.efc;
    p.prune_alpha = o.alpha;
    HNSWIndex hnsw(p);
    hnsw.reserve(base.size());  // size known up front, as hnswlib/FAISS require
    const auto t_build = Clock::now();
    for (VectorId id = 0; id < base.size(); ++id) hnsw.insert(id, base[id]);
    const double build_s = micros_since(t_build) / 1e6;
    const MemoryUsage mem = hnsw.memory_usage();

    std::printf("{\"n\": %zu, \"dim\": %zu, \"queries\": %zu, \"k\": %zu, \"M\": %zu, \"efc\": %zu,\n",
                base.size(), o.dim, queries.size(), o.k, o.M, o.efc);
    std::printf(" \"build_s\": %.3f, \"inserts_per_s\": %.1f,\n", build_s,
                static_cast<double>(base.size()) / build_s);
    std::printf(" \"memory\": {\"vectors\": %zu, \"ids\": %zu, \"graph\": %zu, \"total\": %zu},\n",
                mem.vectors, mem.ids, mem.graph, mem.total());

    // ---- 3. Exact baseline -----------------------------------------------------------
    // Built separately (it has its own copy of the vectors); its build time
    // is just copying, so only search latency is reported.
    if (o.exact) {
        ExactIndex exact(o.dim);
        for (VectorId id = 0; id < base.size(); ++id) exact.insert(id, base[id]);
        for (std::size_t i = 0; i < warm; ++i) exact.search(queries[i], o.k);
        std::vector<double> us;
        us.reserve(queries.size());
        for (const auto& q : queries) {
            const auto t0 = Clock::now();
            const auto r = exact.search(q, o.k);
            us.push_back(micros_since(t0));
            if (r.size() != std::min(o.k, base.size())) throw std::runtime_error("exact: short result");
        }
        std::printf(" \"exact\": {");
        print_latency(summarize(us));
        std::printf("},\n");
    }

    // ---- 4-5. HNSW at each ef_search -------------------------------------------------
    std::printf(" \"hnsw\": [");
    for (std::size_t e = 0; e < o.efs.size(); ++e) {
        const std::size_t ef = o.efs[e];
        for (std::size_t i = 0; i < warm; ++i) hnsw.search(queries[i], o.k, ef);

        std::vector<double> us;
        us.reserve(queries.size());
        std::vector<std::uint64_t> ids(queries.size() * o.k, UINT64_MAX);  // MAX = no result
        std::size_t distances = 0;
        for (std::size_t qi = 0; qi < queries.size(); ++qi) {
            SearchStats stats;
            const auto t0 = Clock::now();
            const auto r = hnsw.search(queries[qi], o.k, ef, &stats);
            us.push_back(micros_since(t0));
            distances += stats.distance_computations;
            for (std::size_t j = 0; j < r.size(); ++j) ids[qi * o.k + j] = r[j].id;
        }
        if (!o.out.empty()) {
            std::ofstream f(o.out + ".ef" + std::to_string(ef) + ".ids", std::ios::binary);
            f.write(reinterpret_cast<const char*>(ids.data()),
                    static_cast<std::streamsize>(ids.size() * sizeof(std::uint64_t)));
        }
        std::printf("%s\n  {\"ef\": %zu, ", e ? "," : "", ef);
        print_latency(summarize(us));
        std::printf(", \"distances_per_query\": %.1f}",
                    static_cast<double>(distances) / static_cast<double>(queries.size()));
    }
    std::printf("\n ]}\n");
    return 0;
} catch (const std::exception& ex) {
    std::cerr << "bench_hnsw: " << ex.what() << "\n";
    return 1;
}
