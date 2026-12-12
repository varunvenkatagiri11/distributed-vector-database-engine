// bench_exact: latency / throughput / memory benchmark for ExactIndex,
// comparing the max-heap search() with the full-sort search_full_sort()
// under identical workloads.
//
// Usually driven by benchmarks/run_exact_baseline.py, which generates the
// data with NumPy and independently verifies the results this program writes.
//
// Usage:
//   bench_exact --base base.f32 --queries queries.f32 --dim 128 --k 10
//               [--warmup 10] [--out results_prefix]
//
// Input files are raw little-endian float32, row-major (what NumPy's
// ndarray.tofile() writes). Row i of the base file is inserted with ID i.
//
// Output:
//   * one JSON object on stdout with every measurement;
//   * if --out is given, <out>.heap.ids / <out>.heap.dist and
//     <out>.fullsort.ids / <out>.fullsort.dist: the top-k IDs (uint64) and
//     distances (float32) for every query, nq * k entries each, so a separate
//     tool can check them.

#include <sys/resource.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__APPLE__)
#include <malloc/malloc.h>
#define VECDB_USABLE_SIZE(p) malloc_size(p)
#else
#include <malloc.h>
#define VECDB_USABLE_SIZE(p) malloc_usable_size(p)
#endif

#include "vecdb/exact_index.h"

// =============================================================================
// Heap allocation tracking
//
// Replacing the global operator new/delete lets us measure exactly how many
// bytes the program has allocated at any moment, and the peak since the last
// reset. That gives two real (not estimated) numbers:
//   * index memory: bytes allocated by building the index;
//   * per-query auxiliary memory: the peak extra bytes one search() call
//     allocates (the heap's k slots vs. full sort's n-element array).
//
// The allocator's real block size (malloc_size / malloc_usable_size) is
// counted on both allocation and free, so the totals always balance.
// =============================================================================

namespace alloc_tracker {

std::atomic<std::size_t> current{0};
std::atomic<std::size_t> peak{0};

void on_alloc(void* p) {
    if (!p) return;
    const std::size_t now = current.fetch_add(VECDB_USABLE_SIZE(p)) + VECDB_USABLE_SIZE(p);
    std::size_t prev = peak.load();
    while (now > prev && !peak.compare_exchange_weak(prev, now)) {
    }
}

void on_free(void* p) {
    if (p) current.fetch_sub(VECDB_USABLE_SIZE(p));
}

// Starts a new peak measurement from the current level.
void reset_peak() { peak.store(current.load()); }

void* allocate(std::size_t size) {
    void* p = std::malloc(size ? size : 1);
    if (!p) throw std::bad_alloc();
    on_alloc(p);
    return p;
}

void* allocate_aligned(std::size_t size, std::align_val_t align) {
    void* p = nullptr;
    const std::size_t a = std::max(static_cast<std::size_t>(align), sizeof(void*));
    if (posix_memalign(&p, a, size ? size : 1) != 0) throw std::bad_alloc();
    on_alloc(p);
    return p;
}

void release(void* p) noexcept {
    on_free(p);
    std::free(p);
}

}  // namespace alloc_tracker

void* operator new(std::size_t n) { return alloc_tracker::allocate(n); }
void* operator new[](std::size_t n) { return alloc_tracker::allocate(n); }
void* operator new(std::size_t n, std::align_val_t a) { return alloc_tracker::allocate_aligned(n, a); }
void* operator new[](std::size_t n, std::align_val_t a) { return alloc_tracker::allocate_aligned(n, a); }
void* operator new(std::size_t n, const std::nothrow_t&) noexcept {
    try { return alloc_tracker::allocate(n); } catch (...) { return nullptr; }
}
void* operator new[](std::size_t n, const std::nothrow_t&) noexcept {
    try { return alloc_tracker::allocate(n); } catch (...) { return nullptr; }
}
void operator delete(void* p) noexcept { alloc_tracker::release(p); }
void operator delete[](void* p) noexcept { alloc_tracker::release(p); }
void operator delete(void* p, std::size_t) noexcept { alloc_tracker::release(p); }
void operator delete[](void* p, std::size_t) noexcept { alloc_tracker::release(p); }
void operator delete(void* p, std::align_val_t) noexcept { alloc_tracker::release(p); }
void operator delete[](void* p, std::align_val_t) noexcept { alloc_tracker::release(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { alloc_tracker::release(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { alloc_tracker::release(p); }
void operator delete(void* p, const std::nothrow_t&) noexcept { alloc_tracker::release(p); }
void operator delete[](void* p, const std::nothrow_t&) noexcept { alloc_tracker::release(p); }

// =============================================================================
// Helpers
// =============================================================================

namespace {

using Clock = std::chrono::steady_clock;

struct Options {
    std::string base_path, query_path, out_prefix;
    std::size_t dim = 128, k = 10, warmup = 10;
};

Options parse_args(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::invalid_argument("missing value for " + arg);
            return argv[++i];
        };
        if (arg == "--base") o.base_path = next();
        else if (arg == "--queries") o.query_path = next();
        else if (arg == "--out") o.out_prefix = next();
        else if (arg == "--dim") o.dim = std::stoul(next());
        else if (arg == "--k") o.k = std::stoul(next());
        else if (arg == "--warmup") o.warmup = std::stoul(next());
        else throw std::invalid_argument("unknown argument " + arg);
    }
    if (o.base_path.empty() || o.query_path.empty()) {
        throw std::invalid_argument("--base and --queries are required");
    }
    return o;
}

// Reads a raw float32 file into one flat buffer; returns the row count.
std::vector<float> read_f32(const std::string& path, std::size_t dim, std::size_t& rows) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("cannot open " + path);
    const auto bytes = static_cast<std::size_t>(in.tellg());
    if (bytes % (sizeof(float) * dim) != 0) {
        throw std::runtime_error(path + ": size is not a multiple of dim * 4 bytes");
    }
    rows = bytes / (sizeof(float) * dim);
    std::vector<float> data(rows * dim);
    in.seekg(0);
    in.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(bytes));
    return data;
}

// Peak resident set size of the whole process (includes the load buffers),
// in bytes. macOS reports ru_maxrss in bytes, Linux in kilobytes.
std::size_t peak_rss_bytes() {
    rusage usage{};
    getrusage(RUSAGE_SELF, &usage);
#if defined(__APPLE__)
    return static_cast<std::size_t>(usage.ru_maxrss);
#else
    return static_cast<std::size_t>(usage.ru_maxrss) * 1024;
#endif
}

// Nearest-rank percentile of an already sorted sample.
double percentile(const std::vector<double>& sorted, double p) {
    if (sorted.empty()) return 0;
    const auto rank = static_cast<std::size_t>(std::ceil(p / 100.0 * sorted.size()));
    return sorted[std::clamp<std::size_t>(rank, 1, sorted.size()) - 1];
}

// Everything measured for one search implementation.
struct ImplStats {
    std::vector<double> latencies_us;          // one entry per timed query
    std::size_t max_query_alloc_bytes = 0;     // worst per-query extra heap use
    std::vector<vecdb::SearchResult> results;  // nq * k, for verification
    double total_seconds = 0;
};

using SearchFn = std::vector<vecdb::SearchResult> (vecdb::ExactIndex::*)(
    const vecdb::Vector&, std::size_t) const;

// Runs one query, recording its latency, its peak extra allocation, and its
// results (padded to k so every query occupies exactly k slots).
void run_one(const vecdb::ExactIndex& index, SearchFn fn, const vecdb::Vector& q,
             std::size_t k, ImplStats& stats) {
    alloc_tracker::reset_peak();
    const std::size_t before = alloc_tracker::current.load();
    const auto t0 = Clock::now();
    auto res = (index.*fn)(q, k);
    const auto t1 = Clock::now();
    // The returned vector (k results) is still alive here, so it is part of
    // the measurement for both implementations; the difference between them
    // is the candidate storage used during selection.
    stats.max_query_alloc_bytes =
        std::max(stats.max_query_alloc_bytes, alloc_tracker::peak.load() - before);

    const double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    stats.latencies_us.push_back(us);
    stats.total_seconds += us / 1e6;
    res.resize(k, vecdb::SearchResult{~0ULL, NAN});
    stats.results.insert(stats.results.end(), res.begin(), res.end());
}

void print_impl_json(const char* name, ImplStats& s, std::size_t nq, bool last) {
    std::sort(s.latencies_us.begin(), s.latencies_us.end());
    double mean = 0;
    for (double v : s.latencies_us) mean += v;
    mean /= static_cast<double>(s.latencies_us.size());
    std::printf(
        "    \"%s\": {\"p50_us\": %.2f, \"p95_us\": %.2f, \"p99_us\": %.2f, "
        "\"mean_us\": %.2f, \"min_us\": %.2f, \"max_us\": %.2f, \"qps\": %.2f, "
        "\"query_alloc_bytes\": %zu}%s\n",
        name, percentile(s.latencies_us, 50), percentile(s.latencies_us, 95),
        percentile(s.latencies_us, 99), mean, s.latencies_us.front(), s.latencies_us.back(),
        static_cast<double>(nq) / s.total_seconds, s.max_query_alloc_bytes, last ? "" : ",");
}

void write_results(const std::string& prefix, const ImplStats& s) {
    std::ofstream ids(prefix + ".ids", std::ios::binary), dist(prefix + ".dist", std::ios::binary);
    for (const auto& r : s.results) {
        ids.write(reinterpret_cast<const char*>(&r.id), sizeof(r.id));
        dist.write(reinterpret_cast<const char*>(&r.distance), sizeof(r.distance));
    }
}

}  // namespace

// =============================================================================
// Main
// =============================================================================

int main(int argc, char** argv) try {
    const Options opt = parse_args(argc, argv);

    // ---- Load data -------------------------------------------------------------
    std::size_t n = 0, nq = 0;
    std::vector<float> base = read_f32(opt.base_path, opt.dim, n);
    const std::vector<float> query_buf = read_f32(opt.query_path, opt.dim, nq);
    std::vector<vecdb::Vector> queries(nq);
    for (std::size_t i = 0; i < nq; ++i) {
        queries[i].assign(query_buf.begin() + i * opt.dim, query_buf.begin() + (i + 1) * opt.dim);
    }

    // ---- Build the index, measuring exactly what it allocates ------------------
    // Only allocations made between these two readings belong to the index
    // (contiguous float buffer, ID array, ID->row hash map). The temporary
    // Vector per row is freed inside the loop, so it nets to zero.
    const std::size_t heap_before_build = alloc_tracker::current.load();
    const auto build_t0 = Clock::now();
    vecdb::ExactIndex index(opt.dim);
    for (std::size_t row = 0; row < n; ++row) {
        index.insert(row, vecdb::Vector(base.begin() + row * opt.dim,
                                        base.begin() + (row + 1) * opt.dim));
    }
    const double build_seconds = std::chrono::duration<double>(Clock::now() - build_t0).count();
    const std::size_t index_bytes = alloc_tracker::current.load() - heap_before_build;
    base.clear();
    base.shrink_to_fit();  // the index has its own copy now

    // ---- Warm up ------------------------------------------------------------------
    // Brings the index into cache / page tables and lets the CPU clock settle
    // so the first timed queries are not outliers caused by cold start.
    ImplStats scratch;
    for (std::size_t i = 0; i < std::min(opt.warmup, nq); ++i) {
        run_one(index, &vecdb::ExactIndex::search, queries[i], opt.k, scratch);
        run_one(index, &vecdb::ExactIndex::search_full_sort, queries[i], opt.k, scratch);
    }

    // ---- Timed runs ---------------------------------------------------------------
    // Identical workload: both implementations answer every query. The order
    // alternates per query so neither side systematically benefits from the
    // other having just pulled the data into cache.
    ImplStats heap, full;
    heap.results.reserve(nq * opt.k);
    full.results.reserve(nq * opt.k);
    for (std::size_t i = 0; i < nq; ++i) {
        if (i % 2 == 0) {
            run_one(index, &vecdb::ExactIndex::search, queries[i], opt.k, heap);
            run_one(index, &vecdb::ExactIndex::search_full_sort, queries[i], opt.k, full);
        } else {
            run_one(index, &vecdb::ExactIndex::search_full_sort, queries[i], opt.k, full);
            run_one(index, &vecdb::ExactIndex::search, queries[i], opt.k, heap);
        }
    }

    // In-process cross-check: the two implementations must agree exactly.
    std::size_t mismatched_queries = 0;
    for (std::size_t i = 0; i < nq; ++i) {
        if (!std::equal(heap.results.begin() + i * opt.k, heap.results.begin() + (i + 1) * opt.k,
                        full.results.begin() + i * opt.k,
                        [](const auto& a, const auto& b) { return a.id == b.id && a.distance == b.distance; })) {
            ++mismatched_queries;
        }
    }

    if (!opt.out_prefix.empty()) {
        write_results(opt.out_prefix + ".heap", heap);
        write_results(opt.out_prefix + ".fullsort", full);
    }

    // ---- Report -------------------------------------------------------------------
    std::printf("{\n");
    std::printf("  \"n\": %zu, \"dim\": %zu, \"k\": %zu, \"queries\": %zu, \"warmup\": %zu,\n",
                n, opt.dim, opt.k, nq, opt.warmup);
    std::printf("  \"build_seconds\": %.4f,\n", build_seconds);
    std::printf("  \"index_bytes\": %zu,\n", index_bytes);
    std::printf("  \"raw_vector_bytes\": %zu,\n", n * opt.dim * sizeof(float));
    std::printf("  \"peak_rss_bytes\": %zu,\n", peak_rss_bytes());
    std::printf("  \"heap_vs_fullsort_mismatched_queries\": %zu,\n", mismatched_queries);
    std::printf("  \"impls\": {\n");
    print_impl_json("max_heap", heap, nq, false);
    print_impl_json("full_sort", full, nq, true);
    std::printf("  }\n}\n");
    return mismatched_queries == 0 ? 0 : 2;
} catch (const std::exception& e) {
    std::fprintf(stderr, "bench_exact: %s\n", e.what());
    return 1;
}
