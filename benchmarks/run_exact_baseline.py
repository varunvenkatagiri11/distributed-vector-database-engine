#!/usr/bin/env python3
"""Exact-search performance baseline with independent NumPy verification.

For each dataset size this script:
  1. generates base vectors and queries with NumPy (seeded, reproducible);
  2. runs the C++ benchmark (bench_exact), which times the max-heap search()
     and the full-sort search_full_sort() on the identical workload and writes
     both result sets to disk;
  3. recomputes the exact top-k for the queries with NumPy, completely
     independently of the C++ code, and checks the C++ IDs and distances;
  4. records latency percentiles, throughput and memory.

The output (benchmarks/results/exact_baseline.{json,md}) is the baseline the
HNSW index will be compared against later.

Usage:
    cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
    cmake --build build-release --target bench_exact
    python benchmarks/run_exact_baseline.py              # all four sizes
    python benchmarks/run_exact_baseline.py --sizes 1000 10000
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent

# Queries timed per dataset size. Fewer at large N because each query scans
# every vector; 200 samples still give a meaningful p99 (the 2nd-worst query).
DEFAULT_QUERIES = {1_000: 1000, 10_000: 1000, 100_000: 500, 1_000_000: 200}

# Queries verified against NumPy per size (NumPy is slower than the C++ scan
# at 1M, so verification is capped there; every query is verified elsewhere).
DEFAULT_VERIFY = {1_000: 1000, 10_000: 1000, 100_000: 500, 1_000_000: 100}


# -----------------------------------------------------------------------------
# Data generation
# -----------------------------------------------------------------------------

def generate(n: int, nq: int, dim: int, seed: int, out_dir: Path) -> tuple[Path, Path]:
    """Writes `n` base and `nq` query vectors as raw float32 files.

    Vectors are i.i.d. standard normal. Exact search cost does not depend on
    the data distribution (every vector is scanned), so this is a fair
    workload for a brute-force baseline. Seeds differ per size so each dataset
    is independent but reproducible.
    """
    rng = np.random.default_rng(seed + n)
    base = rng.standard_normal((n, dim), dtype=np.float32)
    queries = rng.standard_normal((nq, dim), dtype=np.float32)
    base_path = out_dir / f"base_{n}x{dim}.f32"
    query_path = out_dir / f"queries_{n}x{dim}.f32"
    base.tofile(base_path)       # raw little-endian, row-major: what bench_exact reads
    queries.tofile(query_path)
    return base_path, query_path


# -----------------------------------------------------------------------------
# Independent verification
# -----------------------------------------------------------------------------

def numpy_top_k(base64: np.ndarray, query: np.ndarray, k: int, chunk: int = 100_000):
    """Exact top-k by squared L2, computed only with NumPy.

    Distances are accumulated in float64, like the C++ code, then rounded to
    float32. Ranking uses the same documented rule: ascending distance, ties
    broken by ascending ID (row index).
    """
    q = query.astype(np.float64)
    dist = np.empty(base64.shape[0], dtype=np.float64)
    for start in range(0, base64.shape[0], chunk):  # bounded temporary memory
        diff = base64[start:start + chunk] - q
        dist[start:start + chunk] = np.einsum("ij,ij->i", diff, diff)
    dist32 = dist.astype(np.float32)

    k = min(k, dist32.size)
    # argpartition finds the k smallest in O(n); include everything tied with
    # the k-th distance so the ID tie-break is decided correctly.
    kth = np.partition(dist32, k - 1)[k - 1]
    cand = np.nonzero(dist32 <= kth)[0]
    order = np.lexsort((cand, dist32[cand]))  # primary: distance, secondary: id
    top = cand[order][:k]
    return top.astype(np.uint64), dist32[top]


def verify(base: np.ndarray, queries: np.ndarray, prefix: Path, k: int, n_verify: int) -> dict:
    """Compares the C++ results for the first `n_verify` queries with NumPy's."""
    nq = queries.shape[0]
    report = {"verified_queries": min(n_verify, nq)}
    base64 = base.astype(np.float64)

    for impl in ("heap", "fullsort"):
        ids = np.fromfile(f"{prefix}.{impl}.ids", dtype=np.uint64).reshape(nq, k)
        dists = np.fromfile(f"{prefix}.{impl}.dist", dtype=np.float32).reshape(nq, k)
        exact_order = 0       # same IDs in the same order
        recall_hits = 0       # same set of IDs, order aside
        max_rel_err = 0.0     # largest distance disagreement
        for i in range(report["verified_queries"]):
            ref_ids, ref_d = numpy_top_k(base64, queries[i], k)
            exact_order += int(np.array_equal(ids[i], ref_ids))
            recall_hits += len(set(ids[i].tolist()) & set(ref_ids.tolist()))
            rel = np.abs(dists[i] - ref_d) / np.maximum(ref_d, 1e-30)
            max_rel_err = max(max_rel_err, float(rel.max()))
        nv = report["verified_queries"]
        report[impl] = {
            "exact_order_match_rate": exact_order / nv,
            f"recall_at_{k}": recall_hits / (nv * k),
            "max_relative_distance_error": max_rel_err,
        }
    return report


# -----------------------------------------------------------------------------
# Reporting
# -----------------------------------------------------------------------------

def mib(b: float) -> str:
    """Human-readable byte count (B, KiB or MiB)."""
    if b < 2**10:
        return f"{b:,.0f} B"
    if b < 2**20:
        return f"{b / 2**10:,.1f} KiB"
    return f"{b / 2**20:,.1f} MiB"


def fmt_us(us: float) -> str:
    return f"{us:,.1f} µs" if us < 1000 else f"{us / 1000:,.2f} ms"


def write_markdown(runs: list[dict], meta: dict, path: Path) -> None:
    lines = [
        "# Exact search baseline",
        "",
        f"Machine: {meta['machine']} · {meta['platform']} · build: {meta['build']}",
        f"Workload: dim {meta['dim']}, k {meta['k']}, squared L2, i.i.d. normal float32 data, "
        "single thread, one query at a time.",
        "",
        "## Latency and throughput",
        "",
        "| N | Impl | p50 | p95 | p99 | Mean | Throughput |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for r in runs:
        for key, label in (("max_heap", "max heap"), ("full_sort", "full sort")):
            s = r["impls"][key]
            lines.append(
                f"| {r['n']:,} | {label} | {fmt_us(s['p50_us'])} | {fmt_us(s['p95_us'])} | "
                f"{fmt_us(s['p99_us'])} | {fmt_us(s['mean_us'])} | {s['qps']:,.1f} QPS |")
    lines += [
        "",
        "## Speed-up of max heap over full sort",
        "",
        "| N | p50 | p99 | Throughput |",
        "|---:|---:|---:|---:|",
    ]
    for r in runs:
        h, f = r["impls"]["max_heap"], r["impls"]["full_sort"]
        lines.append(f"| {r['n']:,} | {f['p50_us'] / h['p50_us']:.2f}× | "
                     f"{f['p99_us'] / h['p99_us']:.2f}× | {h['qps'] / f['qps']:.2f}× |")
    lines += [
        "",
        "## Memory",
        "",
        "| N | Raw vectors | Index (measured) | Index overhead | Per-query extra: max heap | "
        "Per-query extra: full sort | Process peak RSS |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in runs:
        lines.append(
            f"| {r['n']:,} | {mib(r['raw_vector_bytes'])} | {mib(r['index_bytes'])} | "
            f"{r['index_bytes'] / r['raw_vector_bytes']:.2f}× | "
            f"{mib(r['impls']['max_heap']['query_alloc_bytes'])} | "
            f"{mib(r['impls']['full_sort']['query_alloc_bytes'])} | {mib(r['peak_rss_bytes'])} |")
    lines += [
        "",
        "## NumPy verification",
        "",
        "| N | Queries checked | Impl | Exact order match | Recall@k | Max relative distance error |",
        "|---:|---:|---|---:|---:|---:|",
    ]
    recall_key = f"recall_at_{meta['k']}"
    for r in runs:
        v = r["verification"]
        for key, label in (("heap", "max heap"), ("fullsort", "full sort")):
            s = v[key]
            lines.append(
                f"| {r['n']:,} | {v['verified_queries']:,} | {label} | "
                f"{s['exact_order_match_rate']:.2%} | {s[recall_key]:.2%} | "
                f"{s['max_relative_distance_error']:.2e} |")
    lines += [
        "",
        "## Notes",
        "",
        "- Latency is wall time of one `search()` call, measured in C++ with `steady_clock`; "
        "percentiles use the nearest-rank method. Throughput is queries ÷ total time, single thread.",
        "- Both implementations answer every query; the order alternates per query so neither "
        "benefits from the other warming the cache. Warm-up queries are excluded.",
        "- Index and per-query memory are measured by counting heap allocations "
        "(replaced `operator new`/`delete`), not estimated. Per-query memory includes the "
        "k-element result vector for both implementations.",
        "- Peak RSS is for the whole benchmark process, including the file-loading buffers.",
        "- Verification recomputes every distance in NumPy (float64) and ranks by "
        "(distance, ID), independently of the C++ code.",
    ]
    path.write_text("\n".join(lines) + "\n")


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sizes", type=int, nargs="+", default=list(DEFAULT_QUERIES))
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--seed", type=int, default=20261212)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--bench", type=Path, default=ROOT / "build-release" / "bench_exact")
    ap.add_argument("--data-dir", type=Path, default=ROOT / "benchmarks" / "data")
    ap.add_argument("--results-dir", type=Path, default=ROOT / "benchmarks" / "results")
    args = ap.parse_args()

    if not args.bench.exists():
        sys.exit(f"{args.bench} not found; build it first:\n"
                 "  cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release\n"
                 "  cmake --build build-release --target bench_exact")
    args.data_dir.mkdir(parents=True, exist_ok=True)
    args.results_dir.mkdir(parents=True, exist_ok=True)

    runs = []
    failed = False
    for n in args.sizes:
        nq = DEFAULT_QUERIES.get(n, 200)
        print(f"\n=== N = {n:,}, dim = {args.dim}, {nq} queries ===", flush=True)

        t = time.perf_counter()
        base_path, query_path = generate(n, nq, args.dim, args.seed, args.data_dir)
        print(f"  generated data with NumPy in {time.perf_counter() - t:.1f}s", flush=True)

        prefix = args.data_dir / f"results_{n}x{args.dim}"
        t = time.perf_counter()
        proc = subprocess.run(
            [str(args.bench), "--base", str(base_path), "--queries", str(query_path),
             "--dim", str(args.dim), "--k", str(args.k), "--warmup", str(args.warmup),
             "--out", str(prefix)],
            capture_output=True, text=True)
        if proc.returncode not in (0, 2):
            sys.exit(f"bench_exact failed:\n{proc.stderr}")
        run = json.loads(proc.stdout)
        print(f"  C++ benchmark finished in {time.perf_counter() - t:.1f}s", flush=True)
        for key in ("max_heap", "full_sort"):
            s = run["impls"][key]
            print(f"  {key:9s}  p50 {fmt_us(s['p50_us']):>10}  p95 {fmt_us(s['p95_us']):>10}  "
                  f"p99 {fmt_us(s['p99_us']):>10}  {s['qps']:>10,.1f} QPS  "
                  f"query mem {s['query_alloc_bytes']:,} B", flush=True)

        t = time.perf_counter()
        base = np.fromfile(base_path, dtype=np.float32).reshape(n, args.dim)
        queries = np.fromfile(query_path, dtype=np.float32).reshape(nq, args.dim)
        run["verification"] = verify(base, queries, prefix, args.k,
                                     DEFAULT_VERIFY.get(n, 100))
        del base
        v = run["verification"]
        print(f"  NumPy verification of {v['verified_queries']} queries in "
              f"{time.perf_counter() - t:.1f}s: heap exact-order "
              f"{v['heap']['exact_order_match_rate']:.2%}, full-sort exact-order "
              f"{v['fullsort']['exact_order_match_rate']:.2%}", flush=True)

        ok = (run["heap_vs_fullsort_mismatched_queries"] == 0 and
              all(v[i]["exact_order_match_rate"] == 1.0 for i in ("heap", "fullsort")))
        failed |= not ok
        runs.append(run)

    meta = {
        "machine": platform.processor() or platform.machine(),
        "platform": f"{platform.system()} {platform.release()}",
        "build": "Release (-O3)",
        "dim": args.dim, "k": args.k, "seed": args.seed,
        "numpy": np.__version__,
    }
    try:  # nicer CPU name on macOS
        meta["machine"] = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                         capture_output=True, text=True).stdout.strip() or meta["machine"]
    except OSError:
        pass

    (args.results_dir / "exact_baseline.json").write_text(json.dumps({"meta": meta, "runs": runs}, indent=2))
    write_markdown(runs, meta, args.results_dir / "exact_baseline.md")
    print(f"\nWrote {args.results_dir / 'exact_baseline.md'} and exact_baseline.json")
    print("ALL RESULTS VERIFIED" if not failed else "VERIFICATION FAILURES: see report")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
