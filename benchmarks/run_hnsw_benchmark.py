#!/usr/bin/env python3
"""HNSW benchmark: our index vs exact search vs hnswlib vs FAISS.

PURPOSE
    Answers "how good is our HNSW?" with numbers that can be trusted:
      * recall@10 against an exact ground truth computed independently in
        NumPy (not by our own code);
      * search latency (p50 / p95 / p99) and throughput, approximate vs exact;
      * indexing time and memory;
      * the same measurements for hnswlib and FAISS, the two most widely used
        HNSW implementations, with identical data and parameters;
      * a tuning table: the smallest ef_search reaching each recall target,
        and what it costs.

HOW IT WORKS (for each dataset and size)
    1. Generate base vectors and queries with NumPy (seeded, reproducible).
    2. Compute the exact top-k for every query with NumPy (ground truth).
    3. Run build-release/bench_hnsw (C++): builds our HNSWIndex, times exact
       and HNSW search, writes HNSW result IDs; recall is computed here.
    4. Build hnswlib and FAISS HNSW indexes with the same M / ef_construction
       and time them at the same ef_search values.
    5. Write benchmarks/results/hnsw_benchmark.{json,md}.

FAIRNESS RULES
    * One thread everywhere (hnswlib num_threads=1, FAISS omp threads = 1).
    * Same M (M on upper layers, 2*M on layer 0 in all three libraries),
      same ef_construction, same ef_search sweep, same k.
    * Latency for the Python libraries is measured per query in a Python
      loop, which adds a few microseconds of call overhead; their "mean (batch)"
      column instead divides one single-threaded batch call by the number of
      queries, which has no per-call overhead. Compare our mean with theirs.
    * Memory: ours is HNSWIndex::memory_usage() (allocated in-memory bytes,
      including spare capacity); hnswlib and FAISS report the size of the
      serialized index (vectors + graph), a close lower bound of their RAM.

DATASETS
    embedding  "embedding-like": 128-d vectors with low intrinsic dimension
               (32-d clustered latent space, linearly mapped up, plus noise),
               which is how real text/image embeddings behave.
    gaussian   i.i.d. standard normal 128-d: no structure at all, the hardest
               case for any graph index (a stress test, not a realistic one).

USAGE
    cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
    cmake --build build-release --target bench_hnsw
    python3 -m venv .venv && .venv/bin/pip install numpy hnswlib faiss-cpu
    .venv/bin/python benchmarks/run_hnsw_benchmark.py
    .venv/bin/python benchmarks/run_hnsw_benchmark.py --sizes 10000 --datasets embedding
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "benchmarks" / "data"
RESULTS_DIR = ROOT / "benchmarks" / "results"
BENCH = ROOT / "build-release" / "bench_hnsw"

DIM = 128
K = 10
M = 16
EF_CONSTRUCTION = 200
EF_SWEEP = [10, 20, 40, 80, 160, 320]
RECALL_TARGETS = [0.90, 0.95, 0.99]
N_QUERIES = 1000
SEED = 20261213


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def make_dataset(kind: str, n: int, n_queries: int) -> tuple[np.ndarray, np.ndarray]:
    """Returns (base, queries) as float32 arrays of shape (n, DIM) / (nq, DIM).

    Queries come from the same distribution as the base vectors but are not
    copies of them, like real queries.
    """
    rng = np.random.default_rng(SEED)
    total = n + n_queries
    if kind == "gaussian":
        x = rng.standard_normal((total, DIM), dtype=np.float32)
    elif kind == "embedding":
        # 64 cluster centers in a 32-d latent space; each point is a center
        # plus spread, mapped to 128-d by a fixed random linear map, plus a
        # little isotropic noise. Intrinsic dimension ~32, like embeddings.
        latent_dim, clusters = 64, 64
        centers = rng.standard_normal((clusters, latent_dim)) * 1.0
        labels = rng.integers(0, clusters, total)
        z = centers[labels] + rng.standard_normal((total, latent_dim))
        w = rng.standard_normal((latent_dim, DIM)) / np.sqrt(latent_dim)
        x = (z @ w + 0.05 * rng.standard_normal((total, DIM))).astype(np.float32)
    else:
        raise ValueError(kind)
    return np.ascontiguousarray(x[:n]), np.ascontiguousarray(x[n:])


def exact_topk(base: np.ndarray, queries: np.ndarray, k: int) -> np.ndarray:
    """Exact k nearest neighbors (squared L2) per query, in NumPy.

    Independent of the C++ code: uses ||q - x||^2 = ||q||^2 - 2 q.x + ||x||^2
    in float64, processed in query batches to bound memory.
    """
    base64 = base.astype(np.float64)
    norms = (base64 * base64).sum(axis=1)
    out = np.empty((len(queries), k), dtype=np.int64)
    for start in range(0, len(queries), 100):
        q = queries[start:start + 100].astype(np.float64)
        d = norms[None, :] - 2.0 * q @ base64.T + (q * q).sum(axis=1)[:, None]
        part = np.argpartition(d, k, axis=1)[:, :k]
        order = np.take_along_axis(d, part, axis=1).argsort(axis=1)
        out[start:start + 100] = np.take_along_axis(part, order, axis=1)
    return out


def recall_at_k(found: np.ndarray, truth: np.ndarray) -> float:
    """Mean fraction of each query's true top-k present in its results."""
    hits = sum(len(set(f.tolist()) & set(t.tolist())) for f, t in zip(found, truth))
    return hits / truth.size


def latency_stats(us: list[float]) -> dict:
    a = np.sort(np.asarray(us))
    pick = lambda p: float(a[min(len(a) - 1, int(p * len(a)))])
    return {"p50_us": pick(0.50), "p95_us": pick(0.95), "p99_us": pick(0.99),
            "mean_us": float(a.mean()), "qps": 1e6 / float(a.mean())}


# ---------------------------------------------------------------------------
# Our engine (C++)
# ---------------------------------------------------------------------------

def run_ours(base_path: Path, query_path: Path, truth: np.ndarray, tmp: Path) -> dict:
    out_prefix = tmp / "ours"
    cmd = [str(BENCH), "--base", str(base_path), "--queries", str(query_path),
           "--dim", str(DIM), "--k", str(K), "--M", str(M), "--efc", str(EF_CONSTRUCTION),
           "--ef", ",".join(map(str, EF_SWEEP)), "--out", str(out_prefix)]
    result = json.loads(subprocess.run(cmd, check=True, capture_output=True, text=True).stdout)
    for row in result["hnsw"]:
        ids = np.fromfile(f"{out_prefix}.ef{row['ef']}.ids", dtype=np.uint64)
        row["recall"] = recall_at_k(ids.reshape(-1, K).astype(np.int64), truth)
    return result


# ---------------------------------------------------------------------------
# hnswlib and FAISS
# ---------------------------------------------------------------------------

def time_queries(search_one, search_batch, queries: np.ndarray) -> dict:
    """Per-query latencies from a Python loop, plus the batch mean."""
    for q in queries[:20]:  # warm-up
        search_one(q)
    us, found = [], []
    for q in queries:
        t0 = time.perf_counter_ns()
        found.append(search_one(q))
        us.append((time.perf_counter_ns() - t0) / 1e3)
    stats = latency_stats(us)
    t0 = time.perf_counter_ns()
    search_batch(queries)
    stats["batch_mean_us"] = (time.perf_counter_ns() - t0) / 1e3 / len(queries)
    return {"stats": stats, "found": np.asarray(found)}


def run_hnswlib(base: np.ndarray, queries: np.ndarray, truth: np.ndarray, tmp: Path) -> dict:
    import hnswlib

    index = hnswlib.Index(space="l2", dim=DIM)
    index.init_index(max_elements=len(base), ef_construction=EF_CONSTRUCTION, M=M, random_seed=42)
    index.set_num_threads(1)
    t0 = time.perf_counter()
    index.add_items(base, np.arange(len(base)), num_threads=1)
    build_s = time.perf_counter() - t0

    path = tmp / "hnswlib.bin"
    index.save_index(str(path))
    result = {"build_s": build_s, "memory_total": path.stat().st_size, "hnsw": []}
    for ef in EF_SWEEP:
        index.set_ef(ef)
        r = time_queries(lambda q: index.knn_query(q, k=K, num_threads=1)[0][0],
                         lambda qs: index.knn_query(qs, k=K, num_threads=1), queries)
        result["hnsw"].append({"ef": ef, **r["stats"], "recall": recall_at_k(r["found"], truth)})
    return result


def run_faiss(base: np.ndarray, queries: np.ndarray, truth: np.ndarray) -> dict:
    import faiss

    faiss.omp_set_num_threads(1)
    index = faiss.IndexHNSWFlat(DIM, M)  # M upper layers, 2*M on layer 0
    index.hnsw.efConstruction = EF_CONSTRUCTION
    t0 = time.perf_counter()
    index.add(base)
    build_s = time.perf_counter() - t0

    result = {"build_s": build_s, "memory_total": int(faiss.serialize_index(index).size), "hnsw": []}
    for ef in EF_SWEEP:
        index.hnsw.efSearch = ef
        r = time_queries(lambda q: index.search(q[None, :], K)[1][0],
                         lambda qs: index.search(qs, K), queries)
        result["hnsw"].append({"ef": ef, **r["stats"], "recall": recall_at_k(r["found"], truth)})
    return result


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def tuning_points(rows: list[dict]) -> dict:
    """Smallest ef in the sweep reaching each recall target (None if never)."""
    points = {}
    for target in RECALL_TARGETS:
        hit = next((r for r in rows if r["recall"] >= target), None)
        points[str(target)] = hit and {"ef": hit["ef"], "recall": hit["recall"],
                                       "mean_us": hit.get("batch_mean_us", hit["mean_us"])}
    return points


def mib(b: float) -> str:
    return f"{b / 2**20:.1f}"


def write_markdown(runs: list[dict], meta: dict) -> str:
    lines = [
        "# HNSW benchmark: ours vs exact search vs hnswlib vs FAISS", "",
        f"{meta['cpu']}, {meta['os']}. Single thread. dim = {DIM}, k = {K}, "
        f"M = {M}, ef_construction = {EF_CONSTRUCTION}, {N_QUERIES} queries. "
        "Recall@10 is measured against exact top-10 computed independently in NumPy.",
        "",
        "Produced by `benchmarks/run_hnsw_benchmark.py`; see its docstring for method and fairness rules.",
        "",
    ]
    for run in runs:
        ours, hl, fs = run["ours"], run["hnswlib"], run["faiss"]
        n, ds = run["n"], run["dataset"]
        exact = ours["exact"]
        lines += [f"## {ds}, {n:,} vectors", ""]

        # Build + memory
        lines += ["| | build (s) | inserts/s | memory (MiB) |", "|---|---:|---:|---:|",
                  f"| ours | {ours['build_s']:.2f} | {ours['inserts_per_s']:,.0f} | {mib(ours['memory']['total'])} "
                  f"(vectors {mib(ours['memory']['vectors'])}, graph {mib(ours['memory']['graph'])}) |",
                  f"| hnswlib | {hl['build_s']:.2f} | {n / hl['build_s']:,.0f} | {mib(hl['memory_total'])} |",
                  f"| FAISS | {fs['build_s']:.2f} | {n / fs['build_s']:,.0f} | {mib(fs['memory_total'])} |",
                  "", f"Exact search (ours): p50 {exact['p50_us']:,.0f} µs, p99 {exact['p99_us']:,.0f} µs, "
                  f"{exact['qps']:,.0f} QPS.", ""]

        # ef sweep
        lines += ["| ef_search | ours recall | ours p50 / p99 (µs) | ours QPS | speedup vs exact "
                  "| hnswlib recall | hnswlib mean (µs) | FAISS recall | FAISS mean (µs) |",
                  "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for o, h, f in zip(ours["hnsw"], hl["hnsw"], fs["hnsw"]):
            lines.append(
                f"| {o['ef']} | {o['recall']:.3f} | {o['p50_us']:.0f} / {o['p99_us']:.0f} | {o['qps']:,.0f} "
                f"| {exact['mean_us'] / o['mean_us']:,.0f}× | {h['recall']:.3f} | {h['batch_mean_us']:.0f} "
                f"| {f['recall']:.3f} | {f['batch_mean_us']:.0f} |")
        lines.append("")

        # Tuning
        lines += ["Smallest ef_search reaching each recall target (mean latency at that ef):", "",
                  "| target | ours | hnswlib | FAISS |", "|---:|---|---|---|"]
        tp = {name: tuning_points(run[name]["hnsw"]) for name in ("ours", "hnswlib", "faiss")}
        for t in RECALL_TARGETS:
            cell = lambda p: f"ef {p['ef']}: {p['mean_us']:.0f} µs" if p else f"> ef {EF_SWEEP[-1]}"
            lines.append(f"| {t:.2f} | {cell(tp['ours'][str(t)])} | {cell(tp['hnswlib'][str(t)])} "
                         f"| {cell(tp['faiss'][str(t)])} |")
        lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sizes", type=int, nargs="+", default=[10_000, 50_000, 100_000])
    parser.add_argument("--datasets", nargs="+", default=["embedding", "gaussian"],
                        choices=["embedding", "gaussian"])
    args = parser.parse_args()
    if not BENCH.exists():
        sys.exit(f"missing {BENCH}; build it first (see --help)")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    meta = {"cpu": platform.processor() or platform.machine(), "os": f"{platform.system()} {platform.release()}"}
    try:
        meta["cpu"] = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                     capture_output=True, text=True).stdout.strip() or meta["cpu"]
    except OSError:
        pass

    runs = []
    for ds in args.datasets:
        for n in args.sizes:
            print(f"[{ds} n={n:,}] generating data + ground truth", flush=True)
            base, queries = make_dataset(ds, n, N_QUERIES)
            base_path, query_path = DATA_DIR / f"hnsw_{ds}_{n}.base.f32", DATA_DIR / f"hnsw_{ds}_{n}.queries.f32"
            base.tofile(base_path)
            queries.tofile(query_path)
            truth = exact_topk(base, queries, K)

            with tempfile.TemporaryDirectory() as tmp:
                tmp = Path(tmp)
                print("  ours (C++)", flush=True)
                ours = run_ours(base_path, query_path, truth, tmp)
                print("  hnswlib", flush=True)
                hl = run_hnswlib(base, queries, truth, tmp)
                print("  FAISS", flush=True)
                fs = run_faiss(base, queries, truth)
            runs.append({"dataset": ds, "n": n, "ours": ours, "hnswlib": hl, "faiss": fs})
            best = ours["hnsw"][-1]
            print(f"  ours: build {ours['build_s']:.1f}s, recall@{K} {best['recall']:.3f} at ef {best['ef']}; "
                  f"hnswlib build {hl['build_s']:.1f}s; FAISS build {fs['build_s']:.1f}s", flush=True)

    (RESULTS_DIR / "hnsw_benchmark.json").write_text(json.dumps({"meta": meta, "runs": runs}, indent=1))
    (RESULTS_DIR / "hnsw_benchmark.md").write_text(write_markdown(runs, meta))
    print(f"wrote {RESULTS_DIR / 'hnsw_benchmark.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
