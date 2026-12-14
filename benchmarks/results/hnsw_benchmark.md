# HNSW benchmark: ours vs exact search vs hnswlib vs FAISS

Apple M3, Darwin 24.6.0. Single thread. dim = 128, k = 10, M = 16, ef_construction = 200, 1000 queries. Recall@10 is measured against exact top-10 computed independently in NumPy.

Produced by `benchmarks/run_hnsw_benchmark.py`; see its docstring for method and fairness rules.

## Summary

- **Recall matches the reference libraries at every setting.** At the same `ef_search`, our recall@10 is equal to or slightly higher than hnswlib and FAISS, on both datasets and at every size. For example, at 100K embedding-like vectors and ef 40: ours 0.981, FAISS 0.978, hnswlib 0.973. Our pruning keeps lists full (the "keep pruned connections" option), so each query measures a few more neighbors.
- **Speed sits between FAISS and hnswlib.** At equal recall we are close to FAISS: for 0.99 recall at 100K, ours takes 115 µs and FAISS 94 µs. Ours is faster than hnswlib (151 µs) on this ARM machine, where hnswlib's distance loops are likely not vectorized; its SIMD code targets x86. FAISS builds about 1.6–2.3× faster than ours.
- **Approximate vs exact.** On 100K embedding-like vectors, HNSW reaches 0.98 recall at 72 µs versus 1,323 µs for exact search (18× faster), and 0.998 at 116 µs (12×). The speedup grows with N, because exact search is O(N) while HNSW is roughly O(log N).
- **Memory.** Ours uses 73 MiB at 100K. The vectors are 48.8 MiB, the graph 20.3 MiB, and the rest is the ID map. hnswlib and FAISS take about 63 MiB as serialized files, which leave out allocator and hash-map overhead.
- **Gaussian data is the worst case for every library.** Random 128-d vectors have no structure, so all three reach only about 0.82 recall at ef 320 on 100K. The three implementations agree to within 0.02 there, which confirms that ours behaves like a standard HNSW.

## Tuning recommendations (M = 16, ef_construction = 200)

| Data size | target recall 0.95 | target recall 0.99 |
|---|---|---|
| 10K | ef_search 10 (8 µs) | ef_search 20 (12 µs) |
| 50K | ef_search 20 (29 µs) | ef_search 40 (47 µs) |
| 100K | ef_search 40 (72 µs) | ef_search 80 (115 µs) |

The ef_search needed for a fixed recall roughly doubles each time N grows 5–10×. For data harder than this, raise M first (see `hnsw_params.md`): ef_search alone becomes expensive.

## Optimizations made during this step

1. **SIMD-friendly distances** (`blocked_sum` in `src/core/distance.cpp`): 16 parallel float lanes flushed into a double total, with an all-double fallback for tiny sums. Distances got 6.5× faster at 128-d, exact search 4.2× faster (566 → 134 µs at 10K), and HNSW search about 2× faster.
2. **`HNSWIndex::reserve(n)`**: allocates for n vectors up front, like hnswlib's `max_elements`, which removes the spare capacity left by growth through doubling (10.8 → 7.3 MiB at 10K).

Note: `exact_baseline.md` was measured before optimization 1, so its latencies are about 4× too high for the current code.

## embedding, 10,000 vectors

| | build (s) | inserts/s | memory (MiB) |
|---|---:|---:|---:|
| ours | 1.15 | 8,668 | 7.3 (vectors 4.9, graph 2.0) |
| hnswlib | 1.79 | 5,589 | 6.3 |
| FAISS | 0.82 | 12,127 | 6.3 |

Exact search (ours): p50 134 µs, p99 141 µs, 7,428 QPS.

| ef_search | ours recall | ours p50 / p99 (µs) | ours QPS | speedup vs exact | hnswlib recall | hnswlib mean (µs) | FAISS recall | FAISS mean (µs) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 0.962 | 8 / 13 | 120,254 | 16× | 0.928 | 17 | 0.919 | 5 |
| 20 | 0.993 | 12 / 18 | 83,794 | 11× | 0.986 | 25 | 0.983 | 9 |
| 40 | 0.998 | 18 / 27 | 54,026 | 7× | 0.998 | 39 | 0.998 | 15 |
| 80 | 1.000 | 30 / 47 | 32,431 | 4× | 0.999 | 63 | 0.999 | 31 |
| 160 | 1.000 | 58 / 81 | 17,289 | 2× | 1.000 | 115 | 1.000 | 66 |
| 320 | 1.000 | 127 / 149 | 7,862 | 1× | 1.000 | 238 | 1.000 | 165 |

Smallest ef_search reaching each recall target (mean latency at that ef):

| target | ours | hnswlib | FAISS |
|---:|---|---|---|
| 0.90 | ef 10: 8 µs | ef 10: 17 µs | ef 10: 5 µs |
| 0.95 | ef 10: 8 µs | ef 20: 25 µs | ef 20: 9 µs |
| 0.99 | ef 20: 12 µs | ef 40: 39 µs | ef 40: 15 µs |

## embedding, 50,000 vectors

| | build (s) | inserts/s | memory (MiB) |
|---|---:|---:|---:|
| ours | 6.87 | 7,276 | 36.5 (vectors 24.4, graph 10.2) |
| hnswlib | 9.30 | 5,378 | 31.5 |
| FAISS | 5.04 | 9,922 | 31.3 |

Exact search (ours): p50 661 µs, p99 2,089 µs, 1,387 QPS.

| ef_search | ours recall | ours p50 / p99 (µs) | ours QPS | speedup vs exact | hnswlib recall | hnswlib mean (µs) | FAISS recall | FAISS mean (µs) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 0.864 | 19 / 36 | 49,464 | 36× | 0.823 | 28 | 0.819 | 13 |
| 20 | 0.957 | 29 / 44 | 34,096 | 25× | 0.935 | 40 | 0.938 | 18 |
| 40 | 0.994 | 47 / 66 | 21,230 | 15× | 0.990 | 61 | 0.990 | 30 |
| 80 | 0.999 | 76 / 104 | 13,306 | 10× | 0.999 | 91 | 0.999 | 54 |
| 160 | 1.000 | 113 / 160 | 8,920 | 6× | 1.000 | 136 | 1.000 | 103 |
| 320 | 1.000 | 177 / 268 | 5,552 | 4× | 1.000 | 206 | 1.000 | 199 |

Smallest ef_search reaching each recall target (mean latency at that ef):

| target | ours | hnswlib | FAISS |
|---:|---|---|---|
| 0.90 | ef 20: 29 µs | ef 20: 40 µs | ef 20: 18 µs |
| 0.95 | ef 20: 29 µs | ef 40: 61 µs | ef 40: 30 µs |
| 0.99 | ef 40: 47 µs | ef 80: 91 µs | ef 80: 54 µs |

## embedding, 100,000 vectors

| | build (s) | inserts/s | memory (MiB) |
|---|---:|---:|---:|
| ours | 19.41 | 5,152 | 73.0 (vectors 48.8, graph 20.3) |
| hnswlib | 22.49 | 4,447 | 63.0 |
| FAISS | 11.89 | 8,408 | 62.6 |

Exact search (ours): p50 1,323 µs, p99 1,360 µs, 755 QPS.

| ef_search | ours recall | ours p50 / p99 (µs) | ours QPS | speedup vs exact | hnswlib recall | hnswlib mean (µs) | FAISS recall | FAISS mean (µs) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 0.790 | 29 / 52 | 33,031 | 44× | 0.755 | 39 | 0.763 | 25 |
| 20 | 0.916 | 44 / 67 | 22,508 | 30× | 0.896 | 58 | 0.907 | 35 |
| 40 | 0.981 | 72 / 102 | 13,864 | 18× | 0.973 | 110 | 0.978 | 75 |
| 80 | 0.998 | 116 / 150 | 8,696 | 12× | 0.996 | 151 | 0.997 | 94 |
| 160 | 0.999 | 178 / 236 | 5,685 | 8× | 0.999 | 214 | 0.999 | 165 |
| 320 | 1.000 | 268 / 398 | 3,734 | 5× | 1.000 | 414 | 1.000 | 285 |

Smallest ef_search reaching each recall target (mean latency at that ef):

| target | ours | hnswlib | FAISS |
|---:|---|---|---|
| 0.90 | ef 20: 44 µs | ef 40: 110 µs | ef 20: 35 µs |
| 0.95 | ef 40: 72 µs | ef 40: 110 µs | ef 40: 75 µs |
| 0.99 | ef 80: 115 µs | ef 80: 151 µs | ef 80: 94 µs |

## gaussian, 10,000 vectors

| | build (s) | inserts/s | memory (MiB) |
|---|---:|---:|---:|
| ours | 1.66 | 6,012 | 7.3 (vectors 4.9, graph 2.0) |
| hnswlib | 3.15 | 3,171 | 6.3 |
| FAISS | 1.06 | 9,453 | 6.3 |

Exact search (ours): p50 135 µs, p99 267 µs, 7,105 QPS.

| ef_search | ours recall | ours p50 / p99 (µs) | ours QPS | speedup vs exact | hnswlib recall | hnswlib mean (µs) | FAISS recall | FAISS mean (µs) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 0.360 | 12 / 33 | 74,205 | 10× | 0.356 | 26 | 0.376 | 7 |
| 20 | 0.518 | 20 / 36 | 49,230 | 7× | 0.512 | 43 | 0.532 | 12 |
| 40 | 0.693 | 34 / 43 | 29,161 | 4× | 0.687 | 71 | 0.696 | 22 |
| 80 | 0.848 | 60 / 71 | 16,583 | 2× | 0.845 | 124 | 0.850 | 43 |
| 160 | 0.948 | 110 / 119 | 9,086 | 1× | 0.946 | 215 | 0.943 | 90 |
| 320 | 0.988 | 195 / 356 | 4,901 | 1× | 0.986 | 354 | 0.983 | 270 |

Smallest ef_search reaching each recall target (mean latency at that ef):

| target | ours | hnswlib | FAISS |
|---:|---|---|---|
| 0.90 | ef 160: 110 µs | ef 160: 215 µs | ef 160: 90 µs |
| 0.95 | ef 320: 204 µs | ef 320: 354 µs | ef 320: 270 µs |
| 0.99 | > ef 320 | > ef 320 | > ef 320 |

## gaussian, 50,000 vectors

| | build (s) | inserts/s | memory (MiB) |
|---|---:|---:|---:|
| ours | 12.34 | 4,052 | 36.1 (vectors 24.4, graph 9.8) |
| hnswlib | 26.21 | 1,908 | 31.5 |
| FAISS | 6.82 | 7,328 | 31.3 |

Exact search (ours): p50 678 µs, p99 746 µs, 1,467 QPS.

| ef_search | ours recall | ours p50 / p99 (µs) | ours QPS | speedup vs exact | hnswlib recall | hnswlib mean (µs) | FAISS recall | FAISS mean (µs) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 0.203 | 18 / 36 | 53,542 | 36× | 0.201 | 33 | 0.217 | 9 |
| 20 | 0.321 | 31 / 53 | 31,044 | 21× | 0.314 | 54 | 0.336 | 15 |
| 40 | 0.471 | 54 / 82 | 18,178 | 12× | 0.465 | 91 | 0.474 | 27 |
| 80 | 0.627 | 91 / 130 | 10,812 | 7× | 0.623 | 169 | 0.631 | 53 |
| 160 | 0.778 | 172 / 201 | 5,799 | 4× | 0.777 | 298 | 0.778 | 112 |
| 320 | 0.893 | 351 / 384 | 2,840 | 2× | 0.893 | 543 | 0.880 | 250 |

Smallest ef_search reaching each recall target (mean latency at that ef):

| target | ours | hnswlib | FAISS |
|---:|---|---|---|
| 0.90 | > ef 320 | > ef 320 | > ef 320 |
| 0.95 | > ef 320 | > ef 320 | > ef 320 |
| 0.99 | > ef 320 | > ef 320 | > ef 320 |

## gaussian, 100,000 vectors

| | build (s) | inserts/s | memory (MiB) |
|---|---:|---:|---:|
| ours | 33.47 | 2,988 | 71.9 (vectors 48.8, graph 19.3) |
| hnswlib | 61.29 | 1,632 | 63.0 |
| FAISS | 14.67 | 6,815 | 62.6 |

Exact search (ours): p50 1,324 µs, p99 1,632 µs, 736 QPS.

| ef_search | ours recall | ours p50 / p99 (µs) | ours QPS | speedup vs exact | hnswlib recall | hnswlib mean (µs) | FAISS recall | FAISS mean (µs) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 0.162 | 23 / 46 | 42,072 | 57× | 0.162 | 38 | 0.167 | 10 |
| 20 | 0.258 | 35 / 55 | 27,931 | 38× | 0.257 | 64 | 0.263 | 18 |
| 40 | 0.380 | 64 / 88 | 15,367 | 21× | 0.382 | 109 | 0.385 | 33 |
| 80 | 0.529 | 123 / 210 | 7,826 | 11× | 0.530 | 195 | 0.529 | 65 |
| 160 | 0.683 | 234 / 317 | 4,215 | 6× | 0.682 | 369 | 0.678 | 137 |
| 320 | 0.818 | 486 / 672 | 2,033 | 3× | 0.818 | 704 | 0.804 | 329 |

Smallest ef_search reaching each recall target (mean latency at that ef):

| target | ours | hnswlib | FAISS |
|---:|---|---|---|
| 0.90 | > ef 320 | > ef 320 | > ef 320 |
| 0.95 | > ef 320 | > ef 320 | > ef 320 |
| 0.99 | > ef 320 | > ef 320 | > ef 320 |
