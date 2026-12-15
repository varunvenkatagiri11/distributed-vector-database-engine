# HNSW parameter trade-offs

20000 Gaussian vectors, 64 dimensions, L2, 500 queries, k = 10, single thread.
Recall is measured against ExactIndex.

## 1. ef_search (query breadth): M = 16, ef_construction = 200

| ef_search | recall@10 | p50 (us) | p99 (us) | QPS | distances / query |
|---:|---:|---:|---:|---:|---:|
| 10 | 0.375 | 9 | 14 | 105872 | 448 |
| 20 | 0.536 | 17 | 22 | 59457 | 705 |
| 50 | 0.756 | 36 | 44 | 27455 | 1352 |
| 100 | 0.898 | 64 | 70 | 15471 | 2309 |
| 200 | 0.970 | 126 | 189 | 7590 | 3903 |
| 400 | 0.991 | 231 | 395 | 4085 | 6317 |

Exact search would compute 20000 distances per query.

## 2. M (graph connectivity): ef_construction = 200, ef_search = 50

| M | build (s) | graph (MiB) | total (MiB) | recall@10 | p50 (us) | distances / query |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 1.41 | 3.02 | 11.93 | 0.288 | 16 | 392 |
| 8 | 1.78 | 3.49 | 12.39 | 0.541 | 23 | 727 |
| 16 | 3.32 | 4.68 | 13.58 | 0.756 | 34 | 1352 |
| 32 | 8.64 | 7.10 | 16.00 | 0.909 | 52 | 2487 |
| 48 | 20.02 | 9.50 | 18.40 | 0.954 | 81 | 3488 |

## 3. ef_construction (insertion breadth): M = 16, ef_search = 50

| ef_construction | build (s) | recall@10 | p50 (us) | distances / query |
|---:|---:|---:|---:|---:|
| 16 | 1.70 | 0.659 | 35 | 1270 |
| 50 | 1.78 | 0.739 | 33 | 1333 |
| 100 | 2.51 | 0.757 | 33 | 1349 |
| 200 | 3.23 | 0.756 | 35 | 1352 |
| 400 | 4.73 | 0.757 | 35 | 1352 |

## How to read these tables

Apple M3, Release build. Produced by `benchmarks/bench_hnsw_params.cpp`, with prune_alpha = 1.05 (the default).

- **ef_search is the cheapest knob.** On a finished graph it moves recall from 0.38 to 0.99 at query time alone, at 9 → 231 µs. Even ef_search = 400 measures only about a third of the 20,000 vectors.
- **M buys accuracy with memory and build time.** At a fixed ef_search of 50, recall rises from 0.29 (M = 4) to 0.95 (M = 48), while graph memory triples and build time grows about 14×. The vectors themselves (~5 MiB here) cost the same at every M.
- **ef_construction has diminishing returns.** Raising it from 16 to 100 adds 0.10 recall. Going past 100 adds nothing but build time. Query speed doesn't depend on it.
- **Gaussian data is a hard case.** It has no clusters for the graph to exploit, so real embeddings usually reach higher recall at the same settings.
