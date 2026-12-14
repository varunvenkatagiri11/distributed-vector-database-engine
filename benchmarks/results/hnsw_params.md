# HNSW parameter trade-offs

20000 Gaussian vectors, 64 dimensions, L2, 500 queries, k = 10, single thread.
Recall is measured against ExactIndex.

## 1. ef_search (query breadth): M = 16, ef_construction = 200

| ef_search | recall@10 | p50 (us) | p99 (us) | QPS | distances / query |
|---:|---:|---:|---:|---:|---:|
| 10 | 0.367 | 15 | 23 | 64775 | 453 |
| 20 | 0.538 | 25 | 33 | 39060 | 721 |
| 50 | 0.766 | 54 | 66 | 18562 | 1380 |
| 100 | 0.902 | 95 | 117 | 10420 | 2369 |
| 200 | 0.971 | 173 | 200 | 5719 | 4033 |
| 400 | 0.994 | 306 | 366 | 3223 | 6565 |

Exact search would compute 20000 distances per query.

## 2. M (graph connectivity): ef_construction = 200, ef_search = 50

| M | build (s) | graph (MiB) | total (MiB) | recall@10 | p50 (us) | distances / query |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 1.84 | 3.03 | 11.94 | 0.307 | 24 | 393 |
| 8 | 2.60 | 3.51 | 12.41 | 0.555 | 36 | 740 |
| 16 | 5.01 | 4.70 | 13.60 | 0.766 | 54 | 1380 |
| 32 | 15.02 | 7.10 | 16.00 | 0.906 | 89 | 2531 |
| 48 | 34.85 | 9.48 | 18.39 | 0.955 | 119 | 3475 |

## 3. ef_construction (insertion breadth): M = 16, ef_search = 50

| ef_construction | build (s) | recall@10 | p50 (us) | distances / query |
|---:|---:|---:|---:|---:|
| 16 | 3.10 | 0.655 | 53 | 1269 |
| 50 | 3.44 | 0.737 | 56 | 1359 |
| 100 | 3.98 | 0.761 | 56 | 1376 |
| 200 | 5.15 | 0.766 | 56 | 1380 |
| 400 | 7.13 | 0.769 | 56 | 1376 |

## How to read these tables

Apple M3, Release build. Produced by `benchmarks/bench_hnsw_params.cpp`.

- **ef_search is the cheapest knob.** On a finished graph it moves recall from 0.37 to 0.99 at query time alone, at 15 → 306 µs. Every step costs more distance computations, but even ef_search = 400 measures only a third of the 20,000 vectors.
- **M buys accuracy with memory and build time.** At a fixed ef_search of 50, recall rises from 0.31 (M = 4) to 0.96 (M = 48). Over the same range, graph memory triples and build time grows about 19×. The vectors themselves (~5 MiB here) cost the same at every M.
- **ef_construction has diminishing returns.** Raising it from 16 to 100 adds 0.11 recall. Going past 200 adds almost nothing but build time. Query speed doesn't depend on it.
- **Gaussian data is a hard case.** It has no clusters for the graph to exploit, so real embeddings usually reach higher recall at the same settings.
