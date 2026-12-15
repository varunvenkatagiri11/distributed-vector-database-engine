# Exact search baseline

Machine: Apple M3 · Darwin 24.6.0 · build: Release (-O3)
Workload: dim 128, k 10, squared L2, i.i.d. normal float32 data, single thread, one query at a time.

## Latency and throughput

| N | Impl | p50 | p95 | p99 | Mean | Throughput |
|---:|---|---:|---:|---:|---:|---:|
| 1,000 | max heap | 17.6 µs | 42.8 µs | 47.3 µs | 19.1 µs | 52,316.3 QPS |
| 1,000 | full sort | 49.7 µs | 82.5 µs | 120.3 µs | 51.9 µs | 19,268.2 QPS |
| 10,000 | max heap | 138.8 µs | 151.8 µs | 226.7 µs | 146.9 µs | 6,807.1 QPS |
| 10,000 | full sort | 573.1 µs | 625.0 µs | 915.3 µs | 587.0 µs | 1,703.5 QPS |
| 100,000 | max heap | 1.32 ms | 1.39 ms | 1.49 ms | 1.33 ms | 750.2 QPS |
| 100,000 | full sort | 6.93 ms | 7.06 ms | 7.30 ms | 7.03 ms | 142.3 QPS |
| 1,000,000 | max heap | 13.37 ms | 13.99 ms | 14.10 ms | 13.56 ms | 73.7 QPS |
| 1,000,000 | full sort | 80.22 ms | 81.55 ms | 82.02 ms | 80.27 ms | 12.5 QPS |

## Speed-up of max heap over full sort

| N | p50 | p99 | Throughput |
|---:|---:|---:|---:|
| 1,000 | 2.82× | 2.54× | 2.72× |
| 10,000 | 4.13× | 4.04× | 4.00× |
| 100,000 | 5.23× | 4.91× | 5.27× |
| 1,000,000 | 6.00× | 5.82× | 5.92× |

## Memory

| N | Raw vectors | Index (measured) | Index overhead | Per-query extra: max heap | Per-query extra: full sort | Process peak RSS |
|---:|---:|---:|---:|---:|---:|---:|
| 1,000 | 500.0 KiB | 563.8 KiB | 1.13× | 320 B | 16.0 KiB | 11.6 MiB |
| 10,000 | 4.9 MiB | 8.6 MiB | 1.75× | 320 B | 160.0 KiB | 29.3 MiB |
| 100,000 | 48.8 MiB | 68.9 MiB | 1.41× | 320 B | 1.5 MiB | 182.4 MiB |
| 1,000,000 | 488.3 MiB | 566.5 MiB | 1.16× | 320 B | 15.3 MiB | 1,035.4 MiB |

## NumPy verification

| N | Queries checked | Impl | Exact order match | Recall@k | Max relative distance error |
|---:|---:|---|---:|---:|---:|
| 1,000 | 1,000 | max heap | 100.00% | 100.00% | 1.07e-07 |
| 1,000 | 1,000 | full sort | 100.00% | 100.00% | 1.07e-07 |
| 10,000 | 1,000 | max heap | 100.00% | 100.00% | 1.19e-07 |
| 10,000 | 1,000 | full sort | 100.00% | 100.00% | 1.19e-07 |
| 100,000 | 500 | max heap | 100.00% | 100.00% | 1.19e-07 |
| 100,000 | 500 | full sort | 100.00% | 100.00% | 1.19e-07 |
| 1,000,000 | 100 | max heap | 100.00% | 100.00% | 1.18e-07 |
| 1,000,000 | 100 | full sort | 100.00% | 100.00% | 1.18e-07 |

## Notes

- Latency is wall time of one `search()` call, measured in C++ with `steady_clock`; percentiles use the nearest-rank method. Throughput is queries ÷ total time, single thread.
- Both implementations answer every query; the order alternates per query so neither benefits from the other warming the cache. Warm-up queries are excluded.
- Index and per-query memory are measured by counting heap allocations (replaced `operator new`/`delete`), not estimated. Per-query memory includes the k-element result vector for both implementations.
- Peak RSS is for the whole benchmark process, including the file-loading buffers.
- Verification recomputes every distance in NumPy (float64) and ranks by (distance, ID), independently of the C++ code.
- **Re-measured after vectorizing the distance functions** (`blocked_sum` in `src/core/distance.cpp`). Compared with the first baseline, the max-heap search is 3.6–4.5× faster at every size: at 1M vectors, p50 fell from 60.2 ms to 13.4 ms. The full sort gained less, 1.5–1.8×, because sorting all N distances now dominates its time. That widens the heap's advantage from 2.1× to 6.0× at 1M.
