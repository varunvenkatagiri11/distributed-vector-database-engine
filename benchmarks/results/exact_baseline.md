# Exact search baseline

Machine: Apple M3 · Darwin 24.6.0 · build: Release (-O3)
Workload: dim 128, k 10, squared L2, i.i.d. normal float32 data, single thread, one query at a time.

## Latency and throughput

| N | Impl | p50 | p95 | p99 | Mean | Throughput |
|---:|---|---:|---:|---:|---:|---:|
| 1,000 | max heap | 63.8 µs | 66.9 µs | 69.9 µs | 64.2 µs | 15,585.9 QPS |
| 1,000 | full sort | 91.4 µs | 96.0 µs | 98.5 µs | 91.9 µs | 10,883.0 QPS |
| 10,000 | max heap | 604.5 µs | 714.6 µs | 1.25 ms | 633.6 µs | 1,578.3 QPS |
| 10,000 | full sort | 1.03 ms | 1.19 ms | 1.73 ms | 1.06 ms | 939.5 QPS |
| 100,000 | max heap | 6.01 ms | 6.16 ms | 7.27 ms | 6.21 ms | 161.1 QPS |
| 100,000 | full sort | 11.54 ms | 11.75 ms | 14.51 ms | 11.78 ms | 84.9 QPS |
| 1,000,000 | max heap | 60.16 ms | 70.08 ms | 81.60 ms | 61.64 ms | 16.2 QPS |
| 1,000,000 | full sort | 126.69 ms | 143.04 ms | 171.98 ms | 129.29 ms | 7.7 QPS |

## Speed-up of max heap over full sort

| N | p50 | p99 | Throughput |
|---:|---:|---:|---:|
| 1,000 | 1.43× | 1.41× | 1.43× |
| 10,000 | 1.71× | 1.38× | 1.68× |
| 100,000 | 1.92× | 2.00× | 1.90× |
| 1,000,000 | 2.11× | 2.11× | 2.10× |

## Memory

| N | Raw vectors | Index (measured) | Index overhead | Per-query extra: max heap | Per-query extra: full sort | Process peak RSS |
|---:|---:|---:|---:|---:|---:|---:|
| 1,000 | 500.0 KiB | 563.8 KiB | 1.13× | 320 B | 16.0 KiB | 11.0 MiB |
| 10,000 | 4.9 MiB | 8.6 MiB | 1.75× | 320 B | 160.0 KiB | 29.3 MiB |
| 100,000 | 48.8 MiB | 68.9 MiB | 1.41× | 320 B | 1.5 MiB | 181.2 MiB |
| 1,000,000 | 488.3 MiB | 566.5 MiB | 1.16× | 320 B | 15.3 MiB | 1,003.9 MiB |

## NumPy verification

| N | Queries checked | Impl | Exact order match | Recall@k | Max relative distance error |
|---:|---:|---|---:|---:|---:|
| 1,000 | 1,000 | max heap | 100.00% | 100.00% | 0.00e+00 |
| 1,000 | 1,000 | full sort | 100.00% | 100.00% | 0.00e+00 |
| 10,000 | 1,000 | max heap | 100.00% | 100.00% | 0.00e+00 |
| 10,000 | 1,000 | full sort | 100.00% | 100.00% | 0.00e+00 |
| 100,000 | 500 | max heap | 100.00% | 100.00% | 0.00e+00 |
| 100,000 | 500 | full sort | 100.00% | 100.00% | 0.00e+00 |
| 1,000,000 | 100 | max heap | 100.00% | 100.00% | 0.00e+00 |
| 1,000,000 | 100 | full sort | 100.00% | 100.00% | 0.00e+00 |

## Notes

- Latency is wall time of one `search()` call, measured in C++ with `steady_clock`; percentiles use the nearest-rank method. Throughput is queries ÷ total time, single thread.
- Both implementations answer every query; the order alternates per query so neither benefits from the other warming the cache. Warm-up queries are excluded.
- Index and per-query memory are measured by counting heap allocations (replaced `operator new`/`delete`), not estimated. Per-query memory includes the k-element result vector for both implementations.
- Peak RSS is for the whole benchmark process, including the file-loading buffers.
- Verification recomputes every distance in NumPy (float64) and ranks by (distance, ID), independently of the C++ code.
