# Write-ahead log benchmark: what durability costs

Saved run of `bench_wal` (Release build, Apple M3 laptop, internal NVMe SSD,
APFS, single thread, 128-dimension vectors, 540-byte records). Rerun with:

```bash
cmake --build build-release --target bench_wal && ./build-release/bench_wal
```

Sync timings depend almost entirely on the storage device and file system,
so treat these as one machine's numbers, not constants.

## WAL appends

| Sync mode | Records per call | Records | Appends/s | Records/s | Mean latency per call |
|---|---:|---:|---:|---:|---:|
| None | 1 | 20000 | 95972 | 95972 | 10.4 µs |
| Fsync | 1 | 5000 | 18294 | 18294 | 54.7 µs |
| Full | 1 | 1000 | 373 | 373 | 2679.5 µs |
| Full | 10 | 5000 | 388 | 3879 | 2578.1 µs |
| Full | 100 | 20000 | 296 | 29628 | 3375.2 µs |

## Inserts into HNSW (M 16, ef_construction 200)

| Path | Inserts | Inserts/s | Mean latency |
|---|---:|---:|---:|
| HNSWIndex (in memory only) | 5000 | 3243 | 308 µs |
| DurableHNSWIndex, None | 5000 | 2917 | 343 µs |
| DurableHNSWIndex, Fsync | 5000 | 2639 | 379 µs |
| DurableHNSWIndex, Full | 5000 | 333 | 3005 µs |

## Startup replay

| Logged inserts | Log size | Replay time | Inserts/s |
|---:|---:|---:|---:|
| 20000 | 10.3 MiB | 8.69 s | 2302 |

## What this shows

- **Writing is cheap; syncing is not.** Writing a record into the OS page
  cache takes about 10 µs. macOS `fsync` (hands data to the drive) adds about
  45 µs; `F_FULLFSYNC` (also empties the drive's own cache, the only real
  power-loss guarantee on Apple hardware) costs about 2.7 ms.
- **Full sync dominates a durable insert.** An HNSW insert itself takes about
  0.3 ms, so with `SyncMode::Full` the log makes inserts about 9x slower.
  With `None` or `Fsync` the log adds only 10–20%.
- **Group commit recovers almost all of it.** A sync costs about the same
  whether it covers 1 record or 100, so `append_batch` with 100 records
  reaches about 30,000 durable records/s, 80x more than one-by-one.
  `DurableHNSWIndex` does not batch yet (each insert syncs on its own); that
  is the obvious next optimization.
- **Replay rebuilds the graph,** so a restart takes as long as building the
  index did (about 2,300 inserts/s here: ~9 s for 20K vectors, minutes for
  millions). Snapshots of the built graph will bound restart time.
