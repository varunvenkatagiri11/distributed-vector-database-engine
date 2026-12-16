# Write-ahead log benchmark: appends per sync mode and group commit

Saved run of `bench_wal` (Release build, Apple M3, APFS on the internal SSD,
single thread, 128-dimension vectors, 540-byte log records). Rerun with:

```bash
cmake --build build-release --target bench_wal && ./build-release/bench_wal
```

This measures the log on its own. Durable insert latency, file sizes,
snapshots, recovery and checkpoints are in
[storage_benchmark.md](storage_benchmark.md).

Sync timings depend almost entirely on the storage device and file system, so
treat these as one machine's numbers. Runs vary by about ±30% on this laptop.

## WAL appends

| Sync mode | Records per call | Records | Appends/s | Records/s | Mean latency per call |
|---|---:|---:|---:|---:|---:|
| None | 1 | 20000 | 273192 | 273192 | 3.7 µs |
| Fsync | 1 | 5000 | 40504 | 40504 | 24.7 µs |
| Full | 1 | 1000 | 349 | 349 | 2864.0 µs |
| Full | 10 | 5000 | 325 | 3247 | 3079.6 µs |
| Full | 100 | 20000 | 241 | 24098 | 4149.7 µs |

## What this shows

- **Writing is cheap; syncing is not.** Writing a record into the OS page
  cache takes a few µs. macOS `fsync` (hands data to the drive) adds about
  20 µs; `F_FULLFSYNC` (also empties the drive's own cache, the only real
  power-loss guarantee on Apple hardware) costs about 3 ms.
- **Group commit recovers almost all of it.** A full sync costs about the
  same whether it covers 1 record or 100, so `append_batch` with 100 records
  writes ~70× more records per second than one record per call.
  `DurableHNSWIndex` doesn't batch concurrent inserts yet; that is the main
  storage optimization still open.
