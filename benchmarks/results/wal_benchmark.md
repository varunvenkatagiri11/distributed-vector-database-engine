# Write-ahead log, snapshot and checkpoint benchmark: what durability costs

Saved run of `bench_wal` (Release build, Apple M3 laptop, internal NVMe SSD,
APFS, single thread, 128-dimension vectors, 540-byte log records). Rerun with:

```bash
cmake --build build-release --target bench_wal && ./build-release/bench_wal
```

Sync timings depend almost entirely on the storage device and file system,
so treat these as one machine's numbers, not constants. Runs vary by about
±30% on this laptop.

## WAL appends

| Sync mode | Records per call | Records | Appends/s | Records/s | Mean latency per call |
|---|---:|---:|---:|---:|---:|
| None | 1 | 20000 | 80937 | 80937 | 12.4 µs |
| Fsync | 1 | 5000 | 16285 | 16285 | 61.4 µs |
| Full | 1 | 1000 | 263 | 263 | 3799.7 µs |
| Full | 10 | 5000 | 290 | 2899 | 3449.9 µs |
| Full | 100 | 20000 | 207 | 20727 | 4824.6 µs |

## Inserts into HNSW (M 16, ef_construction 200)

| Path | Inserts | Inserts/s | Mean latency |
|---|---:|---:|---:|
| HNSWIndex (in memory only) | 5000 | 1241 | 806 µs |
| DurableHNSWIndex, None | 5000 | 1216 | 822 µs |
| DurableHNSWIndex, Fsync | 5000 | 1406 | 711 µs |
| DurableHNSWIndex, Full | 5000 | 228 | 4380 µs |

## Startup replay

| Logged inserts | Log size | Replay time | Inserts/s |
|---:|---:|---:|---:|
| 20000 | 10.3 MiB | 17.84 s | 1121 |

## Snapshots (20000 vectors)

| Step | Time | Detail |
|---|---:|---|
| write snapshot, sync None | 0.060 s | 9.9 MiB, 165 MiB/s |
| write snapshot, sync Full | 0.066 s | 9.9 MiB, 150 MiB/s |
| read_snapshot (load + verify only) | 0.046 s | 20000 vectors |
| restore: snapshot + log tail | 8.70 s | 20000 from snapshot, 2000 from log |

## Log growth with automatic checkpoints (20000 inserts, no sync)

| checkpoint_log_bytes | Inserts/s | Final log | Largest log | Checkpoints |
|---|---:|---:|---:|---:|
| off (no snapshots) | 2751 | 10.30 MiB | 10.30 MiB | 0 |
| 4 MiB | 2777 | 2.30 MiB | 4.00 MiB | 2 |
| 1 MiB | 2690 | 0.30 MiB | 1.00 MiB | 10 |

## What this shows

- **Writing is cheap; syncing is not.** Writing a record into the OS page
  cache takes under 10 µs. macOS `fsync` (hands data to the drive) adds tens
  of µs; `F_FULLFSYNC` (also empties the drive's own cache, the only real
  power-loss guarantee on Apple hardware) costs about 3 ms.
- **Full sync dominates a durable insert.** An HNSW insert itself takes about
  0.25–0.35 ms, so with `SyncMode::Full` the log makes inserts roughly 10x
  slower. With `None` or `Fsync` the log adds little.
- **Group commit recovers almost all of it.** A sync costs about the same
  whether it covers 1 record or 100, so `append_batch` with 100 records is
  ~70x faster per record than one by one. `DurableHNSWIndex` does not batch
  yet (each insert syncs on its own).
- **Snapshots are cheap to write and read:** about 50–65 ms for 20K vectors
  (~150–200 MiB/s), and one `F_FULLFSYNC` for a whole file costs almost
  nothing extra. Loading and verifying takes about 45 ms.
- **Checkpoints keep the log bounded at almost no cost.** Without them the
  log grows with every insert (10.3 MiB for 20K). With a 1 MiB threshold it
  never exceeded 1 MiB, ending at 0.3 MiB after 10 checkpoints, and insert
  throughput stayed within run-to-run noise. Each checkpoint rewrites the
  whole snapshot, so the cost grows with the collection: the threshold trades
  log size against how often all vectors are rewritten.
- **Restart time is dominated by rebuilding the graph,** with or without a
  snapshot: both re-insert every vector into a fresh HNSW graph. Storing the
  graph's edges in the snapshot is what will make restarts fast.
