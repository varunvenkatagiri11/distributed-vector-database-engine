## What the numbers show

*Hand-written analysis of the run above (Apple M3, APFS on the internal SSD).
`run_storage_benchmark.py` appends this file to the generated report; update it
if a rerun changes the picture.*

**1. The log itself is cheap; making it survive power loss is not.**
With `SyncMode::None` a durable insert runs at 95% of in-memory speed: the
append costs about 3 µs of a ~130 µs insert, almost all of which is the HNSW
graph update. `Fsync` (data handed to the drive) keeps 82%. `Full` (the
drive's own cache emptied too, the only real power-loss guarantee on Apple
hardware) drops to about 310 inserts/s: each insert waits ~2–3 ms for the
flush. Its worst case (max ~20 ms) is a slow flush, not the graph.
Choosing a mode is choosing what failure to survive: `None` survives a process
crash, `Fsync` usually an OS crash, `Full` a power cut.

**2. Group commit is the fix for `Full`, and it isn't wired into inserts yet.**
A flush costs about the same for one record or a hundred
([wal_benchmark.md](wal_benchmark.md): ~70× more records/s with batches of
100), so batching concurrent inserts into one flush would bring `Full` close
to `Fsync` throughput. This is the main storage optimization still open.

**3. Files are about the size of the raw data.** A log record is 540 bytes for
520 bytes of id + floats (12-byte header, 4-byte dimension, 4-byte checksum:
3.8% overhead). A snapshot is exactly 520 bytes per vector plus a 93-byte
header. After a checkpoint the log is 32 bytes (its header).

**4. Snapshots are fast to write.** 90,000 vectors (44.6 MiB) take ~130 ms;
syncing them to disk adds under 10 ms, because one flush covers the whole file.

**5. Restart time is the graph rebuild, nothing else.** Reading and verifying
every byte (all checksums) is under 1% of a restart for every size and
source. The rest is re-inserting every vector into a new HNSW graph, which is
why a restart takes as long as building the index in memory (28 s for 100,000
vectors) and why a snapshot doesn't make it faster. It grows faster than
linearly (1.7 s → 11.9 s → 28.4 s for 10K → 50K → 100K) because each insert
searches a bigger graph. The fix is to store the graph's edges in the
snapshot, so a restart only reads files: from these numbers, well under a
second for 100,000 vectors.

**6. Checkpoints keep the log bounded at almost no cost.** With a 1 MiB
threshold the log never exceeded 1 MiB across 20,000 inserts (10 checkpoints),
for a 4% throughput cost. Without checkpoints it grew to 10.3 MiB and keeps
growing. Each checkpoint rewrites the whole snapshot (~130 ms per 90K vectors
here), so the threshold trades log size against how often that happens.

**Caveats.** One laptop, one SSD, single-threaded inserts. Sync costs on Linux
servers, cloud volumes and battery-backed RAID controllers differ by orders of
magnitude; rerun on the target machine before choosing a sync mode.
