# Distributed Vector Database Engine

A distributed approximate-nearest-neighbor (ANN) vector database written in C++20, using
HNSW indexes sharded across storage nodes and orchestrated by a coordinator.

Why things are built this way, how data flows, and every bug found so far:
see [DESIGN_CHOICES.md](DESIGN_CHOICES.md).

## Layout

| Path | Purpose |
|------|---------|
| `include/vecdb/` | Public headers |
| `src/core/` | Distance metrics, exact (brute-force) search |
| `src/hnsw/` | HNSW approximate-nearest-neighbor index |
| `src/storage/` | Vector storage, binary record format, write-ahead log (with compaction), snapshots, durable index with checkpoints |
| `src/concurrency/` | Thread pool, locking primitives |
| `src/node/` | Storage/query node binary |
| `src/coordinator/` | Coordinator binary (routing, shard map, top-k merge) |
| `proto/` | gRPC service definitions |
| `python/` | Python client package |
| `benchmarks/` | Performance benchmarks |
| `tests/` | Unit tests |
| `monitoring/` | Prometheus config |
| `docker/` | Container images |
| `.github/workflows/` | CI |

## Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
./build/inspect_hnsw_graph   # builds and prints a small HNSW graph
```

## Testing with sanitizers

Two extra builds catch bugs that normal tests can miss. Each needs its own
build directory (they can't be combined); CI runs both on every push.

```bash
# Memory errors and undefined behavior: AddressSanitizer + UBSan, whole suite
cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DVECDB_SANITIZE=ON
cmake --build build-asan --parallel && ctest --test-dir build-asan --output-on-failure --parallel 4

# Data races between threads: ThreadSanitizer, multithreaded tests
cmake -S . -B build-tsan -DCMAKE_BUILD_TYPE=Debug -DVECDB_TSAN=ON
cmake --build build-tsan --target vecdb_tests --parallel
ctest --test-dir build-tsan --output-on-failure -R "Concurren|Thread|Parallel"
```

## Crash recovery testing

[test_crash_recovery.cpp](tests/test_crash_recovery.cpp) kills the database
at every step of an insert, a snapshot and a log compaction, using named
crash points in the storage code ([fault_injection.h](include/vecdb/fault_injection.h)),
then restarts it and checks every acknowledged vector came back bit for bit.
It also covers torn and zero-filled log tails (what a power loss leaves) and
flips every bit of a log to check corruption is always refused, never
silently trimmed. [DESIGN_CHOICES.md](DESIGN_CHOICES.md) lists each failure
and what recovery does about it. To run just these tests:

```bash
./build/vecdb_tests --gtest_filter='*Crash*:IncompleteRecords*:ChecksumValidation*'
```

## Durable inserts

`DurableHNSWIndex` logs every insert to a write-ahead log on disk before
applying it, and rebuilds the index from the log on startup:

```cpp
vecdb::HNSWParams params;
params.dim = 128;
vecdb::DurableHNSWIndex db(params, "data/vectors.wal");  // replays the log if it exists
db.insert(42, embedding);           // returns only once the insert is on disk
auto hits = db.search(query, 10);   // safe to call from many threads; inserts
                                    // still get their turn under heavy search load
```

With a snapshot path, the collection can also be saved as a snapshot: its
configuration, every vector and the log position, written to a temporary
file, synced and atomically renamed into place. Startup then loads the
snapshot and replays only the log records written after it:

```cpp
vecdb::DurableOptions options;
options.snapshot_path = "data/vectors.snapshot";
vecdb::DurableHNSWIndex db(params, "data/vectors.wal", options);
db.checkpoint();   // snapshot, then retire the log records it covers;
                   // inserts wait meanwhile, searches continue
// After a restart: snapshot + log tail -> the identical index.
```

Checkpoints keep the log from growing forever. They also run automatically
whenever the log reaches `options.checkpoint_log_bytes` (64 MiB by default,
0 = off). The snapshot is made durable before any log record is retired, so
a crash at any point loses nothing that was acknowledged.

Guarantees, failure behavior and recovery are documented in
[durable_index.h](include/vecdb/durable_index.h), [storage.h](include/vecdb/storage.h)
and [snapshot.h](include/vecdb/snapshot.h).

## Benchmarks

Exact-search baseline (max heap vs full sort, 1K to 1M vectors at dim 128),
with every result verified independently in NumPy:

```bash
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release --target bench_exact
python benchmarks/run_exact_baseline.py
```

Results are written to `benchmarks/results/exact_baseline.md` (latest run:
[exact_baseline.md](benchmarks/results/exact_baseline.md)).

HNSW tuning: how `M`, `ef_construction` and `ef_search` trade recall
against latency, build time and memory (recall measured against exact search):

```bash
cmake --build build-release --target bench_hnsw_params
./build-release/bench_hnsw_params
```

Latest run: [hnsw_params.md](benchmarks/results/hnsw_params.md).

HNSW against exact search, hnswlib and FAISS (10K–100K vectors, recall@10
checked against an independent NumPy ground truth, single thread):

```bash
cmake --build build-release --target bench_hnsw
python3 -m venv .venv && .venv/bin/pip install numpy hnswlib faiss-cpu
.venv/bin/python benchmarks/run_hnsw_benchmark.py
```

Latest run: [hnsw_benchmark.md](benchmarks/results/hnsw_benchmark.md).

Persistent storage and recovery: durable insert latency (p50/p95/p99) and
throughput against in-memory inserts, write-ahead log and snapshot file sizes,
snapshot creation time, restart time from the log, a snapshot, or both (split
into reading the files and rebuilding the graph), and log size with automatic
checkpoints. The runner builds the benchmark, records the machine, OS,
compiler, file system and git commit, repeats each timing 3 times, and writes
the report:

```bash
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
python3 benchmarks/run_storage_benchmark.py        # ~15 min; --sizes 10000 --reps 1 for a quick check
```

Latest run: [storage_benchmark.md](benchmarks/results/storage_benchmark.md).

The write-ahead log on its own (appends per sync mode, group commit):

```bash
cmake --build build-release --target bench_wal && ./build-release/bench_wal
```

Latest run: [wal_benchmark.md](benchmarks/results/wal_benchmark.md).

## Run a local cluster

```bash
docker compose up --build
```

Starts a coordinator, two nodes, Prometheus (`:9090`) and Grafana (`:3000`).

## Python client

```bash
pip install -e python
```

## Roadmap

- [x] Exact k-NN search (max-heap top-k), verified against NumPy
- [x] HNSW graph (layers, neighbor selection heuristic, tuning parameters)
- [x] Benchmarks against hnswlib and FAISS
- [x] Versioned binary record format; write-ahead log on top of it
- [x] Durable write-ahead log (fsync, crash recovery) and durable HNSW inserts with startup replay
- [x] Snapshots (configuration, vectors, WAL position; atomic write) and snapshot + log-tail recovery
- [x] Checkpoints: WAL compaction after each snapshot, so the log stays bounded
- [x] Crash recovery and corruption testing (named crash points, power-loss tails, every-bit-flip)
- [ ] Graph edges in snapshots (fast restart), deletes
- [ ] gRPC servers for node and coordinator
- [ ] Sharding, replication, and fan-out search
- [ ] Prometheus metrics endpoint
