# Distributed Vector Database Engine

A distributed approximate-nearest-neighbor (ANN) vector database written in C++20, using
HNSW indexes sharded across storage nodes and orchestrated by a coordinator.

Why things are built this way, how data flows, and every bug found so far:
see [DESIGN_CHOICES.md](DESIGN_CHOICES.md).

## Layout

| Path | Purpose |
|------|---------|
| `include/vecdb/` | Public headers |
| `src/core/` | Distance metrics, shared types |
| `src/hnsw/` | HNSW index (currently brute-force placeholder) |
| `src/storage/` | Vector storage, binary record format, write-ahead log, durable index |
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

Durability cost: WAL appends per sync mode, group commit, durable vs
in-memory inserts, and restart (replay) time:

```bash
cmake --build build-release --target bench_wal
./build-release/bench_wal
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
- [ ] Snapshots, log truncation, deletes
- [ ] gRPC servers for node and coordinator
- [ ] Sharding, replication, and fan-out search
- [ ] Prometheus metrics endpoint
