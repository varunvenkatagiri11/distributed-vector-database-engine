# Design choices

This document explains **why** the engine is built the way it is: which alternatives were considered, how data flows through the system, and which bugs were found along the way and how they were fixed. The code comments explain *what* each piece does; this file explains *why this and not something else*.

It is updated as the project grows. Newest bugs are added at the end of the bug log.

---

## 1. What the system is

A distributed vector database: it stores high-dimensional vectors (for example, text or image embeddings) and answers "which stored vectors are most similar to this query?" quickly, even for millions of vectors.

| Layer | Status | Where |
|---|---|---|
| Distance functions | done | `src/core/distance.cpp` |
| Vector storage | done | `src/storage/vector_store.cpp` |
| Exact (brute-force) search | done | `src/core/exact_index.cpp` |
| HNSW approximate search | done | `src/hnsw/hnsw_index.cpp` |
| Binary record format (serialization) | done | `src/storage/serialization.cpp` |
| Write-ahead log (fsync, crash recovery, locking) | done | `src/storage/wal.cpp` |
| Durable HNSW index (log-then-apply, startup replay) | done; inserts only | `src/storage/durable_index.cpp` |
| Thread pool | done, not wired in yet | `src/concurrency/thread_pool.cpp` |
| Storage node / coordinator servers | placeholders | `src/node/`, `src/coordinator/` |
| Network API | defined, not compiled yet | `proto/vecdb.proto` |
| Python client | API defined, stubs | `python/vecdb/` |

---

## 2. How data flows

### Insert (one vector into an HNSW index)

```
caller ──insert(id, vector)──► HNSWIndex
                                 │
                                 ├─ 1. VectorStore::validate: right dimension? finite? not zero (cosine)? new ID?
                                 │      (fails here → exception, index untouched, random generator untouched)
                                 ├─ 2. random_level(): which layers the node joins (most nodes: layer 0 only)
                                 ├─ 3. greedy descent from the entry point through layers above that level
                                 ├─ 4. on each layer the node joins: beam search (ef_construction wide),
                                 │      pick up to M diverse neighbors (select_neighbors)
                                 ├─ 5. store the vector (VectorStore) and create the node
                                 └─ 6. link both ways; if a neighbor's list overflows, prune it (link_and_prune)
```

### Search (k nearest neighbors of a query)

```
query ──► validate ──► greedy descent: top layer → layer 1 (one best node per layer, a few hops each)
                   ──► beam search on layer 0, ef_search wide:
                         candidate min-heap (closest unexplored next) + result max-heap (worst kept on top)
                   ──► rank by (distance, ID), return the best k
```

### Durable insert (`DurableHNSWIndex::insert`)

```
insert(id, v)  [exclusive lock: log order = apply order]
  1. VALIDATE  dimension, finite, not zero under cosine, id not taken
               └─ bad → std::invalid_argument; nothing logged, nothing changed
  2. LOG       encode_record() → write() to the log → sync (SyncMode)
               └─ I/O error → std::runtime_error; NOT acknowledged, index unchanged
                  (a failed sync also locks the log: reopen to recover)
  3. APPLY     HNSWIndex::insert() (only out-of-memory can fail now)
               └─ fails → index marks itself failed; reopen replays the log
  4. ACK       return = durable on disk AND visible to search
```

### Startup recovery (`DurableHNSWIndex` constructor)

```
open log ──► take exclusive lock (flock); a second writer fails here
         ──► read_records() every record
               ├─ clean          → continue
               ├─ torn tail      → truncate the file to the last whole record, sync
               │                   (that record was never acknowledged)
               └─ corrupt        → refuse to start (std::runtime_error), file untouched
         ──► replay in log order into a fresh HNSWIndex
               ├─ insert, new id          → HNSWIndex::insert()
               ├─ insert, id seen before  → skip; first wins (identical / conflicting counted)
               ├─ invalid vector / wrong dimension / delete record → refuse to start
               └─ same seed + same order  → the identical graph as before the restart
```

### Planned distributed flow

```
client ──► coordinator ──► fan out to every shard (storage nodes, in parallel)
                       ◄── each returns its local top-k
           coordinator merges into a global top-k (same bounded max-heap idea as ExactIndex)
```
Writes go to the node that owns the vector's shard, which appends to its write-ahead log before applying the change.

---

## 3. Design choices

### Language, build, tests

| Choice | Over | Why |
|---|---|---|
| C++20 | C++17, Rust | `std::span` gives zero-copy vector views; C++ is the language of the reference libraries (hnswlib, FAISS), so comparisons are like for like. |
| CMake + GoogleTest fetched at configure time | system-installed GoogleTest | Nothing to install; the pinned version (1.15.2) gives the same results on every machine and in CI. |
| One library (`vecdb_core`) linked by every program | compiling sources into each program | Each file compiles once; programs and tests share exactly the same code. |
| AddressSanitizer + UBSan build option and CI job | only normal builds | Memory bugs in C++ often don't crash; the sanitizers turn them into test failures. |

### Distances

| Choice | Over | Why |
|---|---|---|
| **Squared** L2 | true Euclidean distance | The square root is slow and never changes which vector is closest. |
| Every metric expressed as "smaller = closer" (inner product is negated, cosine is 1 − similarity) | metric-specific ranking code | All ranking code (heaps, sorting, pruning) is written once. |
| `VectorView` (`std::span<const float>`) arguments | `const std::vector<float>&` | Lets search measure vectors straight inside the contiguous storage, with no copy. |
| 16 parallel float lanes, flushed into a `double` every 16 terms (`blocked_sum`) | one `double` running sum (the first version) | A single running sum is one long chain the compiler may not reorder, so it can't use SIMD. The lanes made distances **6.5× faster at 128-d**, with results within ~1e-7 of the all-double sum. |
| All-double fallback when a sum is below 1e-20 | always float lanes | Float products of tiny numbers underflow to 0 (see bug 7). |
| Check dimensions in distance functions, but finiteness once at insert/query time | checking every value on every distance call | Distance calls are the hot loop; validating once at the boundary is enough. |

### Storage (`VectorStore`)

| Choice | Over | Why |
|---|---|---|
| One contiguous `std::vector<float>` for all vectors | `std::vector<std::vector<float>>` | One allocation instead of one per vector, sequential memory for fast scans, no per-vector header overhead. |
| Caller IDs are any `uint64_t`, mapped with a hash map | requiring dense IDs 0..n-1 | Real IDs (document IDs, database keys) are sparse; the hash map gives O(1) lookup. |
| Internal row numbers (`NodeId`, 32-bit) used inside the graph | storing 64-bit IDs in adjacency lists | Halves the memory of every link; translated back to caller IDs only in results. |
| Strong exception guarantee: validate, then do everything that can fail (allocate), then commit with operations that cannot fail | simpler insert code | A failed insert (bad vector, out of memory) leaves the index exactly as it was. |
| Shared by `ExactIndex` and `HNSWIndex` | separate storage per index | Both accept exactly the same inputs and use the same distance code, so exact search is a fair ground truth for HNSW. |
| `reserve(n)` | growing only by doubling | Doubling can leave up to 2× spare capacity; reserving when the size is known cut memory from 10.8 to 7.3 MiB at 10K vectors. |

### Exact search (`ExactIndex`)

| Choice | Over | Why |
|---|---|---|
| Bounded max-heap of size k | sorting all n scores | O(n log k) time and O(k) memory instead of O(n log n) and O(n); measured **6× faster at 1M vectors**. The full-sort version is kept (`search_full_sort`) as a benchmark baseline. |
| Ties broken by smaller ID | insertion order | Results depend only on the data, never on the order vectors were inserted, so tests and benchmarks are reproducible. |

### Why HNSW for approximate search

| Option | Why not chosen (for now) |
|---|---|
| IVF (clustering + scanning a few clusters) | Needs a training step and periodic rebuilding as data changes; HNSW supports incremental inserts naturally. |
| Product quantization | Compresses vectors at the cost of accuracy; a later memory optimization, not a first index. |
| LSH (hashing) | Usually needs far more memory for the same recall. |
| **HNSW** | Best recall/speed trade-off in public benchmarks, incremental inserts, no training. |

### HNSW internals

| Choice | Over | Why |
|---|---|---|
| Levels drawn as floor(−ln U · 1/ln M), capped at 16 | fixed layer assignment | The paper's distribution: each layer has ~1/M of the nodes below it, giving O(log n) search. The cap only guards against freak random draws. |
| Neighbor selection **heuristic** (paper's Algorithm 4: skip a candidate that a kept neighbor already "covers") | simply keeping the M closest | Keeps links pointing in different directions, which keeps clusters reachable from each other. |
| **Keep pruned connections**: refill lists to capacity with the best discarded candidates (`fill_to`) | short, heuristic-only lists | Short lists stranded nodes with no incoming link (bug 3). |
| Per-layer **in-degree tracking**, and pruning never removes a node's last incoming link if another link can go | no tracking | A node nobody links to can never be found (bug 3). |
| `prune_alpha` = 1.05: a candidate counts as covered only if a kept neighbor is **clearly** closer (DiskANN's "robust prune") | the paper's strict rule (alpha = 1) | With alpha = 1, far-apart clusters disconnected in about half of random builds (bug 9). Tested 1.02–1.4: anything ≥ 1.02 fixed it; 1.2 cost recall; 1.05 slightly *raised* recall. |
| Exact duplicates: one copy covers the others; ties refilled newest-first | treating copies like any other candidate | Groups of identical vectors walled themselves off (bug 6). |
| Layer-0 limit M0 = 2·M | same limit on every layer | Layer 0 holds every node and does most of the work; the paper recommends 2·M. |
| Visited set with an "epoch" counter | clearing a `std::vector<bool>` or using `unordered_set` per search | Starting a new search is O(1) (bump the epoch) instead of O(n) or a hash-set allocation. |
| Candidate **min-heap** + result **max-heap** capped at ef | a sorted list | The two standard heaps of best-first search: next node to expand is the closest; the worst kept result is evicted in O(log ef). |
| `ef` raised to `k` when smaller | returning fewer than k results | A heap smaller than k could never return k results. |
| (distance, NodeId) ranking everywhere | distance only | Every build and search is deterministic. |
| Defaults M = 16, ef_construction = 200, ef_search = 50 | — | Common defaults; benchmarks (`benchmarks/results/`) show what changing each one costs. |
| `set_ef_search()` on a finished index | rebuilding to change recall | ef_search only affects queries, so it can change at any time; M and ef_construction shape the graph and are fixed at build time. |

### Randomness and reproducibility

| Choice | Over | Why |
|---|---|---|
| Seeded generators everywhere (index levels, test data, benchmarks) | unseeded randomness | Every failure reproduces exactly. |
| Our own distributions (`portable_random.h`) | `std::normal_distribution`, `std::uniform_real_distribution`, `std::shuffle` | The standard fixes the random *engines* but not the *distributions*; Linux and macOS produced different numbers from the same seed (bug 9). Verified: the demo's full graph output is byte-for-byte identical on macOS and Linux. |

### Benchmarking

| Choice | Over | Why |
|---|---|---|
| Ground truth computed independently in NumPy | checking our results with our own code | A bug in our distance code would otherwise check itself. |
| Memory measured by replacing `operator new`/`delete` | estimating from sizes | Real numbers, including allocator overhead. |
| Single thread, same parameters for hnswlib and FAISS | each library's defaults | A like-for-like comparison. |
| Two datasets: "embedding-like" (low intrinsic dimension) and pure Gaussian | one dataset | Real embeddings are structured; Gaussian data is the worst case. Both are reported. |

### Binary serialization

| Choice | Over | Why |
|---|---|---|
| Encode each number byte by byte, **little-endian**, with shifts | writing structs or numbers straight from memory (`write(&x, sizeof x)`) | Memory layout depends on the CPU's byte order and on compiler padding; shifts give identical bytes on every machine. Little-endian because x86 and ARM, almost every machine in use, are little-endian. |
| Floats stored as their exact 32-bit IEEE pattern (`std::bit_cast`) | text (`"0.1"`) | Bit-exact round-trips (including -0.0, infinities, NaN payloads), 4 bytes per value, no parsing. |
| Self-describing records: magic, version, type, flags, length, CRC-32 | a bare sequence of values (the first WAL version) | The magic number spots data that isn't ours. The version lets the format evolve without misreading old files, and flags leave room for options. The length lets a reader tell a record cut short by a crash from a damaged one. The checksum catches damaged bytes. |
| Version on **every record** | one file-level header | The log is appended to forever; per-record versions let one file hold records from before and after an upgrade, and the same records can be sent over the network unchanged. |
| CRC-32 (IEEE), table-driven | no checksum; a cryptographic hash | Catches every single-bit error and almost all others at about one table lookup per byte. Standard, so it can be checked with Python's `zlib.crc32`. Corruption detection, not tamper-proofing, is the goal. |
| "Torn tail" reported separately from corruption | treating any bad record as fatal | A crash during an append normally leaves the last record short. Everything before it is valid and should be recovered, not thrown away. |
| Maximum payload of 64 MiB, checked before allocating | trusting the stored length | A corrupt length field must not make the reader allocate gigabytes or read past the buffer. |
| Validate the whole batch before opening the file | writing record by record | One bad record in a batch writes nothing, instead of leaving half a batch on disk. |
| Serialization stores bits; it does not check that values are finite | validating in the format layer | Validation is the index's job (VectorStore), applied when records are replayed; the format layer must reproduce exactly what it was given. |

### Write-ahead log and durable inserts

| Choice | Over | Why |
|---|---|---|
| Append-only log of records, replayed on startup | writing the whole index to disk on every change | Appending one record is cheap and sequential; replay rebuilds the index after a crash. |
| Log first, then modify the graph | modifying first, or both "at once" | If the process dies between the two, replay re-applies the logged insert. The other order could acknowledge an insert that a crash then loses. |
| Validate before logging | log everything, filter at replay | The log then only holds inserts that will succeed, so replay is a straight re-application and a log entry means "this was acknowledged". |
| Raw POSIX file descriptor (`open`/`write`/`fsync`) | `std::ofstream` (the first version) | A stream gives no way to force data to disk, and hides short writes. |
| `SyncMode::Full` default: `F_FULLFSYNC` on macOS, `fdatasync` on Linux | plain `fsync` everywhere; no sync | On macOS `fsync` only hands data to the drive, whose cache can lose it on power loss; `F_FULLFSYNC` is the only real guarantee. Correctness is the default; `Fsync` and `None` are opt-in for speed (see the cost table below). |
| Sync the directory after creating the log | only syncing the file | A new file's directory entry is separate metadata; without it the whole file can disappear after a power loss. |
| One sync per call; `append_batch` for group commit | always batching | One record per sync is simplest to reason about. `append_batch` shares one sync across many records (80× more records/s); automatic batching of concurrent inserts is future work. |
| On open: trim a torn last record | refuse to open; or keep the bytes | A crash mid-append always leaves one; it was never acknowledged, so dropping it loses nothing, and appending after it would bury later records. |
| On open: refuse a corrupt log, leave it untouched | skip the bad record; truncate at it | Both alternatives silently drop acknowledged writes. A person must decide; `WriteAheadLog::read()` still allows inspection. |
| Roll back a failed write (truncate + reset position) | leave the partial bytes | Keeps the file ending on a record boundary, so the log stays usable after e.g. a full disk. |
| After a failed sync, refuse every later write | retry the sync | After an fsync error Linux may already have dropped the dirty pages, so a retry can "succeed" with the data lost (PostgreSQL's 2018 "fsyncgate"). Reopening re-reads what is really on disk. |
| A failed insert is "not acknowledged, outcome unknown" | promising it is absent | A sync can fail after the bytes reached the disk. Every database has this case; a retry of an insert that did land is rejected as a duplicate, so retrying is safe. |
| `flock` exclusive lock on the log file | trusting callers | Two writers appending to one log would interleave records. The OS releases the lock if the process dies. |
| Replay duplicates: first insert of an id wins | last wins; refuse to start | Matches what the live index did (a second insert of an id was rejected), and skipping before inserting keeps the random levels in step, so the rebuilt graph is identical. |
| Refuse to start on a record that can't be applied | skip it | Skipping would drop an acknowledged insert. A wrong dimension usually means the wrong parameters were passed. |
| Exclusive lock for inserts, shared lock for searches (`std::shared_mutex`) | one mutex for everything; lock-free | Inserts must reach the log in the order they are applied (replay depends on it); searches can run in parallel with each other, which is safe because each borrows its own scratch space (bug 13). |
| Rebuild the graph on replay | storing the graph in the log | Keeps the log small and simple. The cost is restart time (as long as the original build); snapshots will fix that. |

What syncing costs (this Mac, [wal_benchmark.md](benchmarks/results/wal_benchmark.md)): a write into the OS cache is about 10 µs, `fsync` about 55 µs, `F_FULLFSYNC` about 2.7 ms. An HNSW insert is about 0.3 ms, so `Full` makes durable inserts about 9× slower (333/s), while `None`/`Fsync` add 10–20%. Batching 100 records per sync gives about 30,000 durable records/s.

### Concurrency and network (planned parts)

| Choice | Over | Why |
|---|---|---|
| Fixed thread pool | a thread per request | Creating threads is slow and oversubscribes the CPU. |
| gRPC + protobuf | REST/JSON | Binary, typed, generated clients for C++ and Python from one file. |
| Coordinator fans out searches and merges per-shard top-k | routing a query to one node | Each shard only knows its own vectors; the global top-k is the best of the local top-ks. |

---

## 4. Bug log

Each entry: what went wrong, how we found it, the cause, and the fix.

### 1. GitHub login could not be saved
- **Symptom:** `gh auth login` succeeded in the browser but printed `mkdir ~/.config/gh: permission denied`.
- **Found by:** the login output.
- **Cause:** `~/.config` was owned by `root` (left by an installer run with `sudo`).
- **Fix:** `sudo chown -R <user>:staff ~/.config`, then log in again.

### 2. `f({}, {})` stopped compiling
- **Symptom:** distance tests failed to compile after span overloads were added.
- **Found by:** the compiler (ambiguous overload).
- **Cause:** `{}` can become an empty `Vector` or an empty `VectorView`.
- **Fix:** tests write `Vector{}` explicitly.

### 3. Nodes stranded with no incoming link (single-layer NSW)
- **Symptom:** 3,997 of 4,000 nodes reachable from the entry point.
- **Found by:** a reachability test (breadth-first search from the entry point).
- **Cause:** the heuristic left lists short; when pruning dropped a node's only incoming link, nothing pointed to it any more.
- **Fix:** refill pruned lists to capacity (keep pruned connections), track in-degree per layer, and never remove a node's last incoming link if another link can go instead.

### 4. Test threshold mistakes (not engine bugs)
- An "isolated node" check failed on layers holding a single node (the entry point alone), which is isolated by definition. Fixed the test.
- A memory test expected 3× growth from M = 4 to M = 32; the real figure is 2.4× because each node has a fixed overhead. Fixed the threshold.
- `EXPECT_FLOAT_EQ(…, 0.2f * 0.2f)` compared float rounding exactly; changed to `EXPECT_NEAR`.

### 5. Inner product leaves some vectors unreachable (limitation, not fixed)
- **Symptom:** with the inner-product metric, up to ~12% of nodes unreachable in low dimensions.
- **Found by:** the comprehensive correctness tests.
- **Cause:** inner product is not a true distance (a vector is not even closest to itself), so the geometric pruning rule doesn't hold. Short vectors are never kept as anyone's neighbor. hnswlib has the same behavior.
- **Fix:** documented in `types.h`; tests check what *is* guaranteed (valid structure, ≥ 0.97 recall). Recommended alternative: normalize vectors and use cosine.

### 6. Exact duplicate vectors walled themselves off
- **Symptom:** with 50 identical copies of each of 20 vectors, only 50 of 1,000 nodes were reachable.
- **Found by:** `HNSWCorrectnessHardData.ManyExactDuplicateVectors`.
- **Cause:** a copy of a node is at distance 0, so the "covered" rule (`d(c, s) < d(c, node)`) could never drop it; every list filled up with copies of itself. A first fix (`<=`) overshot: a kept copy then "covered" every other candidate. Refilling lists oldest-copy-first then made all lists point at the same old copies, so new copies got no incoming links.
- **Fix:** a candidate is also covered when it is an exact copy (`d = 0`) of a kept neighbor, and equal-distance ties are refilled newest-first so copies form a chain. All 1,000 nodes reachable.

### 7. Tiny vectors looked like zero vectors after the SIMD speed-up
- **Symptom:** a cosine test rejected a vector made of the smallest positive float as "zero".
- **Found by:** `EdgeCosineZero.TinyNonZeroVectorIsAccepted`, written earlier for exactly this case.
- **Cause:** the new float lanes square tiny numbers in float, which underflows to 0.
- **Fix:** sums below 1e-20 are recomputed entirely in double; the leftover tail is always added in double.

### 8. Benchmark microbenchmark measured 0 ns (tooling)
- **Symptom:** a timing loop reported 0.0 ns per distance.
- **Cause:** the compiler saw the same inputs every iteration and removed the repeated calls.
- **Fix:** call through a `volatile` function pointer so each call must happen.

### 9. CI failed on Linux but passed on macOS (two bugs at once)
- **Symptom:** GitHub CI failed `NSWInsert.SeparateClustersStayConnected` on Ubuntu (495 of 600 nodes reachable); it passed on the Mac. The macOS CI job showed "cancelled" only because the Ubuntu job failed first.
- **Found by:** GitHub Actions logs (`gh run view --log-failed`).
- **Cause A, non-portable randomness:** `std::normal_distribution` and `std::uniform_real_distribution` are implemented differently by libstdc++ (Linux) and libc++ (macOS). The same seed gave different test data and different HNSW levels, so CI tested different graphs.
- **Cause B, a real connectivity bug:** re-running the test with 300 seeds showed two far-apart clusters disconnected in **more than half** of builds, even at M = 8; the Mac's seed had simply been lucky. The pruning rule dropped the only long link between clusters whenever any local neighbor was even marginally closer.
- **Fix A:** `include/vecdb/portable_random.h` computes uniform, normal, integer and shuffle values from the engine's raw (standardized) output with fixed formulas. Verified in an Ubuntu 24.04 container with GCC 13: all tests pass, and the demo's full graph output is byte-for-byte identical to macOS.
- **Fix B:** `prune_alpha` = 1.05 (DiskANN's robust prune). 0 of 300 seeds disconnect at M = 4, 6 and 8; recall slightly improved.
- **Side finding:** with the new seeds, small M (6–8) in 24 dimensions occasionally strands ~2 nodes (about 1 build in 4 at M = 6, upper layers; 1 in 60 at M = 8). M = 12 never did in 60 builds. Documented as a known HNSW limitation (shared by hnswlib); tests require full reachability at M ≥ 12 and at most 1% unreachable below.
- **CI improvements:** `fail-fast: false` so every OS reports its own result; tests run 4 at a time (the sanitizer job took 21 minutes running one at a time).

### 10. The first write-ahead log format depended on the machine and could not detect damage
- **Symptom:** none yet (nothing read the log); a design flaw found before it could bite.
- **Found by:** review while designing the versioned record format.
- **Cause:** the log wrote each number's raw in-memory bytes (host byte order), with no magic number, version, length check or checksum. A log written on a big-endian machine would be misread elsewhere, a record cut short by a crash looked like the start of another one, and flipped bits went unnoticed.
- **Fix:** the log now writes versioned, checksummed, little-endian records (`serialization.h`). Tests check that every possible truncation point is reported as a torn tail with all earlier records intact, and that every single-bit flip is detected.

### 11. A failed write left the log unable to append even small records (macOS)
- **Symptom:** after an append failed because the file hit its size limit, the log correctly cut off the partial record, but the next append, which would have fit, also failed with "File too large".
- **Found by:** the new test `WalCrash.FailedWriteIsRolledBackAndTheLogStaysUsable`, which caps the file size (`RLIMIT_FSIZE`) in a child process. I reproduced it outside the test to see the error.
- **Cause:** truncating the file doesn't move the descriptor's file position. It still pointed past the cut, and macOS checks the size limit against that position before applying `O_APPEND`, so every later write looked too large.
- **Fix:** after truncating, also reset the position with `lseek` to the new end. If either step fails, the log marks itself failed instead of risking a torn record mid-file.

### 12. The Linux sanitizer run hung for a day (tooling)
- **Symptom:** a background Docker run of the whole suite under GCC's AddressSanitizer printed nothing for 23 hours.
- **Cause:** not determined; GCC sanitizer Debug builds are many times slower, and the run had no per-test time limit, so one slow or stuck test could block it forever.
- **Fix:** killed it and reran with `ctest --timeout`, so a hang now fails with the test's name instead of stalling.

### 13. Concurrent searches crashed on Linux CI (data race)
- **Symptom:** after pushing the durable-index work, CI's Ubuntu job failed with a segmentation fault in `DurableConcurrency.ParallelInsertsAndSearchesThenReplayMatches`. The same test passed on macOS, locally and under AddressSanitizer.
- **Found by:** CI. ThreadSanitizer then pinpointed it: 7 data race reports in the committed code, 0 after the fix.
- **Cause:** `HNSWIndex::search` kept its "visited" scratch array in one member shared by all searches. `DurableHNSWIndex` let searches run in parallel under a shared lock, so two searches wrote each other's tags, and one could resize the array while another was reading it: the crash. The header even said concurrent searches were unsafe; the shared lock was added without checking it.
- **Fix:** a pool of visited arrays (`VisitedPool`, the same idea as hnswlib's `VisitedListPool`): each search borrows one for its duration, so no two searches share scratch space, and arrays are reused instead of allocated per search. Concurrent searches on one `HNSWIndex` are now documented as safe.
- **Prevention:** a new test runs 8 threads of searches on one index and checks every result against a lone search. A `-DVECDB_TSAN=ON` build option and a ThreadSanitizer CI job now run the multithreaded tests, since AddressSanitizer cannot see races.

---

## 5. Known limitations and next steps

- Inner product: reachability not guaranteed (bug 5).
- Small M (≤ 8) in high dimensions: rare unreachable nodes (bug 9 side finding). Use M ≥ 12.
- No deletes in HNSW yet, so the durable index logs inserts only (a delete record in the log refuses to start).
- Durable inserts sync one at a time: with `SyncMode::Full` about 333/s on this Mac. Automatic group commit across concurrent inserts is the next optimization.
- Restart rebuilds the graph from the log (~9 s for 20K vectors, minutes for millions); snapshots will bound this. The log does not store the index parameters: reopen with the same `HNSWParams` (a wrong dimension is caught, a different M or seed is not).
- The log grows forever: no checkpointing or truncation yet.
- A sync failure is handled by design but can't be triggered in tests; write failures, crashes (SIGKILL) and torn tails are tested.
- FAISS still builds ~1.5–2× faster and searches somewhat faster at equal recall; it uses hand-tuned SIMD kernels.
- Next: snapshots and log truncation, deletes, group commit, the gRPC servers, sharding.
