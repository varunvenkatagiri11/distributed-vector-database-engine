// =============================================================================
// durable_index.h: an HNSW index whose inserts survive crashes
// =============================================================================
//
// PURPOSE
//   Joins the in-memory HNSWIndex (fast, but lost when the process dies) with
//   the WriteAheadLog (slow, but on disk) so that the database supports
//   DURABLE INSERTIONS: once insert() returns, the vector is guaranteed to be
//   in the index after any restart, including one after a crash or power loss.
//
// THE INSERT WORKFLOW (write-ahead logging)
//
//     insert(id, v)
//       1. VALIDATE   dimension, finite values, zero vector under Cosine,
//                     duplicate id. A bad insert throws here and touches
//                     neither the log nor the index.
//       2. LOG        append the record and sync it to disk (WalOptions).
//                     If this fails, the index is unchanged and the insert
//                     throws: it is NOT acknowledged.
//       3. APPLY      insert into the HNSW graph. Validation already passed,
//                     so only running out of memory can fail here.
//       4. ACK        return. The insert is now durable AND visible to search.
//
//   Logging BEFORE modifying the graph is the whole point: if the process
//   dies between steps 2 and 3, replay re-applies the logged insert. The
//   reverse order could acknowledge an insert that a crash then loses.
//
// ACKNOWLEDGMENT SEMANTICS (what a caller can rely on)
//   * insert() returned        durable and searchable.
//   * std::invalid_argument    rejected by validation: nothing was written,
//                              nothing changed; it is safe to fix and retry.
//   * std::runtime_error       the log could not write or sync. The insert was
//                              NOT acknowledged and is not in the index. Its
//                              fate on disk is UNKNOWN: a failed sync may still
//                              have persisted it, so after a restart it may or
//                              may not appear. (Every database has this
//                              "indeterminate outcome"; the caller checks after
//                              reconnecting, or retries, since a retry of an
//                              insert that did land is rejected as a duplicate.)
//                              After a failed sync the log refuses all further
//                              writes, so the index becomes read-only until it
//                              is reopened.
//   * After step 3 fails       (out of memory) the log has a record the graph
//                              doesn't. The index marks itself failed and
//                              refuses further inserts; reopening replays the
//                              log and restores consistency.
//
// STARTUP RECOVERY (replay)
//   The constructor opens the log, which trims a torn last record left by a
//   crash (it was never acknowledged), then re-inserts every logged vector
//   into a fresh HNSWIndex in log order. Because HNSW's level generator is
//   seeded and validation never consumes random numbers, replaying the same
//   log with the same parameters rebuilds the IDENTICAL graph, edge for
//   edge, that existed before the restart.
//
//   Duplicate records: the live path never logs an id twice, but a log can
//   still contain one (e.g. an insert whose sync failed was retried after
//   the log was reopened, or logs were concatenated by hand). Replay does
//   what the live index would have done: the FIRST insert of an id wins and
//   later ones are skipped. Skips are counted separately as identical
//   (harmless) or conflicting (same id, different vector: worth investigating).
//
//   Replay refuses to start (throws std::runtime_error) if a record can't be
//   applied: a vector of the wrong dimension (the log belongs to an index with
//   other parameters), an invalid vector, or a delete record (deletes are not
//   supported yet). Starting anyway would silently drop acknowledged data.
//
// SNAPSHOTS (optional: DurableOptions::snapshot_path)
//   save_snapshot() writes the collection's configuration, every vector and
//   the current log position to a snapshot file, atomically (snapshot.h).
//   On startup, if a snapshot exists:
//     1. its configuration must match the HNSWParams passed in (every field
//        except ef_search, which is a query-time setting the caller may
//        change); otherwise the index refuses to start, naming the field;
//     2. the snapshot's log position (log id + LSN, see storage.h) must fit
//        this log: same log id (otherwise it is another log), and the log
//        must hold every record from that LSN on (otherwise records were
//        lost, and the index refuses to start rather than silently miss them);
//     3. the snapshot's vectors are re-inserted in their original order, then
//        only the log records from the recorded LSN on are replayed.
//   Without a snapshot, a log whose base LSN is above 0 (older records were
//   retired into a snapshot that is now missing) also refuses to start.
//   The result is the identical graph: same vectors, same order, same seed.
//   When snapshots are enabled and none exists yet, one is written right
//   after startup, so the configuration is on disk from the start.
//
// CHECKPOINTS: HOW THE LOG STOPS GROWING
//   checkpoint() (and save_snapshot(), which is the same thing) does two
//   steps, in this order:
//     1. save a snapshot covering every record up to the log's end LSN, and
//        make it durable (temp file, sync, rename, sync directory);
//     2. only then compact the log: retire every record the snapshot covers
//        (WriteAheadLog::compact, also an atomic replace).
//   The order is what prevents data loss: a record is removed from the log
//   only after a durable snapshot holds it. A crash between the steps leaves
//   a new snapshot and an uncompacted log; startup skips the covered records
//   and finishes the compaction. A failed snapshot leaves the log untouched.
//   With DurableOptions::checkpoint_log_bytes set (default 64 MiB), an
//   insert that leaves the log at least that large triggers a checkpoint
//   automatically, so the log stays bounded with no caller action. (A
//   checkpoint rewrites the whole snapshot, so the threshold trades log size
//   against how often all vectors are rewritten.)
//
//   Consistency: save_snapshot() blocks inserts (they take the exclusive
//   lock) for its duration but not searches, so the vectors and the log
//   position it records always match. It syncs the log first, so a durable
//   snapshot never points past the durable end of the log.
//
// LIMITATIONS (roadmap)
//   * Restoring rebuilds the whole graph (from the snapshot's vectors plus
//     the log), which takes as long as building it did: about 20 s for 100K
//     vectors. Storing the graph's edges in the snapshot will fix this.
//   * With SyncMode::None nothing is synced, so a power loss during a
//     checkpoint can lose data (a process crash cannot).
//   * Without snapshots the log does not record the index parameters: the
//     caller must reopen with the same HNSWParams. A wrong dimension is
//     detected, a different M or seed is not.
//   * No deletes yet.
//
// THREAD SAFETY
//   Safe to use from many threads: inserts take an exclusive lock (so the
//   log order is exactly the apply order, which replay depends on), searches
//   take a shared lock and run in parallel with each other.

#pragma once

#include <cstddef>
#include <mutex>
#include <shared_mutex>  // std::shared_lock
#include <string>
#include <vector>

#include "vecdb/shared_mutex.h"  // WriterPreferringSharedMutex
#include "vecdb/hnsw_index.h"
#include "vecdb/snapshot.h"
#include "vecdb/storage.h"
#include "vecdb/types.h"

namespace vecdb {

// What startup recovery found and did.
struct ReplayReport {
    bool created = false;                    // no log existed: started empty
    std::size_t records_read = 0;            // complete records in the log
    std::size_t inserts_applied = 0;         // vectors re-inserted into the graph
    std::size_t identical_duplicates = 0;    // repeated (id, vector): skipped
    std::size_t conflicting_duplicates = 0;  // repeated id with a different vector: skipped, first wins
    std::uint64_t truncated_bytes = 0;       // torn last record trimmed off (crash mid-append)
    bool snapshot_loaded = false;            // started from a snapshot
    std::size_t snapshot_vectors = 0;        // vectors restored from it
    std::size_t records_skipped = 0;         // log records already covered by the snapshot
    bool snapshot_written = false;           // no snapshot existed; one was written at startup
    bool compaction_finished = false;        // a checkpoint interrupted between its steps was completed
    double seconds = 0;                      // wall time of the whole recovery
};

struct DurableOptions {
    WalOptions wal;             // log sync policy; also used for snapshot syncs
    std::string snapshot_path;  // where snapshots live; empty = snapshots disabled
    // Automatic checkpoint once the log reaches this many bytes (0 = only
    // when checkpoint()/save_snapshot() is called). Needs snapshot_path.
    std::uint64_t checkpoint_log_bytes = 64ull << 20;
};

// What one checkpoint did.
struct CheckpointResult {
    SnapshotInfo snapshot;        // the snapshot written
    CompactionResult compaction;  // the log records it retired
};

// Checkpoint counters since the index was opened.
struct CheckpointStats {
    std::uint64_t checkpoints = 0;       // successful, explicit or automatic
    std::uint64_t automatic = 0;         // ...of which triggered by checkpoint_log_bytes
    std::uint64_t failures = 0;          // automatic checkpoints that failed (inserts still succeeded)
    std::string last_error;              // message of the most recent failure
};

class DurableHNSWIndex {
public:
    // Opens (or creates) the log at `wal_path` and rebuilds the index from it
    // (see STARTUP RECOVERY). Throws std::invalid_argument for bad `params`,
    // std::runtime_error if the log can't be opened, is corrupt, is already
    // open elsewhere, or holds a record that can't be replayed.
    DurableHNSWIndex(HNSWParams params, std::string wal_path, WalOptions wal_options = {});

    // Same, with snapshots: restores from the snapshot at
    // options.snapshot_path plus the log tail (see SNAPSHOTS). Also throws
    // std::runtime_error if the snapshot is damaged, its configuration doesn't
    // match `params`, or it doesn't match the log.
    DurableHNSWIndex(HNSWParams params, std::string wal_path, DurableOptions options);

    // Durable insert: validate -> log -> apply -> return. See the header
    // comment for exactly what each outcome means.
    void insert(VectorId id, const Vector& v);

    // Approximate k-NN search, as HNSWIndex::search (ef = 0 uses ef_search).
    std::vector<SearchResult> search(const Vector& query, std::size_t k, std::size_t ef = 0) const;

    // Forces all logged inserts to stable storage (matters with SyncMode::None).
    void sync();

    // CHECKPOINT: saves a consistent snapshot (configuration, every vector,
    // log position) atomically, then retires the log records it covers (see
    // CHECKPOINTS). Inserts wait while it runs; searches continue. Throws
    // std::logic_error if snapshots are disabled, std::runtime_error on an
    // I/O error: if the snapshot failed, the previous snapshot and the log
    // are untouched; if only the compaction failed, the new snapshot is in
    // place and the log still holds everything (or, if its final directory
    // sync failed, the log refuses appends until reopened).
    CheckpointResult checkpoint();

    // The same checkpoint, returning just the snapshot's details.
    SnapshotInfo save_snapshot() { return checkpoint().snapshot; }

    CheckpointStats checkpoint_stats() const;

    std::size_t size() const;
    bool contains(VectorId id) const;
    // True after an insert failed between logging and applying (see above).
    bool failed() const;

    const ReplayReport& recovery() const noexcept { return report_; }
    // Read-only views for inspection and tests. Not synchronized: don't use
    // them while other threads insert.
    const HNSWIndex& index() const noexcept { return index_; }
    const WriteAheadLog& wal() const noexcept { return wal_; }

private:
    // Restores index_ from the snapshot (if any) and the log.
    void recover();
    // Re-inserts log records [first, end) into index_, handling duplicates.
    void replay_records(const std::vector<Record>& records, std::size_t first);
    // Snapshot then compaction. Caller holds snapshot_mutex_ and excludes inserts.
    CheckpointResult checkpoint_locked();

    HNSWIndex index_;
    WriteAheadLog wal_;
    ReplayReport report_;
    DurableOptions options_;
    bool failed_ = false;
    // Exclusive: insert; shared: search/inspection/snapshot. Writer-preferring
    // on every platform, so a steady search load can't starve inserts (bug 17).
    mutable WriterPreferringSharedMutex mutex_;
    mutable std::mutex snapshot_mutex_;  // one checkpoint at a time; also guards checkpoint_stats_
    CheckpointStats checkpoint_stats_;
};

}  // namespace vecdb
