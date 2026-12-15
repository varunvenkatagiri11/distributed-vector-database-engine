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
// LIMITATIONS (roadmap)
//   * Replay rebuilds the whole graph, which takes as long as building it did
//     (about 20 s for 100K vectors). Snapshots will bound this.
//   * The log does not record the index parameters; the caller must reopen
//     with the same HNSWParams. A wrong dimension is detected, a different M
//     or seed is not (the graph would differ but stay correct).
//   * No deletes yet.
//
// THREAD SAFETY
//   Safe to use from many threads: inserts take an exclusive lock (so the
//   log order is exactly the apply order, which replay depends on), searches
//   take a shared lock and run in parallel with each other.

#pragma once

#include <cstddef>
#include <shared_mutex>
#include <string>
#include <vector>

#include "vecdb/hnsw_index.h"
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
    double seconds = 0;                      // wall time of the replay
};

class DurableHNSWIndex {
public:
    // Opens (or creates) the log at `wal_path` and rebuilds the index from it
    // (see STARTUP RECOVERY). Throws std::invalid_argument for bad `params`,
    // std::runtime_error if the log can't be opened, is corrupt, is already
    // open elsewhere, or holds a record that can't be replayed.
    DurableHNSWIndex(HNSWParams params, std::string wal_path, WalOptions wal_options = {});

    // Durable insert: validate -> log -> apply -> return. See the header
    // comment for exactly what each outcome means.
    void insert(VectorId id, const Vector& v);

    // Approximate k-NN search, as HNSWIndex::search (ef = 0 uses ef_search).
    std::vector<SearchResult> search(const Vector& query, std::size_t k, std::size_t ef = 0) const;

    // Forces all logged inserts to stable storage (matters with SyncMode::None).
    void sync();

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
    // Rebuilds index_ from the records the log found on open.
    void replay();

    HNSWIndex index_;
    WriteAheadLog wal_;
    ReplayReport report_;
    bool failed_ = false;
    mutable std::shared_mutex mutex_;  // exclusive: insert; shared: search/inspection
};

}  // namespace vecdb
