// =============================================================================
// durable_index.cpp: implementation of DurableHNSWIndex (see durable_index.h)
// =============================================================================
//
// PURPOSE
//   The glue between the write-ahead log, snapshots and the HNSW graph: the
//   insert workflow (validate -> log -> apply -> acknowledge), startup
//   recovery (snapshot + log tail), and saving snapshots.
//   durable_index.h explains the guarantees; this file implements them.

#include "vecdb/durable_index.h"

#include "vecdb/fault_injection.h"  // crash points for crash-recovery tests

#include <chrono>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <new>
#include <stdexcept>

namespace vecdb {

namespace {

// Names the first configuration field that differs, or returns "" if the
// two describe the same collection. ef_search is deliberately not compared:
// it only affects queries, so a caller may reopen with a different one.
std::string config_mismatch(const HNSWParams& stored, const HNSWParams& given) {
    if (stored.dim != given.dim) return "dim";
    if (stored.metric != given.metric) return "metric";
    if (stored.M != given.M) return "M";
    if (stored.M0 != given.M0) return "M0";
    if (stored.ef_construction != given.ef_construction) return "ef_construction";
    if (stored.prune_alpha != given.prune_alpha) return "prune_alpha";
    if (stored.seed != given.seed) return "seed";
    if (stored.max_level != given.max_level) return "max_level";
    return "";
}

}  // namespace

DurableHNSWIndex::DurableHNSWIndex(HNSWParams params, std::string wal_path, WalOptions wal_options)
    : DurableHNSWIndex(std::move(params), std::move(wal_path), DurableOptions{wal_options, {}}) {}

DurableHNSWIndex::DurableHNSWIndex(HNSWParams params, std::string wal_path, DurableOptions options)
    // Member order matters: index_ first, so bad params throw before the log
    // file is created or locked.
    : index_(std::move(params)), wal_(std::move(wal_path), options.wal), options_(std::move(options)) {
    recover();
}

// =============================================================================
// Startup recovery
// =============================================================================

void DurableHNSWIndex::recover() {
    const auto start = std::chrono::steady_clock::now();
    const WalRecovery& opened = wal_.recovery();
    report_.created = opened.created;
    report_.truncated_bytes = opened.truncated_bytes;  // the torn tail was already trimmed

    const std::vector<Record> records = wal_.take_recovered_records();
    report_.records_read = records.size();
    std::size_t first_unapplied = 0;  // log records before this are in the snapshot

    const bool snapshots = !options_.snapshot_path.empty();
    if (snapshots && std::filesystem::exists(options_.snapshot_path)) {
        // ---- 1. Load and verify the snapshot (throws if damaged) --------------------
        const SnapshotData snap = read_snapshot(options_.snapshot_path);
        const std::string& path = options_.snapshot_path;

        // ---- 2. Its configuration must be this collection's ---------------------------
        if (const std::string field = config_mismatch(snap.info.params, index_.params()); !field.empty()) {
            throw std::runtime_error("DurableHNSWIndex: snapshot " + path + " was taken with a different " + field +
                                     "; reopen with the collection's parameters (read_snapshot_info shows them)");
        }

        // ---- 3. The snapshot's log position must fit this log -------------------------
        // Same log (id), and the log must still hold every record from the
        // snapshot's LSN on. Anything else would silently lose or misapply
        // records, so refuse to start and say why.
        const std::uint64_t base = opened.base_lsn;
        const std::uint64_t end = base + records.size();
        if (snap.info.log_id != opened.log_id) {
            throw std::runtime_error("DurableHNSWIndex: snapshot " + path + " does not match the log (it belongs to log id " +
                                     std::to_string(snap.info.log_id) + ", this log is " +
                                     std::to_string(opened.log_id) + ": lost or replaced log)");
        }
        if (snap.info.wal_lsn < base) {
            throw std::runtime_error("DurableHNSWIndex: log " + wal_.path() + " starts at LSN " + std::to_string(base) +
                                     " but snapshot " + path + " only covers up to LSN " +
                                     std::to_string(snap.info.wal_lsn) + ": records in between are missing");
        }
        if (snap.info.wal_lsn > end) {
            throw std::runtime_error("DurableHNSWIndex: snapshot " + path + " covers up to LSN " +
                                     std::to_string(snap.info.wal_lsn) + " but the log ends at LSN " +
                                     std::to_string(end) + " (log cut short)");
        }
        first_unapplied = static_cast<std::size_t>(snap.info.wal_lsn - base);

        // ---- 4. Restore the vectors in their original order ----------------------------
        // Same order + same seed -> the same random levels -> the same graph.
        index_.reserve(snap.ids.size() + (records.size() - first_unapplied));
        Vector v(snap.info.params.dim);
        for (std::size_t i = 0; i < snap.ids.size(); ++i) {
            const VectorView row = snap.row(i);
            v.assign(row.begin(), row.end());
            try {
                index_.insert(snap.ids[i], v);
            } catch (const std::invalid_argument& e) {
                // The checksum passed, so the snapshot holds what was written;
                // it is still invalid data (e.g. a repeated id).
                throw std::runtime_error("DurableHNSWIndex: snapshot " + path + " holds an invalid vector at row " +
                                         std::to_string(i) + ": " + e.what());
            }
        }
        report_.snapshot_loaded = true;
        report_.snapshot_vectors = snap.ids.size();
        report_.records_skipped = first_unapplied;
    } else {
        // ---- No snapshot: the log must start at the very beginning -----------------------
        // A base LSN above 0 means older records were retired into a snapshot
        // that is now missing; replaying only the rest would silently lose them.
        if (opened.base_lsn > 0) {
            throw std::runtime_error("DurableHNSWIndex: log " + wal_.path() + " starts at LSN " +
                                     std::to_string(opened.base_lsn) +
                                     " (earlier records were retired into a snapshot), but " +
                                     (snapshots ? "no snapshot exists at " + options_.snapshot_path
                                                : std::string("snapshots are disabled")) +
                                     "; refusing to start without it");
        }
        index_.reserve(records.size());
    }

    // ---- 5. Replay the log records the snapshot doesn't cover ---------------------------
    replay_records(records, first_unapplied);

    if (snapshots) {
        std::lock_guard lock(snapshot_mutex_);
        if (!report_.snapshot_loaded) {
            // ---- 6a. First start with snapshots on: checkpoint, so the
            //          configuration is on disk and the log starts compact ----------------
            checkpoint_locked();
            report_.snapshot_written = true;
        } else if (report_.records_skipped > 0) {
            // ---- 6b. A checkpoint was interrupted after its snapshot and before its
            //          compaction: the snapshot is durable, so finish the compaction ------
            wal_.compact(opened.base_lsn + report_.records_skipped);
            report_.compaction_finished = true;
        }
    }
    report_.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

void DurableHNSWIndex::replay_records(const std::vector<Record>& records, std::size_t first) {
    for (std::size_t i = first; i < records.size(); ++i) {
        const Record& r = records[i];
        const std::string where = "record " + std::to_string(i) + " (id " + std::to_string(r.id) + ")";

        if (r.type != RecordType::Insert) {
            throw std::runtime_error("DurableHNSWIndex: cannot replay " + where +
                                     ": delete records are not supported yet");
        }

        // ---- Duplicates: the first insert of an id wins -------------------------
        // This is what the live index did: a second insert of the same id was
        // rejected. Skipping BEFORE index_.insert() also keeps the level
        // generator in step with the original run, so the graph comes out
        // identical.
        if (index_.node_of(r.id)) {
            const VectorView stored = index_.store().get(r.id);
            const bool same = stored.size() == r.vector.size() &&
                              std::memcmp(stored.data(), r.vector.data(), stored.size_bytes()) == 0;
            ++(same ? report_.identical_duplicates : report_.conflicting_duplicates);
            continue;
        }

        // ---- Apply ----------------------------------------------------------------
        // A record the index rejects means the log doesn't match this index
        // (wrong dimension or metric) or holds invalid data. Refuse to start
        // rather than silently drop an acknowledged insert.
        try {
            index_.insert(r.id, r.vector);
        } catch (const std::invalid_argument& e) {
            throw std::runtime_error("DurableHNSWIndex: cannot replay " + where + ": " + e.what() +
                                     " (was this log written with different parameters?)");
        }
        ++report_.inserts_applied;
    }
}

// =============================================================================
// Snapshots
// =============================================================================

CheckpointResult DurableHNSWIndex::checkpoint() {
    if (options_.snapshot_path.empty()) {
        throw std::logic_error("DurableHNSWIndex::checkpoint: snapshots are disabled (no snapshot_path)");
    }
    // One checkpoint at a time (they share the temporary files). Taken before
    // the index lock so a waiting checkpoint never holds up searches.
    std::lock_guard save_lock(snapshot_mutex_);
    // Shared: inserts (exclusive) wait, so the vectors and the log position
    // stay in step; searches continue.
    std::shared_lock lock(mutex_);
    if (failed_) {
        throw std::runtime_error("DurableHNSWIndex: index is inconsistent with its log; reopen it before saving");
    }
    CheckpointResult result = checkpoint_locked();
    ++checkpoint_stats_.checkpoints;
    return result;
}

CheckpointResult DurableHNSWIndex::checkpoint_locked() {
    CheckpointResult result;
    // ---- 1. Durable snapshot ------------------------------------------------------------
    // The snapshot is about to claim the log reaches this position. Make that
    // true on disk first: with a lazily synced log a power loss could
    // otherwise leave a durable snapshot pointing past the log's durable end.
    if (options_.wal.sync != SyncMode::None) wal_.sync();
    result.snapshot = write_snapshot(options_.snapshot_path, index_.params(), index_.store(), wal_.end_lsn(),
                                     wal_.log_id(), options_.wal.sync);
    // write_snapshot() returned, so the snapshot is complete, in place and
    // (unless SyncMode::None) durable. If it had thrown, we would never get
    // here and the log would keep everything.

    fault::crash_point("checkpoint.after_snapshot");  // durable snapshot, log not compacted

    // ---- 2. Only now retire the log records it covers -------------------------------------
    result.compaction = wal_.compact(result.snapshot.wal_lsn);
    return result;
}

CheckpointStats DurableHNSWIndex::checkpoint_stats() const {
    std::lock_guard lock(snapshot_mutex_);
    return checkpoint_stats_;
}

// =============================================================================
// Durable insert
// =============================================================================

void DurableHNSWIndex::insert(VectorId id, const Vector& v) {
    // Exclusive lock for the whole workflow: the order records reach the log
    // must be the order they are applied, because replay re-applies them in
    // log order. It also stops a concurrent insert of the same id from
    // passing validation twice.
    std::unique_lock lock(mutex_);
    if (failed_) {
        throw std::runtime_error("DurableHNSWIndex: index is inconsistent with its log after an earlier "
                                 "failure; reopen it to recover");
    }

    // 1. VALIDATE: throws std::invalid_argument; nothing written or changed.
    index_.validate_insert(id, v);

    // 2. LOG: durable before return (per WalOptions). Throws
    //    std::runtime_error on an I/O error; the index is untouched.
    wal_.append_insert(id, v);
    fault::crash_point("insert.after_log");  // logged, not applied, not acknowledged

    // 3. APPLY: validation passed, so only an allocation failure can throw.
    try {
        index_.insert(id, v);
    } catch (...) {
        // The log now holds an insert the graph doesn't: stop accepting writes
        // until a reopen replays the log and makes them agree again.
        failed_ = true;
        throw;
    }
    // 4. ACK: returning means durable and searchable.

    // 5. AUTOMATIC CHECKPOINT once the log has grown past the threshold. The
    //    insert above already succeeded, so a failing checkpoint must not
    //    fail it: the failure is counted and reported in checkpoint_stats().
    //    try_lock: if an explicit checkpoint is waiting for our lock, it holds
    //    snapshot_mutex_; blocking on it here would deadlock, and that
    //    checkpoint will compact the log anyway.
    if (!options_.snapshot_path.empty() && options_.checkpoint_log_bytes > 0 &&
        wal_.size_bytes() >= options_.checkpoint_log_bytes) {
        std::unique_lock save_lock(snapshot_mutex_, std::try_to_lock);
        if (save_lock.owns_lock()) {
            try {
                checkpoint_locked();
                ++checkpoint_stats_.checkpoints;
                ++checkpoint_stats_.automatic;
            } catch (const std::exception& e) {
                ++checkpoint_stats_.failures;
                checkpoint_stats_.last_error = e.what();
            }
        }
    }
}

// =============================================================================
// Reads
// =============================================================================

std::vector<SearchResult> DurableHNSWIndex::search(const Vector& query, std::size_t k, std::size_t ef) const {
    std::shared_lock lock(mutex_);  // many searches at once; none during an insert
    return index_.search(query, k, ef);
}

void DurableHNSWIndex::sync() {
    std::unique_lock lock(mutex_);
    wal_.sync();
}

std::size_t DurableHNSWIndex::size() const {
    std::shared_lock lock(mutex_);
    return index_.size();
}

bool DurableHNSWIndex::contains(VectorId id) const {
    std::shared_lock lock(mutex_);
    return index_.node_of(id).has_value();
}

bool DurableHNSWIndex::failed() const {
    std::shared_lock lock(mutex_);
    return failed_;
}

}  // namespace vecdb
