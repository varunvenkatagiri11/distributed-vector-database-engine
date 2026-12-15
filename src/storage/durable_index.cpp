// =============================================================================
// durable_index.cpp: implementation of DurableHNSWIndex (see durable_index.h)
// =============================================================================
//
// PURPOSE
//   The glue between the write-ahead log and the HNSW graph: the insert
//   workflow (validate -> log -> apply -> acknowledge) and startup replay.
//   durable_index.h explains the guarantees; this file implements them.

#include "vecdb/durable_index.h"

#include <chrono>
#include <cstring>
#include <mutex>
#include <new>
#include <stdexcept>

namespace vecdb {

DurableHNSWIndex::DurableHNSWIndex(HNSWParams params, std::string wal_path, WalOptions wal_options)
    // Member order matters: index_ first, so bad params throw before the log
    // file is created or locked.
    : index_(std::move(params)), wal_(std::move(wal_path), wal_options) {
    replay();
}

// =============================================================================
// Startup recovery
// =============================================================================

void DurableHNSWIndex::replay() {
    const auto start = std::chrono::steady_clock::now();
    const WalRecovery& opened = wal_.recovery();
    report_.created = opened.created;
    report_.truncated_bytes = opened.truncated_bytes;  // the torn tail was already trimmed

    const std::vector<Record> records = wal_.take_recovered_records();
    report_.records_read = records.size();
    index_.reserve(records.size());  // one allocation instead of repeated doubling

    for (std::size_t i = 0; i < records.size(); ++i) {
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
        if (const auto node = index_.node_of(r.id)) {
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
    report_.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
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
