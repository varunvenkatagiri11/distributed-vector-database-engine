// =============================================================================
// storage.h: write-ahead log (WAL) for durability
// =============================================================================
//
// PURPOSE
//   Makes writes survive a crash. Indexes live in memory; if the process
//   dies, everything in RAM is gone. A write-ahead log records every change
//   (insert / delete) in an append-only file BEFORE it is applied to the
//   in-memory index. After a restart, replaying the log from the beginning
//   rebuilds the exact same index.
//
// FORMAT
//   The log is a sequence of version-1 records as defined in
//   serialization.h: little-endian, each with a magic number, version,
//   length and CRC-32 checksum. So a reader can tell a record cut short by a
//   crash (the last one, normally) from real corruption.
//
// HOW IT FITS (planned)
//   A storage node will call append_insert() / append_delete() for each
//   request, then apply the change to its index; on startup it will call
//   read_all() and replay the records. Applying them to an index, fsync
//   policy, checkpoints/snapshots and log truncation are later roadmap items.
//
// THREAD SAFETY
//   Not thread-safe: concurrent appends could interleave their bytes.

#pragma once

#include <string>

#include "vecdb/serialization.h"
#include "vecdb/types.h"

namespace vecdb {

// Append-only log of index mutations, written to a single file.
class WriteAheadLog {
public:
    // Uses (and, on first append, creates) the log file at `path`.
    // Existing contents are kept: new records are appended after them.
    explicit WriteAheadLog(std::string path);

    // Appends an insert record for (id, v).
    // Throws std::invalid_argument for an empty vector, std::runtime_error
    // if the file cannot be opened or written.
    void append_insert(VectorId id, const Vector& v);

    // Appends a delete record for `id`.
    // Throws std::runtime_error if the file cannot be opened or written.
    void append_delete(VectorId id);

    // Reads every record in the log, in the order they were appended. A
    // torn last record (crash during an append) is reported in
    // ReadResult::truncated_tail, corruption in ReadResult::error; every
    // complete record before either is returned. A log that doesn't exist
    // yet reads as empty.
    ReadResult read_all() const;

    // Location of the log file.
    const std::string& path() const { return path_; }

private:
    std::string path_;  // log file location
};

}  // namespace vecdb
