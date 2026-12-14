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
// HOW IT FITS (planned)
//   A storage node will call append_insert() / append_delete() for each
//   request, then apply the change to its index. Recovery (replay), fsync
//   policy, checkpoints/snapshots and log truncation are later roadmap items;
//   today this class only writes records.
//
// ON-DISK FORMAT (little-endian, records back to back, no file header)
//   Insert record:  [op: u8 = 1][id: u64][dim: u32][dim x f32 values]
//   Delete record:  [op: u8 = 2][id: u64]
//   The op byte tells a reader how long the rest of the record is.
//
// THREAD SAFETY
//   Not thread-safe: concurrent appends could interleave their bytes.

#pragma once

#include <string>

#include "vecdb/types.h"

namespace vecdb {

// Append-only log of index mutations, written to a single file.
class WriteAheadLog {
public:
    // Uses (and, on first append, creates) the log file at `path`.
    // Existing contents are kept: new records are appended after them.
    explicit WriteAheadLog(std::string path);

    // Appends an insert record for (id, v).
    // Throws std::runtime_error if the file cannot be opened.
    void append_insert(VectorId id, const Vector& v);

    // Appends a delete record for `id`.
    // Throws std::runtime_error if the file cannot be opened.
    void append_delete(VectorId id);

    // Location of the log file.
    const std::string& path() const { return path_; }

private:
    std::string path_;  // log file location
};

}  // namespace vecdb
