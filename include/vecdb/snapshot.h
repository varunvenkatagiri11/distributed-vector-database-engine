// =============================================================================
// snapshot.h: crash-safe point-in-time snapshots of a collection
// =============================================================================
//
// PURPOSE
//   Saves the complete state of a collection to one file, and loads it back:
//     * its CONFIGURATION (HNSWParams: dimension, metric, M, ...), so the
//       collection can be reopened without the caller remembering them, and
//       a mismatch is caught instead of silently building a different graph;
//     * every stored VECTOR with its id, in insertion order;
//     * the WAL POSITION the snapshot covers: the log's id and the log
//       sequence number (LSN, storage.h) of the first record NOT included.
//       On restart, only log records from that LSN on are replayed, and once
//       the snapshot is durable, the log records before it can be retired
//       (WriteAheadLog::compact). LSNs, unlike byte offsets, stay valid
//       however often the log is compacted.
//   Together with the write-ahead log this gives "snapshot + log tail"
//   recovery, the scheme most databases use (checkpoint + redo log).
//
// WHY THE GRAPH ISN'T STORED
//   Vectors in insertion order plus the parameters (including the random
//   seed) are enough to rebuild the IDENTICAL graph, so storing edges would
//   only be a restart-speed optimization (the file would be about 1.5x the
//   size). It is a later step; for now restore re-inserts the vectors.
//
// ATOMIC WRITE (the crash-safety protocol)
//   A snapshot is never written in place: a crash halfway would destroy the
//   only good copy. Instead:
//     1. write everything to "<path>.tmp" (same directory, so step 4 is a
//        rename within one file system, which is atomic);
//     2. sync the temporary file (its contents are on disk);
//     3. close it;
//     4. rename("<path>.tmp", "<path>"): the OS replaces the old file with
//        the new one in a single step. Any reader, or a restart after a
//        crash at any moment, sees either the complete old snapshot or the
//        complete new one, never a mix;
//     5. sync the directory (the rename itself is durable).
//   A crash before step 4 leaves the old snapshot untouched plus a stray
//   .tmp file, which is ignored and overwritten by the next save.
//
// FILE FORMAT, VERSION 2 (all integers little-endian, floats as IEEE bits)
//
//   offset size  field
//        0    4  magic "VSNP"
//        4    2  version (1)
//        6    2  flags (reserved, 0)
//        8    4  dim
//       12    1  metric (0 = L2, 1 = InnerProduct, 2 = Cosine)
//       13    8  M
//       21    8  M0
//       29    8  ef_construction
//       37    8  ef_search
//       45    4  max_level (signed)
//       49    8  seed
//       57    8  prune_alpha (IEEE double bits)
//       65    8  wal_lsn       first log LSN NOT in this snapshot (= records covered)
//       73    8  log_id        id of the log the LSN refers to
//       81    8  count         number of vectors
//       89    .  count x [ id u64 | dim x f32 ]
//      end    4  CRC-32 of every byte before it
//
//   Version 1 (before log compaction) stored a byte offset where version 2
//   has log_id. Byte offsets are meaningless after compaction, so version 1
//   files are refused with a clear message rather than misread; they were
//   only ever written during development.
//
//   The file size is fully determined by the header, so a reader checks it
//   before allocating anything: a damaged count can't cause a huge
//   allocation, and a truncated or extended file is caught immediately.
//   The CRC is computed while streaming, so the file is never held twice in
//   memory.

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "vecdb/file_sync.h"
#include "vecdb/hnsw_index.h"
#include "vecdb/types.h"
#include "vecdb/vector_store.h"

namespace vecdb {

inline constexpr std::uint32_t kSnapshotMagic = 0x504E5356;  // "VSNP" when stored little-endian
inline constexpr std::uint16_t kSnapshotVersion = 2;
inline constexpr std::size_t kSnapshotHeaderSize = 89;

// Everything in a snapshot except the vectors.
struct SnapshotInfo {
    HNSWParams params;               // the collection's configuration
    std::uint64_t wal_lsn = 0;       // first log LSN NOT reflected in the snapshot
    std::uint64_t log_id = 0;        // the log that LSN belongs to
    std::uint64_t vectors = 0;       // number of vectors stored
    std::uint64_t file_bytes = 0;    // size of the snapshot file
};

// A fully loaded and verified snapshot.
struct SnapshotData {
    SnapshotInfo info;
    std::vector<VectorId> ids;       // in insertion order
    std::vector<float> values;       // ids.size() x dim, row-major

    // The vector of the i-th id.
    VectorView row(std::size_t i) const {
        const std::size_t dim = info.params.dim;
        return VectorView(values.data() + i * dim, dim);
    }
};

// Writes a snapshot of `store` (all rows, in row order) with the given
// configuration and log position to `path`, atomically (see ATOMIC WRITE).
// `sync` = SyncMode::None skips steps 2 and 5 (tests, bulk tools): the
// replace is still atomic against process crashes, but not power loss.
// Throws std::invalid_argument if `params` doesn't match the store (dim,
// metric), std::runtime_error on an I/O error; on failure the previous
// snapshot at `path` is untouched and the temporary file is removed.
SnapshotInfo write_snapshot(const std::string& path, const HNSWParams& params, const VectorStore& store,
                            std::uint64_t wal_lsn, std::uint64_t log_id, SyncMode sync = SyncMode::Full);

// Reads and fully verifies a snapshot (size, header fields, checksum).
// Throws std::runtime_error, naming the problem, if the file can't be read
// or is damaged in any way: a damaged snapshot is never partly loaded.
SnapshotData read_snapshot(const std::string& path);

// Reads only the header (configuration, log position, vector count) and
// checks the file size; does not read the vectors or verify the checksum.
// For tools and for opening a collection without knowing its parameters.
SnapshotInfo read_snapshot_info(const std::string& path);

// The temporary file a save writes before renaming it into place.
inline std::string snapshot_temp_path(const std::string& path) { return path + ".tmp"; }

}  // namespace vecdb
