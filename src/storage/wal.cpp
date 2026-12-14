// =============================================================================
// wal.cpp: implementation of WriteAheadLog (see storage.h)
// =============================================================================
//
// PURPOSE
//   Serializes insert/delete records into the binary format documented in
//   storage.h and appends them to the log file.
//
// CURRENT LIMITATIONS (roadmap)
//   * The file is reopened for every record: simple, but slow under load.
//     A long-lived stream with batching ("group commit") will replace it.
//   * Data is handed to the OS but not fsync'ed, so a power failure can lose
//     the most recent records. A configurable fsync policy will follow.
//   * No replay/recovery reader yet.

#include <fstream>
#include <stdexcept>

#include "vecdb/storage.h"

namespace vecdb {

namespace {

// First byte of every record: which operation it describes. Fixed values,
// because they are part of the on-disk format and must never change once
// logs exist.
enum class Op : std::uint8_t { Insert = 1, Delete = 2 };

}  // namespace

WriteAheadLog::WriteAheadLog(std::string path) : path_(std::move(path)) {}

void WriteAheadLog::append_insert(VectorId id, const Vector& v) {
    // Binary + append: bytes are written verbatim, always at the end of file.
    std::ofstream out(path_, std::ios::binary | std::ios::app);
    if (!out) throw std::runtime_error("cannot open WAL: " + path_);

    // Record: [op][id][dim][values...]. The dimension is stored so a reader
    // knows how many floats follow without any outside schema.
    const auto op = Op::Insert;
    const auto dim = static_cast<std::uint32_t>(v.size());
    out.write(reinterpret_cast<const char*>(&op), sizeof(op));
    out.write(reinterpret_cast<const char*>(&id), sizeof(id));
    out.write(reinterpret_cast<const char*>(&dim), sizeof(dim));
    out.write(reinterpret_cast<const char*>(v.data()), sizeof(float) * dim);
}

void WriteAheadLog::append_delete(VectorId id) {
    std::ofstream out(path_, std::ios::binary | std::ios::app);
    if (!out) throw std::runtime_error("cannot open WAL: " + path_);

    // Record: [op][id]. A delete needs no payload.
    const auto op = Op::Delete;
    out.write(reinterpret_cast<const char*>(&op), sizeof(op));
    out.write(reinterpret_cast<const char*>(&id), sizeof(id));
}

}  // namespace vecdb
