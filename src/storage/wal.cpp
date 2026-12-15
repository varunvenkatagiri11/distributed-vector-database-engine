// =============================================================================
// wal.cpp: implementation of WriteAheadLog (see storage.h)
// =============================================================================
//
// PURPOSE
//   Appends insert/delete records to the log file in the versioned record
//   format (serialization.h), and reads them back.
//
// HISTORY
//   The first version wrote its own ad-hoc layout: raw in-memory bytes of
//   each number (so the file depended on the machine's byte order), with no
//   magic, version or checksum, so a torn or damaged record could not be
//   detected. It now uses the shared record format, which fixes all three.
//
// CURRENT LIMITATIONS (roadmap)
//   * The file is reopened for every record: simple, but slow under load.
//     A long-lived stream with batching ("group commit") will replace it.
//   * Data is handed to the OS but not fsync'ed, so a power failure can lose
//     the most recent records. A configurable fsync policy will follow.
//   * Records are read back, but not yet replayed into an index.

#include "vecdb/storage.h"

#include <filesystem>

namespace vecdb {

WriteAheadLog::WriteAheadLog(std::string path) : path_(std::move(path)) {}

void WriteAheadLog::append_insert(VectorId id, const Vector& v) {
    const Record record = insert_record(id, v);
    write_records(path_, std::span<const Record>(&record, 1), /*append=*/true);
}

void WriteAheadLog::append_delete(VectorId id) {
    const Record record = delete_record(id);
    write_records(path_, std::span<const Record>(&record, 1), /*append=*/true);
}

ReadResult WriteAheadLog::read_all() const {
    // No file yet means nothing has been logged: an empty, clean log.
    if (!std::filesystem::exists(path_)) return {};
    return read_records(path_);
}

}  // namespace vecdb
