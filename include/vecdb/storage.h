// =============================================================================
// storage.h: write-ahead log (WAL) for durability
// =============================================================================
//
// PURPOSE
//   Makes writes survive a crash. Indexes live in memory; if the process
//   dies or the machine loses power, everything in RAM is gone. A write-ahead
//   log records every change (insert / delete) in an append-only file and
//   forces it to disk BEFORE the change is applied to the in-memory index and
//   acknowledged. After a restart, replaying the log rebuilds the index.
//
//   The rule that makes this work: an operation is acknowledged only after
//   its log record is durable. Then anything a client was told succeeded is
//   on disk, whatever happens next.
//
// FORMAT
//   The file is a sequence of version-1 records from serialization.h. Each
//   record carries its own length and CRC-32 checksum, so on open the log can
//   tell a record cut short by a crash (normal; it is trimmed off) from real
//   corruption (not normal; the log refuses to open).
//
// DURABILITY: WHAT "WRITTEN" MEANS
//   write() only copies bytes into the operating system's page cache. They
//   reach the disk later, when the OS decides. A process crash cannot lose
//   them (the OS still has them), but a kernel crash or power loss can.
//   Forcing them to the disk takes an explicit sync call:
//     * Linux:  fdatasync() flushes the file's data (and the size, which is
//               the metadata a reader needs) to stable storage.
//     * macOS:  fsync() only hands the data to the drive, whose own cache can
//               still lose it on power loss. fcntl(F_FULLFSYNC) also flushes
//               the drive's cache: that is the only real guarantee on Apple
//               hardware, and it is much slower.
//   SyncMode picks the trade-off (see below). After creating a new log file
//   the directory is synced too, otherwise the file itself can vanish after
//   a power loss even though its contents were synced.
//
// RECOVERY ON OPEN
//   Opening an existing log reads it back and checks every record:
//     * clean          appends continue after the last record;
//     * torn tail      the last record was cut short by a crash: it was never
//                      acknowledged, so it is trimmed off (the file is
//                      truncated to the last complete record) and appends
//                      continue from there;
//     * corruption     a damaged record in the middle: the constructor throws.
//                      Appending after it would bury valid records behind
//                      unreadable bytes, and silently dropping everything
//                      after it would lose acknowledged writes. A person or a
//                      repair tool has to decide.
//
// FAILURE HANDLING
//   * A failed write (disk full, I/O error) is rolled back by truncating the
//     file to its previous length, so no torn record is left in the middle of
//     the log; the call throws and the log stays usable.
//   * A failed SYNC is different: after fsync reports an error, the kernel may
//     already have discarded the unwritten pages, and retrying can "succeed"
//     without the data ever reaching disk (the 2018 PostgreSQL "fsyncgate"
//     finding). So the log marks itself failed and refuses every later call.
//     The only safe recovery is to reopen it, which re-reads what is really
//     on disk.
//
// CONCURRENCY
//   * Within a process: every public method takes an internal mutex, so
//     threads can append concurrently and records never interleave.
//   * Across processes: the log takes an exclusive advisory lock (flock) on
//     the file while it is open; a second WriteAheadLog on the same file, in
//     this process or another, fails to open instead of corrupting it. The
//     lock is released automatically when the process exits or crashes.
//
// PLATFORM
//   POSIX (Linux, macOS): it uses file descriptors directly, because
//   std::ofstream offers no way to sync to disk.
//
// HOW IT FITS (planned)
//   A storage node will append each request's record, then apply it to its
//   index, then reply; on startup it will replay read_all() into the index.
//   Checkpoints/snapshots and log truncation are later roadmap items.

#pragma once

#include <cstdint>
#include <mutex>
#include <span>
#include <string>
#include <vector>

#include "vecdb/serialization.h"
#include "vecdb/types.h"

namespace vecdb {

// When appended records are forced to stable storage.
enum class SyncMode {
    // Never sync automatically (call sync() yourself). Survives a process
    // crash, NOT a kernel crash or power loss. For bulk loads and tests.
    None,
    // fdatasync (Linux) / fsync (macOS) after every append. Survives a kernel
    // crash; on macOS the drive's cache may still lose it on power loss.
    Fsync,
    // Strongest guarantee: F_FULLFSYNC on macOS (also flushes the drive's
    // cache), fdatasync on Linux. Survives power loss. The default.
    Full,
};

struct WalOptions {
    SyncMode sync = SyncMode::Full;
};

// What opening the log found.
struct WalRecovery {
    bool created = false;               // the file did not exist and was created
    std::size_t records = 0;            // complete records found in the existing file
    std::uint64_t valid_bytes = 0;      // bytes those records occupy (= file size after recovery)
    std::uint64_t truncated_bytes = 0;  // bytes of a torn last record that were trimmed off
};

// Counters since the log was opened.
struct WalStats {
    std::uint64_t appends = 0;        // append calls that succeeded (a batch counts once)
    std::uint64_t records = 0;        // records written by those calls
    std::uint64_t bytes_written = 0;  // bytes written by those calls
    std::uint64_t syncs = 0;          // successful sync calls (automatic + explicit)
};

// Append-only, crash-safe log of index mutations, written to a single file.
// Opening it recovers the existing contents (see the header comment); every
// append is durable before it returns, according to WalOptions::sync.
class WriteAheadLog {
public:
    // Opens (creating if needed) the log at `path`, takes the exclusive lock
    // and recovers the existing contents.
    // Throws std::runtime_error if the file cannot be opened or locked (e.g.
    // another WriteAheadLog has it open) or if it contains corruption.
    explicit WriteAheadLog(std::string path, WalOptions options = {});

    // Closes the file and releases the lock. Does NOT sync: with
    // SyncMode::None, call sync() first if the data must survive power loss.
    ~WriteAheadLog();

    // Owns a file descriptor and a lock: not copyable or movable.
    WriteAheadLog(const WriteAheadLog&) = delete;
    WriteAheadLog& operator=(const WriteAheadLog&) = delete;

    // ---- Appending --------------------------------------------------------------
    // Each call writes complete records and, unless SyncMode::None, syncs them
    // before returning: when it returns, the records are durable.
    // Throws std::invalid_argument for a record that cannot be encoded (nothing
    // is written), std::runtime_error if writing or syncing fails.

    void append_insert(VectorId id, const Vector& v);
    void append_delete(VectorId id);
    void append(const Record& record);

    // Writes all records with ONE write and ONE sync ("group commit"). Much
    // faster than appending them one by one when syncing is on, because the
    // sync dominates the cost. All records are validated before any is written.
    void append_batch(std::span<const Record> records);

    // Forces everything appended so far to stable storage (using the
    // strongest method, as SyncMode::Full). Useful with SyncMode::None.
    void sync();

    // ---- Reading ------------------------------------------------------------------

    // Reads every record in this log, in append order.
    ReadResult read_all() const;

    // Hands over the records found while opening the log (recovery()), so
    // startup replay doesn't have to read the file a second time. Returns
    // them once; later calls return an empty vector.
    std::vector<Record> take_recovered_records();

    // Reads a log file without opening it for writing (no lock, no recovery),
    // e.g. to inspect a log that another process owns.
    static ReadResult read(const std::string& path);

    // ---- Inspection ---------------------------------------------------------------

    const std::string& path() const { return path_; }
    SyncMode sync_mode() const { return options_.sync; }
    std::uint64_t size_bytes() const;        // current file size: all complete records
    const WalRecovery& recovery() const { return recovery_; }
    WalStats stats() const;
    // True after a sync failure: every later call throws (see FAILURE HANDLING).
    bool failed() const;

private:
    // Writes `bytes` (complete encoded records) and syncs per options_.sync.
    // Caller holds mutex_.
    void write_locked(std::span<const std::uint8_t> bytes, std::uint64_t record_count);
    // Syncs the file with the given strength. Caller holds mutex_.
    void sync_locked(SyncMode how);
    // Throws if failed_. Caller holds mutex_.
    void check_usable() const;

    std::string path_;
    WalOptions options_;
    int fd_ = -1;                // open file descriptor (write-only, append mode)
    std::uint64_t size_ = 0;     // file size = end of the last complete record
    bool failed_ = false;        // set after a sync failure
    WalRecovery recovery_;
    WalStats stats_;
    std::vector<Record> recovered_;  // records read on open, until taken
    mutable std::mutex mutex_;   // serializes every operation on this log
};

}  // namespace vecdb
