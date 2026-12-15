// =============================================================================
// wal.cpp: implementation of WriteAheadLog (see storage.h)
// =============================================================================
//
// PURPOSE
//   Crash-safe, append-only logging on top of the record format in
//   serialization.h: POSIX file I/O, syncing to stable storage, recovery of a
//   torn last record on open, single-writer locking, rollback of failed
//   writes, log sequence numbers and compaction. storage.h explains WHY each
//   of these exists; this file shows HOW.
//
// CONTENTS
//   helpers          error formatting, write loop, header handling, random ids
//   constructor      open/create -> lock -> recover -> ensure a LogStart header
//   append*          encode outside the lock, then write + sync under it
//   write_locked     the write loop, with rollback on failure
//   sync_locked      sync, marking the log failed if that goes wrong
//   compact          retire old records: temp file -> sync -> rename -> sync dir
//   reading / inspection
//
// HISTORY
//   The first version reopened the file with std::ofstream for every record
//   and never synced, so acknowledged writes could be lost on power failure,
//   and its records had no checksums. The second kept one descriptor open and
//   synced according to SyncMode. This one adds the LogStart header (log id +
//   base LSN) so old records can be retired by compaction.

#include "vecdb/storage.h"

#include <fcntl.h>     // open
#include <sys/file.h>  // flock
#include <sys/stat.h>  // fstat
#include <unistd.h>    // write, ftruncate, lseek, close, unlink

#include <cerrno>
#include <cstdio>  // std::rename
#include <cstring>
#include <filesystem>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

#include "vecdb/file_sync.h"  // sync_fd, sync_parent_directory

namespace vecdb {

namespace {

// "WriteAheadLog: <what> <path>: <OS error text>"
std::runtime_error sys_error(const std::string& what, const std::string& path, int err) {
    return std::runtime_error("WriteAheadLog: " + what + " " + path + ": " + std::strerror(err));
}

// Writes all of `bytes`, looping over short writes and EINTR. Returns 0, or
// the errno of the failure (`written` then says how much got out).
int write_all(int fd, std::span<const std::uint8_t> bytes, std::size_t& written) {
    written = 0;
    while (written < bytes.size()) {
        const ssize_t n = ::write(fd, bytes.data() + written, bytes.size() - written);
        if (n < 0) {
            if (errno == EINTR) continue;  // interrupted before writing: retry
            return errno;
        }
        written += static_cast<std::size_t>(n);
    }
    return 0;
}

// A random, non-zero 64-bit log id (0 is reserved for legacy logs).
std::uint64_t new_log_id() {
    std::random_device rd;
    std::uint64_t id = 0;
    while (id == 0) id = (static_cast<std::uint64_t>(rd()) << 32) ^ rd();
    return id;
}

// Splits a log's records into its LogStart header and its data records.
// A log without a header is a legacy log (id 0, base 0). A LogStart anywhere
// but first is corruption: everything from it on is dropped and `error` set.
struct LogContents {
    bool has_header = false;
    std::uint64_t log_id = 0;
    std::uint64_t base_lsn = 0;
};

LogContents split_header(ReadResult& r) {
    LogContents c;
    if (!r.records.empty() && r.records.front().type == RecordType::LogStart) {
        c.has_header = true;
        c.log_id = r.records.front().id;
        c.base_lsn = r.records.front().lsn;
        r.records.erase(r.records.begin());
    }
    for (std::size_t i = 0; i < r.records.size(); ++i) {
        if (r.records[i].type == RecordType::LogStart) {
            if (r.error.empty()) r.error = "log-start record in the middle of the log (data record " + std::to_string(i) + ")";
            r.records.resize(i);
            r.truncated_tail = false;
            break;
        }
    }
    return c;
}

}  // namespace

// =============================================================================
// Opening and closing
// =============================================================================

WriteAheadLog::WriteAheadLog(std::string path, WalOptions options)
    : path_(std::move(path)), options_(options) {
    // ---- 1. Open, learning whether the file is new -----------------------------
    // O_EXCL makes the create fail if the file exists, so `created` is exact.
    // O_APPEND: every write lands at the current end of the file.
    // O_CLOEXEC: the descriptor is not inherited by programs this process runs.
    fd_ = ::open(path_.c_str(), O_WRONLY | O_APPEND | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
    if (fd_ >= 0) {
        recovery_.created = true;
    } else if (errno == EEXIST) {
        fd_ = ::open(path_.c_str(), O_WRONLY | O_APPEND | O_CLOEXEC);
    }
    if (fd_ < 0) throw sys_error("cannot open", path_, errno);

    // From here on, close the descriptor if anything throws: the destructor
    // does not run for an object whose constructor failed.
    try {
        // ---- 2. Exclusive lock: one writer per log -----------------------------
        // LOCK_NB: fail immediately instead of waiting for the other writer.
        if (::flock(fd_, LOCK_EX | LOCK_NB) != 0) {
            if (errno == EWOULDBLOCK) {
                throw std::runtime_error("WriteAheadLog: " + path_ + " is already open by another writer");
            }
            throw sys_error("cannot lock", path_, errno);
        }

        // ---- 3. A leftover compaction file never became the log: discard it ----
        // (compact() only renames a COMPLETE, synced file into place.)
        std::error_code ignored;
        std::filesystem::remove(compaction_temp_path(path_), ignored);

        if (!recovery_.created) {
            // ---- 4. Existing file: check every record (under the lock) ---------
            ReadResult existing = read_records(path_);
            if (!existing.error.empty()) {
                throw std::runtime_error("WriteAheadLog: " + path_ + " is corrupt (" + existing.error +
                                         "); refusing to open it");
            }
            recovery_.valid_bytes = existing.valid_bytes;
            if (existing.truncated_tail) {
                // Trim the torn record so new appends start on a boundary.
                struct stat st {};
                if (::fstat(fd_, &st) != 0) throw sys_error("cannot stat", path_, errno);
                recovery_.truncated_bytes = static_cast<std::uint64_t>(st.st_size) - existing.valid_bytes;
                if (::ftruncate(fd_, static_cast<off_t>(existing.valid_bytes)) != 0) {
                    throw sys_error("cannot trim torn record from", path_, errno);
                }
                // Make the trim durable before anything is appended after it.
                if (const int err = sync_fd(fd_, SyncMode::Full)) throw sys_error("cannot sync", path_, err);
            }
            const LogContents header = split_header(existing);
            if (!existing.error.empty()) {
                throw std::runtime_error("WriteAheadLog: " + path_ + " is corrupt (" + existing.error +
                                         "); refusing to open it");
            }
            log_id_ = header.log_id;
            base_lsn_ = header.base_lsn;
            recovery_.legacy = !header.has_header && existing.valid_bytes > 0;
            recovery_.records = existing.records.size();
            // Keep the records for take_recovered_records() (startup replay).
            recovered_ = std::move(existing.records);
        }
        size_ = recovery_.valid_bytes;
        records_ = recovery_.records;

        // ---- 5. New (or empty) log: write its LogStart header -----------------------
        // An existing but empty file (a crash right after creating it, or a
        // torn header trimmed to nothing) gets a header too.
        if (size_ == 0) {
            log_id_ = new_log_id();
            base_lsn_ = 0;
            const std::vector<std::uint8_t> header = encode_record(log_start_record(log_id_, 0));
            std::size_t written = 0;
            if (const int err = write_all(fd_, header, written)) throw sys_error("cannot write header to", path_, err);
            if (const int err = sync_fd(fd_, options_.sync)) throw sys_error("cannot sync", path_, err);
            size_ = header.size();
            // A new file is only durable once its directory entry is.
            if (recovery_.created && options_.sync != SyncMode::None) {
                try {
                    sync_parent_directory(path_);
                } catch (const std::runtime_error& e) {
                    throw std::runtime_error(std::string("WriteAheadLog: ") + e.what());
                }
            }
        }
        recovery_.log_id = log_id_;
        recovery_.base_lsn = base_lsn_;
    } catch (...) {
        ::close(fd_);  // also releases the lock
        throw;
    }
}

WriteAheadLog::~WriteAheadLog() {
    if (fd_ >= 0) ::close(fd_);  // closing the descriptor releases the flock
}

// =============================================================================
// Appending
// =============================================================================

void WriteAheadLog::append_insert(VectorId id, const Vector& v) { append(insert_record(id, v)); }

void WriteAheadLog::append_delete(VectorId id) { append(delete_record(id)); }

void WriteAheadLog::append(const Record& record) {
    if (record.type == RecordType::LogStart) {
        throw std::invalid_argument("WriteAheadLog::append: log-start records are written by the log itself");
    }
    // Encode before taking the lock: it may throw std::invalid_argument
    // (nothing written), and other threads needn't wait for it.
    const std::vector<std::uint8_t> bytes = encode_record(record);
    std::lock_guard lock(mutex_);
    write_locked(bytes, 1);
}

void WriteAheadLog::append_batch(std::span<const Record> records) {
    if (records.empty()) return;
    // Encoding every record first validates the whole batch: one bad record
    // throws here and none of the batch is written.
    std::vector<std::uint8_t> bytes;
    for (const Record& r : records) {
        if (r.type == RecordType::LogStart) {
            throw std::invalid_argument("WriteAheadLog::append_batch: log-start records are written by the log itself");
        }
        encode_record(r, bytes);
    }
    std::lock_guard lock(mutex_);
    write_locked(bytes, records.size());
}

void WriteAheadLog::sync() {
    std::lock_guard lock(mutex_);
    check_usable();
    sync_locked(SyncMode::Full);
}

void WriteAheadLog::write_locked(std::span<const std::uint8_t> bytes, std::uint64_t record_count) {
    check_usable();

    // ---- Write all bytes -------------------------------------------------------
    std::size_t done = 0;
    if (const int err = write_all(fd_, bytes, done)) {
        // Some bytes of this call may already be in the file: cut them off so
        // the log still ends on a complete record, and move the file position
        // back to the new end too (macOS checks the file size limit against the
        // position BEFORE applying O_APPEND, so a stale position makes the next,
        // smaller append fail: bug 11). If either step fails, the file may end
        // in a torn record and must not be appended to: mark the log failed
        // (reopening trims the tear).
        if (done > 0) {
            const auto end = static_cast<off_t>(size_);
            if (::ftruncate(fd_, end) != 0 || ::lseek(fd_, end, SEEK_SET) != end) failed_ = true;
        }
        throw sys_error("write failed for", path_, err);
    }
    size_ += bytes.size();
    records_ += record_count;

    // ---- Make it durable ----------------------------------------------------------
    // Throws (and marks the log failed) if the sync fails; the records are
    // then in the file but were never acknowledged.
    if (options_.sync != SyncMode::None) sync_locked(options_.sync);

    stats_.appends += 1;
    stats_.records += record_count;
    stats_.bytes_written += bytes.size();
}

void WriteAheadLog::sync_locked(SyncMode how) {
    if (const int err = sync_fd(fd_, how)) {
        // After a failed sync the kernel may have dropped the unwritten pages;
        // a later "successful" sync would not bring them back. Refuse further
        // use (see FAILURE HANDLING in storage.h).
        failed_ = true;
        throw sys_error("sync failed (log is now unusable; reopen it) for", path_, err);
    }
    stats_.syncs += 1;
}

void WriteAheadLog::check_usable() const {
    if (failed_) {
        throw std::runtime_error("WriteAheadLog: " + path_ + " is unusable after an earlier I/O failure; reopen it");
    }
}

// =============================================================================
// Compaction
// =============================================================================

CompactionResult WriteAheadLog::compact(std::uint64_t keep_from) {
    std::lock_guard lock(mutex_);
    check_usable();
    const std::uint64_t end = base_lsn_ + records_;
    if (keep_from < base_lsn_ || keep_from > end) {
        throw std::invalid_argument("WriteAheadLog::compact: keep_from " + std::to_string(keep_from) +
                                    " is outside the log [" + std::to_string(base_lsn_) + ", " +
                                    std::to_string(end) + "]");
    }
    CompactionResult result;
    result.bytes_before = size_;
    result.records_kept = records_;
    if (keep_from == base_lsn_) {  // nothing to retire
        result.bytes_after = size_;
        return result;
    }

    // ---- 1. The records to keep (LSN >= keep_from) ----------------------------------
    // Read back from the file itself: it is the truth, and holding the lock
    // means no append is half-written.
    ReadResult current = read_records(path_);
    split_header(current);
    if (!current.clean() || current.records.size() != records_) {
        throw std::runtime_error("WriteAheadLog::compact: " + path_ + " changed unexpectedly (" + current.error + ")");
    }
    const std::size_t drop = static_cast<std::size_t>(keep_from - base_lsn_);
    std::vector<std::uint8_t> bytes = encode_record(log_start_record(log_id_, keep_from));
    for (std::size_t i = drop; i < current.records.size(); ++i) encode_record(current.records[i], bytes);

    // ---- 2. Write the new log to a temporary file, lock it, sync it --------------------
    const std::string tmp = compaction_temp_path(path_);
    const int tfd = ::open(tmp.c_str(), O_WRONLY | O_APPEND | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (tfd < 0) throw sys_error("cannot create", tmp, errno);
    try {
        // Lock the new file BEFORE it gets the log's name, so there is no
        // moment where the path names an unlocked log another writer could open.
        if (::flock(tfd, LOCK_EX | LOCK_NB) != 0) throw sys_error("cannot lock", tmp, errno);
        std::size_t written = 0;
        if (const int err = write_all(tfd, bytes, written)) throw sys_error("write failed for", tmp, err);
        // The new log must be on disk BEFORE it replaces the old one.
        if (const int err = sync_fd(tfd, options_.sync == SyncMode::None ? SyncMode::None : SyncMode::Full)) {
            throw sys_error("cannot sync", tmp, err);
        }
        // ---- 3. Atomically replace the old log ------------------------------------
        if (std::rename(tmp.c_str(), path_.c_str()) != 0) throw sys_error("cannot rename over", path_, errno);
    } catch (...) {
        ::close(tfd);
        ::unlink(tmp.c_str());  // the old log is untouched and still in use
        throw;
    }

    // ---- 4. Switch to the new file --------------------------------------------------
    // The old file is no longer reachable by name: appending to it would lose
    // data, so switch before anything else can fail.
    ::close(fd_);  // releases the old file's lock
    fd_ = tfd;
    size_ = bytes.size();
    base_lsn_ = keep_from;
    records_ = current.records.size() - drop;
    stats_.compactions += 1;

    // ---- 5. Make the rename durable ------------------------------------------------
    // If this fails, a power loss could bring the OLD log back while new
    // appends went to the new one: stop accepting appends (as after a failed
    // sync); reopening re-reads whichever log is really on disk.
    if (options_.sync != SyncMode::None) {
        try {
            sync_parent_directory(path_);
        } catch (const std::runtime_error& e) {
            failed_ = true;
            throw std::runtime_error(std::string("WriteAheadLog::compact: log replaced but ") + e.what() +
                                     "; log is now unusable, reopen it");
        }
    }
    result.records_removed = drop;
    result.records_kept = records_;
    result.bytes_after = size_;
    return result;
}

// =============================================================================
// Reading and inspection
// =============================================================================

ReadResult WriteAheadLog::read_all() const {
    // Holding the lock means no append is half-written while we read.
    std::lock_guard lock(mutex_);
    ReadResult r = read_records(path_);
    split_header(r);
    return r;
}

std::vector<Record> WriteAheadLog::take_recovered_records() {
    std::lock_guard lock(mutex_);
    return std::exchange(recovered_, {});
}

ReadResult WriteAheadLog::read(const std::string& path) {
    // A log that doesn't exist yet has no records.
    if (!std::filesystem::exists(path)) return {};
    ReadResult r = read_records(path);
    split_header(r);
    return r;
}

std::uint64_t WriteAheadLog::size_bytes() const {
    std::lock_guard lock(mutex_);
    return size_;
}

std::uint64_t WriteAheadLog::record_count() const {
    std::lock_guard lock(mutex_);
    return records_;
}

std::uint64_t WriteAheadLog::log_id() const {
    std::lock_guard lock(mutex_);
    return log_id_;
}

std::uint64_t WriteAheadLog::base_lsn() const {
    std::lock_guard lock(mutex_);
    return base_lsn_;
}

std::uint64_t WriteAheadLog::end_lsn() const {
    std::lock_guard lock(mutex_);
    return base_lsn_ + records_;
}

WalStats WriteAheadLog::stats() const {
    std::lock_guard lock(mutex_);
    return stats_;
}

bool WriteAheadLog::failed() const {
    std::lock_guard lock(mutex_);
    return failed_;
}

}  // namespace vecdb
