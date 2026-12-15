// =============================================================================
// wal.cpp: implementation of WriteAheadLog (see storage.h)
// =============================================================================
//
// PURPOSE
//   Crash-safe, append-only logging on top of the record format in
//   serialization.h: POSIX file I/O, syncing to stable storage, recovery of a
//   torn last record on open, single-writer locking, and rollback of failed
//   writes. storage.h explains WHY each of these exists; this file shows HOW.
//
// CONTENTS
//   helpers          error formatting, directory sync, platform sync call
//   constructor      open/create -> lock -> recover existing contents
//   append*          encode outside the lock, then write + sync under it
//   write_locked     the write loop, with rollback on failure
//   sync_locked      sync, marking the log failed if that goes wrong
//   reading / inspection
//
// HISTORY
//   The first version reopened the file with std::ofstream for every record
//   and never synced, so acknowledged writes could be lost on power failure,
//   and its records had no checksums. It now keeps one descriptor open and
//   syncs according to SyncMode.

#include "vecdb/storage.h"

#include <fcntl.h>     // open, fcntl, F_FULLFSYNC (macOS)
#include <sys/file.h>  // flock
#include <sys/stat.h>  // fstat
#include <unistd.h>    // write, fsync, fdatasync, ftruncate, close

#include <cerrno>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <utility>
#include <vector>

namespace vecdb {

namespace {

// "WriteAheadLog: <what> <path>: <OS error text>"
std::runtime_error sys_error(const std::string& what, const std::string& path, int err) {
    return std::runtime_error("WriteAheadLog: " + what + " " + path + ": " + std::strerror(err));
}

// Calls `fn` until it does not fail with EINTR (interrupted by a signal,
// which is not an error: the call simply has to be repeated).
template <typename Fn>
int retry_eintr(Fn fn) {
    int rc;
    do {
        rc = fn();
    } while (rc != 0 && errno == EINTR);
    return rc;
}

// Syncs `fd` to stable storage. Returns 0 on success, otherwise the errno.
int sync_fd(int fd, SyncMode how) {
#if defined(__APPLE__)
    if (how == SyncMode::Full) {
        // F_FULLFSYNC also flushes the drive's own write cache (see storage.h).
        if (retry_eintr([&] { return ::fcntl(fd, F_FULLFSYNC) == -1 ? -1 : 0; }) == 0) return 0;
        // Some file systems (network, FUSE) don't support it: fall back to
        // fsync rather than failing. Any other error is a real I/O error.
        if (errno != ENOTSUP && errno != EINVAL && errno != ENOTTY) return errno;
    }
    return retry_eintr([&] { return ::fsync(fd); }) == 0 ? 0 : errno;
#else
    // On Linux fdatasync reaches stable storage (the kernel issues the drive
    // cache flush). It skips metadata a reader doesn't need, such as the
    // modification time, but does flush the file size.
    (void)how;
    return retry_eintr([&] { return ::fdatasync(fd); }) == 0 ? 0 : errno;
#endif
}

// A newly created file is only durable once its DIRECTORY entry is: sync the
// directory that contains `path`.
void sync_parent_directory(const std::string& path) {
    std::filesystem::path dir = std::filesystem::path(path).parent_path();
    if (dir.empty()) dir = ".";
    const int dfd = ::open(dir.c_str(), O_RDONLY | O_CLOEXEC);
    if (dfd < 0) throw sys_error("cannot open directory of", path, errno);
    const int rc = retry_eintr([&] { return ::fsync(dfd); });
    const int err = errno;
    ::close(dfd);
    if (rc != 0) throw sys_error("cannot sync directory of", path, err);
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

        if (recovery_.created) {
            // ---- 3a. New file: make its directory entry durable ---------------
            sync_parent_directory(path_);
        } else {
            // ---- 3b. Existing file: check every record (under the lock) ------
            ReadResult existing = read_records(path_);
            if (!existing.error.empty()) {
                throw std::runtime_error("WriteAheadLog: " + path_ + " is corrupt (" + existing.error +
                                         "); refusing to open it");
            }
            recovery_.records = existing.records.size();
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
            // Keep the records for take_recovered_records() (startup replay).
            recovered_ = std::move(existing.records);
        }
        size_ = recovery_.valid_bytes;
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
    for (const Record& r : records) encode_record(r, bytes);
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
    // write() may write fewer bytes than asked (a "short write"), so loop until
    // everything is out or an error occurs.
    std::size_t done = 0;
    while (done < bytes.size()) {
        const ssize_t n = ::write(fd_, bytes.data() + done, bytes.size() - done);
        if (n < 0) {
            if (errno == EINTR) continue;  // interrupted before writing: retry
            const int err = errno;
            // Some bytes of this call may already be in the file: cut them
            // off so the log still ends on a complete record, and move the
            // file position back to the new end too (macOS checks the file
            // size limit against the position BEFORE applying O_APPEND, so a
            // stale position makes the next, smaller append fail). If either
            // step fails, the file may end in a torn record and must not be
            // appended to: mark the log failed (reopening trims the tear).
            if (done > 0) {
                const auto end = static_cast<off_t>(size_);
                if (::ftruncate(fd_, end) != 0 || ::lseek(fd_, end, SEEK_SET) != end) failed_ = true;
            }
            throw sys_error("write failed for", path_, err);
        }
        done += static_cast<std::size_t>(n);
    }
    size_ += bytes.size();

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
// Reading and inspection
// =============================================================================

ReadResult WriteAheadLog::read_all() const {
    // Holding the lock means no append is half-written while we read.
    std::lock_guard lock(mutex_);
    return read_records(path_);
}

std::vector<Record> WriteAheadLog::take_recovered_records() {
    std::lock_guard lock(mutex_);
    return std::exchange(recovered_, {});
}

ReadResult WriteAheadLog::read(const std::string& path) {
    // A log that doesn't exist yet has no records.
    if (!std::filesystem::exists(path)) return {};
    return read_records(path);
}

std::uint64_t WriteAheadLog::size_bytes() const {
    std::lock_guard lock(mutex_);
    return size_;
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
