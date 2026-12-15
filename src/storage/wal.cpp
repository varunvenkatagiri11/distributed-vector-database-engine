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
#include <fstream>
#include <iterator>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

#include "vecdb/fault_injection.h"  // crash points for crash-recovery tests
#include "vecdb/file_sync.h"        // sync_fd, sync_parent_directory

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

// True if the damage at `bad` (the first byte that isn't a valid record) is
// the zero-filled end a POWER LOSS leaves behind, rather than real damage.
//
// WHY: after a power loss, some file systems (ext4 and XFS on Linux, for
// example) bring a file back with its new SIZE but without all of the data
// that was being written: the missing part reads as zeros. Those bytes come
// from an append whose sync never completed, so it was never acknowledged.
// Refusing to start over them (as before, bug 15) turned an ordinary power
// cut into a database that won't open.
//
// Two shapes count as that, and nothing else:
//   1. everything from `bad` to the end of the file is zero (the whole
//      unfinished append was lost); or
//   2. `bad` starts a record whose header is intact, and everything from
//      that record's CHECKSUM field to the end of the file is zero (the
//      start of the append reached the disk, its end didn't).
// A damaged record that was acknowledged can't look like either without
// its checksum and everything after it turning to zeros, which is not how
// bit rot or a flipped bit looks; those still refuse to open.
bool is_zero_filled_tail(const std::string& path, std::uint64_t bad) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) return false;
    const auto size = static_cast<std::uint64_t>(in.tellg());

    // Returns true if bytes [from, size) are all zero.
    auto zero_from = [&](std::uint64_t from) {
        in.clear();
        if (!in.seekg(static_cast<std::streamoff>(from))) return false;
        char buf[64 * 1024];
        while (in) {
            in.read(buf, sizeof buf);
            for (std::streamsize i = 0; i < in.gcount(); ++i)
                if (buf[i] != 0) return false;
        }
        return true;
    };
    if (zero_from(bad)) return true;  // shape 1

    // Shape 2: read the header at `bad`; it must be a real record header.
    std::uint8_t h[kRecordHeaderSize];
    in.clear();
    if (!in.seekg(static_cast<std::streamoff>(bad)) || !in.read(reinterpret_cast<char*>(h), sizeof h)) return false;
    auto le = [&](int at, int n) {
        std::uint64_t v = 0;
        for (int i = n - 1; i >= 0; --i) v = (v << 8) | h[at + i];
        return v;
    };
    const std::uint64_t payload = le(8, 4);
    if (le(0, 4) != kRecordMagic || payload > kMaxPayloadSize) return false;
    const std::uint64_t checksum_at = bad + kRecordHeaderSize + payload;
    return checksum_at < size && zero_from(checksum_at);
}

// Returns why an apparently TORN tail (a record at `start` that seems cut
// short) is really DAMAGE, or "" if it is a genuine torn tail.
//
// WHY (bug 16): the decoder calls a record "cut short" when its length
// field says it needs more bytes than the file has left. A crash mid-append
// produces exactly that, and the fix is to trim the tail. But a single
// flipped bit in a length field produces it too, and trimming then deletes
// every record after the damaged one: a flipped bit in the log header's
// length once made recovery erase the whole log. Two checks tell them apart:
//   1. a crash cuts off the END of the file, so nothing complete can follow
//      the torn record. If a complete, checksum-valid record starts anywhere
//      after `start`, the length field is damaged;
//   2. if the "cut short" record is the last one, re-read it with the length
//      the file actually has room for. If its checksum then matches (odds of
//      that by chance: 1 in 2^32), the record is complete and only its
//      length field is damaged.
// A crash can't produce either, so neither ever rejects a real torn tail.
std::string damaged_tail_reason(const std::string& path, std::uint64_t start) {
    std::ifstream in(path, std::ios::binary);
    if (!in.seekg(static_cast<std::streamoff>(start))) return "";
    const std::vector<std::uint8_t> tail{std::istreambuf_iterator<char>(in), {}};
    const std::span<const std::uint8_t> t(tail);

    // ---- Check 1: a complete record after the "torn" one -------------------------
    for (std::size_t i = 1; i + kRecordHeaderSize + kRecordChecksumSize <= t.size(); ++i) {
        if (t[i] != (kRecordMagic & 0xFF)) continue;  // quick filter before a full decode
        if (decode_record(t.subspan(i)).status == DecodeStatus::Ok) {
            return "record at byte " + std::to_string(start) + " looks cut short, but a complete record follows at byte " +
                   std::to_string(start + i) + " (damaged length field, not a crash)";
        }
    }
    // ---- Check 2: the last record is complete under its real length ----------------
    if (t.size() >= kRecordHeaderSize + kRecordChecksumSize) {
        std::vector<std::uint8_t> fixed(tail.begin(), tail.end() - kRecordChecksumSize);
        const auto real_len = static_cast<std::uint32_t>(fixed.size() - kRecordHeaderSize);
        for (int b = 0; b < 4; ++b) fixed[8 + b] = static_cast<std::uint8_t>(real_len >> (8 * b));  // length field
        std::uint32_t stored = 0;
        for (int b = 3; b >= 0; --b) stored = (stored << 8) | tail[tail.size() - 4 + b];
        if (crc32(fixed) == stored) {
            return "record at byte " + std::to_string(start) + " is complete, but its length field is damaged";
        }
    }
    return "";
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
            if (!existing.error.empty() && is_zero_filled_tail(path_, existing.valid_bytes)) {
                // Zero-filled end after a power loss: never acknowledged, trim it
                // like any torn tail (see is_zero_filled_tail).
                existing.error.clear();
                existing.truncated_tail = true;
                recovery_.zero_filled_tail = true;
            }
            if (existing.truncated_tail) {
                // Make sure the "torn tail" isn't a damaged length field (bug 16).
                existing.error = damaged_tail_reason(path_, existing.valid_bytes);
            }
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

    // Crash-recovery tests: crash with only part of this append on disk.
    if (fault::triggered("wal.torn_write")) {
        std::size_t ignored = 0;
        write_all(fd_, bytes.first(bytes.size() / 2), ignored);
        fault::crash();
    }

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
    fault::crash_point("wal.after_write");  // in the file, not synced, not acknowledged

    // ---- Make it durable ----------------------------------------------------------
    // Throws (and marks the log failed) if the sync fails; the records are
    // then in the file but were never acknowledged.
    if (options_.sync != SyncMode::None) sync_locked(options_.sync);
    fault::crash_point("wal.after_sync");  // durable, but the caller hasn't heard yet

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
        if (fault::triggered("compact.torn_write")) {  // crash-recovery tests: half-written new log
            write_all(tfd, std::span<const std::uint8_t>(bytes).first(bytes.size() / 2), written);
            fault::crash();
        }
        if (const int err = write_all(tfd, bytes, written)) throw sys_error("write failed for", tmp, err);
        // The new log must be on disk BEFORE it replaces the old one.
        if (const int err = sync_fd(tfd, options_.sync == SyncMode::None ? SyncMode::None : SyncMode::Full)) {
            throw sys_error("cannot sync", tmp, err);
        }
        fault::crash_point("compact.before_rename");  // new log complete + synced, old log still in place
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
    fault::crash_point("compact.after_rename");  // new log in place, directory not yet synced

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
