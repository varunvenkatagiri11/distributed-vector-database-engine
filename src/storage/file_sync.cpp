// =============================================================================
// file_sync.cpp: implementation of file_sync.h
// =============================================================================
//
// PURPOSE
//   Platform-specific sync calls used by the write-ahead log and snapshots.
//   (Moved here from wal.cpp when snapshots needed the same calls.)

#include "vecdb/file_sync.h"

#include <fcntl.h>   // open, fcntl, F_FULLFSYNC (macOS)
#include <unistd.h>  // fsync, fdatasync, close

#include <cerrno>
#include <cstring>
#include <filesystem>
#include <stdexcept>

namespace vecdb {

namespace {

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

}  // namespace

int sync_fd(int fd, SyncMode how) {
    if (how == SyncMode::None) return 0;
#if defined(__APPLE__)
    if (how == SyncMode::Full) {
        // F_FULLFSYNC also flushes the drive's own write cache.
        if (retry_eintr([&] { return ::fcntl(fd, F_FULLFSYNC) == -1 ? -1 : 0; }) == 0) return 0;
        // Unsupported on some file systems: fall back to fsync rather than
        // failing. Any other error is a real I/O error.
        if (errno != ENOTSUP && errno != EINVAL && errno != ENOTTY) return errno;
    }
    return retry_eintr([&] { return ::fsync(fd); }) == 0 ? 0 : errno;
#else
    // On Linux fdatasync reaches stable storage (the kernel issues the drive
    // cache flush). It skips metadata a reader doesn't need, such as the
    // modification time, but does flush the file size.
    return retry_eintr([&] { return ::fdatasync(fd); }) == 0 ? 0 : errno;
#endif
}

void sync_parent_directory(const std::string& path) {
    std::filesystem::path dir = std::filesystem::path(path).parent_path();
    if (dir.empty()) dir = ".";
    const int dfd = ::open(dir.c_str(), O_RDONLY | O_CLOEXEC);
    if (dfd < 0) {
        throw std::runtime_error("cannot open directory of " + path + ": " + std::strerror(errno));
    }
    const int rc = retry_eintr([&] { return ::fsync(dfd); });
    const int err = errno;
    ::close(dfd);
    if (rc != 0) throw std::runtime_error("cannot sync directory of " + path + ": " + std::strerror(err));
}

}  // namespace vecdb
