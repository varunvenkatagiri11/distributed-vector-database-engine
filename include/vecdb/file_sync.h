// =============================================================================
// file_sync.h: forcing files to stable storage (POSIX)
// =============================================================================
//
// PURPOSE
//   The small set of operating-system calls every durable file in the engine
//   needs: the write-ahead log (storage.h) and snapshots (snapshot.h). Kept
//   in one place so the platform differences are handled once.
//
// WHY THIS IS NEEDED
//   write() only copies bytes into the OS page cache; they reach the disk
//   later. A process crash can't lose them, but a kernel crash or power loss
//   can. Making them durable takes an explicit sync:
//     * Linux:  fdatasync() flushes the data (and the file size) to stable
//               storage, including the drive's cache.
//     * macOS:  fsync() only hands data to the drive, whose own cache can
//               still lose it on power loss; fcntl(F_FULLFSYNC) also flushes
//               that cache. It is the only real guarantee on Apple hardware,
//               and costs milliseconds (see benchmarks/results/wal_benchmark.md).
//   A file's NAME is stored in its directory, which is separate metadata:
//   after creating or renaming a file, the directory must be synced too, or
//   the file (or the rename) can vanish after a power loss.

#pragma once

#include <string>

namespace vecdb {

// When / how strongly data is forced to stable storage.
enum class SyncMode {
    // Never sync automatically. Survives a process crash, NOT a kernel crash
    // or power loss. For bulk loads and tests.
    None,
    // fdatasync (Linux) / fsync (macOS). Survives a kernel crash; on macOS
    // the drive's cache may still lose it on power loss.
    Fsync,
    // Strongest: F_FULLFSYNC on macOS, fdatasync on Linux. Survives power loss.
    Full,
};

// Syncs the open file `fd` with the given strength (SyncMode::None does
// nothing). Returns 0 on success, otherwise the errno. Retries if
// interrupted by a signal. On macOS, falls back from F_FULLFSYNC to fsync on
// file systems that don't support it (network, FUSE).
int sync_fd(int fd, SyncMode how);

// Syncs the directory that contains `path`, making a file created or renamed
// there durable. Throws std::runtime_error on failure.
void sync_parent_directory(const std::string& path);

}  // namespace vecdb
