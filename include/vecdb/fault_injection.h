// =============================================================================
// fault_injection.h: named crash points for crash-recovery testing
// =============================================================================
//
// PURPOSE
//   Lets a test kill the process at an EXACT step of a durable operation:
//   after a log record is written but before it is synced, halfway through
//   writing a snapshot, after a snapshot is renamed into place but before the
//   directory is synced, between a checkpoint's snapshot and its compaction,
//   and so on. Killing a process at a random moment (SIGKILL) also finds
//   bugs, but only by luck; a crash point hits the same step on every run,
//   on every machine.
//
// HOW IT WORKS
//   The storage code calls crash_point("snapshot.before_rename") etc. at
//   each step where a crash leaves a distinct state on disk. Normally that
//   is a single relaxed atomic load that finds nothing armed. A test, in a
//   forked child process, arms one point:
//
//       fault::arm("snapshot.before_rename");        // crash on the 1st hit
//       fault::arm("wal.after_write", 41);           // crash on the 42nd hit
//
//   and the next matching hit ends the process at once with std::_Exit(77):
//   no destructors, no stream flushing, no unlocking. That is what a crash
//   looks like to the files: whatever write() calls completed are in the
//   OS page cache, nothing else is. The parent checks the child exited with
//   kCrashExitCode (so the point was really reached) and then recovers.
//
//   Some points simulate a TORN write instead of a clean stop: the code
//   writes only part of its bytes, then crashes ("wal.torn_write",
//   "snapshot.torn_write", "compact.torn_write"). Those use triggered()
//   directly, so the caller can do the partial write first.
//
//   What a process crash can't simulate is a POWER LOSS, where even data
//   that write() accepted can vanish or turn to zeros. Those states are
//   built directly by tests (truncated files, zero-filled tails).
//
// CRASH POINTS (where each one sits and what it leaves behind)
//   wal.torn_write          half of an append's bytes written
//   wal.after_write         append written, not yet synced, not acknowledged
//   wal.after_sync          append durable, not yet acknowledged
//   insert.after_log        insert logged, not applied to the index
//   snapshot.torn_write     temp snapshot file half written
//   snapshot.before_sync    temp file complete, not synced
//   snapshot.before_rename  temp file synced, not yet in place
//   snapshot.after_rename   new snapshot in place, directory not synced
//   checkpoint.after_snapshot  durable snapshot, log not yet compacted
//   compact.torn_write      new log file half written
//   compact.before_rename   new log complete and synced, old log still in place
//   compact.after_rename    new log in place, directory not synced
//
// SAFETY
//   Nothing is armed unless code calls arm(), which only tests do. The
//   points are compiled into every build so the tested code is the shipped
//   code; the cost when disarmed is one atomic load per point.
//
// STATUS
//   Used by tests/test_crash_recovery.cpp.

#pragma once

#include <cstdint>
#include <string>

namespace vecdb::fault {

// Exit status of a process ended by a crash point.
inline constexpr int kCrashExitCode = 77;

// Arms `point`: its (skip + 1)-th hit from now on triggers. Replaces any
// previously armed point. Call it in the process that should crash.
void arm(const std::string& point, std::uint64_t skip = 0);

// Disarms the current point, if any.
void disarm() noexcept;

// Records a hit of `point` and returns true if it is the hit that should
// trigger (after which nothing is armed). Use it where the caller needs to
// do something first, e.g. a partial write; otherwise use crash_point().
bool triggered(const char* point) noexcept;

// Ends the process immediately, like a crash (std::_Exit(kCrashExitCode)).
[[noreturn]] void crash() noexcept;

// The usual form: crash here if this point is armed and due.
inline void crash_point(const char* point) noexcept {
    if (triggered(point)) crash();
}

}  // namespace vecdb::fault
