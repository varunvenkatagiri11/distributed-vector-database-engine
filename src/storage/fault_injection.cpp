// =============================================================================
// fault_injection.cpp: implementation of the crash points (see fault_injection.h)
// =============================================================================
//
// PURPOSE
//   Holds the one armed crash point and its countdown. The fast path, used
//   on every hit in normal operation, is a single relaxed atomic load of
//   `g_armed`; only when a point is armed does a hit take the mutex and
//   compare names.

#include "vecdb/fault_injection.h"

#include <atomic>
#include <cstdlib>  // std::_Exit
#include <cstring>
#include <mutex>

namespace vecdb::fault {

namespace {

std::atomic<bool> g_armed{false};  // fast check: is anything armed?
std::mutex g_mutex;                // guards the two fields below
std::string g_point;               // the armed point's name
std::uint64_t g_skip = 0;          // matching hits still to let through

}  // namespace

void arm(const std::string& point, std::uint64_t skip) {
    std::lock_guard lock(g_mutex);
    g_point = point;
    g_skip = skip;
    g_armed.store(true, std::memory_order_release);
}

void disarm() noexcept {
    std::lock_guard lock(g_mutex);
    g_armed.store(false, std::memory_order_release);
    g_point.clear();
}

bool triggered(const char* point) noexcept {
    if (!g_armed.load(std::memory_order_relaxed)) return false;  // the normal case
    std::lock_guard lock(g_mutex);
    if (!g_armed.load(std::memory_order_relaxed) || g_point != point) return false;
    if (g_skip > 0) {
        --g_skip;
        return false;
    }
    g_armed.store(false, std::memory_order_relaxed);  // fires once
    return true;
}

void crash() noexcept {
    // _Exit: no atexit handlers, no destructors, no stdio flushing. Open
    // descriptors are closed by the kernel (as in any crash), which also
    // releases flock()s.
    std::_Exit(kCrashExitCode);
}

}  // namespace vecdb::fault
