// =============================================================================
// snapshot.cpp: implementation of snapshot.h
// =============================================================================
//
// PURPOSE
//   Streams a collection to a snapshot file with the atomic-write protocol,
//   and reads one back with every check needed to trust it.
//
// CONTENTS
//   encoding helpers      little-endian puts/gets, metric <-> byte
//   FileWriter            buffered POSIX writer with a running CRC-32
//   write_snapshot        temp file -> sync -> close -> rename -> sync dir
//   read_header / read_snapshot / read_snapshot_info

#include "vecdb/snapshot.h"

#include <fcntl.h>
#include <unistd.h>

#include <array>
#include <bit>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>

#include "vecdb/fault_injection.h"  // crash points for crash-recovery tests
#include "vecdb/serialization.h"  // crc32

namespace vecdb {

namespace {

// ---- Little-endian encoding (byte by byte: same file on every CPU) ------------

void put(std::vector<std::uint8_t>& out, std::uint64_t v, int bytes) {
    for (int i = 0; i < bytes; ++i) out.push_back(static_cast<std::uint8_t>(v >> (8 * i)));
}

std::uint64_t get(const std::uint8_t* p, int bytes) {
    std::uint64_t v = 0;
    for (int i = 0; i < bytes; ++i) v |= static_cast<std::uint64_t>(p[i]) << (8 * i);
    return v;
}

// Explicit codes, so reordering the Metric enum can never change the format.
std::uint8_t metric_code(Metric m) {
    switch (m) {
        case Metric::L2: return 0;
        case Metric::InnerProduct: return 1;
        case Metric::Cosine: return 2;
    }
    throw std::invalid_argument("snapshot: unknown metric");
}

bool metric_from_code(std::uint8_t code, Metric& out) {
    switch (code) {
        case 0: out = Metric::L2; return true;
        case 1: out = Metric::InnerProduct; return true;
        case 2: out = Metric::Cosine; return true;
        default: return false;
    }
}

std::size_t row_bytes(std::size_t dim) { return 8 + 4 * dim; }

std::runtime_error io_error(const std::string& what, const std::string& path, int err) {
    return std::runtime_error("snapshot: " + what + " " + path + ": " + std::strerror(err));
}

std::runtime_error corrupt(const std::string& path, const std::string& why) {
    return std::runtime_error("snapshot: " + path + " is corrupt (" + why + ")");
}

// ---- Buffered writer with a running checksum -----------------------------------
// Collects bytes in a 1 MiB buffer and writes it out with write(), handling
// short writes and EINTR, while updating the CRC of everything written.
class FileWriter {
public:
    FileWriter(int fd, std::string path) : fd_(fd), path_(std::move(path)) { buf_.reserve(kBufferSize); }

    std::vector<std::uint8_t>& buffer() { return buf_; }

    // Writes the buffer if it is (nearly) full.
    void maybe_flush() {
        if (buf_.size() >= kBufferSize) flush();
    }

    void flush() {
        crc_ = crc32(buf_, crc_);
        std::size_t done = 0;
        while (done < buf_.size()) {
            const ssize_t n = ::write(fd_, buf_.data() + done, buf_.size() - done);
            if (n < 0) {
                if (errno == EINTR) continue;
                throw io_error("write failed for", path_, errno);
            }
            done += static_cast<std::size_t>(n);
        }
        buf_.clear();
    }

    // Flushes the data, then appends the CRC of everything written.
    void finish() {
        flush();
        put(buf_, crc_, 4);
        std::size_t done = 0;
        while (done < buf_.size()) {
            const ssize_t n = ::write(fd_, buf_.data() + done, buf_.size() - done);
            if (n < 0) {
                if (errno == EINTR) continue;
                throw io_error("write failed for", path_, errno);
            }
            done += static_cast<std::size_t>(n);
        }
        buf_.clear();
    }

private:
    static constexpr std::size_t kBufferSize = 1 << 20;
    int fd_;
    std::string path_;
    std::vector<std::uint8_t> buf_;
    std::uint32_t crc_ = 0;
};

// ---- Header ------------------------------------------------------------------------

void encode_header(std::vector<std::uint8_t>& out, const HNSWParams& p, std::uint64_t wal_lsn,
                   std::uint64_t log_id, std::uint64_t count) {
    put(out, kSnapshotMagic, 4);
    put(out, kSnapshotVersion, 2);
    put(out, 0, 2);  // flags
    put(out, p.dim, 4);
    put(out, metric_code(p.metric), 1);
    put(out, p.M, 8);
    put(out, p.M0, 8);
    put(out, p.ef_construction, 8);
    put(out, p.ef_search, 8);
    put(out, static_cast<std::uint32_t>(p.max_level), 4);
    put(out, p.seed, 8);
    put(out, std::bit_cast<std::uint64_t>(p.prune_alpha), 8);
    put(out, wal_lsn, 8);
    put(out, log_id, 8);
    put(out, count, 8);
}

// Decodes and checks the header against the actual file size. Every field
// that sizes something is validated here, before anything is allocated.
SnapshotInfo decode_header(const std::uint8_t* h, std::uint64_t file_size, const std::string& path) {
    if (get(h, 4) != kSnapshotMagic) throw corrupt(path, "bad magic: not a snapshot");
    const auto version = static_cast<std::uint16_t>(get(h + 4, 2));
    if (version == 1) {
        throw std::runtime_error("snapshot: " + path + " is version 1, written before log compaction; its log "
                                 "position can't be trusted. Delete it: the next start rebuilds from the log");
    }
    if (version != kSnapshotVersion) {
        throw std::runtime_error("snapshot: " + path + " has unsupported version " + std::to_string(version) +
                                 " (this reader supports " + std::to_string(kSnapshotVersion) + ")");
    }
    if (get(h + 6, 2) != 0) throw corrupt(path, "unknown flags");

    SnapshotInfo info;
    HNSWParams& p = info.params;
    p.dim = static_cast<std::size_t>(get(h + 8, 4));
    if (!metric_from_code(h[12], p.metric)) throw corrupt(path, "unknown metric " + std::to_string(h[12]));
    p.M = static_cast<std::size_t>(get(h + 13, 8));
    p.M0 = static_cast<std::size_t>(get(h + 21, 8));
    p.ef_construction = static_cast<std::size_t>(get(h + 29, 8));
    p.ef_search = static_cast<std::size_t>(get(h + 37, 8));
    p.max_level = static_cast<int>(static_cast<std::int32_t>(get(h + 45, 4)));
    p.seed = get(h + 49, 8);
    p.prune_alpha = std::bit_cast<double>(get(h + 57, 8));
    info.wal_lsn = get(h + 65, 8);
    info.log_id = get(h + 73, 8);
    info.vectors = get(h + 81, 8);
    info.file_bytes = file_size;

    if (p.dim == 0) throw corrupt(path, "dimension 0");
    // The size check: header + count rows + CRC must be EXACTLY the file
    // size. Divide instead of multiplying so a huge count can't overflow.
    const std::uint64_t body = file_size - kSnapshotHeaderSize - 4;  // caller ensured file_size >= header + 4
    const std::uint64_t rb = row_bytes(p.dim);
    if (info.vectors > body / rb || info.vectors * rb != body) {
        throw corrupt(path, "file size " + std::to_string(file_size) + " does not match " +
                                std::to_string(info.vectors) + " vectors of dimension " + std::to_string(p.dim) +
                                " (truncated or extended)");
    }
    return info;
}

// Opens `path` and reads its header. Leaves `in` positioned after it.
SnapshotInfo open_and_read_header(const std::string& path, std::ifstream& in, std::uint32_t& crc) {
    std::error_code ec;
    const std::uint64_t size = std::filesystem::file_size(path, ec);
    if (ec) throw std::runtime_error("snapshot: cannot read " + path + ": " + ec.message());
    in.open(path, std::ios::binary);
    if (!in) throw std::runtime_error("snapshot: cannot open " + path);
    if (size < kSnapshotHeaderSize + 4) throw corrupt(path, "file too short (" + std::to_string(size) + " bytes)");

    std::array<std::uint8_t, kSnapshotHeaderSize> h{};
    if (!in.read(reinterpret_cast<char*>(h.data()), static_cast<std::streamsize>(h.size()))) {
        throw std::runtime_error("snapshot: read failed for " + path);
    }
    crc = crc32(h);
    return decode_header(h.data(), size, path);
}

}  // namespace

// =============================================================================
// Writing
// =============================================================================

SnapshotInfo write_snapshot(const std::string& path, const HNSWParams& params, const VectorStore& store,
                            std::uint64_t wal_lsn, std::uint64_t log_id, SyncMode sync) {
    if (params.dim != store.dim() || params.metric != store.metric()) {
        throw std::invalid_argument("write_snapshot: params do not match the store (dim or metric)");
    }
    const std::string tmp = snapshot_temp_path(path);

    // ---- 1. Write everything to the temporary file --------------------------------
    // O_TRUNC: a stray .tmp from an earlier crash is simply overwritten.
    const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0) throw io_error("cannot create", tmp, errno);
    bool fd_open = true;
    try {
        FileWriter w(fd, tmp);
        encode_header(w.buffer(), params, wal_lsn, log_id, store.size());
        for (std::size_t r = 0; r < store.size(); ++r) {
            put(w.buffer(), store.id_at(r), 8);
            for (float x : store.row(r)) put(w.buffer(), std::bit_cast<std::uint32_t>(x), 4);
            w.maybe_flush();
            // Crash-recovery tests: crash with the temp file half written.
            if (r == store.size() / 2 && fault::triggered("snapshot.torn_write")) {
                w.flush();
                fault::crash();
            }
        }
        w.finish();
        fault::crash_point("snapshot.before_sync");  // temp file complete, not synced

        // ---- 2. Its contents must be on disk BEFORE the rename publishes it -----
        // Otherwise a power loss could leave the new name pointing at a file
        // whose data never made it.
        if (const int err = sync_fd(fd, sync)) throw io_error("cannot sync", tmp, err);

        // ---- 3. Close (close can report a deferred write error) -----------------
        fd_open = false;
        if (::close(fd) != 0) throw io_error("cannot close", tmp, errno);

        // ---- 4. Atomically replace the old snapshot ------------------------------
        fault::crash_point("snapshot.before_rename");  // temp synced, old snapshot still in place
        if (std::rename(tmp.c_str(), path.c_str()) != 0) throw io_error("cannot rename into place", path, errno);
        fault::crash_point("snapshot.after_rename");   // new snapshot in place, directory not synced
    } catch (...) {
        if (fd_open) ::close(fd);
        ::unlink(tmp.c_str());  // the old snapshot (if any) is untouched
        throw;
    }

    // ---- 5. Make the rename durable --------------------------------------------------
    // The new snapshot is already in place; if this fails it may revert to the
    // old one after a power loss, which is still a consistent state.
    if (sync != SyncMode::None) sync_parent_directory(path);

    SnapshotInfo info;
    info.params = params;
    info.wal_lsn = wal_lsn;
    info.log_id = log_id;
    info.vectors = store.size();
    info.file_bytes = kSnapshotHeaderSize + store.size() * row_bytes(store.dim()) + 4;
    return info;
}

// =============================================================================
// Reading
// =============================================================================

SnapshotInfo read_snapshot_info(const std::string& path) {
    std::ifstream in;
    std::uint32_t crc = 0;
    return open_and_read_header(path, in, crc);
}

SnapshotData read_snapshot(const std::string& path) {
    std::ifstream in;
    std::uint32_t crc = 0;
    SnapshotData data;
    data.info = open_and_read_header(path, in, crc);
    const std::size_t dim = data.info.params.dim;
    const std::size_t n = static_cast<std::size_t>(data.info.vectors);

    // Safe to allocate: the size check proved the file really holds n rows.
    data.ids.resize(n);
    data.values.resize(n * dim);

    // ---- Rows, in chunks, updating the checksum as we go ------------------------------
    const std::size_t rb = row_bytes(dim);
    const std::size_t rows_per_chunk = std::max<std::size_t>(1, (1u << 20) / rb);
    std::vector<std::uint8_t> chunk;
    for (std::size_t first = 0; first < n; first += rows_per_chunk) {
        const std::size_t rows = std::min(rows_per_chunk, n - first);
        chunk.resize(rows * rb);
        if (!in.read(reinterpret_cast<char*>(chunk.data()), static_cast<std::streamsize>(chunk.size()))) {
            throw std::runtime_error("snapshot: read failed for " + path);
        }
        crc = crc32(chunk, crc);
        const std::uint8_t* p = chunk.data();
        for (std::size_t r = first; r < first + rows; ++r) {
            data.ids[r] = get(p, 8);
            p += 8;
            float* out = data.values.data() + r * dim;
            for (std::size_t j = 0; j < dim; ++j, p += 4) {
                out[j] = std::bit_cast<float>(static_cast<std::uint32_t>(get(p, 4)));
            }
        }
    }

    // ---- Checksum: only now is anything trusted ----------------------------------------
    std::array<std::uint8_t, 4> stored{};
    if (!in.read(reinterpret_cast<char*>(stored.data()), 4)) throw std::runtime_error("snapshot: read failed for " + path);
    if (get(stored.data(), 4) != crc) throw corrupt(path, "checksum mismatch");
    return data;
}

}  // namespace vecdb
