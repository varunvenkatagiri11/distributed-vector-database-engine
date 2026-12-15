// =============================================================================
// serialization.cpp: implementation of the record format (see serialization.h)
// =============================================================================
//
// PURPOSE
//   Encodes Records into the version-1 byte layout and decodes them back,
//   with every check needed to read untrusted or damaged bytes safely.
//
// CONTENTS
//   ByteWriter / ByteReader   little-endian primitives (u8..u64, f32)
//   crc32                     table-driven CRC-32 (IEEE)
//   encode_record             header + payload + checksum
//   decode_record             the inverse, classifying every failure as
//                             Truncated or Corrupt
//   decode_records            a whole buffer of back-to-back records
//   write_records / read_records   file wrappers
//
// SAFETY RULE FOR DECODING
//   Bytes from disk are untrusted. Every length is checked against the bytes
//   actually available BEFORE it is used, so a corrupt length can never make
//   the reader run past the buffer or allocate a huge vector.

#include "vecdb/serialization.h"

#include <array>
#include <bit>
#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>

namespace vecdb {

namespace {

// ---- Little-endian primitives -------------------------------------------------
// Each multi-byte value is split into bytes with shifts, lowest byte first.
// Shifts operate on VALUES, not on memory, so this produces the same bytes
// on little- and big-endian machines alike.

class ByteWriter {
public:
    explicit ByteWriter(std::vector<std::uint8_t>& out) : out_(out) {}

    void u8(std::uint8_t v) { out_.push_back(v); }
    void u16(std::uint16_t v) { put(v, 2); }
    void u32(std::uint32_t v) { put(v, 4); }
    void u64(std::uint64_t v) { put(v, 8); }
    // A float is written as its exact IEEE-754 bit pattern.
    void f32(float v) { u32(std::bit_cast<std::uint32_t>(v)); }

private:
    void put(std::uint64_t v, int bytes) {
        for (int i = 0; i < bytes; ++i) out_.push_back(static_cast<std::uint8_t>(v >> (8 * i)));
    }
    std::vector<std::uint8_t>& out_;
};

// Reads from a span the caller has ALREADY checked is long enough; the
// decoder checks lengths up front so the reader itself stays simple.
class ByteReader {
public:
    explicit ByteReader(std::span<const std::uint8_t> in) : in_(in) {}

    std::uint8_t u8() { return in_[pos_++]; }
    std::uint16_t u16() { return static_cast<std::uint16_t>(get(2)); }
    std::uint32_t u32() { return static_cast<std::uint32_t>(get(4)); }
    std::uint64_t u64() { return get(8); }
    float f32() { return std::bit_cast<float>(u32()); }

private:
    std::uint64_t get(int bytes) {
        std::uint64_t v = 0;
        for (int i = 0; i < bytes; ++i) v |= static_cast<std::uint64_t>(in_[pos_++]) << (8 * i);
        return v;
    }
    std::span<const std::uint8_t> in_;
    std::size_t pos_ = 0;
};

// ---- CRC-32 -----------------------------------------------------------------------
// The standard reflected CRC-32 with polynomial 0xEDB88320. The 256-entry
// table is computed once at compile time; each byte then costs one lookup.

constexpr std::array<std::uint32_t, 256> make_crc_table() {
    std::array<std::uint32_t, 256> table{};
    for (std::uint32_t i = 0; i < 256; ++i) {
        std::uint32_t c = i;
        for (int bit = 0; bit < 8; ++bit) c = (c & 1u) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
        table[i] = c;
    }
    return table;
}
constexpr auto kCrcTable = make_crc_table();

// ---- Payload sizes -------------------------------------------------------------------

constexpr std::size_t kInsertFixed = 8 + 4;  // id + dim, before the floats
constexpr std::size_t kDeletePayload = 8;    // id
constexpr std::size_t kLogStartPayload = 16; // log id + base LSN

// Payload size of `r`, or throws if the record cannot be encoded.
std::size_t payload_size(const Record& r) {
    switch (r.type) {
        case RecordType::Insert: {
            if (r.vector.empty()) {
                throw std::invalid_argument("encode_record: insert record needs a non-empty vector");
            }
            // Compare in a wide type first so a huge dimension cannot overflow.
            const std::uint64_t bytes = kInsertFixed + 4ull * r.vector.size();
            if (bytes > kMaxPayloadSize) {
                throw std::invalid_argument("encode_record: vector too large for one record");
            }
            return static_cast<std::size_t>(bytes);
        }
        case RecordType::Delete:
            if (!r.vector.empty()) {
                throw std::invalid_argument("encode_record: delete record must not carry a vector");
            }
            return kDeletePayload;
        case RecordType::LogStart:
            if (!r.vector.empty()) {
                throw std::invalid_argument("encode_record: log-start record must not carry a vector");
            }
            return kLogStartPayload;
    }
    throw std::invalid_argument("encode_record: unknown record type");
}

DecodeResult fail(DecodeStatus status, std::string why) {
    DecodeResult r;
    r.status = status;
    r.error = std::move(why);
    return r;
}

}  // namespace

// =============================================================================
// Record helpers
// =============================================================================

bool Record::operator==(const Record& other) const {
    if (type != other.type || id != other.id || lsn != other.lsn || vector.size() != other.vector.size()) return false;
    // Compare bit patterns, not float values (see the header).
    return vector.empty() ||
           std::memcmp(vector.data(), other.vector.data(), vector.size() * sizeof(float)) == 0;
}

Record insert_record(VectorId id, Vector v) { return {RecordType::Insert, id, std::move(v)}; }
Record delete_record(VectorId id) { return {RecordType::Delete, id, {}}; }
Record log_start_record(std::uint64_t log_id, std::uint64_t base_lsn) {
    return {RecordType::LogStart, log_id, {}, base_lsn};
}

std::uint32_t crc32(std::span<const std::uint8_t> bytes, std::uint32_t previous) {
    // The final XOR is undone first, so continuing from `previous` is the
    // same as never having stopped.
    std::uint32_t c = previous ^ 0xFFFFFFFFu;
    for (std::uint8_t b : bytes) c = kCrcTable[(c ^ b) & 0xFFu] ^ (c >> 8);
    return c ^ 0xFFFFFFFFu;
}

// =============================================================================
// Encoding
// =============================================================================

std::size_t encoded_size(const Record& record) {
    return kRecordHeaderSize + payload_size(record) + kRecordChecksumSize;
}

void encode_record(const Record& record, std::vector<std::uint8_t>& out) {
    // Validate (and size) before touching `out`, so a bad record leaves the
    // caller's buffer unchanged.
    const std::size_t payload = payload_size(record);
    const std::size_t start = out.size();
    out.reserve(start + kRecordHeaderSize + payload + kRecordChecksumSize);

    ByteWriter w(out);
    // Header.
    w.u32(kRecordMagic);
    w.u16(kRecordVersion);
    w.u8(static_cast<std::uint8_t>(record.type));
    w.u8(0);  // flags: none defined in version 1
    w.u32(static_cast<std::uint32_t>(payload));
    // Payload.
    w.u64(record.id);
    if (record.type == RecordType::LogStart) w.u64(record.lsn);
    if (record.type == RecordType::Insert) {
        w.u32(static_cast<std::uint32_t>(record.vector.size()));
        for (float x : record.vector) w.f32(x);
    }
    // Checksum over everything this record wrote so far: header + payload.
    w.u32(crc32(std::span<const std::uint8_t>(out).subspan(start)));
}

std::vector<std::uint8_t> encode_record(const Record& record) {
    std::vector<std::uint8_t> out;
    encode_record(record, out);
    return out;
}

// =============================================================================
// Decoding
// =============================================================================

DecodeResult decode_record(std::span<const std::uint8_t> bytes) {
    // ---- 1. Header ------------------------------------------------------------
    // Fewer bytes than a header: the record was cut short (or the data ended).
    if (bytes.size() < kRecordHeaderSize) {
        return fail(DecodeStatus::Truncated, "incomplete record header (" +
                                                 std::to_string(bytes.size()) + " of " +
                                                 std::to_string(kRecordHeaderSize) + " bytes)");
    }
    ByteReader header(bytes.first(kRecordHeaderSize));
    const std::uint32_t magic = header.u32();
    const std::uint16_t version = header.u16();
    const std::uint8_t type = header.u8();
    const std::uint8_t flags = header.u8();
    const std::uint32_t payload_len = header.u32();

    // Checked in this order so the error names the most basic problem.
    if (magic != kRecordMagic) return fail(DecodeStatus::Corrupt, "bad magic: not a record");
    if (version != kRecordVersion) {
        return fail(DecodeStatus::Corrupt, "unsupported record version " + std::to_string(version) +
                                               " (this reader supports " +
                                               std::to_string(kRecordVersion) + ")");
    }
    if (flags != 0) return fail(DecodeStatus::Corrupt, "unknown flags " + std::to_string(flags));
    if (payload_len > kMaxPayloadSize) {
        return fail(DecodeStatus::Corrupt, "payload length " + std::to_string(payload_len) +
                                               " exceeds the maximum");
    }

    // ---- 2. Whole record present? ------------------------------------------------
    // payload_len is bounded above, so this sum cannot overflow.
    const std::size_t total = kRecordHeaderSize + payload_len + kRecordChecksumSize;
    if (bytes.size() < total) {
        return fail(DecodeStatus::Truncated, "record cut short (" + std::to_string(bytes.size()) +
                                                 " of " + std::to_string(total) + " bytes)");
    }

    // ---- 3. Checksum, before trusting any payload byte ------------------------
    const auto covered = bytes.first(kRecordHeaderSize + payload_len);
    const std::uint32_t stored = ByteReader(bytes.subspan(covered.size(), 4)).u32();
    if (crc32(covered) != stored) return fail(DecodeStatus::Corrupt, "checksum mismatch");

    // ---- 4. Payload --------------------------------------------------------------
    ByteReader p(bytes.subspan(kRecordHeaderSize, payload_len));
    DecodeResult result;
    switch (static_cast<RecordType>(type)) {
        case RecordType::Insert: {
            if (payload_len < kInsertFixed) return fail(DecodeStatus::Corrupt, "insert payload too short");
            result.record.type = RecordType::Insert;
            result.record.id = p.u64();
            const std::uint32_t dim = p.u32();
            // The dimension must account for exactly the remaining bytes.
            if (dim == 0 || kInsertFixed + 4ull * dim != payload_len) {
                return fail(DecodeStatus::Corrupt, "insert dimension " + std::to_string(dim) +
                                                       " does not match payload length");
            }
            result.record.vector.resize(dim);
            for (float& x : result.record.vector) x = p.f32();
            break;
        }
        case RecordType::Delete:
            if (payload_len != kDeletePayload) {
                return fail(DecodeStatus::Corrupt, "delete payload must be 8 bytes");
            }
            result.record.type = RecordType::Delete;
            result.record.id = p.u64();
            break;
        case RecordType::LogStart:
            if (payload_len != kLogStartPayload) {
                return fail(DecodeStatus::Corrupt, "log-start payload must be 16 bytes");
            }
            result.record.type = RecordType::LogStart;
            result.record.id = p.u64();
            result.record.lsn = p.u64();
            break;
        default:
            return fail(DecodeStatus::Corrupt, "unknown record type " + std::to_string(type));
    }
    result.status = DecodeStatus::Ok;
    result.size = total;
    return result;
}

ReadResult decode_records(std::span<const std::uint8_t> bytes) {
    ReadResult out;
    while (out.valid_bytes < bytes.size()) {
        DecodeResult r = decode_record(bytes.subspan(out.valid_bytes));
        if (r.status == DecodeStatus::Truncated) {
            out.truncated_tail = true;  // expected after a crash mid-append
            break;
        }
        if (r.status == DecodeStatus::Corrupt) {
            // Without a trustworthy length there is no safe way to find the
            // next record boundary, so stop here.
            out.error = r.error + " at byte " + std::to_string(out.valid_bytes);
            break;
        }
        out.valid_bytes += r.size;
        out.records.push_back(std::move(r.record));
    }
    return out;
}

// =============================================================================
// Files
// =============================================================================

void write_records(const std::string& path, std::span<const Record> records, bool append) {
    // Encode everything first: an invalid record throws before the file is
    // opened, so a bad batch never leaves half its records on disk.
    std::vector<std::uint8_t> bytes;
    for (const Record& r : records) encode_record(r, bytes);

    // Binary mode: bytes go to disk exactly as encoded (see the header).
    std::ofstream out(path, std::ios::binary | (append ? std::ios::app : std::ios::trunc));
    if (!out) throw std::runtime_error("write_records: cannot open " + path);
    out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    out.flush();
    if (!out) throw std::runtime_error("write_records: write failed for " + path);
}

ReadResult read_records(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("read_records: cannot open " + path);
    // Read the whole file into memory, then decode from the buffer.
    std::vector<std::uint8_t> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (in.bad()) throw std::runtime_error("read_records: read failed for " + path);
    return decode_records(bytes);
}

}  // namespace vecdb
