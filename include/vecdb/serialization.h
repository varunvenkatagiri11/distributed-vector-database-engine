// =============================================================================
// serialization.h: versioned binary record format for vectors on disk
// =============================================================================
//
// PURPOSE
//   Turns vector operations ("insert vector v with ID 42", "delete ID 7") into
//   bytes that can be written to a file and read back EXACTLY, on any machine,
//   even after a crash cut a write short. It is the on-disk language of the
//   engine: the write-ahead log (storage.h) uses it today; snapshots and
//   replication between nodes will use it later.
//
// HOW C++ WRITES BINARY FILES (and why this format does it the careful way)
//   * std::ofstream opened with std::ios::binary writes bytes verbatim. In
//     text mode some platforms would translate '\n' (0x0A) into "\r\n" and
//     corrupt any binary value that happens to contain that byte.
//   * out.write(ptr, n) copies n raw bytes from memory. Writing a struct or a
//     number that way (write(&x, sizeof x)) dumps its in-memory layout, which
//     depends on the machine:
//       - ENDIANNESS: the uint32 0x01020304 is stored as 04 03 02 01 on x86
//         and ARM (little-endian) but 01 02 03 04 on big-endian CPUs;
//       - PADDING: compilers insert invisible gap bytes inside structs, with
//         unspecified contents, and different compilers pad differently.
//     So this format never writes structs. Every number is encoded byte by
//     byte with shifts into a fixed LITTLE-ENDIAN order, which gives the same
//     bytes on every CPU and compiler.
//   * Floats are stored as their exact 32-bit IEEE-754 pattern (std::bit_cast
//     to uint32), never as text: every value, including -0.0, infinities,
//     NaN payloads and denormals, round-trips bit for bit.
//
// RECORD FORMAT, VERSION 1 (all integers little-endian)
//
//   offset  size  field
//   ------  ----  -----------------------------------------------------------
//        0     4  magic        "VREC" (bytes 56 52 45 43): marks a record start
//        4     2  version      format version, currently 1
//        6     1  type         1 = Insert, 2 = Delete
//        7     1  flags        reserved, must be 0
//        8     4  payload_len  number of payload bytes that follow (N)
//       12     N  payload      depends on type (below)
//     12+N     4  crc32        CRC-32 (IEEE) of bytes [0, 12+N): header + payload
//
//   Insert payload: id u64 | dim u32 | dim x f32      (N = 12 + 4 * dim)
//   Delete payload: id u64                            (N = 8)
//   LogStart payload: log_id u64 | base_lsn u64       (N = 16)
//
//   LogStart (type 3) is the first record of every write-ahead log created
//   since log compaction was added (storage.h). It names the log (a random
//   log_id) and says which log sequence number its first data record has
//   (base_lsn), so positions stay meaningful after old records are removed.
//   Readers older than it reject type 3 as unknown: new logs are not
//   readable by older builds, but old logs are readable by new ones.
//
// WHY EACH FIELD EXISTS
//   magic        a reader can tell a record from garbage (e.g. a file that is
//                not ours, or a read that started at the wrong offset);
//   version      the format can change later: a new reader can still read
//                old files, and an old reader refuses new records with a
//                clear "unsupported version" error instead of misreading them;
//   flags        room for future options (e.g. compression) without a new
//                version; must be 0 today, so old readers notice if set;
//   payload_len  a reader knows where the record ends before parsing it, and
//                can tell a record cut short by a crash ("truncated") apart
//                from a damaged one ("corrupt");
//   crc32        detects damaged bytes (disk errors, partial overwrites):
//                any single flipped bit, and almost any other damage, changes
//                the checksum.
//
// TRUNCATED vs CORRUPT
//   A crash while appending leaves a SHORT last record: a torn tail. That is
//   expected after a crash, and every complete record before it is still
//   valid, so readers report it separately (ReadResult::truncated_tail)
//   instead of failing. Anything else that doesn't parse (bad magic, unknown
//   version or type, checksum mismatch, impossible lengths) is CORRUPTION:
//   reading stops there and ReadResult::error says why.
//
// WHAT THIS LAYER DOES NOT DO
//   It does not validate vector CONTENTS (finite values, a particular
//   dimension): that is VectorStore's job when records are applied to an
//   index. Serialization stores exactly what it is given, bit for bit.

#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "vecdb/types.h"

namespace vecdb {

// ---- Format constants --------------------------------------------------------

inline constexpr std::uint32_t kRecordMagic = 0x43455256;  // "VREC" when stored little-endian
inline constexpr std::uint16_t kRecordVersion = 1;          // the version this code writes
inline constexpr std::size_t kRecordHeaderSize = 12;        // magic + version + type + flags + length
inline constexpr std::size_t kRecordChecksumSize = 4;       // trailing CRC-32
// Largest payload a reader accepts: 64 MiB (a 16-million-dimension vector).
// Protects against allocating gigabytes because of a corrupt length field.
inline constexpr std::uint32_t kMaxPayloadSize = 64u << 20;

enum class RecordType : std::uint8_t {
    Insert = 1,  // store `vector` under `id`
    Delete = 2,  // remove `id`; `vector` is empty
    LogStart = 3,  // write-ahead log header: `id` = log id, `lsn` = base LSN
};

// One logged operation.
struct Record {
    RecordType type = RecordType::Insert;
    VectorId id = 0;
    Vector vector;  // Insert only; empty for Delete and LogStart
    std::uint64_t lsn = 0;  // LogStart only: sequence number of the log's first data record

    // Bit-exact comparison: two floats are equal only if their bit patterns
    // are, so NaN == NaN here and -0.0 != +0.0. That is what "round-trips
    // exactly" means, and what the tests check.
    bool operator==(const Record& other) const;
};

// Convenience constructors.
Record insert_record(VectorId id, Vector v);
Record delete_record(VectorId id);
Record log_start_record(std::uint64_t log_id, std::uint64_t base_lsn);

// ---- Encoding ------------------------------------------------------------------

// Appends the encoded record to `out`. Throws std::invalid_argument for a
// record that cannot be represented: an Insert with an empty vector or a
// payload above kMaxPayloadSize, or a Delete/LogStart carrying a vector.
void encode_record(const Record& record, std::vector<std::uint8_t>& out);

// Same, returning a fresh buffer.
std::vector<std::uint8_t> encode_record(const Record& record);

// Number of bytes encode_record() produces for `record`.
std::size_t encoded_size(const Record& record);

// ---- Decoding ------------------------------------------------------------------

enum class DecodeStatus {
    Ok,         // a complete, valid record was decoded
    Truncated,  // the bytes end before the record does (torn tail after a crash)
    Corrupt,    // the bytes are not a valid record (see `error`)
};

struct DecodeResult {
    DecodeStatus status = DecodeStatus::Corrupt;
    Record record;          // valid only when status == Ok
    std::size_t size = 0;   // bytes the record occupied (when Ok)
    std::string error;      // human-readable reason (when Corrupt or Truncated)
};

// Decodes ONE record from the start of `bytes`. Never reads past the end of
// `bytes` and never throws on bad input: problems are reported in the result.
DecodeResult decode_record(std::span<const std::uint8_t> bytes);

// Result of decoding a whole buffer or file of back-to-back records.
struct ReadResult {
    std::vector<Record> records;  // every valid record, in order, up to the first problem
    std::size_t valid_bytes = 0;  // bytes covered by `records`: safe point to truncate/append
    bool truncated_tail = false;  // the data ended mid-record (normal after a crash)
    std::string error;            // non-empty if reading stopped at corruption

    // True if every byte was a valid record (no torn tail, no corruption).
    bool clean() const noexcept { return !truncated_tail && error.empty(); }
};

// Decodes records one after another until the data ends, a record is cut
// short, or corruption is found. Never throws on bad input.
ReadResult decode_records(std::span<const std::uint8_t> bytes);

// ---- Files ---------------------------------------------------------------------

// Writes `records` to `path`: replacing the file, or appending to it when
// `append` is true. Throws std::runtime_error if the file cannot be opened
// or written, and std::invalid_argument for an unencodable record (checked
// for ALL records before any byte is written).
void write_records(const std::string& path, std::span<const Record> records, bool append = false);

// Reads and decodes every record in `path` (see decode_records()).
// Throws std::runtime_error if the file cannot be opened or read; a missing
// or damaged file content is otherwise reported in the result.
ReadResult read_records(const std::string& path);

// ---- Checksum ------------------------------------------------------------------

// CRC-32 (IEEE 802.3 polynomial, as used by zip, PNG and Ethernet), so the
// checksums can be verified with standard tools (e.g. Python's zlib.crc32).
//
// Incremental, with the same convention as zlib: pass the CRC of the data so
// far as `previous` to continue it, so crc32(b, crc32(a)) == crc32(a + b).
// That lets a large file be checksummed piece by piece as it streams
// (snapshots), without holding it all in memory.
std::uint32_t crc32(std::span<const std::uint8_t> bytes, std::uint32_t previous = 0);

}  // namespace vecdb
