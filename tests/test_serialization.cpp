// =============================================================================
// test_serialization.cpp: tests for the binary record format and the WAL
// =============================================================================
//
// PURPOSE
//   Proves that what is written is exactly what is read back, and that
//   damaged or cut-short data is recognized instead of misread:
//     1. FORMAT       golden bytes computed independently (Python's struct +
//                     zlib.crc32) pin the exact layout, so it cannot change
//                     by accident: same bytes on every machine.
//     2. ROUND-TRIP   bit-exact for every ID and float value, including
//                     -0.0, infinities, NaN payloads and denormals; records
//                     and whole files of 10,000 vectors.
//     3. DAMAGE       every truncation point is reported as a torn tail with
//                     all earlier records intact; every single flipped bit is
//                     caught; bad magic, versions, types, flags and lengths
//                     are rejected with a clear reason.
//     4. WAL          the write-ahead log appends and reads the same records.
//
// Runs under AddressSanitizer in CI, which also proves the decoder never
// reads outside the buffer it is given, whatever the input.

#include <gtest/gtest.h>

#include <bit>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "vecdb/portable_random.h"
#include "vecdb/serialization.h"
#include "vecdb/storage.h"

using namespace vecdb;
using Bytes = std::vector<std::uint8_t>;

namespace {

// A fresh, empty file path inside the system temp directory, removed when
// the guard goes out of scope.
struct TempFile {
    std::filesystem::path path;
    explicit TempFile(const std::string& name)
        : path(std::filesystem::temp_directory_path() /
               ("vecdb_test_" + name + "_" + std::to_string(::testing::UnitTest::GetInstance()->random_seed()) + ".bin")) {
        std::filesystem::remove(path);
    }
    ~TempFile() { std::filesystem::remove(path); }
    std::string str() const { return path.string(); }
};

Bytes encode_all(const std::vector<Record>& records) {
    Bytes out;
    for (const auto& r : records) encode_record(r, out);
    return out;
}

// Floats chosen to break any encoding that isn't bit-exact.
std::vector<float> tricky_floats() {
    using L = std::numeric_limits<float>;
    return {0.f,          -0.f,          1.f,           -2.5f,         L::max(),  L::lowest(),
            L::min(),     L::denorm_min(), -L::denorm_min(), L::infinity(), -L::infinity(),
            L::epsilon(), 3.14159265f,
            std::bit_cast<float>(0x7FC00001u),   // quiet NaN with a payload
            std::bit_cast<float>(0xFFA12345u)};  // negative NaN with another payload
}

}  // namespace

// =============================================================================
// 1. Exact format (golden bytes)
// =============================================================================

TEST(SerializationFormat, Crc32MatchesTheStandardCheckValue) {
    // "123456789" -> 0xCBF43926 is the published check value of CRC-32/IEEE.
    const std::string s = "123456789";
    EXPECT_EQ(crc32(std::span(reinterpret_cast<const std::uint8_t*>(s.data()), s.size())), 0xCBF43926u);
}

TEST(SerializationFormat, DeleteRecordGoldenBytes) {
    // Bytes computed independently in Python: struct.pack("<...") + zlib.crc32.
    const Bytes expected = {
        0x56, 0x52, 0x45, 0x43,                          // magic "VREC"
        0x01, 0x00,                                      // version 1
        0x02,                                            // type Delete
        0x00,                                            // flags
        0x08, 0x00, 0x00, 0x00,                          // payload length 8
        0x08, 0x07, 0x06, 0x05, 0x04, 0x03, 0x02, 0x01,  // id 0x0102030405060708, little-endian
        0xC1, 0xE2, 0x79, 0xAD,                          // CRC-32
    };
    const Record r = delete_record(0x0102030405060708ull);
    EXPECT_EQ(encode_record(r), expected);
    EXPECT_EQ(encoded_size(r), expected.size());
}

TEST(SerializationFormat, InsertRecordGoldenBytes) {
    const Bytes expected = {
        0x56, 0x52, 0x45, 0x43, 0x01, 0x00, 0x01, 0x00,  // magic, version 1, type Insert, flags
        0x14, 0x00, 0x00, 0x00,                          // payload length 20 = 8 + 4 + 2*4
        0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,  // id 1
        0x02, 0x00, 0x00, 0x00,                          // dim 2
        0x00, 0x00, 0x80, 0x3F,                          // 1.0f  = 0x3F800000
        0x00, 0x00, 0x20, 0xC0,                          // -2.5f = 0xC0200000
        0xD9, 0xFD, 0xF3, 0x88,                          // CRC-32
    };
    EXPECT_EQ(encode_record(insert_record(1, {1.f, -2.5f})), expected);
}

// =============================================================================
// 2. Round-trips
// =============================================================================

TEST(SerializationRoundTrip, ExtremeIdsAndBothTypes) {
    for (VectorId id : {VectorId{0}, VectorId{1}, VectorId{0x8000000000000000ull},
                        std::numeric_limits<VectorId>::max()}) {
        for (const Record& r : {insert_record(id, {1.f, 2.f, 3.f}), delete_record(id)}) {
            const Bytes bytes = encode_record(r);
            const DecodeResult d = decode_record(bytes);
            ASSERT_EQ(d.status, DecodeStatus::Ok) << d.error;
            EXPECT_EQ(d.record, r);
            EXPECT_EQ(d.size, bytes.size());
        }
    }
}

TEST(SerializationRoundTrip, EveryFloatBitPatternSurvives) {
    // Bit-exact, not just value-equal: -0.0 stays -0.0 and each NaN keeps
    // its payload bits.
    const Record r = insert_record(7, tricky_floats());
    const DecodeResult d = decode_record(encode_record(r));
    ASSERT_EQ(d.status, DecodeStatus::Ok) << d.error;
    ASSERT_EQ(d.record.vector.size(), r.vector.size());
    for (std::size_t i = 0; i < r.vector.size(); ++i) {
        EXPECT_EQ(std::bit_cast<std::uint32_t>(d.record.vector[i]),
                  std::bit_cast<std::uint32_t>(r.vector[i]))
            << "value " << i;
    }
}

TEST(SerializationRoundTrip, RandomFloatBitsAcrossDimensions) {
    // Random 32-bit patterns (any float at all, NaNs included) in vectors of
    // typical and awkward sizes.
    std::mt19937 rng(77);
    for (std::size_t dim : {1u, 2u, 3u, 127u, 128u, 1536u, 4096u}) {
        Vector v(dim);
        for (auto& x : v) x = std::bit_cast<float>(static_cast<std::uint32_t>(rng()));
        const Record r = insert_record(dim, v);
        const DecodeResult d = decode_record(encode_record(r));
        ASSERT_EQ(d.status, DecodeStatus::Ok) << "dim " << dim << ": " << d.error;
        EXPECT_EQ(d.record, r) << "dim " << dim;
    }
}

TEST(SerializationRoundTrip, ManyRecordsBackToBack) {
    std::mt19937 rng(5);
    PortableNormal<float> coord;
    std::vector<Record> records;
    for (VectorId id = 0; id < 500; ++id) {
        if (id % 7 == 3) {
            records.push_back(delete_record(id - 1));
        } else {
            Vector v(1 + id % 40);
            for (auto& x : v) x = coord(rng);
            records.push_back(insert_record(id * 1'000'003ull, v));
        }
    }
    const Bytes bytes = encode_all(records);
    const ReadResult r = decode_records(bytes);
    EXPECT_TRUE(r.clean()) << r.error;
    EXPECT_EQ(r.valid_bytes, bytes.size());
    EXPECT_EQ(r.records, records);
}

TEST(SerializationRoundTrip, EmptyInputHasNoRecords) {
    const ReadResult r = decode_records({});
    EXPECT_TRUE(r.clean());
    EXPECT_TRUE(r.records.empty());
    EXPECT_EQ(r.valid_bytes, 0u);
}

TEST(SerializationFiles, TenThousandVectorsRoundTripThroughAFile) {
    TempFile file("10k");
    std::mt19937 rng(11);
    PortableNormal<float> coord;
    std::vector<Record> records;
    for (VectorId id = 0; id < 10'000; ++id) {
        Vector v(128);
        for (auto& x : v) x = coord(rng);
        records.push_back(insert_record(id, std::move(v)));
    }
    write_records(file.str(), records);

    // File size is exactly the sum of the record sizes: no padding, no header.
    EXPECT_EQ(std::filesystem::file_size(file.path), 10'000u * (12 + 8 + 4 + 128 * 4 + 4));
    const ReadResult r = read_records(file.str());
    EXPECT_TRUE(r.clean()) << r.error;
    EXPECT_EQ(r.records, records);
}

TEST(SerializationFiles, AppendKeepsEarlierRecordsAndTruncateReplacesThem) {
    TempFile file("append");
    const std::vector<Record> first = {insert_record(1, {1.f}), delete_record(9)};
    const std::vector<Record> second = {insert_record(2, {2.f, 3.f})};

    write_records(file.str(), first);
    write_records(file.str(), second, /*append=*/true);
    std::vector<Record> both = first;
    both.insert(both.end(), second.begin(), second.end());
    EXPECT_EQ(read_records(file.str()).records, both);

    write_records(file.str(), second);  // default: replace the file
    EXPECT_EQ(read_records(file.str()).records, second);
}

TEST(SerializationFiles, InvalidBatchWritesNothing) {
    // All records are encoded before the file is opened, so one bad record
    // means none of the batch reaches disk.
    TempFile file("invalid");
    write_records(file.str(), std::vector<Record>{insert_record(1, {1.f})});
    const std::vector<Record> batch = {insert_record(2, {2.f}), insert_record(3, {})};
    EXPECT_THROW(write_records(file.str(), batch, /*append=*/true), std::invalid_argument);
    EXPECT_EQ(read_records(file.str()).records.size(), 1u);
}

TEST(SerializationFiles, MissingFileThrows) {
    EXPECT_THROW(read_records("/nonexistent/dir/vecdb.bin"), std::runtime_error);
    EXPECT_THROW(write_records("/nonexistent/dir/vecdb.bin", std::vector<Record>{delete_record(1)}),
                 std::runtime_error);
}

// =============================================================================
// 3. Damaged data
// =============================================================================

TEST(SerializationDamage, EveryTruncationPointIsATornTail) {
    // Simulate a crash at every possible byte while the THIRD record was
    // being written: the first two must always survive, and the cut must be
    // reported as a torn tail, never as corruption or as a bogus record.
    const std::vector<Record> records = {insert_record(1, {1.f, 2.f}), delete_record(1),
                                         insert_record(2, {3.f, 4.f, 5.f})};
    const Bytes all = encode_all(records);
    const std::size_t third_start = all.size() - encoded_size(records[2]);
    for (std::size_t cut = third_start + 1; cut < all.size(); ++cut) {
        const ReadResult r = decode_records(std::span(all).first(cut));
        EXPECT_TRUE(r.truncated_tail) << "cut at " << cut;
        EXPECT_TRUE(r.error.empty()) << "cut at " << cut << ": " << r.error;
        ASSERT_EQ(r.records.size(), 2u) << "cut at " << cut;
        EXPECT_EQ(r.valid_bytes, third_start);
    }
}

TEST(SerializationDamage, EverySingleBitFlipIsDetected) {
    // Flip each of the record's bits in turn. Each flip must be rejected (or,
    // for a flip in the length field that makes the record look longer than
    // the data, reported as truncated): never decoded as a valid record.
    const Bytes good = encode_record(insert_record(42, {1.f, -2.f, 3.5f}));
    for (std::size_t byte = 0; byte < good.size(); ++byte) {
        for (int bit = 0; bit < 8; ++bit) {
            Bytes bad = good;
            bad[byte] ^= static_cast<std::uint8_t>(1u << bit);
            const DecodeResult d = decode_record(bad);
            EXPECT_NE(d.status, DecodeStatus::Ok) << "byte " << byte << " bit " << bit;
        }
    }
}

TEST(SerializationDamage, CorruptionStopsReadingButKeepsEarlierRecords) {
    const std::vector<Record> records = {insert_record(1, {1.f}), insert_record(2, {2.f}),
                                         insert_record(3, {3.f})};
    Bytes bytes = encode_all(records);
    const std::size_t second = encoded_size(records[0]);
    bytes[second + 14] ^= 0xFF;  // damage the second record's payload
    const ReadResult r = decode_records(bytes);
    EXPECT_FALSE(r.clean());
    EXPECT_FALSE(r.truncated_tail);
    EXPECT_NE(r.error.find("checksum mismatch"), std::string::npos) << r.error;
    EXPECT_NE(r.error.find("at byte " + std::to_string(second)), std::string::npos) << r.error;
    EXPECT_EQ(r.records, std::vector<Record>{records[0]});
    EXPECT_EQ(r.valid_bytes, second);
}

namespace {

// Re-encodes a header field and recomputes the CRC, so the record is
// internally consistent and ONLY the chosen field is wrong. This tests the
// field checks themselves, not the checksum.
Bytes with_field(Bytes bytes, std::size_t offset, std::vector<std::uint8_t> value) {
    for (std::size_t i = 0; i < value.size(); ++i) bytes[offset + i] = value[i];
    const std::size_t body = bytes.size() - 4;
    const std::uint32_t c = crc32(std::span(bytes).first(body));
    for (int i = 0; i < 4; ++i) bytes[body + i] = static_cast<std::uint8_t>(c >> (8 * i));
    return bytes;
}

void expect_corrupt(const Bytes& bytes, const std::string& reason) {
    const DecodeResult d = decode_record(bytes);
    EXPECT_EQ(d.status, DecodeStatus::Corrupt) << reason;
    EXPECT_NE(d.error.find(reason), std::string::npos) << "got: " << d.error;
}

}  // namespace

TEST(SerializationDamage, EachHeaderFieldIsValidated) {
    const Bytes good = encode_record(insert_record(5, {1.f, 2.f}));
    expect_corrupt(with_field(good, 0, {'X', 'R', 'E', 'C'}), "bad magic");
    expect_corrupt(with_field(good, 4, {0x02, 0x00}), "unsupported record version 2");
    expect_corrupt(with_field(good, 4, {0x00, 0x00}), "unsupported record version 0");
    expect_corrupt(with_field(good, 6, {0x09}), "unknown record type 9");
    expect_corrupt(with_field(good, 7, {0x01}), "unknown flags");
    // Insert whose dim disagrees with the payload length.
    expect_corrupt(with_field(good, 20, {0x03, 0x00, 0x00, 0x00}), "does not match payload length");
    expect_corrupt(with_field(good, 20, {0x00, 0x00, 0x00, 0x00}), "does not match payload length");
}

TEST(SerializationDamage, HugeLengthIsRejectedWithoutAllocating) {
    // A corrupt length of ~4 GB must be refused from the header alone, not
    // trusted (which would try to allocate it or read far past the buffer).
    Bytes bytes = encode_record(delete_record(1));
    bytes[8] = bytes[9] = bytes[10] = bytes[11] = 0xFF;
    expect_corrupt(bytes, "exceeds the maximum");
}

TEST(SerializationDamage, NonRecordFileIsCorruptNotTruncated) {
    // A file that was never ours, e.g. text, is reported as corruption.
    const std::string text = "this is not a vector database file at all";
    const ReadResult r = decode_records(std::span(reinterpret_cast<const std::uint8_t*>(text.data()), text.size()));
    EXPECT_FALSE(r.truncated_tail);
    EXPECT_NE(r.error.find("bad magic"), std::string::npos) << r.error;
    EXPECT_TRUE(r.records.empty());
}

TEST(SerializationDamage, RandomGarbageNeverCrashesOrDecodes) {
    // Fuzz: random bytes, and random bytes behind a valid header. Under
    // AddressSanitizer this also proves no out-of-bounds reads.
    std::mt19937 rng(2024);
    for (int trial = 0; trial < 2000; ++trial) {
        Bytes bytes(PortableUniformInt<std::size_t>(0, 200)(rng));
        for (auto& b : bytes) b = static_cast<std::uint8_t>(rng());
        if (trial % 2 == 0 && bytes.size() >= 12) {
            const Bytes header = encode_record(delete_record(0));
            std::copy(header.begin(), header.begin() + 8, bytes.begin());  // valid magic/version/type
        }
        const ReadResult r = decode_records(bytes);
        EXPECT_LE(r.valid_bytes, bytes.size());
        EXPECT_TRUE(r.records.empty()) << "trial " << trial;  // a random CRC match is ~1 in 4 billion
    }
}

TEST(SerializationEncode, UnrepresentableRecordsAreRejected) {
    std::vector<std::uint8_t> out = {0xAA};
    EXPECT_THROW(encode_record(insert_record(1, {}), out), std::invalid_argument);
    EXPECT_THROW(encode_record(Record{RecordType::Delete, 1, {1.f}}, out), std::invalid_argument);
    EXPECT_THROW(encode_record(Record{static_cast<RecordType>(7), 1, {}}, out), std::invalid_argument);
    EXPECT_EQ(out, (std::vector<std::uint8_t>{0xAA}));  // caller's buffer untouched
}

// =============================================================================
// 4. Write-ahead log
// =============================================================================

TEST(WriteAheadLog, AppendsAndReadsBackInOrder) {
    TempFile file("wal");
    WriteAheadLog wal(file.str());
    EXPECT_TRUE(wal.read_all().records.empty());  // no file yet: empty log

    wal.append_insert(10, {1.f, 2.f});
    wal.append_delete(10);
    wal.append_insert(11, tricky_floats());

    const ReadResult r = wal.read_all();
    EXPECT_TRUE(r.clean()) << r.error;
    EXPECT_EQ(r.records, (std::vector<Record>{insert_record(10, {1.f, 2.f}), delete_record(10),
                                              insert_record(11, tricky_floats())}));
}

TEST(WriteAheadLog, SurvivesATornLastRecord) {
    // Simulate a crash mid-append by chopping bytes off the file's end: the
    // complete records are still readable and the tear is reported.
    TempFile file("wal_torn");
    WriteAheadLog wal(file.str());
    wal.append_insert(1, {1.f});
    wal.append_insert(2, {2.f, 2.f});
    std::filesystem::resize_file(file.path, std::filesystem::file_size(file.path) - 5);

    const ReadResult r = wal.read_all();
    EXPECT_TRUE(r.truncated_tail);
    EXPECT_EQ(r.records, std::vector<Record>{insert_record(1, {1.f})});
}

TEST(WriteAheadLog, RejectsAnEmptyVector) {
    TempFile file("wal_empty");
    WriteAheadLog wal(file.str());
    EXPECT_THROW(wal.append_insert(1, {}), std::invalid_argument);
    EXPECT_FALSE(std::filesystem::exists(file.path));  // nothing written
}
