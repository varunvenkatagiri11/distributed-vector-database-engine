#include <fstream>
#include <stdexcept>

#include "vecdb/storage.h"

namespace vecdb {

namespace {
enum class Op : std::uint8_t { Insert = 1, Delete = 2 };
}

WriteAheadLog::WriteAheadLog(std::string path) : path_(std::move(path)) {}

void WriteAheadLog::append_insert(VectorId id, const Vector& v) {
    std::ofstream out(path_, std::ios::binary | std::ios::app);
    if (!out) throw std::runtime_error("cannot open WAL: " + path_);
    const auto op = Op::Insert;
    const auto dim = static_cast<std::uint32_t>(v.size());
    out.write(reinterpret_cast<const char*>(&op), sizeof(op));
    out.write(reinterpret_cast<const char*>(&id), sizeof(id));
    out.write(reinterpret_cast<const char*>(&dim), sizeof(dim));
    out.write(reinterpret_cast<const char*>(v.data()), sizeof(float) * dim);
}

void WriteAheadLog::append_delete(VectorId id) {
    std::ofstream out(path_, std::ios::binary | std::ios::app);
    if (!out) throw std::runtime_error("cannot open WAL: " + path_);
    const auto op = Op::Delete;
    out.write(reinterpret_cast<const char*>(&op), sizeof(op));
    out.write(reinterpret_cast<const char*>(&id), sizeof(id));
}

}  // namespace vecdb
