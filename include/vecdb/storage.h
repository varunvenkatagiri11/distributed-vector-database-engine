#pragma once

#include <string>

#include "vecdb/types.h"

namespace vecdb {

// Append-only write-ahead log for durability.
class WriteAheadLog {
public:
    explicit WriteAheadLog(std::string path);
    void append_insert(VectorId id, const Vector& v);
    void append_delete(VectorId id);
    const std::string& path() const { return path_; }

private:
    std::string path_;
};

}  // namespace vecdb
