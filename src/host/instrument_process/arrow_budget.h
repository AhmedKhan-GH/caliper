#pragma once

#include "../../caliper_codes.gen.h"
#include <duckdb.hpp>
#include <duckdb/common/types/uuid.hpp>

namespace caliper_host::arrow_budget {

inline void too_large() {
    throw duckdb::InvalidInputException("%s: Arrow conversion exceeds the message limit.",
                                        caliper_codes::kAppInstrumentProcessResultLimit);
}

// DuckDB's ArrowBuffer grows to the next power of two. Account for each
// column's buffers separately, including those reserved before the first row.
class Column {
    using Type = duckdb::PhysicalType;
    using Id = duckdb::LogicalTypeId;

    size_t& remaining_;
    duckdb::LogicalType type_;
    std::vector<Column> children_;
    uint64_t rows_ = 0, payload_ = 0;
    uint64_t validity_ = 0, data_ = 0, variable_ = 0, selection_ = 0;

    static uint64_t product(uint64_t n, uint64_t width) {
        if (width && n > UINT64_MAX / width) too_large();
        return n * width;
    }
    void reserve(uint64_t& capacity, uint64_t bytes) {
        if (bytes <= capacity) return;
        if (bytes - capacity > remaining_) too_large();
        const auto needed = duckdb::NextPowerOfTwo(bytes); // bounded by the message limit
        if (needed - capacity > remaining_) too_large();
        remaining_ -= needed - capacity;
        capacity = needed;
    }
    void reserve_rows(uint64_t n) {
        using namespace duckdb;
        const auto physical = type_.InternalType();
        reserve(validity_, n / 8 + (n % 8 != 0));
        if (physical == Type::ARRAY || physical == Type::STRUCT) return;
        if (physical == Type::LIST || physical == Type::VARCHAR || type_.id() == Id::UUID) {
            // Covers regular/large offsets, list views and inline string views.
            reserve(data_, product(n + 1, sizeof(string_t)));
            if (physical == Type::VARCHAR) reserve(variable_, n);
        } else {
            const auto width = type_.id() == Id::DECIMAL ? sizeof(hugeint_t) : GetTypeIdSize(physical);
            reserve(data_, product(n, width));
        }
    }
    void add_bytes(uint64_t length, uint64_t copies) {
        auto bytes = product(length, copies);
        if (bytes > UINT64_MAX - payload_) too_large();
        payload_ += bytes;
        reserve(variable_, payload_);
    }

public:
    Column(size_t& remaining, const duckdb::LogicalType& type, uint64_t initial)
        : remaining_(remaining), type_(type) {
        using namespace duckdb;
        reserve_rows(initial);
        const auto physical = type.InternalType();
        if (physical == Type::STRUCT) {
            for (auto& child : StructType::GetChildTypes(type))
                children_.emplace_back(remaining, child.second, initial);
        } else if (physical == Type::LIST) {
            children_.emplace_back(remaining, ListType::GetChildType(type), initial);
        } else if (physical == Type::ARRAY) {
            children_.emplace_back(remaining, ArrayType::GetChildType(type), product(initial, ArrayType::GetSize(type)));
        } else if (type.id() == Id::ENUM) {
            const auto n = EnumType::GetSize(type);
            children_.emplace_back(remaining, LogicalType::VARCHAR, n);
            children_.back().append(EnumType::GetValuesInsertOrder(type), 0, n);
        }
    }

    void append(const duckdb::Vector& vector, uint64_t first, uint64_t n, uint64_t copies = 1) {
        using namespace duckdb;
        if (!n || !copies) return;
        const auto count = product(n, copies);
        if (count > UINT64_MAX - rows_) too_large();
        const auto physical = type_.InternalType();
        // Dictionary selections and constant vectors can reuse the same input
        // value many times. Charge the expanded result for each occurrence.
        if (vector.GetVectorType() == VectorType::DICTIONARY_VECTOR) {
            const auto& sel = DictionaryVector::SelVector(vector);
            for (uint64_t i = first; i < first + n; ++i)
                append(DictionaryVector::Child(vector), sel.get_index(i), 1, copies);
            return;
        }
        rows_ += count;
        reserve_rows(rows_);
        if (type_.id() == Id::UUID) add_bytes(UUID::STRING_SIZE, count);
        if (physical != Type::LIST && physical != Type::ARRAY && physical != Type::VARCHAR &&
            physical != Type::STRUCT) return;

        const bool constant = vector.GetVectorType() == VectorType::CONSTANT_VECTOR;
        if (constant) { first = 0; copies = count; n = 1; }
        if (physical == Type::STRUCT) {
            const auto& fields = StructVector::GetEntries(vector);
            for (size_t i = 0; i < fields.size(); ++i) children_[i].append(*fields[i], first, n, copies);
        } else if (physical == Type::ARRAY) {
            const auto stride = ArrayType::GetSize(type_);
            children_[0].append(ArrayVector::GetEntry(vector), product(first, stride), product(n, stride), copies);
        } else if (vector.GetVectorType() == VectorType::FSST_VECTOR) {
            // An FSST symbol expands to at most eight bytes.
            auto data = FSSTVector::GetCompressedData<string_t>(vector);
            for (uint64_t i = first; i < first + n; ++i)
                if (FSSTVector::Validity(vector).RowIsValid(i)) add_bytes(product(data[i].GetSize(), 8), copies);
        } else {
            for (uint64_t i = first; i < first + n; ++i) {
                if (constant ? ConstantVector::IsNull(vector) : !FlatVector::Validity(vector).RowIsValid(i)) continue;
                if (physical == Type::LIST) {
                    const auto entry = ListVector::GetData(vector)[i];
                    children_[0].append(ListVector::GetEntry(vector), entry.offset, entry.length, copies);
                    reserve(selection_, product(children_[0].rows_, sizeof(sel_t)));
                } else {
                    add_bytes(FlatVector::GetData<string_t>(vector)[i].GetSize(), copies);
                }
            }
        }
    }
};

inline void check(const duckdb::DataChunk& chunk, size_t available) {
    for (const auto& vector : chunk.data) {
        Column column(available, vector.GetType(), chunk.size());
        column.append(vector, 0, chunk.size());
    }
}

} // namespace caliper_host::arrow_budget
