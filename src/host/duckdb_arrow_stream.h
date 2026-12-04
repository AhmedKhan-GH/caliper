#pragma once
// caliper_host — the SQL→Arrow C stream producer, shared verbatim by the two
// host stores that expose a read surface across the ABI: caliper.data.v1
// (DataStore) and caliper.metrics.v1_1 (MetricsStore). Local calls supply a
// materialized result that can outlive the store call. Remote calls can supply
// a streaming result that the consumer drains under the store lock.
//
// Consumer protocol (Arrow C spec): drain via get_schema/get_next until an
// array whose release is NULL (end of stream), then release the stream exactly
// once; release nulls itself.
//
// This is an INTERNAL host header (src/host); no DuckDB type crosses the ABI.
#include <caliper/arrow_c.h>

#include <duckdb.hpp>
#include <duckdb/common/arrow/arrow_converter.hpp>

#include <cerrno>
#include <string>

namespace caliper_host {
namespace arrow_stream {

// Producer state: owns the result and the client properties Arrow
// conversion needs. Heap-allocated, freed by release().
struct State {
    duckdb::unique_ptr<duckdb::QueryResult> result;
    duckdb::ClientProperties props;
    const size_t* remaining = nullptr;
    void (*check)(const duckdb::DataChunk&, size_t) = nullptr;
    std::string error;  // last get_next/get_schema failure, for get_last_error
};

inline int get_schema(ArrowArrayStream* self, ArrowSchema* out) {
    auto* st = static_cast<State*>(self->private_data);
    try {
        duckdb::ArrowConverter::ToArrowSchema(out, st->result->types,
                                              st->result->names, st->props);
        return 0;
    } catch (const std::exception& e) {
        st->error = e.what();
        return EIO;
    }
}

inline int get_next(ArrowArrayStream* self, ArrowArray* out) {
    auto* st = static_cast<State*>(self->private_data);
    try {
        auto chunk = st->result->FetchRaw();
        if (st->result->HasError()) {
            st->error = st->result->GetError();
            return EIO;
        }
        if (!chunk || chunk->size() == 0) {
            out->release = nullptr;  // spec: released empty array = stream end
            return 0;
        }
        if (st->check) st->check(*chunk, *st->remaining);
        chunk->Flatten();
        duckdb::ArrowConverter::ToArrowArray(*chunk, out, st->props, {});
        return 0;
    } catch (const std::exception& e) {
        st->error = e.what();
        return EIO;
    }
}

inline const char* get_last_error(ArrowArrayStream* self) {
    auto* st = static_cast<State*>(self->private_data);
    return st->error.empty() ? nullptr : st->error.c_str();
}

inline void release(ArrowArrayStream* self) {
    if (!self->release) return;
    delete static_cast<State*>(self->private_data);
    self->private_data = nullptr;
    self->release = nullptr;  // spec: release must null itself
}

// Hand a successful result out as a live ArrowArrayStream. The stream owns
// the result. The caller keeps the connection locked for a streaming result.
inline void fill(duckdb::unique_ptr<duckdb::QueryResult> result,
                 duckdb::ClientProperties props, ArrowArrayStream* out,
                 const size_t* remaining = nullptr,
                 void (*check)(const duckdb::DataChunk&, size_t) = nullptr) {
    auto* st = new State;
    st->remaining = remaining;
    st->check = check;
    st->result = std::move(result);
    st->props  = std::move(props);
    out->get_schema     = &get_schema;
    out->get_next       = &get_next;
    out->get_last_error = &get_last_error;
    out->release        = &release;
    out->private_data   = st;
}

}  // namespace arrow_stream
}  // namespace caliper_host
