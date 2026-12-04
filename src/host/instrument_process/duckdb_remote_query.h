#pragma once

#include "remote_query.h"
#include "arrow_budget.h"
#include "regular_query_files.h"
#include "../duckdb_arrow_stream.h"

#include <duckdb/main/client_context_state.hpp>

namespace caliper_host {

class RemoteQueryScope {
    class QueryBeginState final : public duckdb::ClientContextState {
    public:
        explicit QueryBeginState(RemoteQueryCancellation& cancellation)
            : cancellation_(cancellation) {}

        void QueryBegin(duckdb::ClientContext& context) override {
            // DuckDB clears interrupts when it starts a query. Restore a
            // cancellation that arrives between arming and that reset.
            if (cancellation_.cancelled()) context.Interrupt();
        }

    private:
        RemoteQueryCancellation& cancellation_;
    };

public:
    // The store lock must cover this scope, including removal of the hook.
    RemoteQueryScope(duckdb::Connection& connection, RemoteQueryCancellation& cancellation)
        : connection_(connection), cancellation_(cancellation) {
        std::lock_guard lock(cancellation_.mutex_);
        if (cancellation_.cancelled_) return;
        connection_.context->registered_state->Insert(
            kRemoteQueryState, duckdb::make_shared_ptr<QueryBeginState>(cancellation_));
        cancellation_.connection_ = &connection_;
        cancellation_.interrupt_ = [](void* con) {
            static_cast<duckdb::Connection*>(con)->Interrupt();
        };
        armed_ = true;
    }

    ~RemoteQueryScope() {
        if (!armed_) return;
        std::lock_guard lock(cancellation_.mutex_);
        cancellation_.interrupt_ = nullptr;
        cancellation_.connection_ = nullptr;
        connection_.context->registered_state->Remove(kRemoteQueryState);
        connection_.context->ClearInterrupt();
    }

    RemoteQueryScope(const RemoteQueryScope&) = delete;
    RemoteQueryScope& operator=(const RemoteQueryScope&) = delete;

    bool armed() const { return armed_; }

private:
    duckdb::Connection& connection_;
    RemoteQueryCancellation& cancellation_;
    bool armed_ = false;
};

inline duckdb::QueryParameters remote_query_parameters() {
    duckdb::QueryParameters parameters(duckdb::QueryResultOutputType::ALLOW_STREAMING);
    parameters.memory_type = duckdb::QueryResultMemoryType::BUFFER_MANAGED;
    return parameters;
}

// Start and drain under the original store lock. A null consumer is only for
// the registration DDL, which DuckDB executes before it returns the result.
template <typename Start>
bool run_remote_query(duckdb::Connection& connection, RemoteQueryCancellation& cancellation,
                      const RemoteArrowConsumer* consume, std::string& error, Start start) {
    try {
        RemoteQueryScope scope(connection, cancellation);
        if (!scope.armed()) {
            error = kRemoteQueryCancelled;
            return false;
        }
        // Every result of the request ends inside the scope: the streaming tail of a batch whose
        // head is materialized, a stream that stopped at the message limit, and an error. A task
        // left running would open its later files after the scope and could block in a pipe.
        // Without an active query this does nothing, and an explicit transaction stays open.
        struct EndActiveQuery {
            duckdb::Connection& connection;
            ~EndActiveQuery() {
                try {
                    connection.context->CancelTransaction();
                } catch (...) {
                }
            }
        } end_active_query{connection};
        auto result = start();
        if (!result) return false;  // start supplied the validation error
        if (result->HasError()) {
            error = result->GetError();
            return false;
        }
        if (!consume) return true;

        struct Stream {
            ArrowArrayStream c{};
            ~Stream() { if (c.release) c.release(&c); }
        } stream;
        bool ok = false;
        try {
            if (!cancellation.cancelled()) {
                size_t remaining = caliper_surface::service::kMessageBytes;
                arrow_stream::fill(std::move(result), connection.context->GetClientProperties(),
                                   &stream.c, &remaining, arrow_budget::check);
                ok = (*consume)(stream.c, error, remaining);
            }
        } catch (const std::exception& e) {
            error = e.what();
        }
        if (cancellation.cancelled()) {
            error = kRemoteQueryCancelled;
            return false;
        }
        return ok;
    } catch (const std::exception& e) {
        error = e.what();
        return false;
    }
}

}  // namespace caliper_host
