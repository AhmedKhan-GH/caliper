#include "data_session.h"
#include "data_store_internal.h"
#include "duckdb_remote_query.h"

#include <duckdb/catalog/catalog.hpp>
#include <duckdb/main/client_data.hpp>
#include <duckdb/main/prepared_statement_data.hpp>
#include <duckdb/parser/parser.hpp>
#include <duckdb/parser/statement/copy_statement.hpp>
#include <duckdb/parser/statement/execute_statement.hpp>
#include <duckdb/parser/statement/explain_statement.hpp>
#include <duckdb/parser/statement/multi_statement.hpp>

namespace caliper_host {
using namespace data_store_detail;
namespace {
bool temporary_source(duckdb::Connection& connection, const std::string& uri) {
    if (!is_identifier(uri)) return false;
    auto& context = *connection.context;
    bool found = false;
    context.RunFunctionInTransaction([&] {
        auto& catalog = duckdb::Catalog::GetCatalog(context, TEMP_CATALOG);
        found = bool(catalog.GetEntry(context, duckdb::CatalogType::TABLE_ENTRY, DEFAULT_SCHEMA,
                                      uri, duckdb::OnEntryNotFound::RETURN_NULL));
    });
    return found;
}

// DuckDB omits some temporary writes from the bound modification properties.
bool writes_session_data(duckdb::Connection& con, const duckdb::SQLStatement& sql) {
    using duckdb::StatementType;
    switch (sql.type) {
    case StatementType::MULTI_STATEMENT:
        // PIVOT adds enum definitions before the original statement. Expanded
        // ALTER also ends with its user-visible operation.
        return writes_session_data(con, *sql.Cast<duckdb::MultiStatement>().statements.back());
    case StatementType::INSERT_STATEMENT:
    case StatementType::UPDATE_STATEMENT:
    case StatementType::DELETE_STATEMENT:
    case StatementType::MERGE_INTO_STATEMENT:
    case StatementType::CREATE_STATEMENT:
    case StatementType::ALTER_STATEMENT:
    case StatementType::DROP_STATEMENT:
        return true;
    case StatementType::COPY_STATEMENT:
        return sql.Cast<duckdb::CopyStatement>().info->is_from;
    case StatementType::EXECUTE_STATEMENT: {
        const auto& prepared = duckdb::ClientData::Get(*con.context).prepared_statements;
        const auto it = prepared.find(sql.Cast<duckdb::ExecuteStatement>().name);
        // A preceding PREPARE in this batch can still supply the statement.
        return it == prepared.end() || writes_session_data(con, *it->second->unbound_statement);
    }
    case StatementType::EXPLAIN_STATEMENT: {
        const auto& explain = sql.Cast<duckdb::ExplainStatement>();
        return explain.explain_type == duckdb::ExplainType::EXPLAIN_ANALYZE &&
               writes_session_data(con, *explain.stmt);
    }
    default:
        return false;
    }
}

}  // namespace

struct DataStore::RemoteSession::Impl {
    explicit Impl(duckdb::DuckDB& db) : con(db) {}
    duckdb::Connection con;
};

DataStore::RemoteSession::RemoteSession(DataStore& store, RemoteQueryCancellation& cancellation)
    : store_(store), cancellation_(cancellation) {}

DataStore::RemoteSession::~RemoteSession() = default;

bool DataStore::RemoteSession::connect() {
    if (!store_.impl_->opened) { set_error("data store is not open"); return false; }
    try {
        if (!impl_) impl_ = std::make_unique<Impl>(*store_.impl_->db);
        return true;
    } catch (const std::exception& e) {
        set_error(e.what());
        return false;
    }
}

bool DataStore::RemoteSession::query(const std::string& sql, const RemoteArrowConsumer& consume) {
    auto lock = cancellation_.lock_store(store_.impl_->mu);
    if (!lock) { set_error(kRemoteQueryCancelled); return false; }
    if (!connect()) return false;

    auto& con = impl_->con;
    bool implicit_write = false;
    bool write_executed = false;
    const bool ok = run_remote_query(con, cancellation_, &consume, t_last_error,
                                    [&]() -> duckdb::unique_ptr<duckdb::QueryResult> {
        auto statements = con.ExtractStatements(sql);
        if (statements.size() > 1) {
            duckdb::Parser parser(con.context->GetParserOptions());
            parser.ParseQuery(sql);
            bool writes = false;
            for (const auto& original : parser.statements) {
                if (parser.statements.size() > 1 &&
                    original->type == duckdb::StatementType::TRANSACTION_STATEMENT) {
                    set_error("Send transaction control as a separate data.v1.query call.");
                    return {};
                }
                writes |= writes_session_data(con, *original);
            }
            if ((writes || parser.statements.size() > 1) && con.IsAutoCommit()) {
                con.BeginTransaction();
                implicit_write = true;
            }
            auto result = con.SendQuery(sql, remote_query_parameters());
            write_executed = writes && !result->HasError();
            return result;
        }
        if (statements.empty()) return con.SendQuery(sql, remote_query_parameters());

        auto& statement = *statements.front();
        const auto type = statement.type;
        const bool plain_explain = type == duckdb::StatementType::EXPLAIN_STATEMENT &&
            statement.Cast<duckdb::ExplainStatement>().explain_type == duckdb::ExplainType::EXPLAIN_STANDARD;
        const bool session_write = writes_session_data(con, statement);
        auto pending = con.PendingQuery(std::move(statements.front()), remote_query_parameters());
        if (pending->HasError()) { set_error(pending->GetError()); return {}; }

        const bool writes = session_write || (!plain_explain && !pending->properties.IsReadOnly());
        if (writes && con.IsAutoCommit()) {
            // The plan has an active transaction. Keep it open across Arrow encoding.
            con.SetAutoCommit(false);
            implicit_write = true;
        }
        auto result = pending->Execute();
        write_executed = writes && !result->HasError();
        return result;
    });

    try {
        if (ok && !implicit_write) return true;
        if (ok && !cancellation_.cancelled()) {
            con.Commit();
            return true;
        }
        if (ok) set_error(kRemoteQueryCancelled);
        if ((implicit_write || write_executed) && con.HasActiveTransaction()) {
            con.Rollback();
            if (!implicit_write) t_last_error += " The active transaction was rolled back.";
        }
    } catch (const std::exception& e) {
        // Discard a connection that still has an unresolved transaction.
        if (con.HasActiveTransaction()) impl_.reset();
        if (ok) set_error(e.what());
        else t_last_error += " Rollback failed: " + std::string(e.what());
    }
    return false;
}

bool DataStore::RemoteSession::register_dataset(const std::string& name, const std::string& uri) {
    auto lock = cancellation_.lock_store(store_.impl_->mu);
    if (!lock) { set_error(kRemoteQueryCancelled); return false; }
    if (!connect()) return false;
    auto& con = impl_->con;
    return run_remote_query(con, cancellation_, nullptr, t_last_error,
                            [&]() -> duckdb::unique_ptr<duckdb::QueryResult> {
        const auto sql = dataset_registration_sql(name, uri, temporary_source(con, uri));
        if (sql.empty()) return {};
        return con.SendQuery(sql, remote_query_parameters());
    });
}

bool DataStore::RemoteSession::open_dataset(const std::string& name, const RemoteArrowConsumer& consume) {
    if (!is_identifier(name)) {
        set_error("dataset name must be an identifier: " + name);
        return false;
    }
    return query("SELECT * FROM " + name, consume);
}

}  // namespace caliper_host
