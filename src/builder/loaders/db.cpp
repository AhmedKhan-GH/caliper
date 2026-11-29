// Db: DuckDB opened with the safety settings, behind a small interface. This is
// the one file of the module that includes duckdb.hpp.
#include "db.h"

#include "caliper_codes.gen.h"
#include "duckdb_sizing.h"
#include "progress_watchdog.h"

#include <duckdb.hpp>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <condition_variable>
#include <filesystem>
#include <mutex>
#include <thread>

namespace caliper_builder {

uint32_t default_query_silence_ms() {
    const int clamped = caliper_host::clamp_silence_int_ms(caliper_host::query_silence_ms());
    return static_cast<uint32_t>(std::max(1, clamped));
}

namespace detail {

using json = nlohmann::json;

struct Db::Impl {
    std::unique_ptr<duckdb::DuckDB> db;
    std::unique_ptr<duckdb::Connection> con;
};

namespace {

std::string message_of(const std::exception& e) {
    try {
        return duckdb::ErrorData(e).Message();
    } catch (...) {
        return e.what();
    }
}

Error error_of(duckdb::ExceptionType type, const std::string& message) {
    if (type == duckdb::ExceptionType::PERMISSION) {
        return Error(caliper_codes::kLoaderPathNotAllowed, "The database refused to read a path: " + message);
    }
    if (type == duckdb::ExceptionType::INTERRUPT) return Error(caliper_codes::kQueryTimeout, "The query was interrupted.");
    return Error(caliper_codes::kLoaderSql, message);
}

Error error_of(duckdb::QueryResult& r) { return error_of(r.GetErrorType(), r.GetError()); }

Error error_of(const std::exception& e) {
    try {
        duckdb::ErrorData data(e);
        return error_of(data.Type(), data.Message());
    } catch (...) {
        return Error(caliper_codes::kLoaderSql, e.what());
    }
}

json float_json(double v) {
    if (std::isnan(v)) return "NaN";
    if (std::isinf(v)) return v > 0 ? "Infinity" : "-Infinity";
    return v;
}

json value_json(const duckdb::Value& v) {
    if (v.IsNull()) return nullptr;
    using duckdb::LogicalTypeId;
    switch (v.type().id()) {
        case LogicalTypeId::BOOLEAN: return v.GetValue<bool>();
        case LogicalTypeId::TINYINT:
        case LogicalTypeId::SMALLINT:
        case LogicalTypeId::INTEGER:
        case LogicalTypeId::BIGINT: return v.GetValue<int64_t>();
        case LogicalTypeId::UTINYINT:
        case LogicalTypeId::USMALLINT:
        case LogicalTypeId::UINTEGER:
        case LogicalTypeId::UBIGINT: return v.GetValue<uint64_t>();
        case LogicalTypeId::FLOAT:
        case LogicalTypeId::DOUBLE: return float_json(v.GetValue<double>());
        case LogicalTypeId::DECIMAL: {
            const double d = v.GetValue<double>();
            return std::isfinite(d) ? json(d) : json(v.ToString());
        }
        case LogicalTypeId::VARCHAR: return v.GetValue<std::string>();
        case LogicalTypeId::HUGEINT:
        case LogicalTypeId::UHUGEINT: {
            // A 128-bit integer is a JSON number when it fits 64 bits (sum() of BIGINT is one), text otherwise.
            const std::string text = v.ToString();
            errno = 0;
            char* end = nullptr;
            if (!text.empty() && text[0] == '-') {
                const long long n = std::strtoll(text.c_str(), &end, 10);
                if (errno == 0 && end && *end == '\0') return static_cast<int64_t>(n);
            } else {
                const unsigned long long n = std::strtoull(text.c_str(), &end, 10);
                if (errno == 0 && end && *end == '\0') return static_cast<uint64_t>(n);
            }
            return text;
        }
        default: return v.ToString();
    }
}

}  // namespace

Error Db::open(const std::string& path, const DbOptions& options, std::unique_ptr<Db>* out) {
    std::unique_ptr<Db> db(new Db());
    db->impl_ = std::make_unique<Impl>();
    try {
        duckdb::DBConfig config;
        // temp_directory must be set before external access is disabled, which forbids changing it.
        if (!options.temp_directory.empty()) {
            config.SetOptionByName("temp_directory", duckdb::Value(options.temp_directory));
        }
        const std::string mem_limit =
            options.memory_limit.empty()
                ? caliper_host::duckdb_limits_for(
                      "DATA", caliper_host::duckdb_default_limits(
                                  caliper_host::kWorkspaceDuckDBLimits,
                                  caliper_host::machine_resources()))
                      .memory_limit
                : options.memory_limit;
        config.SetOptionByName("threads", duckdb::Value::BIGINT(options.threads));
        config.SetOptionByName("memory_limit", duckdb::Value(mem_limit));
        config.SetOptionByName("autoinstall_known_extensions", duckdb::Value::BOOLEAN(false));
        config.SetOptionByName("autoload_known_extensions", duckdb::Value::BOOLEAN(false));
        config.SetOptionByName("allow_community_extensions", duckdb::Value::BOOLEAN(false));
        config.SetOptionByName("allow_persistent_secrets", duckdb::Value::BOOLEAN(false));
        config.SetOptionByName("enable_external_access", duckdb::Value::BOOLEAN(false));
        const char sep = static_cast<char>(std::filesystem::path::preferred_separator);
        for (std::string dir : options.allowed_directories) {
            if (dir.empty()) continue;
            if (dir.back() != sep) dir += sep;
            config.options.allowed_directories.insert(dir);
        }
        for (const std::string& file : options.allowed_files) config.options.allowed_paths.insert(file);
        config.SetOptionByName("lock_configuration", duckdb::Value::BOOLEAN(true));
        db->impl_->db = std::make_unique<duckdb::DuckDB>(path.empty() ? nullptr : path.c_str(), &config);
        db->impl_->con = std::make_unique<duckdb::Connection>(*db->impl_->db);
    } catch (const std::exception& e) {
        return Error(caliper_codes::kLoaderDatabase, "The workspace database could not be opened: " + message_of(e), path);
    }
    *out = std::move(db);
    return {};
}

Db::~Db() {
    if (!impl_) return;
    try {
        impl_->con.reset();
        impl_->db.reset();
    } catch (...) {
    }
}

Error Db::execute(const std::string& sql) {
    try {
        auto r = impl_->con->Query(sql);
        if (r->HasError()) return error_of(*r);
    } catch (const std::exception& e) {
        return error_of(e);
    }
    return {};
}

Error Db::rows(const std::string& sql, json* out) {
    *out = json::array();
    try {
        auto r = impl_->con->Query(sql);
        if (r->HasError()) return error_of(*r);
        for (duckdb::idx_t row = 0; row < r->RowCount(); ++row) {
            json values = json::array();
            for (duckdb::idx_t col = 0; col < r->ColumnCount(); ++col) values.push_back(value_json(r->GetValue(col, row)));
            out->push_back(std::move(values));
        }
    } catch (const std::exception& e) {
        return error_of(e);
    }
    return {};
}

Error Db::scalar(const std::string& sql, int64_t* out) {
    json r;
    if (Error e = rows(sql, &r)) return e;
    if (r.empty() || r[0].empty() || !r[0][0].is_number_integer()) {
        return Error(caliper_codes::kLoaderSql, "The query did not return an integer.");
    }
    *out = r[0][0].get<int64_t>();
    return {};
}

Error Db::describe(const std::string& relation_sql, std::vector<ColumnInfo>* out) {
    out->clear();
    try {
        auto r = impl_->con->Query("SELECT * FROM (" + relation_sql + ") LIMIT 0");
        if (r->HasError()) return error_of(*r);
        for (duckdb::idx_t i = 0; i < r->ColumnCount(); ++i) out->push_back({r->names[i], r->types[i].ToString()});
    } catch (const std::exception& e) {
        return error_of(e);
    }
    return {};
}

namespace {

Error check_one(duckdb::Connection& con, const std::string& sql, duckdb::StatementType type, const char* what) {
    try {
        auto statements = con.ExtractStatements(sql);
        if (statements.size() != 1 || statements[0]->type != type) {
            return Error(caliper_codes::kLoaderSqlNotSelect, std::string("The SQL must be exactly one ") + what + " statement.");
        }
    } catch (const std::exception& e) {
        return Error(caliper_codes::kLoaderSql, "The SQL does not parse: " + message_of(e));
    }
    return {};
}

}  // namespace

Error Db::check_select(const std::string& sql) {
    return check_one(*impl_->con, sql, duckdb::StatementType::SELECT_STATEMENT, "SELECT");
}

Error Db::check_create(const std::string& sql) {
    return check_one(*impl_->con, sql, duckdb::StatementType::CREATE_STATEMENT, "CREATE");
}

QueryResult Db::query(const std::string& sql, uint64_t row_limit, uint32_t timeout_ms, uint64_t cursor) {
    QueryResult result;
    const auto start = std::chrono::steady_clock::now();
    if (row_limit < 1) row_limit = 1;
    if (timeout_ms == 0) timeout_ms = default_query_silence_ms();
    duckdb::Connection& con = *impl_->con;
    std::vector<duckdb::unique_ptr<duckdb::SQLStatement>> statements;
    try {
        statements = con.ExtractStatements(sql);
    } catch (const std::exception& e) {
        result.error = Error(caliper_codes::kLoaderSql, "The SQL does not parse: " + message_of(e));
        return result;
    }
    if (statements.size() != 1 || statements[0]->type != duckdb::StatementType::SELECT_STATEMENT) {
        result.error = Error(caliper_codes::kLoaderSqlNotSelect, "The SQL must be exactly one SELECT statement.");
        return result;
    }
    try {
        con.BeginTransaction();
    } catch (const std::exception& e) {
        result.error = error_of(e);
        return result;
    }
    // Enable DuckDB operator progress tracking without printing a terminal bar
    // so the silence watchdog observes forward progress between fetched chunks.
    struct ProgressConfigGuard {
        duckdb::ClientContext* ctx = nullptr;
        bool prev_enable = false;
        bool prev_print = true;
        int prev_wait = 2000;
        explicit ProgressConfigGuard(duckdb::ClientContext* c) : ctx(c) {
            if (!ctx) return;
            prev_enable = ctx->config.enable_progress_bar;
            prev_print = ctx->config.print_progress_bar;
            prev_wait = ctx->config.wait_time;
            ctx->config.enable_progress_bar = true;
            ctx->config.print_progress_bar = false;
            ctx->config.wait_time = 0;
        }
        ~ProgressConfigGuard() {
            if (!ctx) return;
            ctx->config.enable_progress_bar = prev_enable;
            ctx->config.print_progress_bar = prev_print;
            ctx->config.wait_time = prev_wait;
        }
    };
    ProgressConfigGuard progress_guard(con.context.get());

    // The silence watchdog interrupts the query when no progress is observed
    // for `timeout_ms`; it never fires after `done`.
    std::mutex m;
    std::condition_variable cv;
    bool done = false, fired = false;
    caliper_host::ProgressWatchdog watchdog(static_cast<int64_t>(timeout_ms));
    const auto poll_ms = std::clamp<uint32_t>(timeout_ms / 4, 5, 50);
    std::thread watchdog_thread([&] {
        uint64_t last_rows = 0;
        double last_pct = 0.0;
        std::unique_lock<std::mutex> lock(m);
        while (!done) {
            if (cv.wait_for(lock, std::chrono::milliseconds(poll_ms), [&] { return done; })) {
                break;
            }
            if (con.context) {
                auto qp = con.context->GetQueryProgress();
                const uint64_t rows = qp.GetRowsProcesseed();
                const double pct = qp.GetPercentage();
                if (pct >= 0.0 && (rows != last_rows || pct != last_pct)) {
                    last_rows = rows;
                    last_pct = pct;
                    watchdog.touch();
                }
            }
            if (watchdog.expired()) {
                fired = true;
                con.Interrupt();
                break;
            }
        }
    });
    try {
        auto r = con.SendQuery(std::move(statements[0]));
        watchdog.touch();
        if (r->HasError()) {
            result.error = error_of(*r);
        } else {
            for (duckdb::idx_t i = 0; i < r->ColumnCount(); ++i) {
                result.columns.push_back({r->names[i], r->types[i].ToString()});
            }
            uint64_t seen = 0;
            uint64_t materialized = 0;
            while (true) {
                auto chunk = r->Fetch();
                if (!chunk || chunk->size() == 0) {
                    if (r->HasError()) result.error = error_of(*r);
                    break;
                }
                const uint64_t chunk_rows = static_cast<uint64_t>(chunk->size());
                watchdog.touch(chunk_rows);
                // Skip materializing cells when the chunk lies strictly before
                // `cursor` or after the requested page is already full.
                if (result.rows.size() >= row_limit || (cursor > seen && chunk_rows <= cursor - seen)) {
                    seen += chunk_rows;
                    continue;
                }
                const uint64_t start_row = cursor > seen ? (cursor - seen) : 0;
                const uint64_t remaining = row_limit - static_cast<uint64_t>(result.rows.size());
                const uint64_t take = std::min(chunk_rows - start_row, remaining);
                const duckdb::idx_t begin_idx = static_cast<duckdb::idx_t>(start_row);
                const duckdb::idx_t end_idx = static_cast<duckdb::idx_t>(start_row + take);
                for (duckdb::idx_t row = begin_idx; row < end_idx; ++row) {
                    json values = json::array();
                    for (duckdb::idx_t col = 0; col < chunk->ColumnCount(); ++col) {
                        values.push_back(value_json(chunk->GetValue(col, row)));
                    }
                    result.rows.push_back(std::move(values));
                    ++materialized;
                    if ((materialized & 1023u) == 0) watchdog.touch(1024);
                }
                seen += chunk_rows;
            }
            if (!result.error) {
                result.total_rows = seen;
                const uint64_t returned = static_cast<uint64_t>(result.rows.size());
                if (seen > cursor && returned < (seen - cursor)) {
                    result.truncated = true;
                    result.next_cursor = cursor + returned;
                } else {
                    result.truncated = false;
                    result.next_cursor.reset();
                }
            }
        }
    } catch (const std::exception& e) {
        result.error = error_of(e);
    }
    {
        std::lock_guard<std::mutex> lock(m);
        done = true;
    }
    cv.notify_all();
    watchdog_thread.join();
    try {
        con.Rollback();
    } catch (...) {
    }
    if (result.error && fired) {
        result.error = Error(caliper_codes::kQueryTimeout,
                             "The query made no progress within its silence limit of " + std::to_string(timeout_ms) + " ms.");
    }
    if (result.error) {
        result.rows = json::array();
        result.columns.clear();
        result.total_rows = 0;
        result.truncated = false;
        result.next_cursor.reset();
    }
    result.elapsed_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    return result;
}

Error Db::begin() { return execute("BEGIN TRANSACTION"); }
Error Db::commit() { return execute("COMMIT"); }
Error Db::rollback() { return execute("ROLLBACK"); }

bool Db::has_table_function(const std::string& name) {
    int64_t n = 0;
    if (scalar("SELECT count(*) FROM duckdb_functions() WHERE function_type = 'table' AND function_name = " +
                   sql_literal(name),
               &n)) {
        return false;
    }
    return n > 0;
}

std::string Db::relation_type(const std::string& name) {
    json r;
    if (rows("SELECT table_type FROM information_schema.tables WHERE table_schema = 'main' AND table_name = " +
                 sql_literal(name),
             &r) ||
        r.empty() || !r[0][0].is_string()) {
        return "";
    }
    return r[0][0].get<std::string>();
}

Error Db::drop_relation(const std::string& name) {
    const std::string type = relation_type(name);
    if (type == "VIEW") return execute("DROP VIEW " + sql_identifier(name));
    if (!type.empty()) return execute("DROP TABLE " + sql_identifier(name));
    return {};
}

bool Db::needs_quotes(const std::string& name) {
    int64_t n = 0;
    if (scalar("SELECT count(*) FROM duckdb_keywords() WHERE keyword_name = " + sql_literal(name) +
                   " AND keyword_category <> 'unreserved'",
               &n)) {
        return false;
    }
    return n > 0;
}

bool sql_text_ok(const std::string& s, bool allow_tab) {
    for (unsigned char c : s) {
        if (c == 0) return false;
        if (c < 0x20 && !(allow_tab && c == '\t')) return false;
    }
    return true;
}

std::string sql_literal(const std::string& s) {
    std::string out = "'";
    for (char c : s) {
        if (c == '\'') out += "''";
        else out += c;
    }
    return out + "'";
}

std::string sql_identifier(const std::string& s) {
    std::string out = "\"";
    for (char c : s) {
        if (c == '"') out += "\"\"";
        else out += c;
    }
    return out + "\"";
}

}  // namespace detail
}  // namespace caliper_builder
