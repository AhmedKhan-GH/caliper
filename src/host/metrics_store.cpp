#include "instrument_process/regular_query_files.h"
#include "metrics_store.h"
#include "duckdb_arrow_stream.h"   // shared SQL→Arrow producer (also data.v1)
#include "duckdb_config.h"         // explicit threads/memory_limit (§11)
#include "env_gen.h"
#include "instrument_process/duckdb_remote_query.h"

#include <duckdb.hpp>

#include <atomic>
#include <mutex>
#include <string>
#include <unordered_set>

namespace caliper_host {
namespace {
// Each thread sees the error of ITS last failing query() (the metrics.v1_1
// last_error contract, mirroring data.v1); a shared string would let one
// thread's failure overwrite another's mid-read.
thread_local std::string t_query_error;

duckdb::unique_ptr<duckdb::SQLStatement> metrics_select(duckdb::Connection& connection,
                                                       const std::string& sql) {
    // Parse before execution. The live metrics connection accepts exactly
    // one SELECT through this service.
    try {
        auto stmts = connection.ExtractStatements(sql);
        if (stmts.size() != 1 ||
            stmts[0]->type != duckdb::StatementType::SELECT_STATEMENT) {
            t_query_error =
                "metrics.v1_1.query accepts a single read-only SELECT statement";
            return {};
        }
        return std::move(stmts.front());
    } catch (const std::exception& e) {
        t_query_error = std::string("parse error: ") + e.what();
        return {};
    }
}
}  // namespace

// All state (connection + prepared statements + mutex) lives here so no DuckDB
// type escapes into the header. One connection, one mutex — every public method
// takes the lock, so calls from job threads serialize (metrics.v1 contract).
struct MetricsStore::Impl {
    std::unique_ptr<duckdb::DuckDB>     db;
    std::unique_ptr<duckdb::Connection> con;

    // Prepared once at open; re-bound under the mutex on every write.
    std::unique_ptr<duckdb::PreparedStatement> ins_run;
    std::unique_ptr<duckdb::PreparedStatement> ins_scalar;
    std::unique_ptr<duckdb::PreparedStatement> ins_histogram;
    std::unique_ptr<duckdb::PreparedStatement> ins_image;
    std::unique_ptr<duckdb::PreparedStatement> upd_end_run;
    std::unique_ptr<duckdb::PreparedStatement> upd_hparams;

    std::mutex mu;
    uint64_t   next_id = 1;  // monotonic id source; seeded MAX(id)+1 on open

    // Grows with every change of runs or scalars (revision()); written under
    // mu, read without it.
    std::atomic<uint64_t> revision{1};
    void changed() { revision.fetch_add(1, std::memory_order_release); }

    // Known run ids, kept in sync under mu. Writers probe this instead of a SQL
    // COUNT so a hot training loop (a scalar per step) stays inert-for-unknown
    // without a round-trip per call. Seeded from disk in open().
    std::unordered_set<uint64_t> known_runs;

    // Caller must hold mu.
    bool run_exists(uint64_t run) const {
        return known_runs.count(run) != 0;
    }
};

MetricsStore::MetricsStore() : impl_(std::make_unique<Impl>()) {}
MetricsStore::~MetricsStore() = default;

void MetricsStore::close() {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->ins_run.reset(); impl_->ins_scalar.reset();
    impl_->ins_histogram.reset(); impl_->ins_image.reset();
    impl_->upd_end_run.reset(); impl_->upd_hparams.reset();
    impl_->con.reset();
    impl_->db.reset();
    impl_->known_runs.clear();
    impl_->changed();
}

bool MetricsStore::open(const std::string& path) {
    std::lock_guard<std::mutex> lk(impl_->mu);

    const char* target = (path == ":memory:") ? nullptr : path.c_str();
    // DuckDB throws (e.g. IOException when another Caliper instance holds the
    // file lock) — a failed open must degrade to a no-op service, never
    // terminate the host. Same guard as ArtifactStore/DataStore.
    try {
        duckdb::DBConfig cfg;
        configure_query_files(cfg);
        duckdb_apply_resolved_limits(
            "METRICS", caliper_env::kDuckdbMetricsThreads,
            caliper_env::kDuckdbMetricsMemoryLimit, kMetricsDuckDBLimits,
            [&](int64_t n) { cfg.SetOptionByName("threads", duckdb::Value::BIGINT(n)); },
            [&](const std::string& m) { cfg.SetOptionByName("memory_limit", duckdb::Value(m)); });
        impl_->db  = std::make_unique<duckdb::DuckDB>(target, &cfg);
        impl_->con = std::make_unique<duckdb::Connection>(*impl_->db);
    } catch (const std::exception&) {
        impl_->db.reset();
        impl_->con.reset();
        return false;
    }

    auto run_ddl = [&](const char* sql) {
        auto r = impl_->con->Query(sql);
        return r && !r->HasError();
    };

    bool ok = true;
    ok &= run_ddl("CREATE TABLE IF NOT EXISTS runs ("
                  "id BIGINT PRIMARY KEY, experiment VARCHAR, name VARCHAR, "
                  "done BOOLEAN, hparams VARCHAR)");
    ok &= run_ddl("CREATE TABLE IF NOT EXISTS scalars ("
                  "run BIGINT, tag VARCHAR, step BIGINT, value DOUBLE)");
    ok &= run_ddl("CREATE TABLE IF NOT EXISTS histograms ("
                  "run BIGINT, tag VARCHAR, step BIGINT, count BIGINT, data BLOB)");
    ok &= run_ddl("CREATE TABLE IF NOT EXISTS images ("
                  "run BIGINT, tag VARCHAR, step BIGINT, w INT, h INT, c INT, data BLOB)");
    if (!ok) return false;

    // Seed the in-memory run set and the id counter from any persisted rows so
    // a reopened on-disk store recognizes existing runs and never re-issues an
    // id (next_id = MAX(id)+1).
    {
        auto r = impl_->con->Query("SELECT id FROM runs");
        if (r && !r->HasError()) {
            for (auto chunk = r->Fetch(); chunk; chunk = r->Fetch()) {
                for (duckdb::idx_t row = 0; row < chunk->size(); ++row) {
                    auto id = static_cast<uint64_t>(
                        chunk->GetValue(0, row).GetValue<int64_t>());
                    impl_->known_runs.insert(id);
                    if (id + 1 > impl_->next_id) impl_->next_id = id + 1;
                }
            }
        }
    }

    auto& con = *impl_->con;
    impl_->changed();
    impl_->ins_run       = con.Prepare("INSERT INTO runs VALUES (?, ?, ?, ?, ?)");
    impl_->ins_scalar    = con.Prepare("INSERT INTO scalars VALUES (?, ?, ?, ?)");
    impl_->ins_histogram = con.Prepare("INSERT INTO histograms VALUES (?, ?, ?, ?, ?)");
    impl_->ins_image     = con.Prepare("INSERT INTO images VALUES (?, ?, ?, ?, ?, ?, ?)");
    impl_->upd_end_run   = con.Prepare("UPDATE runs SET done = TRUE WHERE id = ?");
    impl_->upd_hparams   = con.Prepare("UPDATE runs SET hparams = ? WHERE id = ?");

    return impl_->ins_run && impl_->ins_scalar && impl_->ins_histogram &&
           impl_->ins_image && impl_->upd_end_run && impl_->upd_hparams;
}

uint64_t MetricsStore::begin_run(const std::string& experiment,
                                 const std::string& name) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (!impl_->con) return 0;

    uint64_t id = impl_->next_id;
    duckdb::vector<duckdb::Value> args;
    args.push_back(duckdb::Value::BIGINT(static_cast<int64_t>(id)));
    args.push_back(duckdb::Value(experiment));   // VARCHAR, verbatim
    args.push_back(duckdb::Value(name));         // VARCHAR, verbatim
    args.push_back(duckdb::Value::BOOLEAN(false));
    args.push_back(duckdb::Value(duckdb::LogicalType::VARCHAR));  // NULL hparams
    auto res = impl_->ins_run->Execute(args, /*allow_stream_result=*/true);
    if (!res || res->HasError()) return 0;
    impl_->known_runs.insert(id);
    ++impl_->next_id;
    impl_->changed();
    return id;
}

void MetricsStore::end_run(uint64_t run) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (!impl_->con) return;
    impl_->upd_end_run->Execute(static_cast<int64_t>(run));  // no-op if id absent
}

void MetricsStore::scalar(uint64_t run, const std::string& tag,
                          int64_t step, double value) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (!impl_->con || !impl_->run_exists(run)) return;
    duckdb::vector<duckdb::Value> args;
    args.push_back(duckdb::Value::BIGINT(static_cast<int64_t>(run)));
    args.push_back(duckdb::Value(tag));          // VARCHAR, verbatim
    args.push_back(duckdb::Value::BIGINT(step));
    args.push_back(duckdb::Value::DOUBLE(value));
    impl_->ins_scalar->Execute(args, /*allow_stream_result=*/true);
    impl_->changed();
}

void MetricsStore::histogram(uint64_t run, const std::string& tag, int64_t step,
                             const float* values, int64_t count) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (!impl_->con || !impl_->run_exists(run) || count < 0) return;
    if (count > 0 && !values) return;

    duckdb::vector<duckdb::Value> args;
    args.push_back(duckdb::Value::BIGINT(static_cast<int64_t>(run)));
    args.push_back(duckdb::Value(tag));
    args.push_back(duckdb::Value::BIGINT(step));
    args.push_back(duckdb::Value::BIGINT(count));
    args.push_back(duckdb::Value::BLOB(
        reinterpret_cast<duckdb::const_data_ptr_t>(values),
        static_cast<duckdb::idx_t>(count) * sizeof(float)));
    impl_->ins_histogram->Execute(args, /*allow_stream_result=*/true);
}

void MetricsStore::image(uint64_t run, const std::string& tag, int64_t step,
                         const void* bytes, int32_t w, int32_t h, int32_t c) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (!impl_->con || !impl_->run_exists(run)) return;
    if (w < 0 || h < 0 || c < 0) return;

    const size_t n = static_cast<size_t>(w) * static_cast<size_t>(h) *
                     static_cast<size_t>(c);
    if (n > 0 && !bytes) return;

    duckdb::vector<duckdb::Value> args;
    args.push_back(duckdb::Value::BIGINT(static_cast<int64_t>(run)));
    args.push_back(duckdb::Value(tag));
    args.push_back(duckdb::Value::BIGINT(step));
    args.push_back(duckdb::Value::INTEGER(w));
    args.push_back(duckdb::Value::INTEGER(h));
    args.push_back(duckdb::Value::INTEGER(c));
    args.push_back(duckdb::Value::BLOB(
        reinterpret_cast<duckdb::const_data_ptr_t>(bytes), static_cast<duckdb::idx_t>(n)));
    impl_->ins_image->Execute(args, /*allow_stream_result=*/true);
}

void MetricsStore::hparams_json(uint64_t run, const std::string& json_utf8) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (!impl_->con) return;
    duckdb::vector<duckdb::Value> args;
    args.push_back(duckdb::Value(json_utf8));            // VARCHAR, verbatim
    args.push_back(duckdb::Value::BIGINT(static_cast<int64_t>(run)));
    impl_->upd_hparams->Execute(args, /*allow_stream_result=*/true);  // no-op if absent
}

void MetricsStore::delete_run(uint64_t run) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (!impl_->con) return;
    const int64_t id = static_cast<int64_t>(run);
    auto del = [&](const char* sql) {
        auto stmt = impl_->con->Prepare(sql);
        if (!stmt->HasError()) stmt->Execute(id);
    };
    del("DELETE FROM scalars WHERE run = ?");
    del("DELETE FROM histograms WHERE run = ?");
    del("DELETE FROM images WHERE run = ?");
    del("DELETE FROM runs WHERE id = ?");
    impl_->known_runs.erase(run);   // future writes to this id: inert
    impl_->changed();
}

void MetricsStore::clear_all() {
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (!impl_->con) return;
    for (const char* sql : {"DELETE FROM scalars", "DELETE FROM histograms",
                            "DELETE FROM images", "DELETE FROM runs"})
        impl_->con->Query(sql);
    impl_->known_runs.clear();
    impl_->changed();
    // next_id is deliberately NOT reset: artifacts lineage keys on run ids.
}

std::vector<RunInfo> MetricsStore::runs() {
    std::lock_guard<std::mutex> lk(impl_->mu);
    std::vector<RunInfo> out;
    if (!impl_->con) return out;

    auto res = impl_->con->Query(
        "SELECT id, experiment, name, done, hparams FROM runs ORDER BY id");
    if (!res || res->HasError()) return out;

    for (auto chunk = res->Fetch(); chunk; chunk = res->Fetch()) {
        for (duckdb::idx_t row = 0; row < chunk->size(); ++row) {
            RunInfo r;
            r.id         = static_cast<uint64_t>(chunk->GetValue(0, row).GetValue<int64_t>());
            r.experiment = duckdb::StringValue::Get(chunk->GetValue(1, row));
            r.name       = duckdb::StringValue::Get(chunk->GetValue(2, row));
            r.done       = chunk->GetValue(3, row).GetValue<bool>();
            auto hp      = chunk->GetValue(4, row);
            r.hparams    = hp.IsNull() ? std::string() : duckdb::StringValue::Get(hp);
            out.push_back(std::move(r));
        }
    }
    return out;
}

std::vector<std::string> MetricsStore::scalar_tags(uint64_t run) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    std::vector<std::string> out;
    if (!impl_->con) return out;

    auto stmt = impl_->con->Prepare(
        "SELECT DISTINCT tag FROM scalars WHERE run = ?");
    if (!stmt || stmt->HasError()) return out;
    auto res = stmt->Execute(static_cast<int64_t>(run));
    if (!res || res->HasError()) return out;

    for (auto chunk = res->Fetch(); chunk; chunk = res->Fetch()) {
        for (duckdb::idx_t row = 0; row < chunk->size(); ++row) {
            out.push_back(duckdb::StringValue::Get(chunk->GetValue(0, row)));
        }
    }
    return out;
}

std::vector<std::pair<int64_t, double>> MetricsStore::scalars(
    uint64_t run, const std::string& tag) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    std::vector<std::pair<int64_t, double>> out;
    if (!impl_->con) return out;

    // ORDER BY step is the §16 contract: shuffled-order writes read back
    // strictly step-ascending.
    auto stmt = impl_->con->Prepare(
        "SELECT step, value FROM scalars WHERE run = ? AND tag = ? ORDER BY step");
    if (!stmt || stmt->HasError()) return out;
    duckdb::vector<duckdb::Value> args;
    args.push_back(duckdb::Value::BIGINT(static_cast<int64_t>(run)));
    args.push_back(duckdb::Value(tag));
    auto res = stmt->Execute(args, /*allow_stream_result=*/true);
    if (!res || res->HasError()) return out;

    for (auto chunk = res->Fetch(); chunk; chunk = res->Fetch()) {
        for (duckdb::idx_t row = 0; row < chunk->size(); ++row) {
            out.emplace_back(chunk->GetValue(0, row).GetValue<int64_t>(),
                             chunk->GetValue(1, row).GetValue<double>());
        }
    }
    return out;
}

uint64_t MetricsStore::revision() const {
    return impl_->revision.load(std::memory_order_acquire);
}

std::vector<ScalarSeriesInfo> MetricsStore::scalar_series() {
    std::lock_guard<std::mutex> lk(impl_->mu);
    std::vector<ScalarSeriesInfo> out;
    if (!impl_->con) return out;
    // The row ID breaks ties when more than one point has the largest step.
    auto res = impl_->con->Query(
        "SELECT run, tag, COUNT(*), MAX(step), ARG_MAX(value, (step, rowid)) "
        "FROM scalars GROUP BY run, tag ORDER BY run, tag");
    if (!res || res->HasError()) return out;
    for (auto chunk = res->Fetch(); chunk; chunk = res->Fetch()) {
        for (duckdb::idx_t row = 0; row < chunk->size(); ++row) {
            ScalarSeriesInfo s;
            s.run       = static_cast<uint64_t>(chunk->GetValue(0, row).GetValue<int64_t>());
            s.tag       = duckdb::StringValue::Get(chunk->GetValue(1, row));
            s.points    = chunk->GetValue(2, row).GetValue<int64_t>();
            s.last_step = chunk->GetValue(3, row).GetValue<int64_t>();
            s.last_value = chunk->GetValue(4, row).GetValue<double>();
            out.push_back(std::move(s));
        }
    }
    return out;
}

std::vector<std::pair<int64_t, double>> MetricsStore::scalars(uint64_t run, const std::string& tag,
                                                              uint64_t last) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    std::vector<std::pair<int64_t, double>> out;
    if (!impl_->con || last == 0) return out;
    auto stmt = impl_->con->Prepare(
        "SELECT step, value FROM (SELECT step, value FROM scalars WHERE run = ? AND tag = ? "
        "ORDER BY step DESC LIMIT ?) ORDER BY step");
    if (!stmt || stmt->HasError()) return out;
    duckdb::vector<duckdb::Value> args;
    args.push_back(duckdb::Value::BIGINT(static_cast<int64_t>(run)));
    args.push_back(duckdb::Value(tag));
    args.push_back(duckdb::Value::BIGINT(static_cast<int64_t>(last > (uint64_t)INT64_MAX ? INT64_MAX : last)));
    auto res = stmt->Execute(args, /*allow_stream_result=*/true);
    if (!res || res->HasError()) return out;
    for (auto chunk = res->Fetch(); chunk; chunk = res->Fetch()) {
        for (duckdb::idx_t row = 0; row < chunk->size(); ++row) {
            out.emplace_back(chunk->GetValue(0, row).GetValue<int64_t>(),
                             chunk->GetValue(1, row).GetValue<double>());
        }
    }
    return out;
}

bool MetricsStore::query(const std::string& sql, ArrowArrayStream* out) {
    if (!out) { t_query_error = "null output stream"; return false; }
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (!impl_->con) { t_query_error = "metrics store is not open"; return false; }

    if (!metrics_select(*impl_->con, sql)) return false;

    auto result = impl_->con->Query(sql);   // materializes fully
    if (!result || result->HasError()) {
        t_query_error = result ? result->GetError() : "query failed";
        return false;
    }

    arrow_stream::fill(std::move(result), impl_->con->context->GetClientProperties(), out);
    return true;
}

bool MetricsStore::query_remote(const std::string& sql,
                                RemoteQueryCancellation& cancellation,
                                const RemoteArrowConsumer& consume) {
    auto lock = cancellation.lock_store(impl_->mu);
    if (!lock) { t_query_error = kRemoteQueryCancelled; return false; }
    if (!impl_->con) { t_query_error = "metrics store is not open"; return false; }
    auto& con = *impl_->con;
    return run_remote_query(con, cancellation, &consume, t_query_error,
                            [&]() -> duckdb::unique_ptr<duckdb::QueryResult> {
        auto statement = metrics_select(con, sql);
        if (!statement) return {};
        return con.SendQuery(std::move(statement), remote_query_parameters());
    });
}

std::string MetricsStore::last_error() const { return t_query_error; }

std::vector<HistogramInfo> MetricsStore::histograms(uint64_t run,
                                                    const std::string& tag) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    std::vector<HistogramInfo> out;
    if (!impl_->con) return out;

    auto stmt = impl_->con->Prepare(
        "SELECT step, count, octet_length(data) FROM histograms "
        "WHERE run = ? AND tag = ? ORDER BY step");
    if (!stmt || stmt->HasError()) return out;
    duckdb::vector<duckdb::Value> args;
    args.push_back(duckdb::Value::BIGINT(static_cast<int64_t>(run)));
    args.push_back(duckdb::Value(tag));
    auto res = stmt->Execute(args, /*allow_stream_result=*/true);
    if (!res || res->HasError()) return out;

    for (auto chunk = res->Fetch(); chunk; chunk = res->Fetch()) {
        for (duckdb::idx_t row = 0; row < chunk->size(); ++row) {
            HistogramInfo h;
            h.step        = chunk->GetValue(0, row).GetValue<int64_t>();
            h.count       = chunk->GetValue(1, row).GetValue<int64_t>();
            h.byte_length = chunk->GetValue(2, row).GetValue<int64_t>();
            out.push_back(h);
        }
    }
    return out;
}

}  // namespace caliper_host
