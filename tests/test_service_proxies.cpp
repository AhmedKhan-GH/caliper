#include <doctest/doctest.h>

#include <caliper/embed.h>
#include <caliper/services/artifacts_v1.h>
#include <caliper/services/data_v1.h>
#include <caliper/services/feed_v1.h>
#include <caliper/services/log_v1.h>
#include <caliper/services/metrics_v1_1.h>

#include <arrow/c/bridge.h>
#include <arrow/record_batch.h>
#include <arrow/table.h>

#include "feed_store.h"
#include "host_services.h"
#include "job_system.h"
#include "instrument_process/service_proxy.h"
#include "instrument_process/arrow_stream.h"
#include "instrument_process/data_session.h"
#include "test_temp.h"

#include <array>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <future>
#include <iterator>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>
#include <fcntl.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

namespace {
namespace ipc = caliper_surface::service;
namespace fs = std::filesystem;

struct AppData {
    const fs::path root = caliper_test::unique_temp_path("service-proxies");

    ~AppData() {
        std::error_code error;
        fs::remove_all(root, error);
    }
};

class AppStores {
public:
    AppStores() {
        const auto data_dir = data_.root.string();
        CaliperCoreDesc desc{};
        desc.struct_size = sizeof(desc);
        desc.renderer = CALIPER_RENDERER_DEFAULT;
        desc.data_dir = data_dir.c_str();
        core_.reset(caliper_core_create(&desc));
        REQUIRE(core_ != nullptr);
    }

private:
    AppData data_;
    std::unique_ptr<CaliperCore, decltype(&caliper_core_shutdown)> core_{
        nullptr, caliper_core_shutdown};
};

class ServiceSession {
public:
    ServiceSession() {
        REQUIRE(socketpair(AF_UNIX, SOCK_STREAM, 0, frames_.fds.data()) == 0);
        server_ = ipc::Server::start(frames_.fds[0]);
        REQUIRE(server_ != nullptr);
        connected_ = ipc::start_client(frames_.fds[1]);
        REQUIRE(connected_);
    }

    ~ServiceSession() {
        if (connected_) ipc::stop_client();
    }

private:
    struct FrameSockets {
        std::array<int, 2> fds{-1, -1};

        ~FrameSockets() {
            for (int fd : fds) {
                if (fd >= 0) close(fd);
            }
        }
    };

    FrameSockets frames_;
    std::unique_ptr<ipc::Server> server_;
    bool connected_ = false;
};

template<class Table>
struct ServiceTables {
    explicit ServiceTables(const char* id)
        : direct(static_cast<const Table*>(caliper_host::services_get(id))),
          proxy(static_cast<const Table*>(ipc::proxy_table(id))) {
        REQUIRE(direct != nullptr);
        REQUIRE(proxy != nullptr);
    }

    const Table* direct;
    const Table* proxy;
};

struct StreamOutput {
    ArrowArrayStream stream{};

    ~StreamOutput() {
        if (stream.release) stream.release(&stream);
    }
};

using Query = bool (*)(const char*, ArrowArrayStream*);

std::shared_ptr<arrow::Table> read_table(Query query, const std::string& input) {
    INFO(input);
    StreamOutput output;
    REQUIRE(query(input.c_str(), &output.stream));
    auto reader = arrow::ImportRecordBatchReader(&output.stream);
    REQUIRE_MESSAGE(reader.ok(), reader.status().ToString());
    auto table = (*reader)->ToTable();
    REQUIRE_MESSAGE(table.ok(), table.status().ToString());
    return *table;
}

template<class Table>
void check_failed_query(const ServiceTables<Table>& service, Query direct, Query proxy,
                        const char* input) {
    INFO(input);
    const auto check = [&](const Table& api, Query query) {
        int marker = 0;
        StreamOutput output;
        output.stream.private_data = &marker;
        output.stream.release = [](ArrowArrayStream* stream) { stream->release = nullptr; };
        const auto original = output.stream;

        CHECK_FALSE(query(input, &output.stream));
        CHECK(output.stream.get_schema == original.get_schema);
        CHECK(output.stream.get_next == original.get_next);
        CHECK(output.stream.get_last_error == original.get_last_error);
        CHECK(output.stream.release == original.release);
        CHECK(output.stream.private_data == original.private_data);
        const char* error = api.last_error();
        REQUIRE(error != nullptr);
        REQUIRE(*error != '\0');
        return std::string(error);
    };
    const auto direct_error = check(*service.direct, direct);
    CHECK(check(*service.proxy, proxy) == direct_error);
}

uint64_t write_metrics(const CaliperMetricsV1& metrics) {
    const auto run = metrics.begin_run("service parity", "train");
    REQUIRE(run != 0);
    metrics.scalar(run, "loss", 12, 0.125);
    const float samples[] = {-1.5f, 0.0f, 3.25f};
    metrics.histogram(run, "weights", 13, samples, std::size(samples));

    uint8_t pixels[] = {0, 1, 127, 255, 4, 5};
    CaliperTensor image{};
    image.struct_size = sizeof(image);
    image.device = CALIPER_DEV_CPU;
    image.dtype = CALIPER_DT_U8;
    image.ndim = 3;
    image.shape[0] = 1;
    image.shape[1] = 2;
    image.shape[2] = 3;
    image.strides[0] = 6;
    image.strides[1] = 3;
    image.strides[2] = 1;
    image.data = pixels;
    metrics.image(run, "preview", 14, &image);
    metrics.hparams_json(run, R"({"epochs":2})");
    metrics.end_run(run);
    return run;
}

std::string metric_rows(uint64_t run) {
    return "SELECT r.experiment, r.name, r.hparams, "
           "s.tag AS scalar_tag, s.step AS scalar_step, s.value, "
           "h.tag AS hist_tag, h.step AS hist_step, h.count, h.data AS histogram, "
           "i.tag AS image_tag, i.step AS image_step, i.w, i.h, i.c, i.data AS image "
           "FROM runs r JOIN scalars s ON s.run = r.id "
           "JOIN histograms h ON h.run = r.id JOIN images i ON i.run = r.id "
           "WHERE r.done AND r.id = " + std::to_string(run);
}

using LogLine = std::pair<CaliperLogLevel, std::string>;

struct LogCapture {
    std::mutex mutex;
    std::vector<LogLine> lines;

    LogCapture() {
        caliper_host::set_instrument_log_sink(
            [](void* userdata, CaliperLogLevel level, const char* text) {
                auto& capture = *static_cast<LogCapture*>(userdata);
                std::lock_guard lock(capture.mutex);
                capture.lines.emplace_back(level, text);
            },
            this);
    }

    ~LogCapture() {
        caliper_host::set_instrument_log_sink(nullptr, nullptr);
    }
};

CaliperFeedChannelInfo channel_info(const CaliperFeedV1& feed, const std::string& id) {
    for (uint32_t index = 0; index < feed.channel_count(); ++index) {
        CaliperFeedChannelInfo info{};
        info.struct_size = sizeof(info);
        if (feed.channel_info(index, &info) && id == info.id) return info;
    }
    FAIL("Feed channel is missing: ", id);
    return {};
}

template<size_t Count>
void check_feed_read(const ServiceTables<CaliperFeedV1>& feed, const char* id,
                     uint64_t start, uint64_t first, uint64_t last) {
    std::array<CaliperFeedSample, Count> direct{}, proxy{};
    uint64_t direct_cursor = start;
    uint64_t proxy_cursor = start;
    REQUIRE(feed.direct->read(id, direct.data(), Count, &direct_cursor) == Count);
    REQUIRE(feed.proxy->read(id, proxy.data(), Count, &proxy_cursor) == Count);
    CHECK(direct.front().seq == first);
    CHECK(direct_cursor == last);
    CHECK(proxy_cursor == direct_cursor);
    for (size_t i = 0; i < Count; ++i) {
        CHECK(proxy[i].seq == direct[i].seq);
        CHECK(proxy[i].t_ns == direct[i].t_ns);
        CHECK(proxy[i].value == direct[i].value);
    }
}
} // namespace

TEST_CASE("service proxies: metrics persist the same run and payloads over IPC") {
    AppStores stores;
    ServiceSession session;
    // start_client reserves this thread for frame calls. get() forwards a
    // failed REQUIRE to doctest after the worker exits.
    std::async(std::launch::async, [] {
        const ServiceTables<CaliperMetricsV1> metrics(CALIPER_METRICS_V1);
        const ServiceTables<CaliperMetricsV1_1> reader(CALIPER_METRICS_V1_1);
        const auto direct_run = write_metrics(*metrics.direct);
        const auto proxy_run = write_metrics(*metrics.proxy);
        REQUIRE(proxy_run != direct_run);
        const auto direct = read_table(reader.direct->query, metric_rows(direct_run));
        REQUIRE(direct->num_rows() == 1);
        const auto written_by_proxy = read_table(reader.direct->query, metric_rows(proxy_run));
        CHECK(direct->Equals(*written_by_proxy, /*check_metadata=*/true));

        const auto read_by_proxy = read_table(reader.proxy->query, metric_rows(proxy_run));
        CHECK(written_by_proxy->Equals(*read_by_proxy, /*check_metadata=*/true));
        check_failed_query(reader, reader.direct->query, reader.proxy->query, "DELETE FROM runs");
    }).get();
}

TEST_CASE("service proxies: Arrow queries preserve datasets, schemas and rows") {
    AppStores stores;
    ServiceSession session;
    std::async(std::launch::async, [] {
        const ServiceTables<CaliperDataV1> data(CALIPER_DATA_V1);
        {
            StreamOutput create;
            REQUIRE(data.direct->query(
                "CREATE TABLE points AS SELECT 7::BIGINT AS sample, 'train' AS label",
                &create.stream));
        }
        REQUIRE(data.direct->register_dataset("direct_points", "points"));
        REQUIRE(data.proxy->register_dataset("proxy_points", "points"));
        const auto dataset = read_table(data.direct->open_dataset, "direct_points");
        REQUIRE(dataset->num_rows() == 1);
        const auto registered_by_proxy = read_table(data.direct->open_dataset, "proxy_points");
        CHECK(dataset->Equals(*registered_by_proxy, /*check_metadata=*/true));
        const auto opened_by_proxy = read_table(data.proxy->open_dataset, "proxy_points");
        CHECK(registered_by_proxy->Equals(*opened_by_proxy, /*check_metadata=*/true));

        AppData files;
        fs::create_directories(files.root);
        const auto csv = files.root / "samples.csv";
        std::ofstream(csv) << "value\n3\n";
        REQUIRE(data.proxy->register_dataset("sample_file", csv.c_str()));
        CHECK(read_table(data.proxy->open_dataset, "sample_file")->num_rows() == 1);
        const auto special = files.root / "stream.csv";
        int pipe_fds[2];
        REQUIRE(pipe(pipe_fds) == 0);
        constexpr char rows[] = "value\n3\n";
        REQUIRE(write(pipe_fds[1], rows, sizeof(rows) - 1) == sizeof(rows) - 1);
        close(pipe_fds[1]);
        fs::create_symlink("/dev/fd/" + std::to_string(pipe_fds[0]), special);
        CHECK_FALSE(data.proxy->register_dataset("sample_device", special.c_str()));
        CHECK(std::string(data.proxy->last_error()).find("regular file") != std::string::npos);
        close(pipe_fds[0]);

        // A database file attached out of process keeps DuckDB's write lock, thus another
        // process sees the lock while the file is attached.
        const auto attached = files.root / "attached.duckdb";
        {
            StreamOutput attach;
            const std::string sql = "ATTACH '" + attached.string() + "' AS attached_db";
            REQUIRE(data.proxy->query(sql.c_str(), &attach.stream));
        }
        struct Detach {
            const ServiceTables<CaliperDataV1>& data;
            ~Detach() {
                StreamOutput detach;
                data.proxy->query("DETACH DATABASE IF EXISTS attached_db", &detach.stream);
            }
        } detach_at_exit{data};
        const pid_t probe = fork();
        if (probe == 0) {
            const int fd = open(attached.c_str(), O_RDWR);
            struct flock lock{};
            lock.l_type = F_WRLCK;
            lock.l_whence = SEEK_SET;
            _exit(fd >= 0 && fcntl(fd, F_GETLK, &lock) == 0 && lock.l_type != F_UNLCK ? 0 : 1);
        }
        REQUIRE(probe > 0);
        int probe_status = 0;
        REQUIRE(waitpid(probe, &probe_status, 0) == probe);
        CHECK((WIFEXITED(probe_status) && WEXITSTATUS(probe_status) == 0));

        const auto empty_sql = "SELECT * FROM points WHERE FALSE";
        const auto empty = read_table(data.direct->query, empty_sql);
        REQUIRE(empty->num_rows() == 0);
        CHECK(empty->Equals(*read_table(data.proxy->query, empty_sql), /*check_metadata=*/true));

        // 5,000 rows span DuckDB's standard 2,048-row vectors.
        const auto multi_sql =
            "SELECT i AS sample, CASE WHEN i % 3 = 0 THEN NULL ELSE 'row-' || i END AS label, "
            "i % 2 = 0 AS even FROM range(5000) AS samples(i) ORDER BY i";
        const auto multi = read_table(data.direct->query, multi_sql);
        REQUIRE(multi->num_rows() == 5000);
        CHECK(multi->Equals(*read_table(data.proxy->query, multi_sql), /*check_metadata=*/true));

        const auto pivot_sql = "PIVOT points ON label USING sum(sample)";
        const auto pivot = read_table(data.direct->query, pivot_sql);
        CHECK(pivot->Equals(*read_table(data.proxy->query, pivot_sql), true));

        const char* batch = "CREATE TEMP TABLE batch_values (n INTEGER); SELECT 3 AS first; "
                            "INSERT INTO batch_values VALUES (4); SELECT n FROM batch_values";
        CHECK(read_table(data.direct->query, batch)->Equals(*read_table(data.proxy->query, batch)));
        CHECK(read_table(data.proxy->query, "SELECT * FROM batch_values")->num_rows() == 1);

        const auto enum_sql = "SELECT 'second'::ENUM('first', 'second') AS category";
        const auto dictionary = read_table(data.direct->query, enum_sql);
        CHECK(dictionary->Equals(*read_table(data.proxy->query, enum_sql), true));

        // A BIGINT column of this length cannot fit in one IPC reply. The
        // next query must still use the same store connection successfully.
        const auto oversized = "SELECT * FROM range(" +
            std::to_string(ipc::kMessageBytes / sizeof(int64_t) + 1) + ")";
        StreamOutput rejected;
        CHECK_FALSE(data.proxy->query(oversized.c_str(), &rejected.stream));
        CHECK(rejected.stream.release == nullptr);
        CHECK(std::string(data.proxy->last_error()).find("app.instrument_process_result_limit") != std::string::npos);
        CHECK(read_table(data.proxy->open_dataset, "proxy_points")->Equals(*dataset));

        check_failed_query(data, data.direct->open_dataset, data.proxy->open_dataset,
                           "missing_points");
        const std::string last_error = data.proxy->last_error();
        CHECK(read_table(data.proxy->query, empty_sql)->num_rows() == 0);
        CHECK(data.proxy->last_error() == last_error);
    }).get();
}

TEST_CASE("service proxies: a child exit releases a pending data query") {
    AppStores stores;
    caliper_host::RemoteQueryCancellation cancel;
    caliper_host::DataStore::RemoteSession holder(caliper_host::host_data_store(), cancel);
    REQUIRE(holder.query("SELECT 1", [&](ArrowArrayStream&, std::string&, size_t&) {
        // The app store stays locked until this callback returns.
        int frames[2], input[2];
        REQUIRE(socketpair(AF_UNIX, SOCK_STREAM, 0, frames) == 0);
        REQUIRE(socketpair(AF_UNIX, SOCK_STREAM, 0, input) == 0);
        auto server = ipc::Server::start(frames[0]);
        REQUIRE(server);
        int store = ipc::accept_lane(frames[1]);
        int status = ipc::accept_lane(frames[1]);
        REQUIRE(store >= 0);
        REQUIRE(status >= 0);
        close(frames[0]);
        close(frames[1]);

        ipc::Message query{ipc::Op::data_query};
        query.name = "SELECT 1";
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(ipc::kCallTimeoutMs);
        REQUIRE(ipc::send_message(input[0], query, deadline));
        shutdown(input[0], SHUT_WR);
        // After fork the child uses only async-signal-safe system calls.
        auto child = fork();
        if (child == 0) {
            char bytes[256];
            ssize_t n;
            while ((n = read(input[1], bytes, sizeof(bytes))) > 0) {
                if (write(store, bytes, n) != n) _exit(1);
            }
            _exit(n == 0 ? 0 : 1);
        }
        REQUIRE(child > 0);
        close(input[0]);
        close(input[1]);
        close(store);
        close(status);
        int result = 0;
        REQUIRE(waitpid(child, &result, 0) == child);
        REQUIRE(WIFEXITED(result));
        REQUIRE(WEXITSTATUS(result) == 0);
        while (!server->finish() && std::chrono::steady_clock::now() < deadline)
            std::this_thread::sleep_for(std::chrono::milliseconds(ipc::kRefreshMs));
        CHECK(server->finish());
        return true;
    }));
}

TEST_CASE("service proxies: incomplete Arrow replies leave the output untouched") {
    AppStores stores;
    const ServiceTables<CaliperDataV1> data(CALIPER_DATA_V1);
    StreamOutput input, output;
    REQUIRE(data.direct->query("SELECT 1 AS value", &input.stream));
    auto reply = ipc::encode_table(input.stream);
    REQUIRE(reply.op == ipc::Op::ok);
    std::string error;
    auto wrong_op = reply;
    wrong_op.op = ipc::Op::data_query;
    CHECK_FALSE(ipc::decode_table(std::move(wrong_op), &output.stream, error));
    // Remove one byte of the batch body but leave the standard IPC end marker.
    reply.bytes.erase(reply.bytes.end() - 9);
    CHECK_FALSE(ipc::decode_table(std::move(reply), &output.stream, error));
    CHECK(output.stream.release == nullptr);
}

TEST_CASE("service proxies: data transactions end with the instrument") {
    AppStores stores;
    const ServiceTables<CaliperDataV1> data(CALIPER_DATA_V1);
    std::async(std::launch::async, [&] {
        read_table(data.direct->query, "CREATE TABLE samples (value BIGINT)");
    }).get();

    {
        ServiceSession session;
        std::async(std::launch::async, [&] {
            read_table(data.proxy->query, "CREATE TEMP TABLE local_sample AS SELECT 7 AS value");
            REQUIRE(data.proxy->register_dataset("local_dataset", "local_sample"));
            CHECK(read_table(data.proxy->open_dataset, "local_dataset")->num_rows() == 1);
            read_table(data.proxy->query, "BEGIN");
            read_table(data.proxy->query, "INSERT INTO samples VALUES (7)");
            CHECK(read_table(data.proxy->query, "SELECT value FROM samples")->num_rows() == 1);
            CHECK(read_table(data.direct->query, "SELECT value FROM samples")->num_rows() == 0);
        }).get();
    }

    {
        ServiceSession session;
        std::async(std::launch::async, [&] {
            StreamOutput rejected;
            REQUIRE_FALSE(data.proxy->query("COMMIT", &rejected.stream));
            CHECK_FALSE(data.proxy->open_dataset("local_dataset", &rejected.stream));
            CHECK(read_table(data.proxy->query, "SELECT value FROM samples")->num_rows() == 0);
            read_table(data.proxy->query, "BEGIN");
            read_table(data.proxy->query, "INSERT INTO samples VALUES (8)");
            CHECK_FALSE(data.proxy->query("PIVOT samples ON value USING sum(missing)", &rejected.stream));
            CHECK(read_table(data.proxy->query, "SELECT value FROM samples")->num_rows() == 1);
            read_table(data.proxy->query, "COMMIT");
            CHECK(read_table(data.direct->query, "SELECT value FROM samples")->num_rows() == 1);
        }).get();
    }
}

TEST_CASE("service proxies: a rejected write result rolls back the write") {
    AppStores stores;
    caliper_host::RemoteQueryCancellation cancel;
    caliper_host::DataStore::RemoteSession conversion(caliper_host::host_data_store(), cancel);
    // A small conversion budget tests nested values without a large allocation.
    REQUIRE_FALSE(conversion.query("SELECT [{'label': repeat('a', 256)}]", [](
            ArrowArrayStream& stream, std::string& error, size_t& remaining) {
        remaining = 128;
        ArrowArray batch{};
        const auto result = stream.get_next(&stream, &batch);
        if (batch.release) batch.release(&batch);
        if (result) error = stream.get_last_error(&stream);
        return result == 0;
    }));
    CHECK(caliper_host::host_data_store().last_error().find("app.instrument_process_result_limit") != std::string::npos);
    ServiceSession session;
    std::async(std::launch::async, [] {
        const ServiceTables<CaliperDataV1> data(CALIPER_DATA_V1);
        read_table(data.direct->query, "CREATE TABLE samples (value BIGINT)");
        // The string alone fills the IPC reply before the schema and batch headers.
        const auto oversized = "INSERT INTO samples VALUES (7) RETURNING repeat(value::VARCHAR, " +
            std::to_string(ipc::kMessageBytes) + ")";
        StreamOutput rejected;
        REQUIRE_FALSE(data.proxy->query(oversized.c_str(), &rejected.stream));
        CHECK(rejected.stream.release == nullptr);
        CHECK(std::string(data.proxy->last_error()).find("app.instrument_process_result_limit") != std::string::npos);
        CHECK(read_table(data.direct->query, "SELECT value FROM samples")->num_rows() == 0);
        CHECK(read_table(data.proxy->query, "INSERT INTO samples VALUES (8) RETURNING value")->num_rows() == 1);
        CHECK(read_table(data.direct->query, "SELECT value FROM samples")->num_rows() == 1);
    }).get();
}

TEST_CASE("service proxies: artifacts keep embedded NUL bytes") {
    AppStores stores;
    ServiceSession session;
    std::async(std::launch::async, [] {
        const ServiceTables<CaliperArtifactsV1> artifacts(CALIPER_ARTIFACTS_V1);
        const std::string bytes{"A\0B\0", 4};
        char proxy_digest[65]{};
        REQUIRE(artifacts.proxy->put("proxy.bin", bytes.data(), bytes.size(), 0, proxy_digest));
        CHECK(artifacts.proxy->exists("proxy.bin"));
        CHECK(artifacts.direct->exists("proxy.bin"));
        const char* proxy_path = artifacts.proxy->path_of("proxy.bin");
        REQUIRE(proxy_path != nullptr);
        const std::string path = proxy_path;
        const char* direct_path = artifacts.direct->path_of("proxy.bin");
        REQUIRE(direct_path != nullptr);
        CHECK(path == direct_path);

        std::ifstream file(path, std::ios::binary);
        REQUIRE(file.is_open());
        const std::string stored{std::istreambuf_iterator<char>(file), {}};
        CHECK(stored == bytes);

        char direct_digest[65]{};
        REQUIRE(artifacts.direct->put("direct.bin", bytes.data(), bytes.size(), 0, direct_digest));
        CHECK(std::string_view(proxy_digest, sizeof(proxy_digest)) ==
              std::string_view(direct_digest, sizeof(direct_digest)));
    }).get();
}

TEST_CASE("service proxies: the log sink receives the same lines and levels") {
    AppStores stores;
    LogCapture capture;
    const ServiceTables<CaliperLogV1> log(CALIPER_LOG_V1);
    const std::vector<LogLine> lines{{CALIPER_LOG_DEBUG, "detail"},
                                     {CALIPER_LOG_INFO, "progress 50%"},
                                     {CALIPER_LOG_WARN, "retry"},
                                     {CALIPER_LOG_ERROR, "failed"}};
    for (const auto& [level, text] : lines) log.direct->log(level, text.c_str());
    CHECK(capture.lines == lines);
    capture.lines.clear();

    {
        ServiceSession session;
        for (const auto& [level, text] : lines) log.proxy->log(level, text.c_str());
    } // Stop drains the log queue, and server teardown joins the sink caller.
    CHECK(capture.lines == lines);
}

TEST_CASE("service proxies: a feed tail and an overrun preserve the reader cursor") {
    AppStores stores;
    const auto id = caliper_test::unique_temp_path("proxy-feed").filename().string();
    auto& store = caliper_host::host_feed_store();
    REQUIRE(store.add_channel(id, "Parity feed", "ms", 10.0f, 3));
    REQUIRE(store.push(id, 100, 0.5f) == 1);

    ServiceSession session;
    const ServiceTables<CaliperFeedV1> feed(CALIPER_FEED_V1);
    CHECK(feed.proxy->caps() == feed.direct->caps());
    const auto direct_info = channel_info(*feed.direct, id);
    const auto proxy_info = channel_info(*feed.proxy, id);
    CHECK(std::string(proxy_info.name) == direct_info.name);
    CHECK(std::string(proxy_info.units) == direct_info.units);
    CHECK(proxy_info.nominal_hz == direct_info.nominal_hz);
    check_feed_read<1>(feed, id.c_str(), 0, 1, 1);

    for (int64_t i = 2; i <= 6; ++i) REQUIRE(store.push(id, i * 100, i + 0.5f) == i);

    // Wait for the published sequence. The service call timeout bounds the
    // hang guard, and the refresh interval sets the poll cadence.
    using Clock = std::chrono::steady_clock;
    const auto deadline = Clock::now() + std::chrono::milliseconds(ipc::kCallTimeoutMs);
    uint64_t newest = 0;
    do {
        CaliperFeedSample sample{};
        newest = 0;
        feed.proxy->read(id.c_str(), &sample, 1, &newest);
        if (newest == 6) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(ipc::kRefreshMs));
    } while (Clock::now() < deadline);
    REQUIRE(newest == 6);

    check_feed_read<2>(feed, id.c_str(), 0, 5, 6);
    check_feed_read<3>(feed, id.c_str(), 1, 4, 6);
}

TEST_CASE("service proxies: the Jobs tray shows progress and cancels the instrument job") {
    AppStores stores;
    ServiceSession session;
    auto& jobs = caliper_host::host_job_system();
    const auto label = caliper_test::unique_temp_path("proxy-job").filename().string();
    const auto id = jobs.submit(label, [](void*, const CaliperJobControl* control) {
        control->progress(control, 0.5f, "working");
        while (!control->cancelled(control))
            std::this_thread::yield();
        control->progress(control, 0.5f, "cancelled");
    }, nullptr);
    REQUIRE(id != 0);

    // Observe delivered rows. State arrival ends the wait, while assertions
    // below check the content independently of the publication event.
    const auto published = [&](const auto& arrived) {
        for (;;) {
            for (const auto& row : jobs.views())
                if (arrived(row)) return row;
            std::this_thread::yield();
        }
    };
    const auto running = published([&](const auto& row) {
        return row.id != id && row.label == label && (!row.message.empty() || !row.running);
    });
    const auto tray_id = running.id;
    REQUIRE(tray_id != 0);
    CHECK(running.running);
    CHECK(running.progress == 0.5f);
    CHECK(running.message == "working");
    CHECK_FALSE(running.failed);
    jobs.request_cancel(tray_id);
    const auto finished = published([&](const auto& row) {
        return row.id == tray_id && !row.running;
    });
    CHECK(finished.label == label);
    CHECK(finished.progress == 0.5f);
    CHECK(finished.message == "Stopped.");
    CHECK_FALSE(finished.failed);
    CHECK_FALSE(jobs.is_running(id));
}
