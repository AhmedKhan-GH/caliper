#include "service_proxy.h"
#include "arrow_stream.h"
#include "feed_proxy.h"
#include "remote_jobs.h"
#include "host_services.h"
#include "data_session.h"
#include "metrics_store.h"

#include <caliper/services/artifacts_v1.h>
#include <caliper/services/metrics_v1_1.h>
#include <atomic>
#include <cstring>
#include <thread>
#include <set>

namespace caliper_surface::service {
namespace {
template<class Table> const Table& local(const char* id) {
    return *static_cast<const Table*>(caliper_host::services_get(id));
}

using caliper_host::RemoteQueryCancellation;

Message dispatch(Message& q, RemoteQueryCancellation& cancellation,
                 caliper_host::DataStore::RemoteSession& data) {
    auto& metrics = local<CaliperMetricsV1_1>(CALIPER_METRICS_V1_1);
    auto& artifacts = local<CaliperArtifactsV1>(CALIPER_ARTIFACTS_V1);
    const char* name = q.name.c_str();
    Message result{Op::ok};
    switch (q.op) {
    case Op::log:
        local<CaliperLogV1>(CALIPER_LOG_V1).log(
            q.flags <= CALIPER_LOG_ERROR ? static_cast<CaliperLogLevel>(q.flags) : CALIPER_LOG_INFO, q.text.c_str());
        break;
    case Op::begin_run: result.id = metrics.begin_run(name, q.text.c_str()); break;
    case Op::end_run: metrics.end_run(q.id); break;
    case Op::scalar: metrics.scalar(q.id, name, q.step, q.value); break;
    case Op::hparams: metrics.hparams_json(q.id, name); break;
    case Op::histogram: {
        if (q.bytes.size() % sizeof(float)) return failure("Invalid histogram length.");
        std::vector<float> values(q.bytes.size() / sizeof(float));
        if (!values.empty()) std::memcpy(values.data(), q.bytes.data(), q.bytes.size());
        metrics.histogram(q.id, name, q.step, values.data(), values.size());
        break;
    }
    case Op::image: {
        CaliperTensor t{};
        t.struct_size = sizeof(t);
        t.ndim = 3;
        t.dtype = CALIPER_DT_U8;
        t.device = CALIPER_DEV_CPU;
        t.data = q.bytes.data();
        uint64_t length = 1;
        for (int i = 2; i >= 0; --i) {
            if (q.shape[i] > INT32_MAX || (length && q.shape[i] > kMessageBytes / length))
                return failure("Invalid image shape.");
            t.strides[i] = length;
            t.shape[i] = q.shape[i];
            length *= q.shape[i];
        }
        if (length != q.bytes.size()) return failure("Invalid image length.");
        metrics.image(q.id, name, q.step, &t);
        break;
    }
    case Op::metrics_query:
    case Op::data_query:
    case Op::open_dataset: {
        auto& runs = caliper_host::host_metrics_store();
        auto encode = [&](ArrowArrayStream& stream, std::string& error, size_t& remaining) {
            result = encode_table(stream, &remaining);
            if (result.op == Op::error) {
                error = std::move(result.text);
                return false;
            }
            return true;
        };
        if (q.op == Op::metrics_query) {
            if (!runs.query_remote(q.name, cancellation, encode)) return failure(runs.last_error());
        } else if (q.op == Op::data_query) {
            if (!data.query(q.name, encode)) return failure(caliper_host::host_data_store().last_error());
        } else if (!data.open_dataset(q.name, encode)) {
            return failure(caliper_host::host_data_store().last_error());
        }
        break;
    }
    case Op::register_dataset: {
        if (!data.register_dataset(q.name, q.text))
            return failure(caliper_host::host_data_store().last_error());
        break;
    }
    case Op::put: {
        char digest[65]{};
        const uint8_t empty = 0;
        if (!artifacts.put(name, q.bytes.empty() ? &empty : q.bytes.data(), q.bytes.size(), q.id, digest))
            return failure("The app could not store the artifact.");
        result.text = digest;
        break;
    }
    case Op::path_of:
        if (const char* path = artifacts.path_of(name)) result.text = path;
        break;
    case Op::exists: result.flags = artifacts.exists(name); break;
    case Op::feed_info:
    case Op::feed_read: return serve_feed(q);
    default: return failure("Unknown instrument service request.");
    }
    return result;
}
} // namespace

struct Server::QueryState {
    RemoteQueryCancellation cancellation;
    std::atomic<Deadline::duration::rep> deadline{Deadline::max().time_since_epoch().count()};
};

struct Server::State {
    State(int fd, int peer_fd, bool status, QueryState& query)
        : fd(fd), peer_fd(peer_fd), status(status), query(query), worker([this] { serve(); finished.store(true); }) {}
    ~State() {
        disconnect(fd);
        worker.join();
        if (peer_fd >= 0) close_lane(peer_fd);
        close_lane(fd);
    }
    void serve() {
        caliper_host::DataStore::RemoteSession data(caliper_host::host_data_store(), query.cancellation);
        RemoteJobs jobs;
        std::set<uint64_t> open_runs;
        for (;;) {
            // The status lane also enforces the store deadline if the child stops
            // scheduling threads and cannot signal its own timeout.
            if (status && std::chrono::steady_clock::now().time_since_epoch().count() >= query.deadline.load()) break;
            const auto ready = wait_for_request(fd, status ? kRefreshMs : -1);
            if (ready < 0) break;
            if (ready == 0) continue;
            try {
                const auto timeout = std::chrono::milliseconds(kCallTimeoutMs);
                Message q;
                if (!read_message(fd, q, std::chrono::steady_clock::now() + timeout)) break;
                if (peer_fd >= 0) {
                    // Darwin can collect a socket held only by an unread SCM_RIGHTS
                    // message. The first request proves the child now owns its copy.
                    close_lane(peer_fd);
                    peer_fd = -1;
                }
                if (status != (q.op == Op::job || q.op == Op::feed_info || q.op == Op::feed_read)) break;
                if (!status) query.deadline.store((std::chrono::steady_clock::now() + timeout).time_since_epoch().count());
                auto r = q.op == Op::job ? jobs.job_update(q) : dispatch(q, query.cancellation, data);
                if (!status) query.deadline.store(Deadline::max().time_since_epoch().count());
                if (q.op == Op::begin_run && r.id) open_runs.insert(r.id);
                if (q.op == Op::end_run) open_runs.erase(q.id);
                if (!fits(r)) r = failure("The app reply exceeds the instrument service message limit.");
                if (!send_message(fd, r, std::chrono::steady_clock::now() + timeout)) break;
            } catch (const std::exception&) {
                break;
            }
        }
        query.cancellation.cancel();
        disconnect(fd);
        for (auto run : open_runs) local<CaliperMetricsV1_1>(CALIPER_METRICS_V1_1).end_run(run);
    }
    int fd;
    int peer_fd;
    bool status;
    QueryState& query;
    std::atomic<bool> finished{false};
    std::thread worker;
};

Server::Server() : query_(std::make_unique<QueryState>()) {}

std::unique_ptr<Server> Server::start(int frame_fd) {
    std::unique_ptr<Server> server(new Server);
    auto open = [&](bool status) -> std::unique_ptr<State> {
        int peer_fd = -1;
        int fd = open_lane(frame_fd, peer_fd);
        if (fd < 0) return {};
        try { return std::make_unique<State>(fd, peer_fd, status, *server->query_); }
        catch (...) { close_lane(fd); close_lane(peer_fd); return {}; }
    };
    server->stores_ = open(false);
    if (!server->stores_) return {};
    server->status_ = open(true);
    if (!server->status_) return {};
    return server;
}
Server::~Server() { query_->cancellation.cancel(); }
bool Server::finish() {
    query_->cancellation.cancel();
    disconnect(stores_->fd);
    disconnect(status_->fd);
    return stores_->finished.load() && status_->finished.load();
}
} // namespace caliper_surface::service
