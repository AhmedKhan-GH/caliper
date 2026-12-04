#include "service_proxy.h"
#include "arrow_stream.h"
#include "feed_proxy.h"
#include <caliper/services/artifacts_v1.h>
#include <caliper/services/data_v1.h>
#include <caliper/services/log_v1.h>
#include <caliper/services/metrics_v1_1.h>
#include <cstring>

namespace caliper_surface::service {
namespace {
thread_local std::string data_error, metrics_error, artifact_path;

Message request(Op op, const char* name = nullptr, const char* text = nullptr) {
    Message m{op};
    if (!set_string(m.name, name) || !set_string(m.text, text))
        return failure("Text exceeds the instrument service message limit.");
    return m;
}

void log_line(CaliperLogLevel level, const char* line) {
    auto m = request(Op::log, nullptr, line);
    m.flags = level;
    if (m.op == Op::log) enqueue_log(std::move(m));
}

uint64_t begin_run(const char* experiment, const char* name) {
    return call(request(Op::begin_run, experiment, name)).id;
}

Message metric(Op op, uint64_t run, const char* tag = nullptr, int64_t step = 0) {
    auto m = request(op, tag);
    m.id = run;
    m.step = step;
    return m;
}
void end_run(uint64_t run) { call(metric(Op::end_run, run)); }
void scalar(uint64_t run, const char* tag, int64_t step, double value) {
    auto m = metric(Op::scalar, run, tag, step);
    m.value = value;
    call(std::move(m));
}
bool set_bytes(Message& m, const void* data, uint64_t size) {
    if (m.op == Op::error || size > kMessageBytes - m.name.size() - m.text.size() || (size && !data))
        return false;
    const auto* begin = static_cast<const uint8_t*>(data);
    if (size) m.bytes.assign(begin, begin + size);
    return true;
}
void histogram(uint64_t run, const char* tag, int64_t step, const float* values, int64_t count) {
    auto m = metric(Op::histogram, run, tag, step);
    if (count >= 0 && uint64_t(count) <= kMessageBytes / sizeof(float) &&
        set_bytes(m, values, count * sizeof(float))) call(std::move(m));
}
void image(uint64_t run, const char* tag, int64_t step, const CaliperTensor* t) {
    auto m = metric(Op::image, run, tag, step);
    if (!t || t->struct_size < sizeof(*t) || t->device != CALIPER_DEV_CPU ||
        t->dtype != CALIPER_DT_U8 || t->ndim != 3) {
        log_line(CALIPER_LOG_WARN, "metrics.v1: image() dropped a non-contiguous or non-CPU-u8-HWC tensor");
        return;
    }
    uint64_t size = 1;
    for (int i = 2; i >= 0; --i) {
        if (t->strides[i] != int64_t(size) || t->shape[i] < 0 ||
            t->shape[i] > INT32_MAX || (size && uint64_t(t->shape[i]) > kMessageBytes / size)) {
            log_line(CALIPER_LOG_WARN, "metrics.v1: image() dropped an invalid or oversized tensor");
            return;
        }
        m.shape[i] = uint32_t(t->shape[i]);
        size *= m.shape[i];
    }
    if (set_bytes(m, t->data, size)) call(std::move(m));
}
void hparams(uint64_t run, const char* text) { call(metric(Op::hparams, run, text)); }

bool table(Op op, const char* name, ArrowArrayStream* out, std::string& error) {
    if (!out) { error = "null output stream"; return false; }
    return decode_table(call(request(op, name)), out, error);
}
bool metrics_query(const char* sql, ArrowArrayStream* out) { return table(Op::metrics_query, sql, out, metrics_error); }
bool data_query(const char* sql, ArrowArrayStream* out) { return table(Op::data_query, sql, out, data_error); }
bool open_dataset(const char* name, ArrowArrayStream* out) { return table(Op::open_dataset, name, out, data_error); }
bool register_dataset(const char* name, const char* uri) {
    auto result = call(request(Op::register_dataset, name, uri));
    if (result.op != Op::ok) data_error = std::move(result.text);
    return result.op == Op::ok;
}

bool put(const char* name, const void* bytes, uint64_t len, uint64_t run, char digest[65]) {
    auto m = request(Op::put, name);
    m.id = run;
    if (!digest || !bytes || !set_bytes(m, bytes, len)) return false;
    auto result = call(std::move(m));
    if (result.op != Op::ok || result.text.size() != 64) return false;
    std::memcpy(digest, result.text.c_str(), 65);
    return true;
}
const char* path_of(const char* name) {
    if (!name) return nullptr;
    auto r = call(request(Op::path_of, name));
    artifact_path = std::move(r.text);
    return r.op == Op::ok && !artifact_path.empty() ? artifact_path.c_str() : nullptr;
}
bool exists(const char* name) { return name && call(request(Op::exists, name)).flags; }

const CaliperLogV1 log{sizeof(log), log_line};
const CaliperMetricsV1 metrics{sizeof(metrics), begin_run, end_run, scalar, histogram, image, hparams};
const CaliperMetricsV1_1 metrics11{sizeof(metrics11), begin_run, end_run, scalar, histogram, image,
    hparams, metrics_query, [] { return metrics_error.c_str(); }};
const CaliperDataV1 data{sizeof(data), data_query, register_dataset, open_dataset, [] { return data_error.c_str(); }};
const CaliperArtifactsV1 artifacts{sizeof(artifacts), put, path_of, exists};
} // namespace

const void* proxy_table(const char* id) {
    if (std::strcmp(id, CALIPER_LOG_V1) == 0) return &log;
    if (std::strcmp(id, CALIPER_METRICS_V1) == 0) return &metrics;
    if (std::strcmp(id, CALIPER_METRICS_V1_1) == 0) return &metrics11;
    if (std::strcmp(id, CALIPER_ARTIFACTS_V1) == 0) return &artifacts;
    if (std::strcmp(id, CALIPER_DATA_V1) == 0) return &data;
    return feed_table(id);
}

} // namespace caliper_surface::service
