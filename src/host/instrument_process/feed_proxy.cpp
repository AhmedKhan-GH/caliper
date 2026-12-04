#include "feed_proxy.h"
#include "service_proxy.h"
#include "host_services.h"
#include "feed_store.h"

#include <algorithm>
#include <cstring>

namespace caliper_surface::service {
namespace {
caliper_host::FeedStore cache;
const CaliperFeedV1 feed{
    sizeof(feed), [] { return cache.caps(); }, [] { return cache.channel_count(); },
    [](uint32_t i, CaliperFeedChannelInfo* info) { return cache.channel_info(i, info); },
    [](const char* id, CaliperFeedSample* out, uint32_t max, uint64_t* cursor) {
        return cache.read(id, out, max, cursor);
    }, nullptr
};
} // namespace

const void* feed_table(const char* id) { return std::strcmp(id, CALIPER_FEED_V1) == 0 ? &feed : nullptr; }

Message serve_feed(const Message& q) {
    auto& store = caliper_host::host_feed_store();
    Message result{Op::ok};
    if (q.op == Op::feed_info) {
        result.flags = store.channel_count();
        CaliperFeedChannelInfo info{};
        info.struct_size = sizeof(info);
        if (q.id >= result.flags || !store.channel_info(uint32_t(q.id), &info)) return result;
        uint32_t capacity;
        if (!store.ring_state(info.id, &capacity, &result.id)) return failure("Unknown feed channel.");
        result.shape[0] = capacity;
        const auto* bytes = reinterpret_cast<const uint8_t*>(&info);
        result.bytes.assign(bytes, bytes + sizeof(info));
        return result;
    }
    uint32_t capacity;
    uint64_t newest;
    if (!store.ring_state(q.name, &capacity, &newest)) return failure("Unknown feed channel.");
    if (capacity > kMessageBytes / sizeof(CaliperFeedSample)) return failure("Feed ring exceeds the message limit.");
    if (q.id >= newest) return result;
    // A zero cursor requests the entire retained tail, including its original sequence numbers.
    // The ring can advance after ring_state(). Request its full capacity so the first
    // tail, or the tail after an overrun, comes from one read under the channel lock.
    thread_local std::vector<CaliperFeedSample> samples;
    samples.resize(capacity);
    auto cursor = q.id;
    const auto count = store.read(q.name.c_str(), samples.data(), capacity, &cursor);
    auto* begin = reinterpret_cast<const uint8_t*>(samples.data());
    result.bytes.assign(begin, begin + count * sizeof(samples[0]));
    return result;
}

// Only the service worker modifies the cache. Readers take the same short local
// ring locks as in-process instruments and never wait for a socket or app store.
void refresh_feed() {
    for (uint32_t i = 0;; ++i) {
        Message q{Op::feed_info};
        q.id = i;
        auto r = call(std::move(q));
        if (r.op != Op::ok || i >= r.flags || r.bytes.size() != sizeof(CaliperFeedChannelInfo)) return;
        CaliperFeedChannelInfo info{};
        std::memcpy(&info, r.bytes.data(), sizeof(info));
        if (!r.shape[0] || r.shape[0] > kMessageBytes / sizeof(CaliperFeedSample) ||
            !memchr(info.id, 0, sizeof(info.id)) || !memchr(info.name, 0, sizeof(info.name)) ||
            !memchr(info.units, 0, sizeof(info.units))) return;
        uint64_t cursor = 0;
        if (!cache.ring_state(info.id, nullptr, &cursor))
            cache.add_channel(info.id, info.name, info.units, info.nominal_hz, r.shape[0]);
        if (cursor != r.id) {
            Message read{Op::feed_read};
            read.name = info.id;
            read.id = cursor;
            auto batch = call(std::move(read));
            if (batch.op != Op::ok || batch.bytes.size() % sizeof(CaliperFeedSample)) return;
            cache.import_samples(info.id, batch.bytes.data(), batch.bytes.size() / sizeof(CaliperFeedSample));
        }
        if (i + 1 == r.flags) return;
    }
}
} // namespace caliper_surface::service
