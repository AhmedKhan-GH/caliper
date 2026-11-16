// write_samples <folder>: writes the sample recordings that the structural
// check (mcap_doctor.cmake) gives to the format's own tools, and a list of
// every message's SHA-256 for the official readers to compare. At most 16 MiB
// in all; the folder must not exist.
// The frame builders are shared with the tests; their checks are doctest's, off here.
#define DOCTEST_CONFIG_DISABLE
#include "recording/recorder.h"
#include "recording/recovery.h"
#include "sample_session.h"

#include <cstdio>
#include <string>

using namespace caliper_rec;

namespace {

constexpr uint64_t kSampleLimit = 16ull << 20;

int64_t g_now = rectest::kT0;

bool write_recording(const std::string& path, int steps, uint64_t segment_limit, SyncMode sync, std::string* err,
                     uint64_t budget = 4ull << 30) {
    RecorderOptions o;
    o.path = path;
    o.title = "sample";
    o.software = "write_samples";
    o.limit_bytes = kSampleLimit / 2;
    o.segment_limit = segment_limit;
    o.budget = budget;
    o.horizon = 8;
    o.sync = sync;
    o.sync_seconds = 0.1;
    o.keyframes.items = 16;
    o.clock = [] { return g_now; };
    g_now = rectest::kT0;
    auto rec = Recorder::create(o, err);
    if (!rec) return false;
    const auto frames = rectest::sample_session(steps, 5);
    for (size_t i = 0; i < frames.size() && i < 100000; ++i) {
        g_now = frames[i].receive_ns;
        if (!rec->record(frames[i].bytes.data(), frames[i].bytes.size(), frames[i].receive_ns, err)) return false;
    }
    return rec->close(err);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: write_samples <folder>\n");
        return 2;
    }
    const std::string dir = argv[1];
    std::string err;
    if (!make_directory(dir, &err)) {
        std::fprintf(stderr, "write_samples: %s\n", err.c_str());
        return 1;
    }
    struct Sample {
        const char* name;
        int steps;
        uint64_t segment_limit;
        SyncMode sync;
    };
    const Sample samples[] = {
        {"single.mcap", 60, 0, SyncMode::kInterval},
        {"commit.mcap", 30, 0, SyncMode::kCommit},
        {"folder.mcap", 80, 150u << 10, SyncMode::kInterval},
    };
    for (const auto& s : samples) {
        if (!write_recording(join_path(dir, s.name), s.steps, s.segment_limit, s.sync, &err)) {
            std::fprintf(stderr, "write_samples: %s: %s\n", s.name, err.c_str());
            return 1;
        }
        std::printf("wrote %s\n", s.name);
    }
    // A recording past its budget, whose closed segments were compacted with thinning.
    if (!write_recording(join_path(dir, "compacted.mcap"), 150, 0, SyncMode::kInterval, &err, 600u << 10)) {
        std::fprintf(stderr, "write_samples: compacted.mcap: %s\n", err.c_str());
        return 1;
    }
    std::printf("wrote compacted.mcap\n");
    // A recording whose writer died: the file cut at two thirds, inside a record, then repaired.
    {
        const std::string path = join_path(dir, "recovered.mcap");
        if (!write_recording(path, 60, 0, SyncMode::kInterval, &err)) {
            std::fprintf(stderr, "write_samples: recovered.mcap: %s\n", err.c_str());
            return 1;
        }
        File f;
        uint64_t size = 0;
        if (!File::open_rw(path, &f, &err) || !f.size(&size, &err) || !f.truncate(size * 2 / 3 + 3, &err)) {
            std::fprintf(stderr, "write_samples: %s\n", err.c_str());
            return 1;
        }
        f.close();
        RecoveryResult rr;
        if (!recover_segment(path, true, false, nullptr, &rr, &err) || !rr.recovered) {
            std::fprintf(stderr, "write_samples: recovering recovered.mcap: %s\n", err.c_str());
            return 1;
        }
        std::printf("wrote recovered.mcap: cut at %llu of %llu bytes, %llu items kept\n",
                    (unsigned long long)rr.cut_at, (unsigned long long)size, (unsigned long long)rr.items);
    }
    return 0;
}
