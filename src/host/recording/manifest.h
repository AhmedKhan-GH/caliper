#pragma once
// manifest.h: manifest.json of a recording that became a folder of segments
// (design/recordings.md, "Segments and the manifest"). It is replaced as a
// whole through replace_file(): written to manifest.json.tmp, synced, renamed
// over manifest.json, and the folder synced.
#include "net/json.h"
#include "recording/file_io.h"

#include <cstdint>
#include <string>
#include <vector>

namespace caliper_rec {

constexpr const char* kManifestName = "manifest.json";
constexpr const char* kLockName = "LOCK";
constexpr uint64_t kManifestMaxBytes = 1ull << 20;
constexpr size_t kManifestMaxSegments = 65536;

struct ManifestSegment {
    std::string file;           // seg-NNNNN.mcap
    std::string state;          // open or closed
    uint64_t bytes = 0;
    uint64_t first_item = 0;
    uint64_t items = 0;
    bool recovered = false;
    uint64_t compactions = 0;
};

struct Manifest {
    std::string uid;
    uint64_t created_unix_ns = 0;
    uint64_t generation = 0;
    caliper_net::Json config = caliper_net::Json::object();
    std::vector<ManifestSegment> segments;

    std::string to_json() const;
    // Checks of design/recordings.md, "Limits of the format": at most 1 MiB and
    // 65,536 segments, file names seg-NNNNN.mcap and never a path, first_item
    // increasing.
    static bool parse(const std::string& text, Manifest* out, std::string* err);
    static bool read(const std::string& path, Manifest* out, std::string* err);
};

// "seg-00042.mcap" for 42.
std::string segment_file_name(uint32_t n);
// The number of a name of that form, or -1.
int64_t segment_number(const std::string& name);

}  // namespace caliper_rec
