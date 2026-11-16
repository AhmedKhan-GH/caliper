#include "recording/manifest.h"

#include <cstdio>

namespace caliper_rec {

using caliper_net::Json;

std::string segment_file_name(uint32_t n) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "seg-%05u.mcap", n);
    return buf;
}

int64_t segment_number(const std::string& name) {
    if (name.size() != 14 || name.compare(0, 4, "seg-") != 0 || name.compare(9, 5, ".mcap") != 0) return -1;
    int64_t v = 0;
    for (size_t i = 4; i < 9; ++i) {
        if (name[i] < '0' || name[i] > '9') return -1;
        v = v * 10 + (name[i] - '0');
    }
    return v;
}

std::string Manifest::to_json() const {
    Json m = Json::object();
    m.set("format", "caliper.recording");
    m.set("version", 1);
    m.set("profile", "caliper");
    m.set("uid", uid);
    m.set("created_unix_ns", created_unix_ns);
    m.set("generation", generation);
    m.set("config", config);
    Json segs = Json::array();
    for (const auto& s : segments) {
        Json o = Json::object();
        o.set("file", s.file);
        o.set("state", s.state);
        o.set("bytes", s.bytes);
        o.set("first_item", s.first_item);
        o.set("items", s.items);
        o.set("recovered", s.recovered);
        o.set("compactions", s.compactions);
        segs.push(std::move(o));
    }
    m.set("segments", std::move(segs));
    return m.dump();
}

bool Manifest::parse(const std::string& text, Manifest* out, std::string* err) {
    auto bad = [&](const std::string& why) {
        if (err) *err = "manifest: " + why;
        return false;
    };
    if (text.size() > kManifestMaxBytes) return bad("larger than 1 MiB");
    Json m;
    std::string why;
    if (!Json::parse(text.data(), text.size(), &m, &why) || !m.is_object()) return bad("not a JSON object: " + why);
    const Json* format = m.find("format");
    const Json* version = m.find("version");
    const Json* profile = m.find("profile");
    uint64_t ver = 0;
    if (!format || !format->is_string() || format->as_string() != "caliper.recording")
        return bad("format is not caliper.recording");
    if (!version || !version->get_u64(&ver) || ver != 1) return bad("version is not 1");
    if (!profile || !profile->is_string() || profile->as_string() != "caliper") return bad("profile is not caliper");
    Manifest r;
    const Json* uid = m.find("uid");
    if (!uid || !uid->is_string()) return bad("no uid");
    r.uid = uid->as_string();
    const Json* created = m.find("created_unix_ns");
    const Json* gen = m.find("generation");
    if (!created || !created->get_u64(&r.created_unix_ns) || !gen || !gen->get_u64(&r.generation))
        return bad("created_unix_ns or generation is not an unsigned integer");
    if (const Json* c = m.find("config")) r.config = *c;
    const Json* segs = m.find("segments");
    if (!segs || !segs->is_array()) return bad("segments is not a list");
    if (segs->size() > kManifestMaxSegments) return bad("more than 65,536 segments");
    for (const Json& s : segs->items()) {
        ManifestSegment g;
        const Json* file = s.find("file");
        const Json* state = s.find("state");
        const Json* rec = s.find("recovered");
        if (!s.is_object() || !file || !file->is_string() || !state || !state->is_string() || !rec || !rec->is_bool())
            return bad("a segment entry is malformed");
        g.file = file->as_string();
        g.state = state->as_string();
        g.recovered = rec->as_bool();
        if (segment_number(g.file) < 0) return bad("segment file '" + g.file + "' is not of the form seg-NNNNN.mcap");
        if (g.state != "open" && g.state != "closed") return bad("segment state '" + g.state + "'");
        const Json* bytes = s.find("bytes");
        const Json* first = s.find("first_item");
        const Json* items = s.find("items");
        const Json* comp = s.find("compactions");
        if (!bytes || !bytes->get_u64(&g.bytes) || !first || !first->get_u64(&g.first_item) || !items ||
            !items->get_u64(&g.items) || !comp || !comp->get_u64(&g.compactions))
            return bad("a segment's numbers are not unsigned integers");
        if (!r.segments.empty()) {
            if (g.first_item < r.segments.back().first_item) return bad("first_item decreases");
            if (segment_number(g.file) <= segment_number(r.segments.back().file)) return bad("segments out of order");
        }
        r.segments.push_back(std::move(g));
    }
    *out = std::move(r);
    return true;
}

bool Manifest::read(const std::string& path, Manifest* out, std::string* err) {
    File f;
    if (!File::open_ro(path, &f, err)) return false;
    uint64_t size = 0;
    if (!f.size(&size, err)) return false;
    if (size > kManifestMaxBytes) {
        if (err) *err = "manifest: larger than 1 MiB";
        return false;
    }
    std::string text((size_t)size, '\0');
    if (size && !f.read_at(0, &text[0], (size_t)size, err)) return false;
    return parse(text, out, err);
}

}  // namespace caliper_rec
